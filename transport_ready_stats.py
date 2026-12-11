"""诊断：统计 TRANSPORT 阶段每个环境在判据各分项上的达标情况与最长连续达标长度。"""

import sys
from pathlib import Path

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

sys.path.insert(0, "/home/xtu/stage_vla")

import torch  # noqa: E402

from eval_policy_500 import (  # noqa: E402
    create_eval_env,
    expand_to_full_action,
    check_stage_ready_and_failure,
    load_stage_networks,
    slice_network_input,
)
from action.action_list import ACTION_LIST  # noqa: E402
from action.franka.controller.franka_controller import FrankaController  # noqa: E402
from action.franka.observation.franka_state_reader import FrankaStateReader  # noqa: E402
from task.two_cube_stack import TwoCubeStackConfig  # noqa: E402

PREFIX = ("REACH", "GRASP", "LIFT")
STAGES = ("REACH", "GRASP", "LIFT", "TRANSPORT")


@torch.inference_mode()
def main() -> int:
    torch.manual_seed(61081)
    device = torch.device("cuda:0")
    cfg = TwoCubeStackConfig()

    env = create_eval_env(num_envs=32, device="cuda:0", seed=61081)
    nets = load_stage_networks(Path("/home/xtu/stage_vla"), None, ACTION_LIST, device)
    for net in nets.values():
        net.requires_grad_(False)

    num_envs = env.unwrapped.num_envs
    reader = FrankaStateReader(environment=env, stable_steps=cfg.stable_steps, device=device)
    controller = FrankaController(environment=env, device=device)

    env.reset()
    env.unwrapped.scene.write_data_to_sim()
    env.unwrapped.sim.forward()
    env.unwrapped.scene.update(dt=0.0)

    stage_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
    stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
    lost_grasp = torch.zeros(num_envs, dtype=torch.long, device=device)
    prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
    done = torch.zeros(num_envs, dtype=torch.bool, device=device)

    n_xy_ok = torch.zeros(num_envs, dtype=torch.long, device=device)
    n_grasp_ok = torch.zeros(num_envs, dtype=torch.long, device=device)
    n_speed_ok = torch.zeros(num_envs, dtype=torch.long, device=device)
    n_ready = torch.zeros(num_envs, dtype=torch.long, device=device)
    n_tr_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    cur_streak = torch.zeros(num_envs, dtype=torch.long, device=device)
    max_streak = torch.zeros(num_envs, dtype=torch.long, device=device)
    pass_count = 0

    state = reader.read_state()
    lift_ref_z = state["object_position"][:, 2].clone()

    max_steps = sum(cfg.max_steps(s) for s in PREFIX) + cfg.max_steps("TRANSPORT")
    for step in range(max_steps):
        if bool(done.all()):
            break
        reader.previous_action = prev_action.clone()
        reader.stable_count = stable_count.clone()
        reader.step_count = stage_steps.clone()
        reach_obs = reader.reach_observation(state=state)
        skill_obs = reader.skill_observation(state=state)

        full_actions = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
        isaac_actions = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
        for s_i, s_name in enumerate(STAGES):
            mask = (~done) & (stage_idx == s_i)
            if not bool(mask.any()):
                continue
            obs = reach_obs if s_name == "REACH" else skill_obs
            act_5 = expand_to_full_action(s_name, nets[s_name](slice_network_input(s_name, obs[mask])))
            full_actions[mask] = act_5
            tmp = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
            tmp[mask] = act_5
            isaac_all = controller.to_isaac_action(s_name, tmp, state=state)
            isaac_actions[mask] = isaac_all[mask]

        env.step(isaac_actions)
        prev_action = torch.where(done.unsqueeze(-1), prev_action, full_actions)
        stage_steps[~done] += 1
        state = reader.read_state()

        tr_mask = (~done) & (stage_idx == 3)
        if bool(tr_mask.any()):
            rel_xy = torch.linalg.norm(
                state["object_position"][:, :2] - state["support_position"][:, :2], dim=-1
            )
            speed = state["object_speed"].view(-1)
            ang = torch.linalg.norm(state["object_angular_velocity"], dim=-1)
            grasp = state["physical_grasp"].bool().view(-1)
            xy_ok = rel_xy <= cfg.transport_xy_m
            g_ok = grasp
            s_ok = speed <= cfg.transport_speed_mps
            full = xy_ok & g_ok & s_ok & (ang <= cfg.transport_angular_speed_radps)
            n_tr_steps[tr_mask] += 1
            n_xy_ok[tr_mask] += xy_ok[tr_mask].long()
            n_grasp_ok[tr_mask] += g_ok[tr_mask].long()
            n_speed_ok[tr_mask] += s_ok[tr_mask].long()
            n_ready[tr_mask] += full[tr_mask].long()
            cur_streak[tr_mask] = torch.where(
                full[tr_mask], cur_streak[tr_mask] + 1, torch.zeros_like(cur_streak[tr_mask])
            )
            max_streak[tr_mask] = torch.maximum(max_streak[tr_mask], cur_streak[tr_mask])

        for s_i, s_name in enumerate(STAGES):
            mask = (~done) & (stage_idx == s_i)
            if not bool(mask.any()):
                continue
            ready, failed = check_stage_ready_and_failure(s_name, cfg, state, lift_ref_z, lost_grasp, mask)
            stable_count[mask] = torch.where(
                ready[mask] & (~failed[mask]), stable_count[mask] + 1, torch.zeros_like(stable_count[mask])
            )
            passed = mask & (stable_count >= cfg.stable_steps) & (~failed)
            timed_out = mask & (~passed) & (~failed) & (stage_steps >= cfg.max_steps(s_name))
            if bool(failed.any()):
                done |= failed
            if bool(timed_out.any()):
                done |= timed_out
            if bool(passed.any()):
                if s_name == "TRANSPORT":
                    pass_count += int(passed.sum())
                    done |= passed
                else:
                    stage_idx[passed] = s_i + 1
                    stage_steps[passed] = 0
                    stable_count[passed] = 0
                    lost_grasp[passed] = 0
                    if s_name == "GRASP":
                        lift_ref_z[passed] = state["object_position"][passed, 2]

    print(f"[STATS] transport_passed={pass_count}/{num_envs}", flush=True)
    print(f"[STATS] tr_steps={n_tr_steps.tolist()}", flush=True)
    print(f"[STATS] xy_ok={n_xy_ok.tolist()}", flush=True)
    print(f"[STATS] grasp_ok={n_grasp_ok.tolist()}", flush=True)
    print(f"[STATS] speed_ok={n_speed_ok.tolist()}", flush=True)
    print(f"[STATS] full_ready={n_ready.tolist()}", flush=True)
    print(f"[STATS] max_streak={max_streak.tolist()}", flush=True)
    print(
        f"[STATS] ratio xy={float(n_xy_ok.sum()) / max(1, int(n_tr_steps.sum())):.3f} "
        f"speed={float(n_speed_ok.sum()) / max(1, int(n_tr_steps.sum())):.3f} "
        f"full={float(n_ready.sum()) / max(1, int(n_tr_steps.sum())):.3f}",
        flush=True,
    )
    env.close()
    return 0


try:
    rc = main()
except Exception:
    import traceback

    traceback.print_exc()
    rc = 1
finally:
    app.close()
print(f"STATS_EXIT={rc}", flush=True)
