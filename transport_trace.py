"""诊断：可视化 TRANSPORT 阶段 32 个环境的 rel_xy 轨迹，判断是"卡在阈值附近"还是"根本不动"。"""

import sys

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

sys.path.insert(0, "/home/xtu/stage_vla")

import torch  # noqa: E402

import train_rl_from_scratch as tr  # noqa: E402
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
    nets = load_stage_networks("/home/xtu/stage_vla", None, ACTION_LIST, device)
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
                    done |= passed
                else:
                    stage_idx[passed] = s_i + 1
                    stage_steps[passed] = 0
                    stable_count[passed] = 0
                    lost_grasp[passed] = 0
                    if s_name == "GRASP":
                        lift_ref_z[passed] = state["object_position"][passed, 2]

        tr_mask = (~done) & (stage_idx == 3)
        if bool(stage_idx.eq(3).any()) and step % 25 == 0:
            rel_xy = torch.linalg.norm(state["object_position"][:, :2] - state["support_position"][:, :2], dim=-1)
            obj_speed = state["object_speed"].view(-1)
            grasp = state["physical_grasp"].bool().view(-1)
            print(
                f"[TRACE] step={step:3d} in_transport={int(stage_idx.eq(3).sum())} active={int(tr_mask.sum())} "
                f"rel_xy mean={float(rel_xy[tr_mask].mean()) if bool(tr_mask.any()) else -1:.4f} "
                f"min={float(rel_xy[tr_mask].min()) if bool(tr_mask.any()) else -1:.4f} "
                f"max={float(rel_xy[tr_mask].max()) if bool(tr_mask.any()) else -1:.4f} "
                f"speed={float(obj_speed[tr_mask].mean()) if bool(tr_mask.any()) else -1:.4f} "
                f"grasp={int(grasp[tr_mask].sum()) if bool(tr_mask.any()) else 0}",
                flush=True,
            )

    rel_xy = torch.linalg.norm(state["object_position"][:, :2] - state["support_position"][:, :2], dim=-1)
    print(f"[TRACE] FINAL stage_idx={stage_idx.tolist()}", flush=True)
    print(f"[TRACE] FINAL rel_xy={[round(float(v), 4) for v in rel_xy]}", flush=True)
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
print(f"TRACE_EXIT={rc}", flush=True)
