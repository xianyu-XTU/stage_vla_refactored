"""用仓库已验证的 REACH/GRASP/LIFT 三个权重跑链，抓取 LIFT 通过瞬间的仿真状态，
作为 TRANSPORT 阶段训练的入口快照（格式与 train_rl_from_scratch 的 SnapshotBuffer 一致）。"""

import argparse
import sys
import time
from pathlib import Path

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

PREFIX_STAGES = ("REACH", "GRASP", "LIFT")
NEXT_STAGE = "TRANSPORT"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-count", type=int, default=2048)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=61081)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="output/rl_from_scratch/snapshots/transport_entry.pt")
    ap.add_argument("--headless", action="store_true", help="ignored, always headless")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = TwoCubeStackConfig()
    repo_root = Path("/home/xtu/stage_vla")

    env = create_eval_env(num_envs=args.num_envs, device=args.device, seed=args.seed)
    nets = load_stage_networks(repo_root, None, ACTION_LIST, device)
    num_envs = env.unwrapped.num_envs
    state_reader = FrankaStateReader(environment=env, stable_steps=cfg.stable_steps, device=device)
    controller = FrankaController(environment=env, device=device)

    collected = {k: [] for k in ("joint_pos", "joint_vel", "cube_1_state", "cube_2_state", "prev_action")}
    total = 0
    batch_idx = 0

    while total < args.target_count:
        batch_idx += 1
        env.reset()
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        env.unwrapped.scene.update(dt=0.0)

        stage_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        lost_grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
        done = torch.zeros(num_envs, dtype=torch.bool, device=device)

        state = state_reader.read_state()
        lift_ref_z = state["object_position"][:, 2].clone()
        max_total_steps = sum(cfg.max_steps(s) for s in PREFIX_STAGES)

        captured_this_batch = 0
        for _ in range(max_total_steps):
            if bool(done.all()):
                break

            if hasattr(state_reader, "previous_action"):
                state_reader.previous_action = prev_action.clone()
            if hasattr(state_reader, "stable_count"):
                state_reader.stable_count = stable_count.clone()
            if hasattr(state_reader, "step_count"):
                state_reader.step_count = stage_steps.clone()

            reach_obs = state_reader.reach_observation(state=state)
            skill_obs = state_reader.skill_observation(state=state)

            full_actions = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
            isaac_actions = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)

            for s_i, s_name in enumerate(PREFIX_STAGES):
                mask = (~done) & (stage_idx == s_i)
                if not bool(mask.any()):
                    continue
                obs = reach_obs if s_name == "REACH" else skill_obs
                net_in = slice_network_input(s_name, obs[mask])
                net_out = nets[s_name](net_in)
                act_5 = expand_to_full_action(s_name, net_out)
                full_actions[mask] = act_5

                tmp_full = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
                tmp_full[mask] = act_5
                isaac_all = controller.to_isaac_action(s_name, tmp_full, state=state)
                isaac_actions[mask] = isaac_all[mask]

            env.step(isaac_actions)
            prev_action = torch.where(done.unsqueeze(-1), prev_action, full_actions)
            stage_steps[~done] += 1

            state = state_reader.read_state()

            for s_i, s_name in enumerate(PREFIX_STAGES):
                mask = (~done) & (stage_idx == s_i)
                if not bool(mask.any()):
                    continue

                ready, failed = check_stage_ready_and_failure(
                    s_name, cfg, state, lift_ref_z, lost_grasp_count, mask
                )
                stable_count[mask] = torch.where(
                    ready[mask] & (~failed[mask]),
                    stable_count[mask] + 1,
                    torch.zeros_like(stable_count[mask]),
                )
                passed = mask & (stable_count >= cfg.stable_steps) & (~failed)
                timed_out = mask & (~passed) & (~failed) & (stage_steps >= cfg.max_steps(s_name))

                if bool(failed.any()):
                    done |= failed
                if bool(timed_out.any()):
                    done |= timed_out

                if bool(passed.any()):
                    if s_name == PREFIX_STAGES[-1]:
                        # LIFT 通过 = TRANSPORT 入口，抓状态
                        ids = torch.nonzero(passed, as_tuple=False).squeeze(-1)
                        snap = tr.capture_sim_state(env, ids, prev_action)
                        for k in collected:
                            collected[k].append(snap[k])
                        captured_this_batch += int(ids.numel())
                        total += int(ids.numel())
                        done |= passed
                    else:
                        stage_idx[passed] = s_i + 1
                        stage_steps[passed] = 0
                        stable_count[passed] = 0
                        lost_grasp_count[passed] = 0
                        if PREFIX_STAGES[s_i + 1] == "LIFT":
                            lift_ref_z[passed] = state["object_position"][passed, 2]

            if total >= args.target_count:
                break

        print(
            f"[GEN] batch={batch_idx} batch_snap={captured_this_batch} total={total}/{args.target_count}",
            flush=True,
        )

    merged = {k: torch.cat(v, dim=0)[: args.target_count] for k, v in collected.items()}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_path)
    print(
        f"[GEN] saved {merged['joint_pos'].shape[0]} snapshots -> {out_path} "
        f"(joint_pos={tuple(merged['joint_pos'].shape)})",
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
print(f"GEN_EXIT={rc}", flush=True)
