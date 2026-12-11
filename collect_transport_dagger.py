"""TRANSPORT P-D Probe & DAgger Dataset Collector for stage_vla_refactored (Isaac Lab 3.0).

Supports two modes:
  1) --probe-episodes N: Evaluate the 8-stage chain with a smooth near-target P-D settling
     controller active ONLY inside TRANSPORT when rel_xy < pd_radius_m, to measure the
     achievable upper bound without modifying any weights.
  2) --collect-episodes N: Roll out the true 8-stage entry (REACH -> GRASP -> LIFT -> TRANSPORT),
     record (skill_obs_55d, pd_expert_action_5d) during TRANSPORT on successful trajectories,
     oversample near-target frames (rel_xy < 0.065m), and save a .pt dataset compatible with
     `train_action.py --action TRANSPORT`.

Usage (Ubuntu / Isaac Lab 3.0):
  # Step 1: 15-min upper-bound probe (no weight changes)
  ~/IsaacLab/isaaclab.sh -p collect_transport_dagger.py --probe-episodes 500 --num-envs 32 --headless

  # Step 2: Collect DAgger dataset from real entry distribution
  ~/IsaacLab/isaaclab.sh -p collect_transport_dagger.py --collect-episodes 320 --num-envs 32 --output output/transport_dagger.pt --headless
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

STAGE_SEQUENCE: tuple[str, ...] = (
    "REACH",
    "GRASP",
    "LIFT",
    "TRANSPORT",
    "ALIGN",
    "DESCEND",
    "RELEASE_STABILIZE",
    "RETREAT",
)


def resolve_symbol(spec: Any) -> Any:
    if not isinstance(spec, str):
        return spec
    if ":" in spec:
        module_name, attr_name = spec.split(":", 1)
    else:
        module_name, attr_name = spec.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr_name)


def slice_network_input(action_name: str, obs: torch.Tensor) -> torch.Tensor:
    if action_name == "DESCEND":
        return obs[:, :3]
    if action_name == "RETREAT":
        return obs[:, 5:6]
    return obs


def expand_to_full_action(action_name: str, net_out: torch.Tensor) -> torch.Tensor:
    batch, device, dtype = net_out.shape[0], net_out.device, net_out.dtype
    if action_name == "DESCEND":
        full = torch.cat([net_out, torch.zeros((batch, 1), device=device, dtype=dtype), -torch.ones((batch, 1), device=device, dtype=dtype)], dim=-1)
    elif action_name == "RELEASE_STABILIZE":
        full = torch.cat([torch.zeros((batch, 4), device=device, dtype=dtype), net_out], dim=-1)
    elif action_name == "RETREAT":
        full = torch.cat([torch.zeros((batch, 2), device=device, dtype=dtype), net_out, torch.zeros((batch, 1), device=device, dtype=dtype), torch.ones((batch, 1), device=device, dtype=dtype)], dim=-1)
    else:
        full = net_out
    return torch.clamp(full, -1.0, 1.0)


def _resolve_stack_task_id(gym_mod, explicit_task_id: str | None = None) -> str:
    if explicit_task_id:
        return explicit_task_id
    registered = set(gym_mod.registry.keys())
    for candidate in (
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        "IsaacContrib-Stack-Cube-Franka-IK-Rel-v0",
        "Isaac-Stack-Cube-Franka-IK-Rel-v0",
    ):
        if candidate in registered:
            return candidate
    fuzzy = sorted(tid for tid in registered if "Stack-Cube-Franka-IK-Rel" in tid)
    if fuzzy:
        return fuzzy[0]
    raise RuntimeError("未找到 Franka 堆叠任务 ID，请通过 --task-id 指定。")


def create_env(num_envs: int, device: str, seed: int, task_id: str | None = None):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    for extra_pkg in ("isaaclab_contrib_tasks", "isaaclab_contrib"):
        try:
            importlib.import_module(extra_pkg)
        except ImportError:
            pass

    from isaaclab_tasks.utils import parse_env_cfg
    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg

    resolved = _resolve_stack_task_id(gym, task_id)
    env_cfg = parse_env_cfg(resolved, device=device, num_envs=num_envs, use_fabric=True)
    env_cfg.seed = seed

    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "arm_action"):
        env_cfg.actions.arm_action.scale = 1.0
    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "gripper_action"):
        env_cfg.actions.gripper_action = FrankaGripperActionCfg(
            asset_name="robot", joint_names=["panda_finger.*"]
        )
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "robot") and "panda_hand" in env_cfg.scene.robot.actuators:
        hand = env_cfg.scene.robot.actuators["panda_hand"]
        if hasattr(hand, "joint_effort_limit"):
            if hasattr(hand, "effort_limit_sim"):
                hand.effort_limit_sim = None
            hand.joint_effort_limit = 40.0
    if hasattr(env_cfg, "terminations"):
        for attr in list(vars(env_cfg.terminations).keys()):
            if not attr.startswith("_"):
                setattr(env_cfg.terminations, attr, None)

    install_finger_contact_sensors(env_cfg)
    return gym.make(resolved, cfg=env_cfg)


def compute_transport_pd_blend(
    base_act_5: torch.Tensor,
    state: dict[str, torch.Tensor],
    step_limit_m: float = 0.005,
    pd_radius_m: float = 0.060,
    kp: float = 0.35,
    kd: float = 0.06,
    target_z_offset_m: float = 0.065,
) -> torch.Tensor:
    """Blend base policy action with a damped P-D settler when rel_xy < pd_radius_m."""
    obj_pos = state["object_position"]
    sup_pos = state["support_position"]
    obj_vel = state["object_velocity"]

    err_xy = sup_pos[:, :2] - obj_pos[:, :2]
    rel_xy = torch.linalg.norm(err_xy, dim=-1, keepdim=True)

    # Desired displacement in meters, then normalize to [-1, 1] by controller step_limit_m.
    # z is NOT re-targeted: only vertical velocity is damped, so carried height is held.
    delta_xy = kp * err_xy - kd * obj_vel[:, :2]
    delta_z = -0.05 * obj_vel[:, 2:3]
    pd_xyz = torch.clamp(torch.cat([delta_xy, delta_z], dim=-1) / max(step_limit_m, 1e-6), -1.0, 1.0)

    pd_act = torch.zeros_like(base_act_5)
    pd_act[:, :3] = pd_xyz
    pd_act[:, 3] = 0.0   # zero dyaw so angular speed stays well below 1.0 rad/s
    pd_act[:, 4] = -1.0  # keep gripper firmly closed

    # Smooth transition weight: 0 outside pd_radius_m, 1 inside 0.75 * pd_radius_m
    alpha = torch.clamp((pd_radius_m - rel_xy) / (0.25 * pd_radius_m), 0.0, 1.0)
    blended = (1.0 - alpha) * base_act_5 + alpha * pd_act
    blended[:, 4] = -1.0
    return torch.clamp(blended, -1.0, 1.0)


@torch.inference_mode()
def run_pd_probe_and_collect(
    env,
    nets: dict[str, torch.nn.Module],
    controller,
    state_reader,
    cfg,
    target_episodes: int,
    device: torch.device,
    pd_radius_m: float,
    kp: float,
    kd: float,
    collect_dagger: bool,
    near_oversample: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    num_envs = env.unwrapped.num_envs
    step_limit_m = float(controller.translation_limits_m.get("TRANSPORT", 0.005))

    stats = {s: {"reached": 0, "passed": 0, "failed": 0, "timed_out": 0} for s in STAGE_SEQUENCE}
    total_episodes = 0
    total_success = 0

    ep_obs_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    ep_act_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    ep_relxy_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    saved_obs: list[torch.Tensor] = []
    saved_act: list[torch.Tensor] = []

    t0 = time.time()
    while total_episodes < target_episodes:
        active_count = min(num_envs, target_episodes - total_episodes)
        active_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        active_mask[:active_count] = True

        env.reset()
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        env.unwrapped.scene.update(dt=0.0)

        for i in range(num_envs):
            ep_obs_buf[i].clear()
            ep_act_buf[i].clear()
            ep_relxy_buf[i].clear()

        stage_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        lost_grasp = torch.zeros(num_envs, dtype=torch.long, device=device)
        prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
        done = ~active_mask

        state = state_reader.read_state()
        lift_ref_z = state["object_position"][:, 2].clone()
        stats["REACH"]["reached"] += active_count
        max_total_steps = sum(cfg.max_steps(s) for s in STAGE_SEQUENCE)

        for _ in range(max_total_steps):
            if bool(done.all()):
                break

            state_reader.previous_action = prev_action.clone()
            state_reader.stable_count = stable_count.clone()
            state_reader.step_count = stage_steps.clone()

            reach_obs = state_reader.reach_observation(state=state)
            skill_obs = state_reader.skill_observation(state=state)

            full_actions = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
            isaac_actions = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)

            for s_i, s_name in enumerate(STAGE_SEQUENCE):
                mask = (~done) & (stage_idx == s_i)
                if not bool(mask.any()):
                    continue
                obs = reach_obs if s_name == "REACH" else skill_obs
                act_5 = expand_to_full_action(s_name, nets[s_name](slice_network_input(s_name, obs[mask])))

                if s_name == "TRANSPORT":
                    masked_state = {k: v[mask] for k, v in state.items() if isinstance(v, torch.Tensor)}
                    act_5 = compute_transport_pd_blend(
                        act_5, masked_state, step_limit_m=step_limit_m, pd_radius_m=pd_radius_m, kp=kp, kd=kd
                    )
                    if collect_dagger:
                        rel_xy_m = torch.linalg.norm(
                            masked_state["object_position"][:, :2] - masked_state["support_position"][:, :2], dim=-1
                        )
                        idxs = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
                        for local_j, env_i in enumerate(idxs):
                            ep_obs_buf[env_i].append(skill_obs[env_i].cpu())
                            ep_act_buf[env_i].append(act_5[local_j].cpu())
                            ep_relxy_buf[env_i].append(rel_xy_m[local_j].cpu())

                full_actions[mask] = act_5
                tmp_full = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
                tmp_full[mask] = act_5
                isaac_actions[mask] = controller.to_isaac_action(s_name, tmp_full, state=state)[mask]

            env.step(isaac_actions)
            prev_action = torch.where(done.unsqueeze(-1), prev_action, full_actions)
            stage_steps[~done] += 1
            state = state_reader.read_state()

            obj_pos, sup_pos = state["object_position"], state["support_position"]
            ee_pos = state["end_effector"]
            left_tip, right_tip = state["left_tip"], state["right_tip"]
            grasp_target = state["grasp_target"]
            gripper_open = state["gripper_open"].bool().view(-1)
            phys_grasp = state["physical_grasp"].bool().view(-1)
            obj_speed = state["object_speed"].view(-1)
            obj_ang_speed = torch.linalg.norm(state["object_angular_velocity"], dim=-1)
            rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
            rel_z = obj_pos[:, 2] - sup_pos[:, 2]

            for s_i, s_name in enumerate(STAGE_SEQUENCE):
                mask = (~done) & (stage_idx == s_i)
                if not bool(mask.any()):
                    continue

                ready = torch.zeros_like(mask)
                failed = torch.zeros_like(mask)
                if s_name == "REACH":
                    tip_mid = 0.5 * (left_tip + right_tip)
                    ready = (
                        (torch.linalg.norm(tip_mid[:, :2] - grasp_target[:, :2], dim=-1) <= cfg.pregrasp_tip_xy_m)
                        & ((tip_mid[:, 2] - grasp_target[:, 2] - cfg.pregrasp_tip_height_m).abs() <= cfg.pregrasp_tip_z_tolerance_m)
                        & gripper_open
                    )
                elif s_name == "GRASP":
                    ready = phys_grasp
                elif s_name == "LIFT":
                    lost_grasp[mask] = torch.where(phys_grasp[mask], torch.zeros_like(lost_grasp[mask]), lost_grasp[mask] + 1)
                    failed = lost_grasp >= 2
                    ready = phys_grasp & ((obj_pos[:, 2] - lift_ref_z) >= cfg.lift_height_m)
                elif s_name == "TRANSPORT":
                    lost_grasp[mask] = torch.where(phys_grasp[mask], torch.zeros_like(lost_grasp[mask]), lost_grasp[mask] + 1)
                    failed = lost_grasp >= 2
                    ready = phys_grasp & (rel_xy <= cfg.transport_xy_m) & (obj_speed <= cfg.transport_speed_mps) & (obj_ang_speed <= cfg.transport_angular_speed_radps)
                elif s_name == "ALIGN":
                    lost_grasp[mask] = torch.where(phys_grasp[mask], torch.zeros_like(lost_grasp[mask]), lost_grasp[mask] + 1)
                    failed = lost_grasp >= 2
                    ready = phys_grasp & (rel_xy <= cfg.align_xy_m) & ((rel_z - cfg.align_height_m).abs() <= cfg.align_height_tolerance_m) & (obj_speed <= cfg.transport_speed_mps)
                elif s_name == "DESCEND":
                    lost_grasp[mask] = torch.where(phys_grasp[mask], torch.zeros_like(lost_grasp[mask]), lost_grasp[mask] + 1)
                    failed = lost_grasp >= 2
                    ready = phys_grasp & (rel_xy <= cfg.align_xy_m) & ((rel_z - cfg.stack_center_separation_m).abs() <= cfg.descend_height_tolerance_m) & (obj_speed <= cfg.transport_speed_mps)
                elif s_name == "RELEASE_STABILIZE":
                    failed = (rel_z < 0.025) | (rel_xy > 0.15)
                    ready = gripper_open & (rel_xy <= cfg.release_xy_m) & ((rel_z - cfg.stack_center_separation_m).abs() <= cfg.release_height_tolerance_m) & (obj_speed <= cfg.transport_speed_mps)
                elif s_name == "RETREAT":
                    failed = (rel_z < 0.025) | (rel_xy > 0.15)
                    rel_ok = gripper_open & (rel_xy <= cfg.release_xy_m) & ((rel_z - cfg.stack_center_separation_m).abs() <= cfg.release_height_tolerance_m) & (obj_speed <= cfg.transport_speed_mps)
                    ready = rel_ok & (torch.linalg.norm(ee_pos - obj_pos, dim=-1) >= cfg.retreat_distance_m) & ((ee_pos[:, 2] - obj_pos[:, 2]) >= cfg.retreat_height_m)

                ready &= mask
                failed &= mask
                stable_count[mask] = torch.where(ready[mask] & (~failed[mask]), stable_count[mask] + 1, torch.zeros_like(stable_count[mask]))
                passed = mask & (stable_count >= cfg.stable_steps) & (~failed)
                timed_out = mask & (~passed) & (~failed) & (stage_steps >= cfg.max_steps(s_name))

                stats[s_name]["failed"] += int(failed.sum().item())
                stats[s_name]["timed_out"] += int(timed_out.sum().item())
                stats[s_name]["passed"] += int(passed.sum().item())

                if os.environ.get("DEBUG_LIFT") == "1" and s_name == "LIFT" and bool(failed.any()):
                    for env_i in torch.nonzero(failed, as_tuple=False).squeeze(-1).tolist()[:6]:
                        print(
                            f"[DBG] env{env_i} LIFT fail @step{int(stage_steps[env_i])} "
                            f"grasp={bool(phys_grasp[env_i])} lost={int(lost_grasp[env_i])} "
                            f"dz={float(obj_pos[env_i, 2] - lift_ref_z[env_i]):.4f} "
                            f"grip_q={state['gripper_position'][env_i].tolist()} "
                            f"grip_cmd={float(isaac_actions[env_i, 6]):.3f} "
                            f"force={state['force'][env_i].tolist()}",
                            flush=True,
                        )
                done |= failed | timed_out

                # Save TRANSPORT trajectory samples immediately when TRANSPORT passes
                if collect_dagger and s_name == "TRANSPORT" and bool(passed.any()):
                    for env_i in torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist():
                        obs_seq = torch.stack(ep_obs_buf[env_i], dim=0)
                        act_seq = torch.stack(ep_act_buf[env_i], dim=0)
                        rxy_seq = torch.stack(ep_relxy_buf[env_i], dim=0)
                        saved_obs.append(obs_seq)
                        saved_act.append(act_seq)
                        if near_oversample > 1:
                            near_idx = rxy_seq < 0.065
                            if bool(near_idx.any()):
                                for _ in range(near_oversample - 1):
                                    saved_obs.append(obs_seq[near_idx])
                                    saved_act.append(act_seq[near_idx])

                if s_i == len(STAGE_SEQUENCE) - 1:
                    total_success += int(passed.sum().item())
                    done |= passed
                elif bool(passed.any()):
                    next_name = STAGE_SEQUENCE[s_i + 1]
                    stats[next_name]["reached"] += int(passed.sum().item())
                    stage_idx[passed] = s_i + 1
                    stage_steps[passed] = 0
                    stable_count[passed] = 0
                    lost_grasp[passed] = 0
                    if next_name == "LIFT":
                        lift_ref_z[passed] = obj_pos[passed, 2]

        total_episodes += active_count
        print(
            f"[PD-PROBE] {total_episodes}/{target_episodes} | Full Success: {total_success}/{total_episodes} "
            f"({100.0 * total_success / total_episodes:.1f}%) | TRANSPORT passed: {stats['TRANSPORT']['passed']}/{stats['TRANSPORT']['reached']} | {time.time() - t0:.1f}s",
            flush=True,
        )

    dataset = None
    if collect_dagger and saved_obs:
        dataset = {
            "observations": torch.cat(saved_obs, dim=0).to(torch.float32),
            "actions": torch.cat(saved_act, dim=0).to(torch.float32),
        }

    summary = {
        "episodes": total_episodes,
        "full_successes": total_success,
        "overall_success_rate_pct": round(100.0 * total_success / max(1, total_episodes), 2),
        "stages": stats,
    }
    return summary, dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TRANSPORT P-D probe & DAgger dataset collector.")
    parser.add_argument("--probe-episodes", type=int, default=0, help="Run P-D upper-bound probe for N episodes.")
    parser.add_argument("--collect-episodes", type=int, default=0, help="Collect DAgger dataset over N episodes.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--pd-radius", type=float, default=0.060)
    parser.add_argument("--kp", type=float, default=0.35)
    parser.add_argument("--kd", type=float, default=0.06)
    parser.add_argument("--near-oversample", type=int, default=4, help="Repeat factor for samples with rel_xy < 65mm.")
    parser.add_argument("--output", type=str, default="output/transport_dagger.pt")
    parser.add_argument("--summary-json", type=str, default="output/eval_transport_pd_probe.json")
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.probe_episodes <= 0 and args.collect_episodes <= 0:
        args.probe_episodes = 128

    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    try:
        from action.action_list import ACTION_LIST
        from action.franka.controller.franka_controller import FrankaController
        from action.franka.observation.franka_state_reader import FrankaStateReader
        from task.two_cube_stack import TwoCubeStackConfig

        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        env = create_env(args.num_envs, args.device, args.seed, args.task_id)

        nets = {}
        for s in STAGE_SEQUENCE:
            b = ACTION_LIST[s]
            net = resolve_symbol(b["network"])().to(device)
            net.load_state_dict(torch.load(repo_root / "action" / b["weight"], map_location=device, weights_only=True), strict=True)
            net.eval()
            nets[s] = net

        cfg = TwoCubeStackConfig()
        state_reader = FrankaStateReader(environment=env, stable_steps=cfg.stable_steps, device=device)
        controller = FrankaController(environment=env, device=device)

        collect_mode = args.collect_episodes > 0
        n_eps = args.collect_episodes if collect_mode else args.probe_episodes
        summary, dataset = run_pd_probe_and_collect(
            env=env,
            nets=nets,
            controller=controller,
            state_reader=state_reader,
            cfg=cfg,
            target_episodes=n_eps,
            device=device,
            pd_radius_m=args.pd_radius,
            kp=args.kp,
            kd=args.kd,
            collect_dagger=collect_mode,
            near_oversample=args.near_oversample,
        )

        out_json = Path(args.summary_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DONE] Summary saved -> {out_json}", flush=True)

        if collect_mode:
            if dataset is None:
                raise RuntimeError("No successful TRANSPORT trajectories were collected.")
            out_pt = Path(args.output)
            out_pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dataset, out_pt)
            print(f"[DONE] Saved DAgger dataset {tuple(dataset['observations'].shape)} -> {out_pt}", flush=True)

        env.close()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            simulation_app.close()
        finally:
            os._exit(1)
    else:
        simulation_app.close()


if __name__ == "__main__":
    main()
