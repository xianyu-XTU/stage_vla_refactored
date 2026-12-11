"""Evaluate the 8-stage Franka stacking policy chain over N episodes (default: 500) on Isaac Lab 3.0 / 2.x.

Place this file in the repository root of `xianyu-XTU/stage_vla_refactored` and run:

    # Ubuntu (Isaac Lab 3.0)
    ~/IsaacLab/isaaclab.sh -p eval_policy_500.py --episodes 500 --num-envs 32 --headless

    # Or test a custom weights directory
    ~/IsaacLab/isaaclab.sh -p eval_policy_500.py --weights-dir output/rl_from_scratch/weights --episodes 500 --num-envs 32 --headless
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
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def slice_network_input(action_name: str, obs: torch.Tensor) -> torch.Tensor:
    if action_name == "DESCEND":
        return obs[:, :3]
    if action_name == "RETREAT":
        return obs[:, 5:6]
    return obs


def expand_to_full_action(action_name: str, net_out: torch.Tensor) -> torch.Tensor:
    batch = net_out.shape[0]
    device = net_out.device
    dtype = net_out.dtype
    if action_name == "DESCEND":
        zeros = torch.zeros((batch, 1), device=device, dtype=dtype)
        neg_ones = -torch.ones((batch, 1), device=device, dtype=dtype)
        full = torch.cat([net_out, zeros, neg_ones], dim=-1)
    elif action_name == "RELEASE_STABILIZE":
        zeros = torch.zeros((batch, 4), device=device, dtype=dtype)
        full = torch.cat([zeros, net_out], dim=-1)
    elif action_name == "RETREAT":
        zeros_xy = torch.zeros((batch, 2), device=device, dtype=dtype)
        zeros_yaw = torch.zeros((batch, 1), device=device, dtype=dtype)
        ones_grip = torch.ones((batch, 1), device=device, dtype=dtype)
        full = torch.cat([zeros_xy, net_out, zeros_yaw, ones_grip], dim=-1)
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
    raise RuntimeError("未找到 Franka 堆叠任务 ID，请通过 --task-id 手动指定。")


def create_eval_env(num_envs: int, device: str, seed: int, task_id: str | None = None):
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

    resolved_task_id = _resolve_stack_task_id(gym, task_id)
    print(f"[EVAL] Task ID: {resolved_task_id} | num_envs={num_envs}", flush=True)

    env_cfg = parse_env_cfg(
        resolved_task_id,
        device=device,
        num_envs=num_envs,
        use_fabric=True,
    )
    env_cfg.seed = seed

    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "arm_action"):
        env_cfg.actions.arm_action.scale = 1.0
    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "gripper_action"):
        env_cfg.actions.gripper_action = FrankaGripperActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
        )
    if (
        hasattr(env_cfg, "scene")
        and hasattr(env_cfg.scene, "robot")
        and hasattr(env_cfg.scene.robot, "actuators")
        and "panda_hand" in env_cfg.scene.robot.actuators
    ):
        hand_actuator = env_cfg.scene.robot.actuators["panda_hand"]
        if hasattr(hand_actuator, "joint_effort_limit"):
            if hasattr(hand_actuator, "effort_limit_sim"):
                hand_actuator.effort_limit_sim = None
            hand_actuator.joint_effort_limit = 40.0
        elif hasattr(hand_actuator, "effort_limit"):
            if hasattr(hand_actuator, "effort_limit_sim"):
                hand_actuator.effort_limit_sim = None
            hand_actuator.effort_limit = 40.0
        else:
            hand_actuator.effort_limit_sim = 40.0

    if hasattr(env_cfg, "terminations"):
        for attr_name in list(vars(env_cfg.terminations).keys()):
            if not attr_name.startswith("_"):
                setattr(env_cfg.terminations, attr_name, None)

    install_finger_contact_sensors(env_cfg)
    return gym.make(resolved_task_id, cfg=env_cfg)


def load_stage_networks(
    repo_root: Path, weights_dir: Path | None, action_list: dict[str, Any], device: torch.device
) -> dict[str, torch.nn.Module]:
    nets: dict[str, torch.nn.Module] = {}
    for stage in STAGE_SEQUENCE:
        binding = action_list[stage]
        net_cls = resolve_symbol(binding["network"])
        net = net_cls().to(device)
        if weights_dir is not None:
            w_path = weights_dir / Path(binding["weight"]).name
        else:
            w_path = repo_root / "action" / binding["weight"]
        if not w_path.exists():
            raise FileNotFoundError(f"Missing weight for {stage}: {w_path}")
        state_dict = torch.load(w_path, map_location=device, weights_only=True)
        net.load_state_dict(state_dict, strict=True)
        net.eval()
        nets[stage] = net
        print(f"[LOAD] {stage:18s} <- {w_path}", flush=True)
    return nets


def _grasp_yaw_misalignment_deg(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute angle (0..45 deg) between gripper finger axis and nearest cube_2 XY face."""
    finger_vec = state["left_tip"][:, :2] - state["right_tip"][:, :2]
    finger_axis = finger_vec / (torch.linalg.norm(finger_vec, dim=-1, keepdim=True) + 1e-6)
    q = state["object_quaternion"]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    cube_x = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)], dim=-1)
    cube_x = cube_x / (torch.linalg.norm(cube_x, dim=-1, keepdim=True) + 1e-6)
    cube_y = torch.stack([-cube_x[:, 1], cube_x[:, 0]], dim=-1)
    dot_max = torch.maximum(
        torch.sum(finger_axis * cube_x, dim=-1).abs(),
        torch.sum(finger_axis * cube_y, dim=-1).abs(),
    ).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dot_max))


def _pd_transport_blend(
    base_act_5: torch.Tensor,
    state: dict[str, torch.Tensor],
    mask: torch.Tensor,
    pd_radius: float,
    pd_kp: float,
    pd_kd: float,
    pd_kw: float,
    wz_deadband: float,
    global_dyaw_scale: float,
    step_limit_m: float = 0.005,
    yaw_limit_rad: float = 0.02,
) -> torch.Tensor:
    """Global dyaw suppression + near-target P-D XY/Z settling & deadbanded wz damping."""
    out = base_act_5.clone()
    out[:, 3] = out[:, 3] * global_dyaw_scale

    if pd_radius <= 0.0:
        out[:, 4] = -1.0
        return torch.clamp(out, -1.0, 1.0)

    obj_pos = state["object_position"][mask]
    sup_pos = state["support_position"][mask]
    obj_vel = state["object_velocity"][mask]
    wz = state["object_angular_velocity"][mask, 2]

    err_xy = sup_pos[:, :2] - obj_pos[:, :2]
    rel_xy = torch.linalg.norm(err_xy, dim=-1, keepdim=True)

    delta_xy = torch.clamp(pd_kp * err_xy - pd_kd * obj_vel[:, :2], -step_limit_m, step_limit_m)
    delta_z = torch.clamp(-0.05 * obj_vel[:, 2:3], -step_limit_m, step_limit_m)
    pd_xyz = torch.cat([delta_xy, delta_z], dim=-1) / max(step_limit_m, 1e-6)

    # Deadbanded anti-spin damping to prevent ±0.02 bang-bang limit-cycle ringing
    wz_eff = torch.sign(wz) * torch.clamp(wz.abs() - wz_deadband, min=0.0)
    pd_dyaw = torch.clamp(-pd_kw * wz_eff, -1.0, 1.0)
    if yaw_limit_rad <= 0.0:
        pd_dyaw = torch.zeros_like(pd_dyaw)

    pd_act = torch.zeros_like(out)
    pd_act[:, :3] = pd_xyz
    pd_act[:, 3] = pd_dyaw
    pd_act[:, 4] = -1.0

    alpha = torch.clamp((pd_radius - rel_xy) / (0.25 * pd_radius), 0.0, 1.0)
    blended = (1.0 - alpha) * out + alpha * pd_act
    blended[:, 4] = -1.0
    return torch.clamp(blended, -1.0, 1.0)


def check_stage_ready_and_failure(
    stage_name: str,
    cfg,
    state: dict[str, torch.Tensor],
    lift_ref_z: torch.Tensor,
    lost_grasp_count: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ready & failure booleans for environments currently in `stage_name`."""
    obj_pos = state["object_position"]
    sup_pos = state["support_position"]
    ee_pos = state["end_effector"]
    left_tip = state["left_tip"]
    right_tip = state["right_tip"]
    grasp_target = state["grasp_target"]
    gripper_open = state["gripper_open"].bool().view(-1)
    phys_grasp = state["physical_grasp"].bool().view(-1)
    obj_speed = state["object_speed"].view(-1)
    obj_ang_speed = torch.linalg.norm(state["object_angular_velocity"], dim=-1)

    rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
    rel_z = obj_pos[:, 2] - sup_pos[:, 2]
    sep_z = cfg.stack_center_separation_m
    align_z = cfg.align_height_m

    ready = torch.zeros_like(mask)
    failed = torch.zeros_like(mask)

    if stage_name == "REACH":
        tip_mid = 0.5 * (left_tip + right_tip)
        tip_xy = torch.linalg.norm(tip_mid[:, :2] - grasp_target[:, :2], dim=-1)
        tip_dz = tip_mid[:, 2] - grasp_target[:, 2]
        ready = (
            (tip_xy <= cfg.pregrasp_tip_xy_m)
            & ((tip_dz - cfg.pregrasp_tip_height_m).abs() <= cfg.pregrasp_tip_z_tolerance_m)
            & gripper_open
        )
    elif stage_name == "GRASP":
        ready = phys_grasp
    elif stage_name == "LIFT":
        lost_grasp_count[mask] = torch.where(
            phys_grasp[mask], torch.zeros_like(lost_grasp_count[mask]), lost_grasp_count[mask] + 1
        )
        failed = lost_grasp_count >= 2
        ready = phys_grasp & ((obj_pos[:, 2] - lift_ref_z) >= cfg.lift_height_m)
    elif stage_name == "TRANSPORT":
        lost_grasp_count[mask] = torch.where(
            phys_grasp[mask], torch.zeros_like(lost_grasp_count[mask]), lost_grasp_count[mask] + 1
        )
        failed = lost_grasp_count >= 2
        ready = (
            phys_grasp
            & (rel_xy <= cfg.transport_xy_m)
            & (obj_speed <= cfg.transport_speed_mps)
            & (obj_ang_speed <= cfg.transport_angular_speed_radps)
        )
    elif stage_name == "ALIGN":
        lost_grasp_count[mask] = torch.where(
            phys_grasp[mask], torch.zeros_like(lost_grasp_count[mask]), lost_grasp_count[mask] + 1
        )
        failed = lost_grasp_count >= 2
        ready = (
            phys_grasp
            & (rel_xy <= cfg.align_xy_m)
            & ((rel_z - align_z).abs() <= cfg.align_height_tolerance_m)
            & (obj_speed <= cfg.transport_speed_mps)
        )
    elif stage_name == "DESCEND":
        lost_grasp_count[mask] = torch.where(
            phys_grasp[mask], torch.zeros_like(lost_grasp_count[mask]), lost_grasp_count[mask] + 1
        )
        failed = lost_grasp_count >= 2
        ready = (
            phys_grasp
            & (rel_xy <= cfg.align_xy_m)
            & ((rel_z - sep_z).abs() <= cfg.descend_height_tolerance_m)
            & (obj_speed <= cfg.transport_speed_mps)
        )
    elif stage_name == "RELEASE_STABILIZE":
        failed = (rel_z < 0.025) | (rel_xy > 0.15)
        ready = (
            gripper_open
            & (rel_xy <= cfg.release_xy_m)
            & ((rel_z - sep_z).abs() <= cfg.release_height_tolerance_m)
            & (obj_speed <= cfg.transport_speed_mps)
        )
    elif stage_name == "RETREAT":
        failed = (rel_z < 0.025) | (rel_xy > 0.15)
        release_ok = (
            gripper_open
            & (rel_xy <= cfg.release_xy_m)
            & ((rel_z - sep_z).abs() <= cfg.release_height_tolerance_m)
            & (obj_speed <= cfg.transport_speed_mps)
        )
        ee_dist = torch.linalg.norm(ee_pos - obj_pos, dim=-1)
        ee_dz = ee_pos[:, 2] - obj_pos[:, 2]
        ready = release_ok & (ee_dist >= cfg.retreat_distance_m) & (ee_dz >= cfg.retreat_height_m)

    return ready & mask, failed & mask


@torch.inference_mode()
def run_evaluation(
    env,
    nets: dict[str, torch.nn.Module],
    target_episodes: int,
    device: torch.device,
    pd_radius: float = 0.0,
    pd_kp: float = 0.50,
    pd_kd: float = 0.10,
    pd_kw: float = 0.35,
    wz_deadband: float = 0.25,
    global_dyaw_scale: float = 0.0,
    collect_dagger_out: Path | None = None,
    near_oversample: int = 4,
    dagger_max_wz: float = 0.45,
) -> dict[str, Any]:
    from action.franka.controller.franka_controller import FrankaController
    from action.franka.observation.franka_state_reader import FrankaStateReader
    from task.two_cube_stack import TwoCubeStackConfig

    cfg = TwoCubeStackConfig()
    num_envs = env.unwrapped.num_envs
    state_reader = FrankaStateReader(environment=env, stable_steps=cfg.stable_steps, device=device)
    controller = FrankaController(environment=env, device=device)

    stats = {
        stage: {"reached": 0, "passed": 0, "failed": 0, "timed_out": 0, "pass_steps_sum": 0}
        for stage in STAGE_SEQUENCE
    }
    total_episodes = 0
    total_success = 0
    total_steps_on_success = 0
    start_time = time.time()

    grasp_yaw_pass: list[float] = []
    grasp_yaw_to: list[float] = []
    to_wz_vals: list[float] = []
    ep_grasp_yaw = torch.zeros(num_envs, dtype=torch.float32, device=device)
    ep_obs_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    ep_act_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    ep_relxy_buf: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    saved_obs: list[torch.Tensor] = []
    saved_act: list[torch.Tensor] = []
    dagger_kept_eps = 0
    dagger_skipped_wz = 0

    batch_idx = 0
    while total_episodes < target_episodes:
        batch_idx += 1
        remaining = target_episodes - total_episodes
        active_count = min(num_envs, remaining)
        active_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        active_mask[:active_count] = True

        # Clean full reset for each parallel batch (guarantees zero stale state across trials)
        env.reset()
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        env.unwrapped.scene.update(dt=0.0)

        stage_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        total_ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        lost_grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
        done = ~active_mask

        for i in range(num_envs):
            ep_obs_buf[i].clear()
            ep_act_buf[i].clear()
            ep_relxy_buf[i].clear()
        ep_grasp_yaw.zero_()
        state = state_reader.read_state()
        lift_ref_z = state["object_position"][:, 2].clone()
        stats["REACH"]["reached"] += active_count

        max_total_steps = sum(cfg.max_steps(s) for s in STAGE_SEQUENCE)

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

            # Compute policy & controller actions grouped by each env's current stage
            for s_i, s_name in enumerate(STAGE_SEQUENCE):
                mask = (~done) & (stage_idx == s_i)
                if not bool(mask.any()):
                    continue
                obs = reach_obs if s_name == "REACH" else skill_obs
                net_in = slice_network_input(s_name, obs[mask])
                net_out = nets[s_name](net_in)
                act_5 = expand_to_full_action(s_name, net_out)
                if s_name == "TRANSPORT":
                    act_5 = _pd_transport_blend(
                        act_5,
                        state,
                        mask,
                        pd_radius=pd_radius,
                        pd_kp=pd_kp,
                        pd_kd=pd_kd,
                        pd_kw=pd_kw,
                        wz_deadband=wz_deadband,
                        global_dyaw_scale=global_dyaw_scale,
                    )
                    if collect_dagger_out is not None:
                        rel_xy_m = torch.linalg.norm(
                            state["object_position"][mask, :2] - state["support_position"][mask, :2],
                            dim=-1,
                        )
                        for local_j, env_i in enumerate(torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()):
                            ep_obs_buf[env_i].append(skill_obs[env_i].cpu())
                            ep_act_buf[env_i].append(act_5[local_j].cpu())
                            ep_relxy_buf[env_i].append(rel_xy_m[local_j].cpu())
                full_actions[mask] = act_5

                # Pass full-batch tensor to controller to keep state indexing aligned
                tmp_full = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
                tmp_full[mask] = act_5
                isaac_all = controller.to_isaac_action(s_name, tmp_full, state=state)
                isaac_actions[mask] = isaac_all[mask]

            env.step(isaac_actions)
            prev_action = torch.where(done.unsqueeze(-1), prev_action, full_actions)
            stage_steps[~done] += 1
            total_ep_steps[~done] += 1

            state = state_reader.read_state()

            # Evaluate stage transitions, failures, and timeouts
            for s_i, s_name in enumerate(STAGE_SEQUENCE):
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

                n_fail = int(failed.sum().item())
                n_to = int(timed_out.sum().item())
                n_pass = int(passed.sum().item())

                if n_fail > 0:
                    stats[s_name]["failed"] += n_fail
                    done |= failed
                if n_to > 0:
                    stats[s_name]["timed_out"] += n_to
                    if s_name == "TRANSPORT":
                        grasp_yaw_to.extend(ep_grasp_yaw[timed_out].cpu().tolist())
                        to_wz_vals.extend(state["object_angular_velocity"][timed_out, 2].abs().cpu().tolist())
                    done |= timed_out
                if n_pass > 0:
                    stats[s_name]["passed"] += n_pass
                    stats[s_name]["pass_steps_sum"] += int(stage_steps[passed].sum().item())
                    if s_name == "GRASP":
                        ep_grasp_yaw[passed] = _grasp_yaw_misalignment_deg(state)[passed]
                    if s_name == "TRANSPORT":
                        grasp_yaw_pass.extend(ep_grasp_yaw[passed].cpu().tolist())
                        if collect_dagger_out is not None:
                            wz_end = state["object_angular_velocity"][:, 2].abs()
                            for env_i in torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist():
                                if float(wz_end[env_i].item()) > dagger_max_wz:
                                    dagger_skipped_wz += 1
                                    continue
                                dagger_kept_eps += 1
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
                        total_success += n_pass
                        total_steps_on_success += int(total_ep_steps[passed].sum().item())
                        done |= passed
                    else:
                        next_name = STAGE_SEQUENCE[s_i + 1]
                        stats[next_name]["reached"] += n_pass
                        stage_idx[passed] = s_i + 1
                        stage_steps[passed] = 0
                        stable_count[passed] = 0
                        lost_grasp_count[passed] = 0
                        if next_name == "LIFT":
                            lift_ref_z[passed] = state["object_position"][passed, 2]

        total_episodes += active_count
        elapsed = time.time() - start_time
        print(
            f"[BATCH {batch_idx:02d}] Progress: {total_episodes:4d}/{target_episodes} | "
            f"Overall Success: {total_success}/{total_episodes} ({100.0 * total_success / total_episodes:.1f}%) | "
            f"{elapsed:.1f}s",
            flush=True,
        )

    elapsed_total = time.time() - start_time
    overall_sr = total_success / max(1, total_episodes)
    mean_succ_steps = total_steps_on_success / max(1, total_success) if total_success > 0 else 0.0

    print("\n================ 500-EPISODE EVALUATION SUMMARY ================", flush=True)
    print(
        f"Total Episodes : {total_episodes}\n"
        f"Full Successes : {total_success} ({overall_sr * 100.0:.2f}%)\n"
        f"Avg Steps (OK) : {mean_succ_steps:.1f}\n"
        f"Wall Time      : {elapsed_total:.1f}s",
        flush=True,
    )
    print(
        f"{'Stage':<18} | {'Reached':>7} | {'Passed':>6} | {'Pass%':>6} | {'Failed':>6} | {'Timeout':>7} | {'AvgStep':>7}",
        flush=True,
    )
    print("-" * 74, flush=True)

    stage_summary = {}
    for s_name in STAGE_SEQUENCE:
        st = stats[s_name]
        pass_rate = 100.0 * st["passed"] / st["reached"] if st["reached"] > 0 else 0.0
        avg_step = st["pass_steps_sum"] / st["passed"] if st["passed"] > 0 else 0.0
        stage_summary[s_name] = {
            **st,
            "pass_rate_pct": round(pass_rate, 2),
            "avg_pass_steps": round(avg_step, 2),
        }
        print(
            f"{s_name:<18} | {st['reached']:>7d} | {st['passed']:>6d} | {pass_rate:>5.1f}% | "
            f"{st['failed']:>6d} | {st['timed_out']:>7d} | {avg_step:>7.1f}",
            flush=True,
        )
    print("================================================================\n", flush=True)

    if grasp_yaw_pass or grasp_yaw_to:
        mean_pass_yaw = sum(grasp_yaw_pass) / max(1, len(grasp_yaw_pass))
        mean_to_yaw = sum(grasp_yaw_to) / max(1, len(grasp_yaw_to))
        mean_to_wz = sum(to_wz_vals) / max(1, len(to_wz_vals))
        print(
            f"[DIAG] GRASP yaw misalignment -> TRANSPORT pass mean={mean_pass_yaw:.2f} deg (n={len(grasp_yaw_pass)}) | "
            f"timeout mean={mean_to_yaw:.2f} deg (n={len(grasp_yaw_to)}), timeout |wz| mean={mean_to_wz:.3f} rad/s",
            flush=True,
        )

    if collect_dagger_out is not None and saved_obs:
        dataset = {
            "observations": torch.cat(saved_obs, dim=0).to(torch.float32),
            "actions": torch.cat(saved_act, dim=0).to(torch.float32),
        }
        collect_dagger_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset, collect_dagger_out)
        print(
            f"[DAGGER] Kept {dagger_kept_eps} elite eps (skipped {dagger_skipped_wz} with |wz|>{dagger_max_wz}), "
            f"saved {tuple(dataset['observations'].shape)} -> {collect_dagger_out}",
            flush=True,
        )

    return {
        "episodes": total_episodes,
        "full_successes": total_success,
        "overall_success_rate_pct": round(overall_sr * 100.0, 2),
        "avg_steps_on_success": round(mean_succ_steps, 2),
        "wall_time_sec": round(elapsed_total, 2),
        "stages": stage_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 8-stage Franka policy success rate over N episodes.")
    parser.add_argument("--episodes", type=int, default=500, help="Total episodes to evaluate (default: 500).")
    parser.add_argument("--num-envs", type=int, default=32, help="Parallel Isaac Lab envs (32~64 recommended).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch/IsaacLab device.")
    parser.add_argument("--seed", type=int, default=61081, help="Random seed.")
    parser.add_argument("--task-id", type=str, default=None, help="Optional Isaac Lab task ID override.")
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Optional directory of 8 .pt weights (default: repo's action/franka/weight/).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="output/eval_policy_500.json",
        help="Path to save the JSON evaluation summary.",
    )
    parser.add_argument("--pd-radius", type=float, default=0.0)
    parser.add_argument("--pd-kp", type=float, default=0.50)
    parser.add_argument("--pd-kd", type=float, default=0.10)
    parser.add_argument("--pd-kw", type=float, default=0.35)
    parser.add_argument("--wz-deadband", type=float, default=0.25)
    parser.add_argument("--global-dyaw-scale", type=float, default=0.0)
    parser.add_argument("--collect-dagger-out", type=str, default=None)
    parser.add_argument("--near-oversample", type=int, default=4)
    parser.add_argument("--dagger-max-wz", type=float, default=0.45)
    parser.add_argument("--headless", action="store_true", help="Run IsaacLab headless (recommended).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    try:
        from action.action_list import ACTION_LIST

        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        weights_dir = Path(args.weights_dir) if args.weights_dir else None

        env = create_eval_env(
            num_envs=args.num_envs,
            device=args.device,
            seed=args.seed,
            task_id=args.task_id,
        )
        nets = load_stage_networks(repo_root, weights_dir, ACTION_LIST, device)
        report = run_evaluation(
            env,
            nets,
            target_episodes=args.episodes,
            device=device,
            pd_radius=args.pd_radius,
            pd_kp=args.pd_kp,
            pd_kd=args.pd_kd,
            pd_kw=args.pd_kw,
            wz_deadband=args.wz_deadband,
            global_dyaw_scale=args.global_dyaw_scale,
            collect_dagger_out=Path(args.collect_dagger_out) if args.collect_dagger_out else None,
            near_oversample=args.near_oversample,
            dagger_max_wz=args.dagger_max_wz,
        )

        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EVAL] Saved JSON report -> {out_path}", flush=True)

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
