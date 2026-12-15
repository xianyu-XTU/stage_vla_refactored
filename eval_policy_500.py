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


_PD_RADIUS = 0.0
_PD_KP = 0.35
_PD_KD = 0.06
_PD_KW = 0.0
_TO_DIAG = {"rel_xy": [], "speed": [], "ang_speed": [], "steps": []}

_DAGGER_OUT = None
_NEAR_OVERSAMPLE = 4
_DAGGER_OBS: list = []
_DAGGER_ACT: list = []
_DAGGER_REL: list = []
_DAGGER_POOL_OBS: list = []
_DAGGER_POOL_ACT: list = []

# [FAIL-VIDEO] configuration (see patch_fail_video.py)
_FVID_DIR = os.environ.get("STAGE_FAIL_VIDEO_DIR", "").strip()
_FVID_TARGETS = os.environ.get("STAGE_FAIL_VIDEO_TARGETS", "").strip()
_FVID_WIDTH = int(os.environ.get("STAGE_FAIL_VIDEO_WIDTH", "480"))
_FVID_HEIGHT = int(os.environ.get("STAGE_FAIL_VIDEO_HEIGHT", "360"))
_FVID_FPS = float(os.environ.get("STAGE_FAIL_VIDEO_FPS", "20"))
_FVID_ENABLED = bool(_FVID_DIR)


def _fvid_parse_targets():
    out = []
    for item in _FVID_TARGETS.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError("bad target %r, expected batch:env[:label]" % item)
        b = int(parts[0])
        e = int(parts[1])
        label = parts[2] if len(parts) > 2 else ("b%02d_e%02d" % (b, e))
        out.append((b, e, label))
    return out


def _fvid_install(env_cfg):
    from video.isaac_video_tool import install_observer_camera

    install_observer_camera(
        env_cfg,
        width=_FVID_WIDTH,
        height=_FVID_HEIGHT,
        fps=_FVID_FPS,
    )
    print(
        "[FAIL-VIDEO] observer camera %dx%d @ %.1f fps"
        % (_FVID_WIDTH, _FVID_HEIGHT, _FVID_FPS),
        flush=True,
    )


def _fvid_begin(env, batch_idx):
    if not _FVID_ENABLED:
        return []
    from video.isaac_video_tool import IsaacVideoTool

    base = getattr(env, "unwrapped", env)
    recs = []
    for b, e, label in _fvid_parse_targets():
        if b != int(batch_idx):
            continue
        out = Path(_FVID_DIR) / ("%s_b%02d_e%02d.mp4" % (label, b, e))
        out.parent.mkdir(parents=True, exist_ok=True)
        tool = IsaacVideoTool(
            base,
            out,
            width=_FVID_WIDTH,
            height=_FVID_HEIGHT,
            fps=_FVID_FPS,
            environment_index=e,
        )
        tool.start()
        recs.append([e, tool, out, 0])
        print("[FAIL-VIDEO] recording batch %d env %d -> %s" % (b, e, out), flush=True)
    return recs


def _fvid_stop(rec, tag):
    e, tool, out, n = rec
    try:
        res = tool.stop()
        print(
            "[FAIL-VIDEO] %s %s frames=%d dur=%.1fs err=%s"
            % (tag, out.name, res.frames, res.duration_s, res.error),
            flush=True,
        )
    except Exception as exc:
        print("[FAIL-VIDEO] stop env %d failed: %s" % (e, exc), flush=True)


def _fvid_step(recs, done):
    if not recs:
        return
    live = []
    for rec in recs:
        e, tool, out, n = rec
        try:
            tool.capture("LIVE", n)
            rec[3] = n + 1
        except Exception as exc:
            print("[FAIL-VIDEO] capture env %d failed: %s" % (e, exc), flush=True)
            try:
                tool.stop()
            except Exception:
                pass
            continue
        if bool(done[e]):
            _fvid_stop(rec, "saved")
            continue
        live.append(rec)
    recs[:] = live


def _fvid_flush(recs):
    for rec in list(recs):
        _fvid_stop(rec, "saved-final")
    recs[:] = []


def _dagger_flush(env_i):
    if not _DAGGER_OBS[env_i]:
        return
    obs_seq = torch.stack(_DAGGER_OBS[env_i], dim=0)
    act_seq = torch.stack(_DAGGER_ACT[env_i], dim=0)
    rel_seq = _DAGGER_REL[env_i]
    _DAGGER_POOL_OBS.append(obs_seq)
    _DAGGER_POOL_ACT.append(act_seq)
    if _NEAR_OVERSAMPLE > 1:
        near = torch.tensor([r < 0.065 for r in rel_seq], dtype=torch.bool)
        if bool(near.any()):
            for _ in range(_NEAR_OVERSAMPLE - 1):
                _DAGGER_POOL_OBS.append(obs_seq[near])
                _DAGGER_POOL_ACT.append(act_seq[near])


def _print_to_diag():
    import statistics as st

    rel = _TO_DIAG["rel_xy"]
    if not rel:
        print("[TO-DIAG] no TRANSPORT timeouts recorded", flush=True)
        return
    n = len(rel)
    far = sum(1 for x in rel if x > 0.060)
    band = sum(1 for x in rel if 0.045 < x <= 0.060)
    inside = sum(1 for x in rel if x <= 0.045)
    print(
        f"[TO-DIAG] TRANSPORT timeouts={n} | >60mm={far} ({100*far/n:.1f}%) | "
        f"45-60mm={band} ({100*band/n:.1f}%) | <=45mm={inside} ({100*inside/n:.1f}%)",
        flush=True,
    )
    print(
        f"[TO-DIAG] rel_xy med={st.median(rel):.4f} m | speed med={st.median(_TO_DIAG['speed']):.4f} m/s "
        f"| ang med={st.median(_TO_DIAG['ang_speed']):.4f} rad/s",
        flush=True,
    )
    if _TO_DIAG.get("wz"):
        print(
            f"[TO-DIAG] |wx|med={st.median([abs(v) for v in _TO_DIAG['wx']]):.3f} rad/s "
            f"|wy|med={st.median([abs(v) for v in _TO_DIAG['wy']]):.3f} rad/s "
            f"|wz|med={st.median([abs(v) for v in _TO_DIAG['wz']]):.3f} rad/s",
            flush=True,
        )


def _pd_transport_blend(act_5, state, mask, step_limit_m=0.005):
    """Blend policy action with a P-D settler toward the support xy when close."""
    obj_pos = state["object_position"][mask]
    sup_pos = state["support_position"][mask]
    obj_vel = state["object_velocity"][mask]
    err_xy = sup_pos[:, :2] - obj_pos[:, :2]
    rel_xy = torch.linalg.norm(err_xy, dim=-1, keepdim=True)
    delta_xy = _PD_KP * err_xy - _PD_KD * obj_vel[:, :2]
    delta_z = -0.05 * obj_vel[:, 2:3]
    pd_xyz = torch.clamp(
        torch.cat([delta_xy, delta_z], dim=-1) / max(step_limit_m, 1e-6),
        -1.0,
        1.0,
    )
    pd_act = torch.zeros_like(act_5)
    pd_act[:, :3] = pd_xyz
    if _PD_KW > 0.0:
        obj_w = state["object_angular_velocity"][mask]
        pd_act[:, 3] = torch.clamp(-_PD_KW * obj_w[:, 2], -1.0, 1.0)
    else:
        pd_act[:, 3] = 0.0
    pd_act[:, 4] = -1.0
    if _PD_RADIUS > 0.0:
        alpha = torch.clamp(
            (_PD_RADIUS - rel_xy) / (0.25 * _PD_RADIUS), 0.0, 1.0
        )
    else:
        alpha = torch.zeros_like(rel_xy)
    blended = (1.0 - alpha) * act_5 + alpha * pd_act
    blended[:, 4] = -1.0
    return torch.clamp(blended, -1.0, 1.0)


def _resolve_stack_task_id(gym_mod, explicit_task_id: str | None = None) -> str:
    if explicit_task_id:
        return explicit_task_id
    registered = set(gym_mod.registry.keys())
    for candidate in (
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
    if _FVID_ENABLED:  # [FAIL-VIDEO]
        _fvid_install(env_cfg)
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
    for _k in _TO_DIAG:
        _TO_DIAG[_k].clear()
    if _DAGGER_OUT is not None:
        _DAGGER_OBS[:] = [[] for _ in range(num_envs)]
        _DAGGER_ACT[:] = [[] for _ in range(num_envs)]
        _DAGGER_REL[:] = [[] for _ in range(num_envs)]

    batch_idx = 0
    while total_episodes < target_episodes:
        batch_idx += 1
        remaining = target_episodes - total_episodes
        active_count = min(num_envs, remaining)
        active_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        active_mask[:active_count] = True

        # Clean full reset for each parallel batch (guarantees zero stale state across trials)
        if _DAGGER_OUT is not None:
            for _i in range(num_envs):
                _DAGGER_OBS[_i].clear()
                _DAGGER_ACT[_i].clear()
                _DAGGER_REL[_i].clear()
        env.reset()
        env.unwrapped.scene.write_data_to_sim()
        env.unwrapped.sim.forward()
        env.unwrapped.scene.update(dt=0.0)
        _fvid_recs = _fvid_begin(env, batch_idx)  # [FAIL-VIDEO]

        stage_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        total_ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        lost_grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        prev_action = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
        done = ~active_mask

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
                if s_name == "TRANSPORT" and _PD_RADIUS > 0.0:
                    act_5 = _pd_transport_blend(act_5, state, mask)
                if s_name == "TRANSPORT" and _DAGGER_OUT is not None:
                    _idxs = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
                    _rel_all = torch.linalg.norm(
                        state["object_position"][:, :2] - state["support_position"][:, :2],
                        dim=-1,
                    )
                    for _lj, _ei in enumerate(_idxs):
                        _DAGGER_OBS[_ei].append(skill_obs[_ei].detach().cpu())
                        _DAGGER_ACT[_ei].append(act_5[_lj].detach().cpu())
                        _DAGGER_REL[_ei].append(float(_rel_all[_ei]))
                full_actions[mask] = act_5

                # Pass full-batch tensor to controller to keep state indexing aligned
                tmp_full = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
                tmp_full[mask] = act_5
                isaac_all = controller.to_isaac_action(s_name, tmp_full, state=state)
                isaac_actions[mask] = isaac_all[mask]

            env.step(isaac_actions)
            if _fvid_recs:  # [FAIL-VIDEO]
                _fvid_step(_fvid_recs, done)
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
                        _obj = state["object_position"][timed_out]
                        _sup = state["support_position"][timed_out]
                        _TO_DIAG["rel_xy"].extend(
                            torch.linalg.norm(_obj[:, :2] - _sup[:, :2], dim=-1).cpu().tolist()
                        )
                        _TO_DIAG["speed"].extend(state["object_speed"][timed_out].cpu().tolist())
                        _TO_DIAG["ang_speed"].extend(
                            torch.linalg.norm(state["object_angular_velocity"][timed_out], dim=-1).cpu().tolist()
                        )
                        _TO_DIAG["steps"].extend(stage_steps[timed_out].cpu().tolist())
                        _wv = state["object_angular_velocity"][timed_out]
                        _TO_DIAG.setdefault("wx", []).extend(_wv[:, 0].cpu().tolist())
                        _TO_DIAG.setdefault("wy", []).extend(_wv[:, 1].cpu().tolist())
                        _TO_DIAG.setdefault("wz", []).extend(_wv[:, 2].cpu().tolist())
                    done |= timed_out
                if n_pass > 0:
                    stats[s_name]["passed"] += n_pass
                    if s_name == "TRANSPORT" and _DAGGER_OUT is not None:
                        for _ei in torch.nonzero(passed, as_tuple=False).squeeze(-1).tolist():
                            _dagger_flush(_ei)
                    stats[s_name]["pass_steps_sum"] += int(stage_steps[passed].sum().item())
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

        if _fvid_recs:  # [FAIL-VIDEO]
            _fvid_flush(_fvid_recs)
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

    if _DAGGER_OUT is not None:
        if _DAGGER_POOL_OBS:
            obs_all = torch.cat(_DAGGER_POOL_OBS, dim=0).to(torch.float32)
            act_all = torch.cat(_DAGGER_POOL_ACT, dim=0).to(torch.float32)
            out_path = Path(_DAGGER_OUT)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"observations": obs_all, "actions": act_all}, out_path)
            print(
                f"[DAGGER] saved dataset obs={tuple(obs_all.shape)} act={tuple(act_all.shape)} -> {out_path}",
                flush=True,
            )
        else:
            print("[DAGGER] no successful TRANSPORT trajectories, nothing saved", flush=True)

    _print_to_diag()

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
    parser.add_argument("--headless", action="store_true", help="Run IsaacLab headless (recommended).")
    parser.add_argument("--pd-radius", type=float, default=0.0, help="P-D settling radius for TRANSPORT (m); 0 disables.")
    parser.add_argument("--pd-kp", type=float, default=0.35)
    parser.add_argument("--pd-kd", type=float, default=0.06)
    parser.add_argument("--pd-kw", type=float, default=0.0, help="yaw damping gain on object wz")
    parser.add_argument("--collect-dagger-out", type=str, default=None,
                        help="If set, collect (obs_55d, action_5d) from successful TRANSPORT rollouts into this .pt")
    parser.add_argument("--near-oversample", type=int, default=4,
                        help="Repeat factor for near-target samples (rel_xy < 65mm)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global _PD_RADIUS, _PD_KP, _PD_KD, _PD_KW, _DAGGER_OUT, _NEAR_OVERSAMPLE
    _DAGGER_OUT = args.collect_dagger_out
    _NEAR_OVERSAMPLE = max(1, int(args.near_oversample))
    _PD_RADIUS = float(args.pd_radius)
    _PD_KP = float(args.pd_kp)
    _PD_KD = float(args.pd_kd)
    _PD_KW = float(args.pd_kw)
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=_FVID_ENABLED)  # [FAIL-VIDEO]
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
        report = run_evaluation(env, nets, target_episodes=args.episodes, device=device)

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