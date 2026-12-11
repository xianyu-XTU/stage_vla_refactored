"""2-minute diagnostic: inspect consecutive frames of signed wz, ee_wz, finger forces, and actions
on TRANSPORT timeout episodes to distinguish PhysX contact chatter vs. IK/upright-carry coupling.

Place in ~/stage_vla/ and run:
  export OMNI_KIT_ACCEPT_EULA=YES
  ~/env_isaaclab/bin/python diagnose_wz_timeseries.py --num-envs 32 --tail-frames 12 --headless
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import torch

STAGE_SEQUENCE: tuple[str, ...] = (
    "REACH",
    "GRASP",
    "LIFT",
    "TRANSPORT",
)


def resolve_symbol(spec: Any) -> Any:
    if not isinstance(spec, str):
        return spec
    if ":" in spec:
        module_name, attr_name = spec.split(":", 1)
    else:
        module_name, attr_name = spec.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr_name)


def expand_to_full_action(action_name: str, net_out: torch.Tensor) -> torch.Tensor:
    return torch.clamp(net_out, -1.0, 1.0)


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


def get_ee_angular_velocity_z(env, device: torch.device) -> torch.Tensor:
    """Read panda_hand (or last body) world angular velocity wz from IsaacLab robot articulation."""
    robot = env.unwrapped.scene["robot"]
    body_names = list(getattr(robot, "body_names", []))
    ee_idx = -1
    for name in ("panda_hand", "panda_link8", "panda_link7"):
        if name in body_names:
            ee_idx = body_names.index(name)
            break
    if hasattr(robot.data, "body_ang_vel_w"):
        return robot.data.body_ang_vel_w[:, ee_idx, 2].to(device)
    return torch.zeros(env.unwrapped.num_envs, device=device)


@torch.inference_mode()
def run_diagnosis(
    env,
    nets: dict[str, torch.nn.Module],
    device: torch.device,
    tail_frames: int = 12,
    max_print_envs: int = 5,
) -> dict[str, Any]:
    from action.franka.controller.franka_controller import FrankaController
    from action.franka.observation.franka_state_reader import FrankaStateReader
    from task.two_cube_stack import TwoCubeStackConfig

    cfg = TwoCubeStackConfig()
    num_envs = env.unwrapped.num_envs
    state_reader = FrankaStateReader(environment=env, stable_steps=cfg.stable_steps, device=device)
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

    state = state_reader.read_state()
    lift_ref_z = state["object_position"][:, 2].clone()

    # Ring buffer storing the last `tail_frames` steps during TRANSPORT for each env
    rings: list[deque[dict[str, float]]] = [deque(maxlen=tail_frames) for _ in range(num_envs)]
    timeout_traces: dict[int, list[dict[str, float]]] = {}
    passed_count = 0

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
            act_5 = expand_to_full_action(s_name, nets[s_name](obs[mask]))
            full_actions[mask] = act_5

            tmp_full = torch.zeros((num_envs, 5), dtype=torch.float32, device=device)
            tmp_full[mask] = act_5
            isaac_actions[mask] = controller.to_isaac_action(s_name, tmp_full, state=state)[mask]

        env.step(isaac_actions)
        prev_action = torch.where(done.unsqueeze(-1), prev_action, full_actions)
        stage_steps[~done] += 1
        state = state_reader.read_state()
        ee_wz = get_ee_angular_velocity_z(env, device)

        obj_pos, sup_pos = state["object_position"], state["support_position"]
        left_tip, right_tip = state["left_tip"], state["right_tip"]
        grasp_target = state["grasp_target"]
        gripper_open = state["gripper_open"].bool().view(-1)
        phys_grasp = state["physical_grasp"].bool().view(-1)
        obj_speed = state["object_speed"].view(-1)
        obj_ang = state["object_angular_velocity"]
        obj_ang_speed = torch.linalg.norm(obj_ang, dim=-1)
        rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
        force = state["force"]

        # Record frame metrics for active TRANSPORT envs
        t_mask = (~done) & (stage_idx == 3)
        if bool(t_mask.any()):
            for env_i in torch.nonzero(t_mask, as_tuple=False).squeeze(-1).tolist():
                rings[env_i].append(
                    {
                        "step": int(stage_steps[env_i].item()),
                        "rel_xy_mm": round(float(rel_xy[env_i].item()) * 1000.0, 2),
                        "v_mps": round(float(obj_speed[env_i].item()), 4),
                        "wz": round(float(obj_ang[env_i, 2].item()), 4),
                        "ang_norm": round(float(obj_ang_speed[env_i].item()), 4),
                        "ee_wz": round(float(ee_wz[env_i].item()), 4),
                        "f_left": round(float(force[env_i, 0].item()), 2),
                        "f_right": round(float(force[env_i, 1].item()), 2),
                        "cmd_dyaw": round(float(isaac_actions[env_i, 5].item()), 4),
                        "cmd_droll": round(float(isaac_actions[env_i, 3].item()), 4),
                        "cmd_dpitch": round(float(isaac_actions[env_i, 4].item()), 4),
                    }
                )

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

            ready &= mask
            failed &= mask
            stable_count[mask] = torch.where(ready[mask] & (~failed[mask]), stable_count[mask] + 1, torch.zeros_like(stable_count[mask]))
            passed = mask & (stable_count >= cfg.stable_steps) & (~failed)
            timed_out = mask & (~passed) & (~failed) & (stage_steps >= cfg.max_steps(s_name))

            if s_name == "TRANSPORT" and bool(timed_out.any()):
                for env_i in torch.nonzero(timed_out, as_tuple=False).squeeze(-1).tolist():
                    timeout_traces[env_i] = list(rings[env_i])

            if s_name == "TRANSPORT":
                passed_count += int(passed.sum().item())
                done |= passed | failed | timed_out
            else:
                done |= failed | timed_out
                if bool(passed.any()):
                    stage_idx[passed] = s_i + 1
                    stage_steps[passed] = 0
                    stable_count[passed] = 0
                    lost_grasp[passed] = 0
                    if STAGE_SEQUENCE[s_i + 1] == "LIFT":
                        lift_ref_z[passed] = obj_pos[passed, 2]

    # Analyze sign-flip rate and |ee_wz| / |wz| across all timed-out envs
    sign_flips = 0
    transitions = 0
    abs_wz_list: list[float] = []
    abs_ee_wz_list: list[float] = []
    for trace in timeout_traces.values():
        wzs = [f["wz"] for f in trace]
        abs_wz_list.extend(abs(w) for w in wzs)
        abs_ee_wz_list.extend(abs(f["ee_wz"]) for f in trace)
        for a, b in zip(wzs[:-1], wzs[1:]):
            transitions += 1
            if (a > 0.05 and b < -0.05) or (a < -0.05 and b > 0.05):
                sign_flips += 1

    flip_rate = sign_flips / max(1, transitions)
    mean_abs_wz = sum(abs_wz_list) / max(1, len(abs_wz_list))
    mean_abs_ee_wz = sum(abs_ee_wz_list) / max(1, len(abs_ee_wz_list))
    ee_ratio = mean_abs_ee_wz / max(1e-6, mean_abs_wz)

    if flip_rate >= 0.35 and ee_ratio < 0.25:
        verdict = "PHYSX_CONTACT_CHATTER (高频正负翻转且末端几乎静止 -> 夹爪接触微抖，建议收口在68.8%)"
    elif ee_ratio >= 0.40:
        verdict = "ARM_IK_OR_LEVELING_COUPLING (末端自身角速度同步偏大 -> 可排查控制器调平项或跑残差PPO)"
    else:
        verdict = "PERSISTENT_SINGLE_SIGN_DRIFT (同号持续旋转/滑移 -> 可尝试热启动残差PPO或调夹爪力)"

    print("\n================ TRANSPORT |wz| 时序诊断汇总 ================", flush=True)
    print(f"Batch envs         : {num_envs} | TRANSPORT passed={passed_count} | timed_out={len(timeout_traces)}", flush=True)
    print(f"Mean |obj wz|      : {mean_abs_wz:.3f} rad/s", flush=True)
    print(f"Mean |ee  wz|      : {mean_abs_ee_wz:.3f} rad/s (ee/obj ratio = {ee_ratio:.2f})", flush=True)
    print(f"wz Sign-Flip Rate  : {flip_rate*100:.1f}% ({sign_flips}/{transitions})", flush=True)
    print(f"Auto Verdict       : {verdict}", flush=True)

    for idx, (env_i, trace) in enumerate(list(timeout_traces.items())[:max_print_envs]):
        print(f"\n--- Timeout Env #{env_i} (last {len(trace)} frames) ---", flush=True)
        print("step | rel_xy |   v   |    wz   |  ee_wz  | f_L / f_R | cmd_dyaw | droll/dpitch", flush=True)
        for f in trace:
            print(
                f"{f['step']:4d} | {f['rel_xy_mm']:5.1f}mm | {f['v_mps']:5.3f} | {f['wz']:+7.3f} | "
                f"{f['ee_wz']:+7.3f} | {f['f_left']:4.1f}/{f['f_right']:4.1f} | {f['cmd_dyaw']:+8.4f} | "
                f"{f['cmd_droll']:+.3f}/{f['cmd_dpitch']:+.3f}",
                flush=True,
            )
    print("=============================================================\n", flush=True)

    return {
        "num_envs": num_envs,
        "transport_passed": passed_count,
        "transport_timed_out": len(timeout_traces),
        "mean_abs_obj_wz": round(mean_abs_wz, 4),
        "mean_abs_ee_wz": round(mean_abs_ee_wz, 4),
        "ee_to_obj_wz_ratio": round(ee_ratio, 4),
        "wz_sign_flip_rate": round(flip_rate, 4),
        "verdict": verdict,
        "sample_traces": {str(k): v for k, v in list(timeout_traces.items())[:max_print_envs]},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose TRANSPORT |wz| sign-flip & ee_wz time-series.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--tail-frames", type=int, default=12)
    parser.add_argument("--max-print-envs", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--output-json", type=str, default="output/diagnose_wz_timeseries.json")
    parser.add_argument("--headless", action="store_true")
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
        env = create_env(args.num_envs, args.device, args.seed, args.task_id)

        nets = {}
        for s in STAGE_SEQUENCE:
            b = ACTION_LIST[s]
            net = resolve_symbol(b["network"])().to(device)
            net.load_state_dict(
                torch.load(repo_root / "action" / b["weight"], map_location=device, weights_only=True),
                strict=True,
            )
            net.eval()
            nets[s] = net

        report = run_diagnosis(
            env, nets, device=device, tail_frames=args.tail_frames, max_print_envs=args.max_print_envs
        )
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DIAG] Saved report -> {out_path}", flush=True)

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
