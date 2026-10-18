"""Run a competition-style lunar resource recovery task without vision."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from isaaclab.app import AppLauncher


LUNAR_OBSERVER_EYE_M = (2.0, 1.0, 1.35)
LUNAR_OBSERVER_TARGET_M = (0.35, 0.0, 0.22)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round",
        choices=("basic", "challenge"),
        default="challenge",
        help="basic recovers 3 resources; challenge recovers all 5",
    )
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


arguments = parse_arguments()
app_launcher = AppLauncher(
    headless=arguments.headless,
    enable_cameras=not arguments.no_video,
    visualizer="none" if arguments.headless else "kit",
)
simulation_app = app_launcher.app


def _tensor(value, *, torch, device):
    if hasattr(value, "torch"):
        value = value.torch
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _reset_franka(base_environment, *, torch, device):
    """Reset only the arm; recovered resources remain in the red zone."""

    robot = base_environment.scene["robot"]
    joint_position = _tensor(
        robot.data.default_joint_pos,
        torch=torch,
        device=device,
    ).clone()
    joint_velocity = _tensor(
        robot.data.default_joint_vel,
        torch=torch,
        device=device,
    ).clone()
    robot.write_joint_position_to_sim_index(position=joint_position)
    robot.write_joint_velocity_to_sim_index(velocity=joint_velocity)
    robot.set_joint_position_target_index(target=joint_position)
    robot.write_data_to_sim()
    robot.reset()
    base_environment.action_manager.reset()
    base_environment.sim.forward()
    base_environment.scene.update(dt=base_environment.physics_dt)
    return joint_position[0].detach().cpu().tolist()


def main() -> int:
    import torch

    from action import ActionInterface, ActionRuntime
    from action.franka.policy.bin_reference import BinPlacementReferencePolicy
    from simulation import (
        RECOVERY_ZONE_ASSET_NAME,
        create_lunar_resource_environment,
    )
    from task import (
        BIN_ACTION_SEQUENCE,
        RECOVERY_SLOT_OFFSETS_XY_M,
        RECOVERY_ZONE_HALF_EXTENTS_XY_M,
        RESOURCE_COLORS,
        RESOURCE_LABELS,
        RESOURCE_SCENE_NAMES,
        RESOURCE_SIZE_XYZ_M,
        PlaceInBinConfig,
        PlaceInBinTask,
        get_lunar_round,
        plan_resource_order,
        resource_inside_recovery_zone,
        score_lunar_round,
    )
    from video import IsaacVideoTool

    round_spec = get_lunar_round(arguments.round)
    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else Path(__file__).resolve().parent
        / "output"
        / "lunar_resource_challenge"
        / round_spec.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result_stem = f"lunar_resource_{round_spec.name}"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = None
    video = None
    video_result = None
    started_at = datetime.now(timezone.utc)
    global_step = 0
    placements = []
    transitions = []
    arm_resets = []

    try:
        environment = create_lunar_resource_environment(
            round_name=round_spec.name,
            device=device,
            record_video=not arguments.no_video,
            seed=arguments.seed,
        )
        environment.reset()
        base_environment = environment.unwrapped
        scene = base_environment.scene

        # No camera or detector is used: localization comes directly from scene state.
        localizations = []
        positions_xy = []
        for index, scene_name in enumerate(RESOURCE_SCENE_NAMES):
            position = _tensor(
                scene[scene_name].data.root_pos_w,
                torch=torch,
                device=device,
            )[0, :3]
            position_list = position.detach().cpu().tolist()
            positions_xy.append(position_list[:2])
            localizations.append(
                {
                    "resource_index": index,
                    "scene_name": scene_name,
                    "label": RESOURCE_LABELS[index],
                    "color": RESOURCE_COLORS[index],
                    "position_m": position_list,
                    "source": "simulator_ground_truth",
                }
            )
        planned_indices = plan_resource_order(round_spec.name, positions_xy)
        selected_colors = {RESOURCE_COLORS[index] for index in planned_indices}

        print(
            f"Round: {round_spec.name}",
            f"Instruction: {round_spec.instruction}",
            "Perception: simulator ground truth (vision disabled)",
            f"Localized resources: {len(localizations)}",
            "Planned recovery order: "
            + " -> ".join(RESOURCE_LABELS[index] for index in planned_indices),
            sep="\n",
            flush=True,
        )

        if not arguments.no_video:
            video = IsaacVideoTool(
                environment,
                output_path=output_dir / f"{result_stem}.mp4",
            )
            video.set_view(
                eye=LUNAR_OBSERVER_EYE_M,
                target=LUNAR_OBSERVER_TARGET_M,
            )
            video.start()

        for order, resource_index in enumerate(planned_indices):
            scene_name = RESOURCE_SCENE_NAMES[resource_index]
            label = RESOURCE_LABELS[resource_index]
            slot_xy = RECOVERY_SLOT_OFFSETS_XY_M[order]
            config = PlaceInBinConfig(
                stable_steps=6,
                lift_height_m=0.050,
                transport_height_m=0.150,
                transport_height_tolerance_m=0.020,
                align_height_tolerance_m=0.012,
                release_height_m=0.028,
                descend_height_tolerance_m=0.010,
                target_offset_xy=slot_xy,
                bin_inner_half_extents_xy=RECOVERY_ZONE_HALF_EXTENTS_XY_M,
                object_height_m=RESOURCE_SIZE_XYZ_M[2],
                bin_floor_height_m=0.0,
                bin_rim_height_m=0.005,
                retreat_height_m=0.120,
            )
            runtime = ActionRuntime(
                environment,
                robot_name="franka",
                device=device,
                controller_options={
                    "translation_limits_m": {"TRANSPORT": 0.006},
                    "object_local_up_axis": "z",
                    "carry_leveling_max_angle_rad": 0.02,
                },
                action_provider=BinPlacementReferencePolicy(
                    target_offset_xy=slot_xy,
                    pregrasp_height_m=config.pregrasp_tip_height_m,
                    transport_height_m=config.transport_height_m,
                    release_height_m=config.release_height_m,
                ),
                object_asset_name=scene_name,
                support_asset_name=RECOVERY_ZONE_ASSET_NAME,
                object_label=label,
                support_label="recovery_zone",
                object_size_m=RESOURCE_SIZE_XYZ_M,
                policy_object_size_m=RESOURCE_SIZE_XYZ_M,
                grasp_height_ratio=0.5,
                object_local_up_axis="z",
                use_object_center_of_mass=False,
            )
            task = PlaceInBinTask(
                ActionInterface(runtime),
                config=config,
                action_sequence=BIN_ACTION_SEQUENCE,
            )
            task.reset(runtime.state_reader.read_state())
            object_transitions = []
            result = None

            while simulation_app.is_running() and not task.done:
                result = task.step()
                global_step += 1
                if video is not None:
                    video.capture(
                        action_name=(
                            f"{order + 1}/{len(planned_indices)} "
                            f"{label} -> recovery zone "
                            f"{result['executed_action']}"
                        ),
                        step=global_step,
                        status=result["status"],
                    )
                if result["transitioned"] or task.done:
                    transition = {
                        "global_step": global_step,
                        "resource": label,
                        "executed_action": result["executed_action"],
                        "next_action": result["current_action"],
                        "status": result["status"],
                    }
                    transitions.append(transition)
                    object_transitions.append(transition)
                    print(
                        f"global_step={global_step} resource={label} "
                        f"executed={result['executed_action']} "
                        f"next={result['current_action']} "
                        f"status={result['status']}",
                        flush=True,
                    )

            object_status = task.status()
            object_status.update(
                {
                    "resource_index": resource_index,
                    "resource_color": RESOURCE_COLORS[resource_index],
                    "slot_offset_xy_m": list(slot_xy),
                    "transitions": object_transitions,
                }
            )
            placements.append(object_status)
            if task.failed or result is None:
                if result is not None:
                    state = result["state"]
                    object_status["failure_diagnostic"] = {
                        "object_position_m": state["object_position"][0]
                        .detach()
                        .cpu()
                        .tolist(),
                        "end_effector_position_m": state["end_effector"][0]
                        .detach()
                        .cpu()
                        .tolist(),
                        "physical_grasp": bool(state["physical_grasp"].all()),
                        "force_n": state["force"][0].detach().cpu().tolist(),
                    }
                break

            if order < len(planned_indices) - 1:
                reset_position = _reset_franka(
                    base_environment,
                    torch=torch,
                    device=device,
                )
                arm_resets.append(
                    {
                        "after_resource": label,
                        "joint_position_rad": reset_position,
                    }
                )

        zone_position = _tensor(
            scene[RECOVERY_ZONE_ASSET_NAME].data.root_pos_w,
            torch=torch,
            device=device,
        )[0, :3].detach().cpu().tolist()
        final_resources = []
        recovered_indices = []
        for index, scene_name in enumerate(RESOURCE_SCENE_NAMES):
            position = _tensor(
                scene[scene_name].data.root_pos_w,
                torch=torch,
                device=device,
            )[0, :3].detach().cpu().tolist()
            inside = resource_inside_recovery_zone(position, zone_position)
            if inside:
                recovered_indices.append(index)
            final_resources.append(
                {
                    "resource_index": index,
                    "label": RESOURCE_LABELS[index],
                    "color": RESOURCE_COLORS[index],
                    "position_m": position,
                    "inside_recovery_zone": inside,
                }
            )

        selected_inside = all(index in recovered_indices for index in planned_indices)
        placement_success = (
            len(placements) == len(planned_indices)
            and all(item["status"] == "success" for item in placements)
        )
        color_requirement_met = (
            not round_spec.require_two_colors or len(selected_colors) >= 2
        )
        success = placement_success and selected_inside and color_requirement_met
        score = score_lunar_round(
            round_spec.name,
            startup_succeeded=global_step > 0,
            localized_count=len(localizations),
            recovered_indices=(
                index for index in recovered_indices if index in planned_indices
            ),
        )

        if video is not None:
            video_result = video.stop()
            video = None

        report = {
            "schema": "stage_vla.lunar_resource_challenge_result.v1",
            "round": round_spec.name,
            "instruction": round_spec.instruction,
            "perception_mode": "simulator_ground_truth",
            "vision_enabled": False,
            "runtime": {"device": device, "seed": arguments.seed},
            "status": "success" if success else "failed",
            "field": {
                "competition_size_m": [1.0, 0.6],
                "recovery_zone_size_m": [0.2, 0.2],
                "recovery_zone_position_m": zone_position,
            },
            "localizations": localizations,
            "plan": {
                "resource_indices": list(planned_indices),
                "resource_labels": [
                    RESOURCE_LABELS[index] for index in planned_indices
                ],
                "planned_actions_per_resource": list(BIN_ACTION_SEQUENCE),
                "collision_avoidance": (
                    "raise to 0.15 m safe transport height before lateral motion"
                ),
            },
            "placements": placements,
            "transitions": transitions,
            "arm_resets": arm_resets,
            "final_validation": {
                "selected_resources_inside": selected_inside,
                "color_requirement_met": color_requirement_met,
                "resources": final_resources,
            },
            "score": score,
            "video": None if video_result is None else video_result.as_dict(),
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        report_path = output_dir / f"{result_stem}_result.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Task status: {report['status']}", flush=True)
        print(f"Score: {score['total']}/{score['maximum']}", flush=True)
        print(f"Result report: {report_path}", flush=True)
        return 0 if success else 1
    finally:
        if video is not None and not video.recorder.stopped:
            video.stop()
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    raise SystemExit(main())
