"""Execute one catalogued multi-object sorting task in Isaac Lab."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from isaaclab.app import AppLauncher


TASK_CHOICES = (
    "sort-grocery-tool",
    "clean-table-left",
    "select-groceries",
    "pack-in-order",
    "cross-sort",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_CHOICES, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


arguments = parse_arguments()
app_launcher = AppLauncher(
    headless=arguments.headless,
    enable_cameras=not arguments.no_video,
)
simulation_app = app_launcher.app


def _tensor(value, *, torch, device):
    if hasattr(value, "torch"):
        value = value.torch
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _reset_franka_between_action_chains(base_environment, *, torch, device):
    """Restore only the robot; placed objects and baskets remain untouched."""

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
        BIN_ASSET_NAMES,
        OBJECT_ASSET_NAMES,
        configure_gripper_for_asset,
        create_multi_object_sorting_environment,
        get_physics_ycb_asset,
        placement_release_height,
        transport_handoff_lift_height,
    )
    from simulation.multi_object_environment import (
        BIN_INNER_HALF_EXTENTS_XY,
        BIN_RIM_HEIGHT_M,
    )
    from task import (
        BIN_ACTION_SEQUENCE,
        PlaceInBinConfig,
        PlaceInBinTask,
        get_multi_object_task,
        object_inside_bin,
    )
    from video import IsaacVideoTool

    task_definition = get_multi_object_task(arguments.task)
    result_stem = task_definition.name.replace("-", "_")
    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else Path(__file__).resolve().parent
        / "output"
        / "multi_object_tasks"
        / result_stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = None
    video = None
    video_result = None
    started_at = datetime.now(timezone.utc)
    global_step = 0
    placement_results = []
    transitions = []
    inter_action_resets = []

    try:
        environment = create_multi_object_sorting_environment(
            task_definition.scene_objects,
            device=device,
            record_video=not arguments.no_video,
            seed=arguments.seed,
        )
        environment.reset()
        base_environment = environment.unwrapped
        object_scene_names = dict(
            zip(task_definition.scene_objects, OBJECT_ASSET_NAMES)
        )
        print(
            f"Task: {task_definition.name}",
            f"Instruction: {task_definition.instruction}",
            f"Description: {task_definition.description}",
            f"Device: {device}",
            sep="\n",
            flush=True,
        )

        if not arguments.no_video:
            video = IsaacVideoTool(
                environment,
                output_path=output_dir / f"{result_stem}.mp4",
            )
            video.start()

        for placement_index, placement in enumerate(
            task_definition.placements,
            start=1,
        ):
            asset = get_physics_ycb_asset(placement.object_name)
            initial_force_n = configure_gripper_for_asset(environment, asset)
            release_height_m = placement_release_height(asset)
            lift_height_m = transport_handoff_lift_height(asset)
            object_scene_name = object_scene_names[placement.object_name]
            target_scene_name = BIN_ASSET_NAMES[placement.target_bin]
            config = PlaceInBinConfig(
                target_offset_xy=placement.slot_xy_m,
                lift_height_m=lift_height_m,
                release_height_m=release_height_m,
                align_height_tolerance_m=(
                    asset.placement_align_height_tolerance_m
                ),
                object_height_m=float(asset.size_xyz_m[2]),
                bin_inner_half_extents_xy=BIN_INNER_HALF_EXTENTS_XY,
                bin_rim_height_m=BIN_RIM_HEIGHT_M,
            )
            runtime = ActionRuntime(
                environment,
                robot_name="franka",
                device=device,
                controller_options={
                    "translation_limits_m": {
                        "TRANSPORT": asset.transport_translation_limit_m,
                    },
                    "object_local_up_axis": asset.local_up_axis,
                    "carry_leveling_max_angle_rad": (
                        asset.carry_leveling_max_angle_rad
                    ),
                },
                action_provider=BinPlacementReferencePolicy(
                    target_offset_xy=placement.slot_xy_m,
                    pregrasp_height_m=config.pregrasp_tip_height_m,
                    transport_height_m=config.transport_height_m,
                    release_height_m=config.release_height_m,
                ),
                object_asset_name=object_scene_name,
                support_asset_name=target_scene_name,
                object_label=asset.label,
                support_label=f"{placement.target_bin}_basket",
                object_size_m=asset.size_xyz_m,
                policy_object_size_m=(0.04, 0.04, 0.04),
                grasp_height_ratio=asset.grasp_height_ratio,
                object_local_up_axis=asset.local_up_axis,
                use_object_center_of_mass=True,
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
                            f"{placement_index}/{len(task_definition.placements)} "
                            f"{asset.label} -> {placement.target_bin} "
                            f"{result['executed_action']}"
                        ),
                        step=global_step,
                        status=result["status"],
                    )
                if result["transitioned"] or task.done:
                    transition = {
                        "global_step": global_step,
                        "object": asset.label,
                        "target_bin": placement.target_bin,
                        "executed_action": result["executed_action"],
                        "next_action": result["current_action"],
                        "status": result["status"],
                    }
                    transitions.append(transition)
                    object_transitions.append(transition)
                    print(
                        f"global_step={global_step} object={asset.label} "
                        f"target={placement.target_bin} "
                        f"executed={result['executed_action']} "
                        f"next={result['current_action']} "
                        f"status={result['status']}",
                        flush=True,
                    )

            object_status = task.status()
            object_status.update(
                {
                    "target_bin": placement.target_bin,
                    "slot_xy_m": list(placement.slot_xy_m),
                    "initial_grip_force_n": initial_force_n,
                    "release_height_m": release_height_m,
                    "lift_height_m": lift_height_m,
                    "transitions": object_transitions,
                }
            )
            placement_results.append(object_status)
            if task.failed:
                state = result["state"]
                object_status["failure_diagnostic"] = {
                    "object_position_m": state["object_position"][0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "support_position_m": state["support_position"][0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "end_effector_position_m": state["end_effector"][0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "grasp_target_m": state["grasp_target"][0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "force_n": state["force"][0].detach().cpu().tolist(),
                    "physical_grasp": bool(state["physical_grasp"].all()),
                    "last_policy_action": runtime.last_action[0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "last_isaac_command": runtime.last_command[0]
                    .detach()
                    .cpu()
                    .tolist(),
                }
                break
            if placement_index < len(task_definition.placements):
                reset_joint_position = _reset_franka_between_action_chains(
                    base_environment,
                    torch=torch,
                    device=device,
                )
                object_status["robot_reset_after_placement"] = True
                inter_action_resets.append(
                    {
                        "after_object": asset.label,
                        "joint_position_rad": reset_joint_position,
                    }
                )

        bin_positions = {
            label: _tensor(
                base_environment.scene[scene_name].data.root_pos_w,
                torch=torch,
                device=device,
            )[:, :3]
            for label, scene_name in BIN_ASSET_NAMES.items()
        }
        final_locations = {}
        for object_name, scene_name in object_scene_names.items():
            position = _tensor(
                base_environment.scene[scene_name].data.root_com_pos_w,
                torch=torch,
                device=device,
            )[:, :3]
            inside = {
                bin_label: bool(
                    object_inside_bin(
                        {
                            "object_position": position,
                            "support_position": bin_position,
                        },
                        PlaceInBinConfig(
                            object_height_m=float(
                                get_physics_ycb_asset(object_name).size_xyz_m[2]
                            ),
                            bin_inner_half_extents_xy=BIN_INNER_HALF_EXTENTS_XY,
                            bin_rim_height_m=BIN_RIM_HEIGHT_M,
                        ),
                    ).all()
                )
                for bin_label, bin_position in bin_positions.items()
            }
            final_locations[object_name] = {
                "position_m": position[0].detach().cpu().tolist(),
                "inside": inside,
            }

        expected_targets = {
            placement.object_name: placement.target_bin
            for placement in task_definition.placements
        }
        placement_success = len(placement_results) == len(
            task_definition.placements
        ) and all(item["status"] == "success" for item in placement_results)
        location_success = all(
            final_locations[object_name]["inside"][target_bin]
            and not final_locations[object_name]["inside"][
                "right" if target_bin == "left" else "left"
            ]
            for object_name, target_bin in expected_targets.items()
        )
        untouched_success = all(
            not any(final_locations[object_name]["inside"].values())
            for object_name in task_definition.scene_objects
            if object_name not in expected_targets
        )
        success = placement_success and location_success and untouched_success

        if video is not None:
            video_result = video.stop()
            video = None

        report = {
            "schema": "stage_vla.multi_object_task_result.v1",
            "task": task_definition.name,
            "instruction": task_definition.instruction,
            "description": task_definition.description,
            "runtime": {"device": device, "seed": arguments.seed},
            "status": "success" if success else "failed",
            "placements": placement_results,
            "transitions": transitions,
            "inter_action_resets": inter_action_resets,
            "final_locations": final_locations,
            "checks": {
                "action_chains_succeeded": placement_success,
                "placed_objects_in_correct_baskets": location_success,
                "unselected_objects_remained_outside": untouched_success,
            },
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
        print(f"Checks: {report['checks']}", flush=True)
        print(f"Result report: {report_path}", flush=True)
        return 0 if success else 1
    finally:
        if video is not None and not video.recorder.stopped:
            video.stop()
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    try:
        exit_code = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
