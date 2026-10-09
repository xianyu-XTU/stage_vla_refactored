"""Run selectable carrot manipulation tasks around a sorting bin."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=(
            "pick-one",
            "move-one",
            "place-one",
            "place-two",
            "place-three",
            "place-three-reverse",
        ),
        default="place-three",
    )
    parser.add_argument(
        "--carrot",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="selected carrot for pick-one, move-one, and place-one",
    )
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


def _to_tensor(value, *, torch, device):
    if hasattr(value, "torch"):
        value = value.torch
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def main() -> int:
    import torch

    from action import ActionInterface, ActionRuntime
    from action.franka.policy.bin_reference import BinPlacementReferencePolicy
    from simulation import (
        CARROT_ASSET_NAMES,
        CARROT_BIN_SLOTS_XY,
        CARROT_LABELS,
        create_three_carrot_bin_environment,
        get_physics_ycb_asset,
    )
    from simulation.carrot_bin_environment import (
        BIN_INNER_HALF_EXTENTS_XY,
        BIN_RIM_HEIGHT_M,
    )
    from task import (
        PlaceInBinConfig,
        PlaceInBinTask,
        get_carrot_task_preset,
        object_inside_bin,
    )
    from video import IsaacVideoTool

    preset = get_carrot_task_preset(arguments.task, arguments.carrot)
    result_stem = preset.name.replace("-", "_")
    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else Path(__file__).resolve().parent
        / "output"
        / "carrot_tasks"
        / result_stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    carrot = get_physics_ycb_asset("carrot")
    environment = None
    video = None
    video_result = None
    started_at = datetime.now(timezone.utc)
    global_step = 0
    object_results = []
    all_transitions = []

    try:
        environment = create_three_carrot_bin_environment(
            device=device,
            record_video=not arguments.no_video,
            seed=arguments.seed,
        )
        environment.reset()
        base_environment = environment.unwrapped
        profile = base_environment.stage_vla_bin_profile
        print(
            f"Task: {preset.name}",
            f"Description: {preset.description}",
            f"Device: {device}",
            f"Carrot USD: {profile['carrot_usd']}",
            f"Bin USD: {profile['bin_usd']}",
            sep="\n",
            flush=True,
        )

        if not arguments.no_video:
            video = IsaacVideoTool(
                environment,
                output_path=output_dir / f"{result_stem}.mp4",
            )
            video.start()

        selected_objects = tuple(
            (
                CARROT_ASSET_NAMES[index],
                CARROT_LABELS[index],
                CARROT_BIN_SLOTS_XY[order],
            )
            for order, index in enumerate(preset.object_indices)
        )
        for task_object_number, (asset_name, label, slot_xy) in enumerate(
            selected_objects,
            start=1,
        ):
            config = PlaceInBinConfig(
                target_offset_xy=slot_xy,
                bin_inner_half_extents_xy=BIN_INNER_HALF_EXTENTS_XY,
                bin_rim_height_m=BIN_RIM_HEIGHT_M,
            )
            runtime = ActionRuntime(
                environment,
                robot_name="franka",
                device=device,
                controller_options={
                    "translation_limits_m": {
                        "TRANSPORT": carrot.transport_translation_limit_m,
                    },
                    "object_local_up_axis": carrot.local_up_axis,
                    "carry_leveling_max_angle_rad": 0.02,
                },
                action_provider=BinPlacementReferencePolicy(
                    target_offset_xy=slot_xy,
                    pregrasp_height_m=config.pregrasp_tip_height_m,
                    transport_height_m=config.transport_height_m,
                    release_height_m=config.release_height_m,
                ),
                object_asset_name=asset_name,
                support_asset_name="blue_sorting_bin",
                object_label=label,
                support_label="basket",
                object_size_m=carrot.size_xyz_m,
                policy_object_size_m=(0.04, 0.04, 0.04),
                grasp_height_ratio=carrot.grasp_height_ratio,
                object_local_up_axis=carrot.local_up_axis,
                use_object_center_of_mass=True,
            )
            task = PlaceInBinTask(
                ActionInterface(runtime),
                config=config,
                action_sequence=preset.action_sequence,
            )
            task.reset(runtime.state_reader.read_state())
            transitions = []

            while simulation_app.is_running() and not task.done:
                result = task.step()
                global_step += 1
                if video is not None:
                    video.capture(
                        action_name=(
                            f"carrot {task_object_number}/{len(selected_objects)} "
                            f"{result['executed_action']}"
                        ),
                        step=global_step,
                        status=result["status"],
                    )
                if result["transitioned"] or task.done:
                    relative = (
                        result["state"]["object_position"]
                        - result["state"]["support_position"]
                    )[0]
                    transition = {
                        "global_step": global_step,
                        "object": label,
                        "executed_action": result["executed_action"],
                        "next_action": result["current_action"],
                        "status": result["status"],
                    }
                    transitions.append(transition)
                    all_transitions.append(transition)
                    print(
                        f"global_step={global_step} object={label} "
                        f"executed={result['executed_action']} "
                        f"next={result['current_action']} "
                        f"status={result['status']} "
                        f"relative_xyz_m={relative.detach().cpu().tolist()}",
                        flush=True,
                    )

            object_status = task.status()
            object_status["global_steps_after_object"] = global_step
            object_status["slot_xy_m"] = list(slot_xy)
            object_status["transitions"] = transitions
            object_status["physical_grasp_at_completion"] = bool(
                result["state"]["physical_grasp"].all()
            )
            object_results.append(object_status)
            if task.failed:
                state = result["state"]
                tip_midpoint = (state["left_tip"] + state["right_tip"]) / 2.0
                diagnostic = {
                    "tip_error_m": (
                        tip_midpoint - state["grasp_target"]
                    )[0].detach().cpu().tolist(),
                    "gripper_position_m": state["gripper_position"][0]
                    .detach()
                    .cpu()
                    .tolist(),
                    "physical_grasp": bool(state["physical_grasp"].all()),
                }
                object_status["failure_diagnostic"] = diagnostic
                print(f"Failure diagnostic: {diagnostic}", flush=True)
                break

        bin_position = _to_tensor(
            base_environment.scene["blue_sorting_bin"].data.root_pos_w,
            torch=torch,
            device=device,
        )[:, :3]
        final_inside = []
        final_positions = []
        for asset_name in CARROT_ASSET_NAMES:
            carrot_position = _to_tensor(
                base_environment.scene[asset_name].data.root_com_pos_w,
                torch=torch,
                device=device,
            )[:, :3]
            state = {
                "object_position": carrot_position,
                "support_position": bin_position,
            }
            final_inside.append(bool(object_inside_bin(state, config).all()))
            final_positions.append(carrot_position[0].detach().cpu().tolist())

        successful_objects = (
            len(object_results) == len(selected_objects)
            and all(
                result["status"] == "success" for result in object_results
            )
        )
        if preset.completion == "inside_basket":
            selected_inside = [
                final_inside[index] for index in preset.object_indices
            ]
            success = successful_objects and all(selected_inside)
        else:
            success = successful_objects and all(
                result["physical_grasp_at_completion"]
                for result in object_results
            )

        if video is not None:
            video_result = video.stop()
            video = None

        report = {
            "schema": "stage_vla.carrot_task_result.v1",
            "task_preset": preset.name,
            "description": preset.description,
            "selected_objects": [
                CARROT_LABELS[index] for index in preset.object_indices
            ],
            "runtime": {"device": device, "seed": arguments.seed},
            "status": "success" if success else "failed",
            "planned_actions_per_carrot": list(preset.action_sequence),
            "objects": object_results,
            "transitions": all_transitions,
            "final_validation": {
                "inside_basket": final_inside,
                "object_positions_m": final_positions,
                "basket_position_m": bin_position[0].detach().cpu().tolist(),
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
        print(f"Final inside basket: {final_inside}", flush=True)
        print(f"Result report: {report_path}", flush=True)
        return 0 if success else 1
    finally:
        if video is not None and not video.recorder.stopped:
            video.stop()
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
