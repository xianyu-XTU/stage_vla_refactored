"""Pick, move, or stack a YCB object using simulator centroid geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--object",
        default="tomato_soup_can",
        choices=(
            "cracker_box",
            "sugar_box",
            "tomato_soup_can",
            "mustard_bottle",
            "banana",
            "large_clamp",
            "carrot",
        ),
    )
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument(
        "--task",
        choices=("auto", "pick", "move", "stack"),
        default="auto",
        help="auto uses each object's validated physical capability",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


arguments = parse_arguments()
app_launcher = AppLauncher(
    headless=arguments.headless,
    enable_cameras=not arguments.no_video,
)
simulation_app = app_launcher.app


def main() -> int:
    import torch

    from action import ActionInterface, ActionRuntime
    from action.franka.policy.centroid_reference import CentroidReferencePolicy
    from agent import StageVLAAgent
    from evaluation import TaskReport
    from orchestration import TaskPlanner
    from simulation import create_ycb_stack_environment, get_physics_ycb_asset
    from task import ycb_stack_config
    from video import IsaacVideoTool

    asset = get_physics_ycb_asset(arguments.object)
    if arguments.task == "auto":
        task_mode = "stack" if asset.stackable else "pick"
    else:
        task_mode = arguments.task
    action_sequences = {
        "pick": ("REACH", "GRASP", "LIFT"),
        "move": ("REACH", "GRASP", "LIFT", "TRANSPORT"),
        "stack": (
            "REACH",
            "GRASP",
            "LIFT",
            "TRANSPORT",
            "ALIGN",
            "DESCEND",
            "RELEASE_STABILIZE",
            "RETREAT",
        ),
    }
    action_sequence = action_sequences[task_mode]
    result_stem = {
        "pick": f"{asset.label}_pick",
        "move": f"{asset.label}_move",
        "stack": f"{asset.label}_on_cube",
    }[task_mode]
    output_dir = (
        arguments.output_dir.resolve()
        if arguments.output_dir is not None
        else Path(__file__).resolve().parent / "output" / asset.label
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = None
    video = None
    video_result = None
    result = None

    try:
        environment = create_ycb_stack_environment(
            asset.name,
            device=device,
            record_video=not arguments.no_video,
            seed=arguments.seed,
            asset_root=arguments.asset_root,
        )
        environment.reset()
        runtime = ActionRuntime(
            environment,
            robot_name="franka",
            device=device,
            controller_options={
                "translation_limits_m": {
                    "TRANSPORT": asset.transport_translation_limit_m,
                },
                "object_local_up_axis": asset.local_up_axis,
                "carry_leveling_max_angle_rad": 0.02,
            },
            action_provider=CentroidReferencePolicy(
                object_height_m=asset.size_xyz_m[2],
                support_height_m=0.04,
                pregrasp_height_m=0.010,
                align_clearance_m=asset.transport_clearance_m,
            ),
            object_asset_name="cube_2",
            support_asset_name="cube_1",
            object_label=asset.label,
            support_label="cube_1",
            object_size_m=asset.size_xyz_m,
            # These weights were trained only on 4 cm cubes.  Keep real YCB
            # geometry for physics while presenting in-domain size features.
            policy_object_size_m=(0.04, 0.04, 0.04),
            grasp_height_ratio=asset.grasp_height_ratio,
            object_local_up_axis=asset.local_up_axis,
            use_object_center_of_mass=True,
        )
        interface = ActionInterface(runtime)
        planner_command = f"STACK(object={asset.label},target=cube_1)"
        report_command = {
            "pick": f"PICK(object={asset.label})",
            "move": f"MOVE(object={asset.label},target=cube_1)",
            "stack": planner_command,
        }[task_mode]
        prepared, task = StageVLAAgent(
            planner=TaskPlanner(action_sequence=action_sequence)
        ).create_stack_task(
            interface,
            planner_command,
            config=ycb_stack_config(
                asset.size_xyz_m,
                lift_height_m=asset.lift_height_m,
                release_xy_m=asset.release_xy_tolerance_m,
            ),
        )
        report = TaskReport(
            report_command,
            prepared,
            device=device,
            seed=arguments.seed,
        )
        initial_state = runtime.state_reader.read_state()
        print(
            f"Object: {asset.name}",
            f"Task mode: {task_mode}",
            f"USD: {asset.simulation_path(arguments.asset_root)}",
            f"Center of mass: {initial_state['object_position'].cpu().tolist()}",
            f"Grasp point: {initial_state['grasp_target'].cpu().tolist()}",
            f"Size: {asset.size_xyz_m}, mass: {asset.mass_kg} kg",
            "Gripper target force: "
            f"{environment.unwrapped.stage_vla_object_profile['initial_force_n']:.3f} N",
            sep="\n",
            flush=True,
        )

        if not arguments.no_video:
            video = IsaacVideoTool(
                environment,
                output_path=output_dir / f"{result_stem}.mp4",
            )
            video.start()

        task.reset(initial_state)
        while simulation_app.is_running() and not task.done:
            result = task.step()
            report.add_step(result)
            if video is not None:
                video.capture_task_step(result)
            if result["transitioned"] or task.done:
                state = result["state"]
                relative = (
                    state["object_position"] - state["support_position"]
                )[0]
                print(
                    f"step={result['total_steps']} "
                    f"executed={result['executed_action']} "
                    f"next={result['current_action']} "
                    f"status={result['status']} "
                    f"relative_xyz_m={relative.detach().cpu().tolist()}",
                    flush=True,
                )

        if video is not None:
            video_result = video.stop()
            video = None
        if task.failed and result is not None:
            state = result["state"]
            print(
                "Failure diagnostics:",
                {
                    "force_n": state["force"].detach().cpu().tolist(),
                    "gripper_position_m": (
                        state["gripper_position"].detach().cpu().tolist()
                    ),
                    "object_center_m": (
                        state["object_position"].detach().cpu().tolist()
                    ),
                    "support_center_m": (
                        state["support_position"].detach().cpu().tolist()
                    ),
                    "end_effector_m": (
                        state["end_effector"].detach().cpu().tolist()
                    ),
                    "left_tip_m": state["left_tip"].detach().cpu().tolist(),
                    "right_tip_m": state["right_tip"].detach().cpu().tolist(),
                    "grasp_point_m": (
                        state["grasp_target"].detach().cpu().tolist()
                    ),
                    "object_quaternion_xyzw": (
                        state["object_quaternion"].detach().cpu().tolist()
                    ),
                    "physical_grasp": (
                        state["physical_grasp"].detach().cpu().tolist()
                    ),
                    "policy_action": (
                        result["action_result"]["policy_action"]
                        .detach()
                        .cpu()
                        .tolist()
                    ),
                    "isaac_action": (
                        result["action_result"]["isaac_action"]
                        .detach()
                        .cpu()
                        .tolist()
                    ),
                },
                flush=True,
            )
        report_path = report.write(
            output_dir / f"{result_stem}_result.json",
            task.status(),
            video_result=video_result,
        )
        print("Task result:", task.status(), flush=True)
        print("Result report:", report_path, flush=True)
        return 0 if task.completed else 1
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
