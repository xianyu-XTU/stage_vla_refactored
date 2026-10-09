import argparse
from pathlib import Path

from configuration import RuntimeConfig
from isaaclab.app import AppLauncher


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config" / "runtime.json"),
    )
    parser.add_argument("--command")
    parser.add_argument("--output-dir")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--use-vision", action="store_true")
    parser.add_argument(
        "--vision-backend",
        choices=(
            "semantic-yolo",
            "contour-yolo",
            "legacy-yolo-color",
            "color-debug",
        ),
        default="semantic-yolo",
        help="RGB-D recognition backend used with --use-vision",
    )
    parser.add_argument(
        "--yolo-checkpoint",
        type=Path,
        help="optional YOLO checkpoint override",
    )
    return parser.parse_args()


arguments = parse_arguments()
runtime_config = RuntimeConfig.load(arguments.config)
command = arguments.command or runtime_config.command
use_vision = arguments.use_vision or runtime_config.use_vision
record_video = runtime_config.record_video and not arguments.no_video
output_dir = (
    Path(arguments.output_dir).resolve()
    if arguments.output_dir
    else runtime_config.output_dir
)

app_launcher = AppLauncher(
    headless=arguments.headless,
    enable_cameras=record_video or use_vision,
)
simulation_app = app_launcher.app


def main() -> None:
    import torch

    from action import ActionInterface, ActionRuntime
    from agent import StageVLAAgent
    from evaluation import TaskReport
    from simulation import create_two_cube_environment
    from video import IsaacVideoTool
    from vision import (
        DEFAULT_YOLO_CUBE_CHECKPOINT,
        VisionRuntime,
        create_contour_yolo_detector,
        create_semantic_yolo_detector,
        create_yolo_cube_vision_service,
    )
    from vision.recognition import ObjectRecognitionModule, YoloRecognitionBackend
    from vision.service import VisionService

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = None
    video = None
    video_result = None
    report = None
    result = None

    try:
        print("Creating IsaacLab environment...", flush=True)
        environment = create_two_cube_environment(
            device=device,
            use_vision=use_vision,
            record_video=record_video,
            seed=runtime_config.seed,
        )
        print("Resetting environment...", flush=True)
        environment.reset()

        print("Creating action interface...", flush=True)
        runtime = ActionRuntime(
            environment,
            robot_name=runtime_config.robot,
            device=device,
        )
        interface = ActionInterface(runtime)
        initial_state = runtime.state_reader.read_state()
        print(
            "Initial object:",
            initial_state["object_position"].detach().cpu().tolist(),
            "end effector:",
            initial_state["end_effector"].detach().cpu().tolist(),
            flush=True,
        )

        vision_runtime = None
        if use_vision:
            vision_service = None
            if arguments.vision_backend == "legacy-yolo-color":
                checkpoint = (
                    arguments.yolo_checkpoint
                    if arguments.yolo_checkpoint is not None
                    else DEFAULT_YOLO_CUBE_CHECKPOINT
                )
                vision_service = create_yolo_cube_vision_service(
                    checkpoint,
                    device=device,
                )
                print(
                    f"Vision backend: legacy color-dependent YOLO ({checkpoint})",
                    flush=True,
                )
            elif arguments.vision_backend in {"semantic-yolo", "contour-yolo"}:
                if arguments.yolo_checkpoint is None:
                    raise ValueError(
                        f"{arguments.vision_backend} requires --yolo-checkpoint"
                    )
                if arguments.vision_backend == "semantic-yolo":
                    detector = create_semantic_yolo_detector(
                        arguments.yolo_checkpoint,
                        labels=("cube",),
                        device=device,
                    )
                else:
                    detector = create_contour_yolo_detector(
                        arguments.yolo_checkpoint,
                        labels=("cube",),
                        device=device,
                    )
                vision_service = VisionService(
                    ObjectRecognitionModule(YoloRecognitionBackend(detector))
                )
                print(
                    f"Vision backend: {arguments.vision_backend} "
                    f"({arguments.yolo_checkpoint})",
                    flush=True,
                )
            else:
                print("Vision backend: color-depth debug only", flush=True)
            vision_runtime = VisionRuntime(
                environment,
                action_interface=interface,
                vision_service=vision_service,
            )

        agent = StageVLAAgent()
        prepared, task = agent.create_two_cube_task(
            interface,
            command,
            vision_runtime=vision_runtime,
        )
        relation = prepared.plan.execution_relations[0]
        print(
            f"Command: {command}",
            f"Plan: {relation.object_label} -> {relation.support_label}",
            f"Actions: {prepared.action_names}",
            sep="\n",
            flush=True,
        )
        report = TaskReport(
            command,
            prepared,
            device=device,
            seed=runtime_config.seed,
        )

        if record_video:
            output_path = output_dir / "two_cube_stack.mp4"
            video = IsaacVideoTool(
                environment,
                output_path=output_path,
                width=runtime_config.video_width,
                height=runtime_config.video_height,
                fps=runtime_config.video_fps,
            )
            video.start()

        print("Resetting task state machine...", flush=True)
        task.reset()
        print("Two-cube stacking task started", flush=True)

        while simulation_app.is_running() and not task.done:
            result = task.step()
            report.add_step(result)

            if video is not None:
                video.capture_task_step(result)

            if result["transitioned"] or task.done:
                print(
                    f"step={result['total_steps']} "
                    f"executed={result['executed_action']} "
                    f"next={result['current_action']} "
                    f"status={result['status']}",
                    flush=True,
                )

        print("Task result:", task.status(), flush=True)

        if task.failed and result is not None:
            final_state = result["state"]
            print(
                "Failure object:",
                final_state["object_position"].detach().cpu().tolist(),
                "end effector:",
                final_state["end_effector"].detach().cpu().tolist(),
                "policy action:",
                result["action_result"]["policy_action"]
                .detach()
                .cpu()
                .tolist(),
                "Isaac action:",
                result["action_result"]["isaac_action"]
                .detach()
                .cpu()
                .tolist(),
                flush=True,
            )

        if video is not None:
            video_result = video.stop()
            video = None
            print("Video result:", video_result.as_dict(), flush=True)

        report_path = report.write(
            output_dir / "two_cube_stack_result.json",
            task.status(),
            video_result=video_result,
        )
        print("Result report:", report_path, flush=True)
    except Exception as error:
        import traceback

        print(f"Task crashed: {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        raise
    finally:
        if video is not None and not video.recorder.stopped:
            video_result = video.stop()
            print("Video result:", video_result.as_dict(), flush=True)

        if environment is not None:
            environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
