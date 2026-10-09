"""Run multiple catalogued manipulation tasks in isolated Isaac Sim processes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from task.multi_object_catalog import MULTI_OBJECT_TASKS


PROJECT_ROOT = Path(__file__).resolve().parent
TASK_RUNNER = PROJECT_ROOT / "run_multi_object_task.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "multi_object_batch"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(MULTI_OBJECT_TASKS),
        default=tuple(MULTI_OBJECT_TASKS),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=61081)
    parser.add_argument("--video-task", choices=tuple(MULTI_OBJECT_TASKS))
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    return parser.parse_args()


def task_report_path(output_root: Path, task_name: str) -> Path:
    stem = task_name.replace("-", "_")
    return output_root / stem / f"{stem}_result.json"


def run_task(task_name: str, arguments: argparse.Namespace) -> dict:
    task_output = arguments.output_dir / task_name.replace("-", "_")
    command = [
        sys.executable,
        str(TASK_RUNNER),
        "--task",
        task_name,
        "--output-dir",
        str(task_output),
        "--seed",
        str(arguments.seed),
    ]
    if not arguments.gui:
        command.append("--headless")
    if arguments.video_task != task_name:
        command.append("--no-video")

    print(f"\n=== Running {task_name} ===", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    report_path = task_report_path(arguments.output_dir, task_name)
    if not report_path.is_file():
        return {
            "task": task_name,
            "status": "error",
            "process_exit_code": completed.returncode,
            "report": str(report_path),
            "error": "Task process did not create a result report",
        }

    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "task": task_name,
        "status": report["status"],
        "process_exit_code": completed.returncode,
        "report": str(report_path),
        "checks": report["checks"],
        "video": report["video"],
        "placements": [
            {
                "object": placement["object"],
                "target_bin": placement["target_bin"],
                "status": placement["status"],
                "failure_reason": placement["failure_reason"],
            }
            for placement in report["placements"]
        ],
    }


def main() -> int:
    arguments = parse_arguments()
    arguments.output_dir = arguments.output_dir.resolve()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    if arguments.video_task and arguments.video_task not in arguments.tasks:
        raise ValueError("--video-task must also be listed in --tasks")

    started_at = datetime.now(timezone.utc)
    results = []
    for task_name in arguments.tasks:
        result = run_task(task_name, arguments)
        results.append(result)
        print(
            f"=== {task_name}: {result['status']} ===",
            flush=True,
        )
        if arguments.stop_on_failure and result["status"] != "success":
            break

    success = len(results) == len(arguments.tasks) and all(
        result["status"] == "success" for result in results
    )
    summary = {
        "schema": "stage_vla.multi_object_batch.v1",
        "status": "success" if success else "failed",
        "requested_tasks": list(arguments.tasks),
        "completed_tasks": len(results),
        "seed": arguments.seed,
        "results": results,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = arguments.output_dir / "batch_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nBatch status: {summary['status']}", flush=True)
    print(f"Batch summary: {summary_path}", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
