"""Repeatedly evaluate every catalogued multi-object task in Isaac Sim."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from task.multi_object_catalog import MULTI_OBJECT_TASKS


PROJECT_ROOT = Path(__file__).resolve().parent
TASK_RUNNER = PROJECT_ROOT / "run_multi_object_task.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "multi_object_reliability"
SUMMARY_NAME = "reliability_summary.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(MULTI_OBJECT_TASKS),
        default=tuple(MULTI_OBJECT_TASKS),
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--trial-start", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=61081)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--summary-name", default=SUMMARY_NAME)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed task reports already present in output-dir.",
    )
    return parser.parse_args()


def result_path(output_root: Path, trial: int, task_name: str) -> Path:
    stem = task_name.replace("-", "_")
    return output_root / f"trial_{trial:02d}" / stem / f"{stem}_result.json"


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checks_passed(report: dict) -> bool:
    checks = report.get("checks", {})
    return all(
        checks.get(name) is True
        for name in (
            "action_chains_succeeded",
            "placed_objects_in_correct_baskets",
            "unselected_objects_remained_outside",
        )
    )


def summarize(records: list[dict], requested_tasks: tuple[str, ...]) -> dict:
    task_summaries = {}
    for task_name in requested_tasks:
        task_records = [item for item in records if item["task"] == task_name]
        successes = sum(item["success"] for item in task_records)
        failures = len(task_records) - successes
        failure_reasons = Counter(
            reason
            for item in task_records
            if not item["success"]
            for reason in item["failure_reasons"]
        )
        task_summaries[task_name] = {
            "runs_completed": len(task_records),
            "successes": successes,
            "failures": failures,
            "success_rate": (
                successes / len(task_records) if task_records else None
            ),
            "failure_reasons": dict(failure_reasons),
        }

    total_successes = sum(item["success"] for item in records)
    return {
        "runs_completed": len(records),
        "successes": total_successes,
        "failures": len(records) - total_successes,
        "success_rate": total_successes / len(records) if records else None,
        "tasks": task_summaries,
    }


def write_summary(
    output_root: Path,
    *,
    arguments: argparse.Namespace,
    records: list[dict],
    started_at: datetime,
) -> Path:
    expected_runs = arguments.trials * len(arguments.tasks)
    statistics = summarize(records, tuple(arguments.tasks))
    payload = {
        "schema": "stage_vla.multi_object_reliability.v1",
        "status": (
            "complete"
            if statistics["runs_completed"] == expected_runs
            else "running"
        ),
        "trials_per_task": arguments.trials,
        "trial_start": arguments.trial_start,
        "seed_start": arguments.seed_start,
        "requested_tasks": list(arguments.tasks),
        "expected_runs": expected_runs,
        "statistics": statistics,
        "records": records,
        "started_at_utc": started_at.isoformat(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path = output_root / arguments.summary_name
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)
    return path


def run_once(
    *,
    task_name: str,
    trial: int,
    seed: int,
    output_root: Path,
    resume: bool,
) -> dict:
    report_path = result_path(output_root, trial, task_name)
    log_path = report_path.parent / "run.log"
    reused = resume and report_path.is_file()
    process_exit_code = 0

    if not reused:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(TASK_RUNNER),
            "--task",
            task_name,
            "--output-dir",
            str(report_path.parent),
            "--seed",
            str(seed),
            "--headless",
            "--no-video",
        ]
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=False,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        process_exit_code = completed.returncode

    if not report_path.is_file():
        return {
            "trial": trial,
            "seed": seed,
            "task": task_name,
            "success": False,
            "status": "missing_report",
            "process_exit_code": process_exit_code,
            "checks": {},
            "failure_reasons": ["Task process did not create a result report"],
            "report": str(report_path),
            "log": str(log_path),
            "reused": reused,
        }

    report = load_report(report_path)
    placement_failures = [
        placement.get("failure_reason") or placement.get("status", "failed")
        for placement in report.get("placements", ())
        if placement.get("status") != "success"
    ]
    passed = (
        process_exit_code == 0
        and report.get("status") == "success"
        and checks_passed(report)
    )
    return {
        "trial": trial,
        "seed": seed,
        "task": task_name,
        "success": passed,
        "status": report.get("status", "unknown"),
        "process_exit_code": process_exit_code,
        "checks": report.get("checks", {}),
        "failure_reasons": placement_failures,
        "report": str(report_path),
        "log": str(log_path),
        "reused": reused,
    }


def main() -> int:
    arguments = parse_arguments()
    if arguments.trials < 1:
        raise ValueError("--trials must be at least 1")
    if arguments.trial_start < 1:
        raise ValueError("--trial-start must be at least 1")
    if Path(arguments.summary_name).name != arguments.summary_name:
        raise ValueError("--summary-name must be a file name")

    arguments.output_dir = arguments.output_dir.resolve()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    records = []

    trial_stop = arguments.trial_start + arguments.trials
    for trial in range(arguments.trial_start, trial_stop):
        seed = arguments.seed_start + trial - 1
        for task_name in arguments.tasks:
            print(
                f"\n=== Trial {trial}: "
                f"{task_name} (seed={seed}) ===",
                flush=True,
            )
            record = run_once(
                task_name=task_name,
                trial=trial,
                seed=seed,
                output_root=arguments.output_dir,
                resume=arguments.resume,
            )
            records.append(record)
            summary_path = write_summary(
                arguments.output_dir,
                arguments=arguments,
                records=records,
                started_at=started_at,
            )
            print(
                f"=== Result: {'success' if record['success'] else 'failed'}; "
                f"completed {len(records)}/{arguments.trials * len(arguments.tasks)} ===",
                flush=True,
            )

    statistics = summarize(records, tuple(arguments.tasks))
    print(f"\nReliability summary: {summary_path}", flush=True)
    print(
        f"Overall: {statistics['successes']}/{statistics['runs_completed']} "
        f"({statistics['success_rate']:.1%})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
