"""Aggregate multi-object reliability reports without rerunning simulation."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from task.multi_object_catalog import MULTI_OBJECT_TASKS


FAILURE_ACTION_PATTERN = re.compile(r"^([A-Z_]+)\b")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=61081)
    return parser.parse_args()


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def main() -> int:
    arguments = parse_arguments()
    output_dir = arguments.output_dir.resolve()
    reports = []
    for path in sorted(output_dir.glob("trial_*/*/*_result.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        reports.append((path, report))

    expected_pairs = {
        (task_name, arguments.seed_start + trial)
        for trial in range(arguments.trials)
        for task_name in MULTI_OBJECT_TASKS
    }
    actual_pairs = {
        (report["task"], int(report["runtime"]["seed"]))
        for _, report in reports
    }
    duplicates = len(reports) - len(actual_pairs)
    missing = sorted(expected_pairs - actual_pairs)
    unexpected = sorted(actual_pairs - expected_pairs)
    if duplicates or missing or unexpected:
        raise RuntimeError(
            f"Invalid report set: duplicates={duplicates}, "
            f"missing={missing}, unexpected={unexpected}"
        )

    records = []
    task_rows = {}
    failure_actions = Counter()
    failure_objects = Counter()
    failure_seeds = Counter()
    failure_reasons = Counter()

    for path, report in reports:
        checks = report["checks"]
        strict_success = (
            report["status"] == "success"
            and checks["action_chains_succeeded"] is True
            and checks["placed_objects_in_correct_baskets"] is True
            and checks["unselected_objects_remained_outside"] is True
        )
        failed_placements = [
            placement
            for placement in report["placements"]
            if placement["status"] != "success"
        ]
        failures = []
        for placement in failed_placements:
            reason = placement.get("failure_reason") or "unknown"
            match = FAILURE_ACTION_PATTERN.match(reason)
            action = match.group(1) if match else "UNKNOWN"
            failure_actions[action] += 1
            failure_objects[placement["object"]] += 1
            failure_reasons[reason] += 1
            failures.append(
                {
                    "object": placement["object"],
                    "action": action,
                    "reason": reason,
                }
            )
        if not strict_success:
            failure_seeds[int(report["runtime"]["seed"])] += 1

        records.append(
            {
                "task": report["task"],
                "seed": int(report["runtime"]["seed"]),
                "strict_success": strict_success,
                "status": report["status"],
                "checks": checks,
                "failures": failures,
                "report": str(path),
            }
        )

    for task_name in MULTI_OBJECT_TASKS:
        items = [item for item in records if item["task"] == task_name]
        strict_successes = sum(item["strict_success"] for item in items)
        action_successes = sum(
            item["checks"]["action_chains_succeeded"] for item in items
        )
        basket_successes = sum(
            item["checks"]["placed_objects_in_correct_baskets"] for item in items
        )
        outside_successes = sum(
            item["checks"]["unselected_objects_remained_outside"] for item in items
        )
        task_rows[task_name] = {
            "runs": len(items),
            "strict_successes": strict_successes,
            "strict_failures": len(items) - strict_successes,
            "strict_success_rate": rate(strict_successes, len(items)),
            "action_chain_success_rate": rate(action_successes, len(items)),
            "correct_basket_rate": rate(basket_successes, len(items)),
            "unselected_outside_rate": rate(outside_successes, len(items)),
            "failed_seeds": [
                item["seed"] for item in items if not item["strict_success"]
            ],
        }

    total = len(records)
    strict_successes = sum(item["strict_success"] for item in records)
    action_successes = sum(
        item["checks"]["action_chains_succeeded"] for item in records
    )
    basket_successes = sum(
        item["checks"]["placed_objects_in_correct_baskets"] for item in records
    )
    outside_successes = sum(
        item["checks"]["unselected_objects_remained_outside"] for item in records
    )
    summary = {
        "schema": "stage_vla.multi_object_reliability_summary.v1",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trials_per_task": arguments.trials,
        "seed_range": [
            arguments.seed_start,
            arguments.seed_start + arguments.trials - 1,
        ],
        "integrity": {
            "report_count": total,
            "unique_task_seed_pairs": len(actual_pairs),
            "duplicate_pairs": duplicates,
            "missing_pairs": len(missing),
        },
        "overall": {
            "runs": total,
            "strict_successes": strict_successes,
            "strict_failures": total - strict_successes,
            "strict_success_rate": rate(strict_successes, total),
            "action_chain_success_rate": rate(action_successes, total),
            "correct_basket_rate": rate(basket_successes, total),
            "unselected_outside_rate": rate(outside_successes, total),
        },
        "tasks": task_rows,
        "failure_analysis": {
            "by_action": dict(failure_actions),
            "by_object": dict(failure_objects),
            "by_seed": {
                str(seed): count for seed, count in sorted(failure_seeds.items())
            },
            "by_reason": dict(failure_reasons),
        },
        "records": sorted(records, key=lambda item: (item["seed"], item["task"])),
    }
    json_path = output_dir / "reliability_summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Multi-object task reliability",
        "",
        f"- Runs: {total}",
        f"- Seeds: {summary['seed_range'][0]}-{summary['seed_range'][1]}",
        f"- Strict success: {strict_successes}/{total} "
        f"({summary['overall']['strict_success_rate']:.1%})",
        f"- Action-chain success: {summary['overall']['action_chain_success_rate']:.1%}",
        f"- Correct-basket rate: {summary['overall']['correct_basket_rate']:.1%}",
        f"- Unselected-outside rate: {summary['overall']['unselected_outside_rate']:.1%}",
        "",
        "| Task | Success | Rate | Failed seeds |",
        "|---|---:|---:|---|",
    ]
    for task_name, row in task_rows.items():
        seeds = ", ".join(str(seed) for seed in row["failed_seeds"]) or "None"
        lines.append(
            f"| {task_name} | {row['strict_successes']}/{row['runs']} | "
            f"{row['strict_success_rate']:.1%} | {seeds} |"
        )
    lines.extend(
        [
            "",
            "## Failure analysis",
            "",
            f"- Actions: {dict(failure_actions)}",
            f"- Objects: {dict(failure_objects)}",
            f"- Seeds: {dict(sorted(failure_seeds.items()))}",
            "",
        ]
    )
    markdown_path = output_dir / "reliability_summary.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(json_path)
    print(markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
