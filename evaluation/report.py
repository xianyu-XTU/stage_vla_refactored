from datetime import datetime, timezone
import json
from pathlib import Path


class TaskReport:
    def __init__(self, command, prepared, device, seed) -> None:
        self.command = command
        self.prepared = prepared
        self.device = str(device)
        self.seed = int(seed)
        self.started_at = datetime.now(timezone.utc)
        self.transitions = []

    def add_step(self, result) -> None:
        if result.get("transitioned") or result.get("status") != "running":
            self.transitions.append(
                {
                    "step": int(result["total_steps"]),
                    "executed_action": result["executed_action"],
                    "next_action": result["current_action"],
                    "status": result["status"],
                }
            )

    def write(self, path, task_status, video_result=None) -> Path:
        output_path = Path(path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        relation = self.prepared.plan.execution_relations[0]
        payload = {
            "schema": "stage_vla.run_result.v1",
            "command": self.command,
            "language_provider": self.prepared.language_provider,
            "plan": {
                "object": relation.object_label,
                "support": relation.support_label,
                "actions": list(self.prepared.action_names),
            },
            "runtime": {"device": self.device, "seed": self.seed},
            "task": dict(task_status),
            "transitions": self.transitions,
            "video": None if video_result is None else video_result.as_dict(),
            "started_at_utc": self.started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

