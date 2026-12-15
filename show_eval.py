import json
from pathlib import Path

for tag in ("y001", "base"):
    p = Path("output/success_videos_%s_ep32_s69171/eval.json" % tag)
    if not p.exists():
        print("%s: no eval.json yet" % tag)
        continue
    d = json.loads(p.read_text())
    print(
        "%s: overall=%.2f%%  %d/%d  steps_ok=%.1f  wall=%.0fs"
        % (
            tag,
            d["overall_success_rate_pct"],
            d["full_successes"],
            d["episodes"],
            d.get("avg_steps_on_success", 0.0),
            d.get("wall_time_sec", 0.0),
        )
    )
    for name, s in d["stages"].items():
        print(
            "   %-10s pass=%6.2f%% failed=%d timed_out=%d avg_pass_steps=%.1f"
            % (name, s["pass_rate_pct"], s["failed"], s["timed_out"], s.get("avg_pass_steps", 0.0))
        )
