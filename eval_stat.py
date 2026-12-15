import json
import sys
from pathlib import Path

for path in sys.argv[1:]:
    p = Path(path)
    if not p.exists():
        print("%s: MISSING" % path)
        continue
    d = json.loads(p.read_text())
    al = d["stages"]["ALIGN"]
    tr = d["stages"]["TRANSPORT"]
    lf = d["stages"]["LIFT"]
    print(
        "%s | overall=%.2f%% (%d/%d) | ALIGN avg_steps=%.1f fail=%d to=%d | TR to=%d fail=%d | LIFT fail=%d | wall=%.0fs"
        % (
            p.name,
            d["overall_success_rate_pct"],
            d["full_successes"],
            d["episodes"],
            al.get("avg_pass_steps", 0.0),
            al["failed"],
            al["timed_out"],
            tr["timed_out"],
            tr["failed"],
            lf["failed"],
            d.get("wall_time_sec", 0.0),
        )
    )
