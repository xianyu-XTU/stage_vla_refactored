"""Print a one-line stage summary for one eval json."""
import json
import sys

path, tag = sys.argv[1], sys.argv[2]
d = json.load(open(path, encoding="utf-8"))
lf, tr, al = d["stages"]["LIFT"], d["stages"]["TRANSPORT"], d["stages"]["ALIGN"]
print(
    f"{tag} | Overall={d['overall_success_rate_pct']:.2f}% | "
    f"LIFT={lf['pass_rate_pct']:.2f}% (fail={lf['failed']}, to={lf['timed_out']}) | "
    f"TR={tr['pass_rate_pct']:.2f}% (drop={tr['failed']}, to={tr['timed_out']}) | "
    f"ALIGN_fail={al['failed'] + al['timed_out']}"
)
