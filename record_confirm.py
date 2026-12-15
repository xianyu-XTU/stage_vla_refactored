import json
from pathlib import Path

CFG = Path("config/baseline_9832.json")
runs = {}
for seed in (69171, 65136, 66760):
    p = Path("output/baseline_9832_s%d_ep500.json" % seed)
    d = json.loads(p.read_text())
    al = d["stages"]["ALIGN"]
    tr = d["stages"]["TRANSPORT"]
    runs[str(seed)] = {
        "episodes": d["episodes"],
        "successes": d["full_successes"],
        "rate_pct": round(d["overall_success_rate_pct"], 2),
        "align_avg_steps": round(al["avg_pass_steps"], 1),
        "transport_timeouts": tr["timed_out"],
        "lift_fails": d["stages"]["LIFT"]["failed"],
    }

total_ok = sum(v["successes"] for v in runs.values())
total_ep = sum(v["episodes"] for v in runs.values())

cfg = json.loads(CFG.read_text())
cfg["confirmed_2026_12_15"] = {
    "note": "3 seeds x 500 eps via run_baseline_9832.sh, controller default 0.01 (no env override), bit-identical to the Y001 sweep",
    "runs": runs,
    "total": [total_ok, total_ep],
    "rate_pct": round(100.0 * total_ok / total_ep, 2),
}
CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("total %d/%d = %.2f%%" % (total_ok, total_ep, 100.0 * total_ok / total_ep))
print(CFG.read_text())
