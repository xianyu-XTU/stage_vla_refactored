"""Pool eval_ms_*.json in a directory and print per-seed + pooled stats."""
import glob
import json
import math
import os
import statistics as st
import sys

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/stage_vla/output/ms6_F10_500")
rows = []
for p in sorted(glob.glob(os.path.join(d, "eval_ms_*.json"))):
    seed = int(os.path.basename(p)[len("eval_ms_"):-5])
    j = json.load(open(p, encoding="utf-8"))
    s = j["stages"]
    rows.append({
        "seed": seed,
        "ep": j["episodes"],
        "succ": j["full_successes"],
        "rate": j["overall_success_rate_pct"],
        "steps": j["avg_steps_on_success"],
        "wall": j["wall_time_sec"],
        "tr_pass": s["TRANSPORT"]["passed"],
        "tr_drop": s["TRANSPORT"]["failed"],
        "tr_to": s["TRANSPORT"]["timed_out"],
        "li_fail": s["LIFT"]["failed"],
        "li_to": s["LIFT"]["timed_out"],
        "al_fail": s["ALIGN"]["failed"] + s["ALIGN"]["timed_out"],
        "lift": s["LIFT"]["pass_rate_pct"],
        "tr_pct": s["TRANSPORT"]["pass_rate_pct"],
    })

if not rows:
    print("no rows")
    sys.exit(1)

rows.sort(key=lambda r: r["seed"])
print(f"{'seed':>7} {'ep':>5} {'succ':>5} {'rate':>8} {'LIFT':>7} {'TR':>7} {'drop':>5} {'to':>4} {'ALIGN':>6} {'steps':>7}")
for r in rows:
    print(f"{r['seed']:>7} {r['ep']:>5} {r['succ']:>5} {r['rate']:>7.2f}% {r['lift']:>6.2f}% {r['tr_pct']:>6.2f}% "
          f"{r['tr_drop']:>5} {r['tr_to']:>4} {r['al_fail']:>6} {r['steps']:>7.1f}")

ep = sum(r["ep"] for r in rows)
succ = sum(r["succ"] for r in rows)
pooled = 100.0 * succ / ep
se = math.sqrt(pooled * (100 - pooled) / ep)
rates = [r["rate"] for r in rows]
print()
print(f"合并 {succ}/{ep} = {pooled:.2f}%  95%CI {pooled - 1.96 * se:.2f}%–{pooled + 1.96 * se:.2f}%")
print(f"种子间 mean={st.mean(rates):.2f}%  median={st.median(rates):.2f}%  "
      f"min={min(rates):.2f}%  max={max(rates):.2f}%  sd(样本)={st.stdev(rates) if len(rates) > 1 else 0:.2f}")
print(f"TRANSPORT 掉块 {sum(r['tr_drop'] for r in rows)}  超时 {sum(r['tr_to'] for r in rows)}  "
      f"LIFT 失败 {sum(r['li_fail'] for r in rows)}  超时 {sum(r['li_to'] for r in rows)}  "
      f"ALIGN 否决 {sum(r['al_fail'] for r in rows)}")
