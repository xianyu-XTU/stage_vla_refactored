"""Per-seed table + failure mix for the roll/pitch A/B screen."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "output/rp_ab_ep128")
groups = {}
for p in sorted(root.glob("*/eval_*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    grp = p.parent.name.split("_s")[0]
    seed = p.parent.name.split("_s")[1].split("_")[0]
    groups.setdefault(grp, []).append((seed, d))

print(f"{'group':<16}{'seed':>7}{'eps':>6}{'succ':>6}{'rate%':>8}"
      f"{'LIFT_f/to':>11}{'TR_drop/to':>11}{'ALIGN_f':>9}")
for grp in sorted(groups):
    for seed, d in sorted(groups[grp]):
        st = d["stages"]
        lf, tr, al = st["LIFT"], st["TRANSPORT"], st["ALIGN"]
        print(f"{grp:<16}{seed:>7}{d['episodes']:>6}{d['full_successes']:>6}"
              f"{d['overall_success_rate_pct']:>8.2f}"
              f"{str(lf['failed']) + '/' + str(lf['timed_out']):>11}"
              f"{str(tr['failed']) + '/' + str(tr['timed_out']):>11}"
              f"{al['failed'] + al['timed_out']:>9}")
    ok = sum(v[1]["full_successes"] for v in groups[grp])
    tot = sum(v[1]["episodes"] for v in groups[grp])
    print(f"{grp:<16}{'ALL':>7}{tot:>6}{ok:>6}{100.0 * ok / tot:>8.2f}")
