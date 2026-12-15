import json
import sys
from pathlib import Path

src = Path("output/force_diag_s69171.jsonl")
rows = []
for line in src.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    rows.append(json.loads(line))

ok = [r for r in rows if r.get("outcome", 1) == 0]
for r in ok:
    r["total"] = int(r.get("n_tr", 0)) + int(r.get("n_lift", 0))

ok.sort(key=lambda r: r["total"])
print("total rows=%d success=%d" % (len(rows), len(ok)))
print("step range: %d .. %d, median %d" % (ok[0]["total"], ok[-1]["total"], ok[len(ok) // 2]["total"]))

# even spread across the success population
n_pick = int(sys.argv[1]) if len(sys.argv) > 1 else 5
idx = [round(i * (len(ok) - 1) / (n_pick - 1)) for i in range(n_pick)]
picked = []
for i in idx:
    r = ok[i]
    picked.append(r)
    print(
        "batch=%d env=%2d total=%3d (tr=%3d lift=%3d) df_tr=%.4f"
        % (r["batch"], r["env"], r["total"], r["n_tr"], r["n_lift"], r.get("df_tr", 0.0))
    )
print("TARGETS=" + ",".join("%d:%d" % (r["batch"], r["env"]) for r in picked))
