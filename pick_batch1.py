import json
from pathlib import Path

rows = [json.loads(l) for l in Path("output/force_diag_s69171.jsonl").read_text().splitlines() if l.strip()]
b1 = sorted([r for r in rows if r["batch"] == 1], key=lambda r: r["env"])
print("batch1 env | outcome | n_tr n_lift | total")
for r in b1:
    print(
        "  %2d | %d | %3d %3d | %3d" % (r["env"], r["outcome"], r["n_tr"], r["n_lift"], r["n_tr"] + r["n_lift"])
    )
ok = [r for r in b1 if r["outcome"] == 0]
print("batch1 success %d/%d" % (len(ok), len(b1)))
print("pick:", ",".join("1:%d" % r["env"] for r in [ok[0], ok[len(ok) // 4], ok[len(ok) // 2], ok[3 * len(ok) // 4], ok[-1]]))
