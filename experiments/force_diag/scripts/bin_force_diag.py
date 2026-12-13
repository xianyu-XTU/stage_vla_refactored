"""Bin the 500 episodes by TRANSPORT length to expose the length confound."""
import json
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
edges = [0, 100, 200, 300, 400, 501]
labels = ["1-100", "101-200", "201-300", "301-400", "401-500"]
df = np.array([r["df_tr"] for r in rows])
ntr = np.array([r["n_tr"] for r in rows])
out = np.array([r["outcome"] for r in rows])
first = np.array([r["first_df_tr"] for r in rows])

print("%-10s %5s %9s %9s %9s %8s %9s" % ("n_tr band", "n", "med|df|", "p90|df|", "fails", "TR_to", "med first"))
for i in range(len(labels)):
    m = (ntr >= edges[i]) & (ntr < edges[i + 1])
    if m.sum() == 0:
        continue
    print("%-10s %5d %9.3f %9.3f %9d %8d %9.3f"
          % (labels[i], int(m.sum()), np.median(df[m]), np.percentile(df[m], 90),
             int((out[m] != 0).sum()), int((out[m] == 8).sum()),
             np.median(first[m][first[m] >= 0]) if (first[m] >= 0).any() else -1))
print()
print("all: median |df| %.3f, p90 %.3f" % (np.median(df), np.percentile(df, 90)))
print("first-step |df|: median %.3f, p90 %.3f (valid: %d)"
      % (np.median(first[first >= 0]), np.percentile(first[first >= 0], 90), int((first >= 0).sum())))
