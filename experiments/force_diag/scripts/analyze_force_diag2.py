"""Deeper look: what actually separates the TRANSPORT timeouts.

Adds to analyze_force_diag.py:
  - the full list of non-success episodes
  - bootstrap CI for the AUC (only 4 positives, so the point estimate alone is misleading)
  - confound check: |df| grows with TRANSPORT length, and with absolute grip force
  - LIFT failures measured with df_lift (they never enter TRANSPORT)
"""

from __future__ import annotations

import json
import sys

import numpy as np

NAMES = {0: "success", 5: "LIFT_fail", 6: "LIFT_timeout", 7: "TR_drop",
         8: "TR_timeout", 9: "ALIGN_fail", 10: "ALIGN_timeout"}


def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(1, len(x) + 1)
    xs = x[order]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    u1 = ranks[y].sum() - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


def boot_auc(x, y, n=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float); y = np.asarray(y, bool)
    pos = np.where(y)[0]; neg = np.where(~y)[0]
    out = []
    for _ in range(n):
        pi = rng.choice(pos, len(pos), replace=True)
        ni = rng.choice(neg, len(neg), replace=True)
        idx = np.concatenate([pi, ni])
        out.append(auc(x[idx], np.concatenate([np.ones(len(pi), bool), np.zeros(len(ni), bool)])))
    return np.percentile(out, [2.5, 97.5])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    out = np.array([r["outcome"] for r in rows])
    df = np.array([r["df_tr"] for r in rows])
    dfl = np.array([r["df_lift"] for r in rows])
    ntr = np.array([r["n_tr"] for r in rows])
    tot = np.array([r["fl_tr"] + r["fr_tr"] for r in rows])
    ratio = np.array([r["ratio_tr"] for r in rows])
    mx = np.array([r["max_df_tr"] for r in rows])

    print("== non-success episodes ==")
    for r in rows:
        if r["outcome"] != 0:
            print("  b%-2d e%-2d %-12s n_tr=%3d df=%6.3f first=%5.3f f=(%.2f, %.2f) maxdf=%.2f"
                  % (r["batch"], r["env"], NAMES.get(r["outcome"], "code%d" % r["outcome"]),
                     r["n_tr"], r["df_tr"], r["first_df_tr"], r["fl_tr"], r["fr_tr"], r["max_df_tr"]))

    y = out == 8
    print("\n== TRANSPORT timeout separator (n_pos=%d) ==" % y.sum())
    for name, f in [("mean|df|", df), ("max|df|", mx), ("ratio", ratio),
                    ("n_tr", ntr), ("total force", tot)]:
        lo, hi = boot_auc(f, y)
        print("  %-12s AUC %.3f  bootstrap 95%% CI [%.3f, %.3f]" % (name, auc(f, y), lo, hi))

    print("\n== confounds ==")
    print("  spearman(mean|df|, n_tr)      = %.3f" % spearman(df, ntr))
    print("  spearman(mean|df|, total force)= %.3f" % spearman(df, tot))
    print("  spearman(n_tr, total force)    = %.3f" % spearman(ntr, tot))

    short = ntr <= np.percentile(ntr, 90)
    print("\n  restricted to the shortest 90%% of TRANSPORT phases (n_tr <= %d):" % np.percentile(ntr, 90))
    ys = (out == 8) & short
    if ys.sum() >= 1:
        lo, hi = boot_auc(df[short], ys[short])
        print("    positives %d / %d, AUC %.3f CI [%.3f, %.3f]"
              % (int(ys.sum()), int(short.sum()), auc(df[short], ys[short]), lo, hi))

    yl = np.isin(out, [5, 6])
    print("\n== LIFT failure (n_pos=%d), using df_lift ==" % yl.sum())
    if yl.sum():
        for name, f in [("mean|df| lift", dfl), ("ratio lift", np.array([r["ratio_tr"] for r in rows]))]:
            print("  %-14s AUC %.3f" % (name, auc(f, yl)))

    print("\n== force magnitude distribution (TRANSPORT) ==")
    q = np.percentile(tot, [5, 25, 50, 75, 95])
    print("  total grip force f_left+f_right: p5 %.2f  p25 %.2f  median %.2f  p75 %.2f  p95 %.2f N"
          % tuple(q))
    print("  per-finger median: %.2f N" % (np.median(tot) / 2.0))


if __name__ == "__main__":
    main()
