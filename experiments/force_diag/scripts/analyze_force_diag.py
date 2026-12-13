"""Correlate per-episode finger-force imbalance with failure type.

Input: JSONL produced by patch_force_diag.py.
Outcome codes: 0 success, 1+s_i*2 = failed at stage s_i, 2+s_i*2 = timed out.
STAGE_SEQUENCE: REACH, GRASP, LIFT, TRANSPORT, ALIGN, DESCEND, RELEASE_STABILIZE, RETREAT
  -> LIFT fail 5, LIFT timeout 6, TRANSPORT drop 7, TRANSPORT timeout 8, ALIGN fail 9, ALIGN timeout 10
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

NAMES = {0: "success", 5: "LIFT_fail", 6: "LIFT_timeout", 7: "TR_drop",
         8: "TR_timeout", 9: "ALIGN_fail", 10: "ALIGN_timeout"}


def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def auc(x, y):
    """Probability that a positive (y=1) sample ranks above a negative one."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    # average ranks for ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    r1 = ranks[y].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    a = u1 / (n1 * n0)
    # normal approximation for the p-value of U
    mu = n1 * n0 / 2.0
    sd = np.sqrt(n1 * n0 * (n1 + n0 + 1) / 12.0)
    z = (u1 - mu) / sd if sd > 0 else 0.0
    from math import erfc
    p = erfc(abs(z) / np.sqrt(2.0))
    return a, p


def main() -> None:
    rows = load(sys.argv[1:])
    if not rows:
        print("no records")
        return
    n = len(rows)
    cnt = Counter(NAMES.get(r["outcome"], "other") for r in rows)
    print("episodes: %d   seeds: %s" % (n, sorted({r["seed"] for r in rows})))
    print("outcomes:", ", ".join("%s=%d" % (k, v) for k, v in cnt.most_common()))

    df = np.array([r["df_tr"] for r in rows])
    ratio = np.array([r["ratio_tr"] for r in rows])
    first = np.array([r["first_df_tr"] for r in rows])
    mx = np.array([r["max_df_tr"] for r in rows])
    fl = np.array([r["fl_tr"] for r in rows])
    fr = np.array([r["fr_tr"] for r in rows])
    out = np.array([r["outcome"] for r in rows])

    print("\noverall |df| during TRANSPORT: median %.3f N, p90 %.3f N, max %.3f N"
          % (np.median(df), np.percentile(df, 90), df.max()))
    print("mean f_left %.3f N, f_right %.3f N, left-stronger in %.1f%% of episodes"
          % (fl.mean(), fr.mean(), 100.0 * (fl > fr).mean()))

    targets = [
        ("any failure", out != 0),
        ("TRANSPORT drop", out == 7),
        ("TRANSPORT timeout", out == 8),
        ("LIFT failure", np.isin(out, [5, 6])),
        ("ALIGN veto", np.isin(out, [9, 10])),
    ]
    feats = [
        ("mean |df| TR", df),
        ("max |df| TR", mx),
        ("first |df| TR", first),
        ("imbalance ratio", ratio),
    ]

    print("\n%-18s %-16s %7s %7s %9s %9s" % ("target", "feature", "n_pos", "n_neg", "AUC", "p"))
    for tname, tmask in targets:
        if tmask.sum() == 0:
            continue
        for fname, fval in feats:
            a, p = auc(fval, tmask)
            print("%-18s %-16s %7d %7d %9.3f %9.3g"
                  % (tname, fname, int(tmask.sum()), int((~tmask).sum()), a, p))

    print("\nquartiles of mean |df| during TRANSPORT (failure rate per band)")
    qs = np.percentile(df, [25, 50, 75])
    bands = [(0, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], np.inf)]
    print("%-22s %6s %9s %9s %9s" % ("band (N)", "n", "fail%", "drop%", "TR_to%"))
    for lo, hi in bands:
        m = (df >= lo) & (df < hi) if np.isfinite(hi) else (df >= lo)
        if m.sum() == 0:
            continue
        print("%-22s %6d %8.1f%% %8.1f%% %8.1f%%"
              % ("%.3f-%.3f" % (lo, hi) if np.isfinite(hi) else ">= %.3f" % lo,
                 int(m.sum()),
                 100.0 * (out[m] != 0).mean(),
                 100.0 * (out[m] == 7).mean(),
                 100.0 * (out[m] == 8).mean()))

    print("\nmean |df| by outcome")
    for code, name in sorted(NAMES.items()):
        m = out == code
        if m.sum() == 0:
            continue
        print("  %-14s n=%3d  |df| %.3f N  ratio %.3f  f_left %.2f  f_right %.2f"
              % (name, int(m.sum()), df[m].mean(), ratio[m].mean(), fl[m].mean(), fr[m].mean()))


if __name__ == "__main__":
    main()
