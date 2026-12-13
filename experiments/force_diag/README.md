# Finger-force imbalance is a symptom of the stall, not a cause

500 episodes, seed 69171, locked `F10_C0015` baseline, weights unchanged.
494 successes, 4 TRANSPORT timeouts, 1 LIFT failure, 1 GRASP timeout
(494/500 = 98.80%, in range with the 98.53% 1500-episode figure).

Question: the residual TRANSPORT timeouts were the only unexplained failure.
Does per-finger force asymmetry (`f_left` vs `f_right`) predict them?

Answer: no. It is downstream of the stall.

## What was measured

`scripts/patch_force_diag.py` adds an env-gated recorder to `eval_policy_500.py`
(`STAGE_FORCE_DIAG=1`), writing one JSONL row per episode: per-step
`|f_left - f_right|` averaged over LIFT and over TRANSPORT, first-step value,
max, imbalance ratio, per-finger means, TRANSPORT length, terminal outcome.
Control loop, criteria and controllers untouched; `--revert` restores the file.

## Key numbers

| quantity | value |
|---|---|
| per-finger grip force, median | **1.20 N** (total 2.41 N), p5–p95 2.08–4.00 N total |
| `|df|` during TRANSPORT, median | **0.048 N** (≈2% of the 2.4 N total load) |
| `|df|` p90 / max | 0.085 N / 0.296 N |
| left finger stronger | 71.4% of episodes |
| `|df|` at the *first* TRANSPORT step, median | **0.046 N** |

The earlier note of "2.58 N vs 1.53 N" is not reproducible at 1.0 N: both
fingers sit near 1.0–2.0 N and differ by ~0.05 N. That figure was from the
1.5 N era or from a single jammed episode.

## The separation is a length artefact

Binned by TRANSPORT length (`scripts/bin_force_diag.py`):

| TRANSPORT steps | n | median `|df|` | p90 | failures | TR timeouts | median first-step `|df|` |
|---|---|---|---|---|---|---|
| 1–100 | 238 | 0.038 | 0.060 | 2 | 0 | 0.039 |
| 101–200 | 198 | 0.049 | 0.082 | 0 | 0 | 0.046 |
| 201–300 | 42 | 0.062 | 0.129 | 0 | 0 | 0.049 |
| 301–400 | 11 | 0.123 | 0.184 | 0 | 0 | 0.051 |
| 401–500 | 11 | **0.132** | 0.227 | 4 | **4** | 0.053 |

All four timeouts ran the full **500-step** cap. Their mean `|df|` is
0.132–0.296 N and their total grip force is 3.9–4.0 N (vs 2.41 N median) — i.e.
the gripper is loading up while the cube is jammed. Their **first-step** `|df|`
is 0.053–0.058 N, indistinguishable from the 0.046 N population median.

So: elevated asymmetry is accumulated during the dwell, not carried into it.
Spearman(`|df|`, n_tr) = 0.288, Spearman(`|df|`, total force) = 0.358 — both
confounds point the same way.

AUC for "mean `|df|` separates TRANSPORT timeout" is 0.988 (bootstrap 95% CI
0.974–0.999), which looks decisive until you notice `n_tr` alone gives AUC 1.000
by construction. Within the 90% of episodes that finish TRANSPORT normally there
are **zero** timeouts, so no threshold on `|df|` can be validated as predictive.

## What this rules out

- Fixing finger-force symmetry cannot prevent the stall: at the moment the cube
  enters TRANSPORT, failing and succeeding episodes are identical in force.
- The "grasp is the bottleneck" reading is now also closed as a *force-balance*
  story. The grasp is symmetric enough; it is the transport endgame that fails.
- It also explains the A2 result (`experiments/carry_leveling/`): damping acted
  on a rotating, stuck cube and converted the timeout into a drop.

## What the 4 timeouts actually are

All four: `n_tr` = 500 (cap), final `rel_xy` ≈ 1.4 mm, object speed ≈ 0.012 m/s,
`|ω|` ≈ 1.49 rad/s (gate 1.0), dominant axes wx/wy. The cube is parked
essentially on target and spinning in place. Combined with total grip force at
the top of its range (4.0 N), the most likely mechanism is **contact jam at the
goal** (cube pressed against the base cube or the support), the fingers loading
up while the policy keeps commanding lateral motion.

Next measurement, if this is pursued: log contact forces / contact count on the
two cube surfaces during TRANSPORT, to distinguish "jammed against cube 1" from
"in-air spin". That is a different instrument from the finger force recorded
here, and it is the only remaining explanation consistent with all the data.

## Layout

```
scripts/patch_force_diag.py     env-gated recorder + --revert
scripts/analyze_force_diag.py   AUC / permutation p / quartile table
scripts/analyze_force_diag2.py  non-success list, bootstrap CI, confounds
scripts/bin_force_diag.py       length-binned table
results/force_diag_s69171.jsonl 500 rows, one per episode
results/force_diag_s69171_eval.json  standard eval report for the same run
```

Reproduce:

```bash
cd ~/stage_vla
~/env_isaaclab/bin/python patch_force_diag.py
STAGE_FORCE_DIAG=1 STAGE_FORCE_DIAG_SEED=69171 \
  STAGE_FORCE_DIAG_OUT=output/force_diag_s69171.jsonl ./run_baseline_9832.sh 69171 500
~/env_isaaclab/bin/python analyze_force_diag2.py output/force_diag_s69171.jsonl
~/env_isaaclab/bin/python bin_force_diag.py output/force_diag_s69171.jsonl
~/env_isaaclab/bin/python patch_force_diag.py --revert
```
