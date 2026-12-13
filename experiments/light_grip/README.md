# Light-grip parameter study (`cube_2` on `cube_1`)

This directory records the grip-force / compression sweep that took the two-cube
stack from **94.80%** to **98.00%**, together with the scripts that produced it
and the raw per-run JSONs.

All numbers below come from `eval_policy_500.py` with the pure r4 distilled
weights (`--pd-radius 0`), `STAGE_GRIP_COUPLE=1`, `STAGE_YAW_LIMIT=0.10`, and
`--num-envs 32`. No task criterion was modified.

## 1. Starting point and the failure being attacked

The validated 1.5 N setting (`INITIAL_FORCE=1.5`, `MIN_FORCE=1.0`,
`MAX_COMP=0.0018`) measured **2844/3000 = 94.80%** (95% CI 94.01–95.59) over six
seeds × 500 episodes.

Failure composition over those 3000 episodes:

| Failure | Count | Share |
|---|---:|---:|
| TRANSPORT timeout | 145 | 92.9% |
| ALIGN veto | 7 | 4.5% |
| LIFT timeout | 2 | 1.3% |
| TRANSPORT drop (lost grasp) | 1 | 0.6% |
| DESCEND failure | 1 | 0.6% |

Every TRANSPORT timeout sits in the `rel_xy <= 45 mm` bucket with a median
relative distance of 2.3 mm and a median speed of 0.0138 m/s — position and
linear speed already satisfy the gate. The only failing term is the angular
velocity gate (1.0 rad/s): residual `|wz|` has a median of **0.964 rad/s** at
1.5 N / 1.8 mm.

Hypothesis: a lighter grip stores less elastic energy in the finger contact, so
the block rings less when the arm decelerates, and the residual `|wz|` drops
below the gate.

## 2. Six-arm probe on the hardest seed (seed 69171, 128 episodes each)

Fixed: `COUPLE=1`, `YAW_LIMIT=0.10`, seed 69171, 128 episodes. Only the initial
force and the maximum compression change. Baseline for this seed at 500 episodes
is 93.60%.

| Tag | Force | Compression | Success | Drops | TRANSPORT timeouts | median \|wz\| on timeouts | mean steps on success |
|---|---:|---:|---:|---:|---:|---:|---:|
| F15_C0015 | 1.5 N | 1.5 mm | 94.53% | 1 | 6 | 1.076 | 550.7 |
| F15_C0012 | 1.5 N | 1.2 mm | 93.75% | 1 | 6 | 1.098 | 548.7 |
| F15_C0010 | 1.5 N | 1.0 mm | 94.53% | 1 | 6 | 0.861 | 550.6 |
| F12_C0015 | 1.2 N | 1.5 mm | 98.44% | 0 | 2 | 0.149 | 532.5 |
| **F10_C0015** | **1.0 N** | **1.5 mm** | **99.22%** | **0** | **1** | 0.378 | 528.7 |
| F10_C0012 | 1.0 N | 1.2 mm | 99.22% | 0 | 1 | 0.378 | 527.5 |

Two reads from this table:

- **Force is the effective knob.** Success climbs monotonically as the grip
  force falls: 94.2% → 98.44% → 99.22%, with TRANSPORT timeouts 6 → 2 → 1 and
  drops 1 → 0 → 0.
- **Compression is not a knob at all.** At 1.5 N, changing compression from
  1.8 mm down to 1.0 mm leaves the result flat and non-monotonic. At 1.0 N,
  `F10_C0015` and `F10_C0012` are numerically identical, including the same
  single timeout episode and the same `|wz|` median — the `minimum_joint` clamp
  (`grasp_width/2 - max_compression`) never binds once the force feedback
  balances at 1.0 N, so the clamp value is irrelevant.

## 3. Probing the lower bound (0.8 N, seed 69171, 128 episodes)

| Tag | Force | Compression | Success | LIFT failures | TRANSPORT drops | TRANSPORT timeouts |
|---|---:|---:|---:|---:|---:|---:|
| F08_C0015 | 0.8 N | 1.5 mm | 96.09% | 3 | 1 | 0 |

At 0.8 N the residual `|wz|` problem disappears completely — there are no
TRANSPORT timeouts left to diagnose — but the grasp no longer holds: three LIFT
failures and one TRANSPORT drop. The trade-off therefore has a knee:

- below ~0.8 N the block is not held,
- at 1.5 N the block rings against the angular-velocity gate,
- **1.0 N is the only point with zero drops and at most one timeout.**

This also corrects a common framing: the "0.2 N safety margin" is not something
1.0 N buys by staying away from 0.8 N. 1.0 N sits in the middle of the two
boundaries at once (four drops away from the 0.8 N edge, five timeouts away
from the 1.5 N edge).

## 4. Wide validation: 50 random seeds × 20 episodes

Seeds drawn uniformly from 60000–69999 (excluding 61081), 20 episodes each,
**1000 episodes** in total.

| Metric | Value |
|---|---|
| Pooled success | **980/1000 = 98.00%** (95% CI 97.13–98.87) |
| Per-seed | mean 98.00%, median 100.00%, min 90.00%, max 100.00% |
| Perfect seeds (20/20) | 32 / 50 |
| 95% seeds (19/20) | 16 / 50 |
| 90% seeds (18/20) | 2 / 50 (65136, 66760) |
| TRANSPORT drops | **0** |
| TRANSPORT timeouts | 15 |
| LIFT failures / timeouts | 2 / 1 |
| ALIGN vetoes | 1 |

Per-1000-episode comparison with the 1.5 N setting:

| Metric | 1.5 N / 1.8 mm (3000 ep) | 1.0 N / 1.5 mm (1000 ep) |
|---|---:|---:|
| Overall success | 94.80% | **98.00%** |
| TRANSPORT timeout rate | 48.3 | 15.0 |
| TRANSPORT drop rate | 0.33 | 0 |
| LIFT failure rate | 0.67 | 3.00 |
| ALIGN veto rate | 2.33 | 1.00 |

The two 95% confidence intervals do not overlap: **+3.20 pp**.

## 5. Recommended configuration

```bash
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10
```

`STAGE_GRIP_MIN_FORCE` has no effect in this range: `franka_gripper_action.py`
computes `target = initial_force + closure * 0.1` with `closure` in `[0, 1]`, so
the target never falls below the initial force and the lower clamp never binds.
It is kept at 0.5 only for parity with older runs.

## 6. Known limitations

1. **20 episodes per seed resolve to 5 pp** (18/20 = 90%, 19/20 = 95%,
   20/20 = 100%). The apparent per-seed spread is mostly that quantization and
   must not be compared with the 1.16 pp spread measured at 500 episodes per
   seed. The trustworthy number is the pooled 1000-episode figure.
2. **The equivalence of 20-episode and 500-episode runs has not been verified.**
   If short runs are systematically easier, 98.00% is optimistic. Re-running the
   two worst seeds (65136, 66760) plus the historically hardest seed 69171 at
   500 episodes each would settle it.
3. Every probe result above is **single-seed**. Seed-level conclusions do not
   transfer; only the pooled 50-seed number does.
4. Failure totals attribute 19 of 20 failures in the 1.0 N sweep and 155 of 156
   in the 1.5 N runs; one episode in each falls between the LIFT and TRANSPORT
   stage counters and is not classified.

## 7. Layout

```
experiments/light_grip/
├── README.md
├── scripts/
│   ├── run_light_grip_probe_v2.sh      # six-arm probe (EPISODES=128 or 500)
│   ├── summarize_light_grip_probe.py   # comparison report with CI / discriminability
│   ├── run_ms50_ep20.sh                # 50 seeds x 20 episodes
│   ├── summary_ms6.py                  # pooled per-seed + aggregate stats
│   └── report_one.py                   # one-line stage summary for a single JSON
└── results/
    ├── probe_ep128_s69171/             # eval_<tag>.json for the seven probe arms
    └── ms50_F10_ep20/                  # eval_ms_<seed>.json for the 50 seeds
```

## 8. Reproducing

```bash
export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR=$HOME/.cache/isaac_assets
export OMNI_KIT_ACCEPT_EULA=YES

cd ~/stage_vla

# six-arm probe, 128 episodes per arm (~17 min total)
EPISODES=128 ./experiments/light_grip/scripts/run_light_grip_probe_v2.sh

# 50 random seeds x 20 episodes (~37 min total)
./experiments/light_grip/scripts/run_ms50_ep20.sh

# re-pool any results directory
~/env_isaaclab/bin/python experiments/light_grip/scripts/summary_ms6.py \
    output/ms50_F10_ep20
```

Scripts expect to live next to the repository root in the paths shown above; the
`.sh` drivers resolve the repo from `$REPO_DIR` (default `~/stage_vla`) and the
interpreter from `$PY_BIN` (default `~/env_isaaclab/bin/python`).

## 9. Note on runtime

- 500 episodes × 32 envs: ~640 s per seed.
- 128 episodes: ~175 s per arm including simulator start-up.
- 20 episodes: ~44 s per seed, dominated by start-up rather than simulation.
