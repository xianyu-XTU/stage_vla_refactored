# Failure archive: what was tried, what broke, and why

Every dead end in the two-cube stack project, with the raw evaluation JSON that
produced the number. The purpose is negative knowledge: know what not to re-run,
and know which failure mechanism each result actually demonstrates.

Baseline discipline for reading the numbers: the usable baseline changed three
times, and percentages from different eras are **not** comparable.

| Era | Baseline | Where |
|---|---:|---|
| 2026-12-06 | 22.80% (114/500) | `04_policy_learning/eval_policy_500.json` |
| 2026-12-10 (yaw 0.10 + couple, 1.5 N) | 76.60% (383/500) | `04_policy_learning/eval_yaw_010_500.json` |
| 2026-12-11..13 (1.5 N, six seeds) | 94.80% (2844/3000) | `05_baseline_15n/` |
| 2026-12-13 (1.0 N, locked) | 98.32% (2458/2500) | `../light_grip/` |

## Index

| # | Experiment | Change | Result | Baseline at the time | Failure mechanism |
|---|---|---|---:|---:|---|
| 01 | TRANSPORT direct RL | train TRANSPORT by RL from teacher rollouts | **10.16%** (13/128), 79 drops | 22.80% | no grasp authority; policy abandons grip |
| 01 | Freeze `dyaw` | zero the yaw channel, damp object `wz` only | 65.62% (84/128) | 76.60% | only one axis damped; roll/pitch untouched |
| 01 | r5 distill (4 arms) | distill a `wz`-damping teacher | 87.50–96.88% (128 ep) | 94.80% | teacher ceiling; no roll/pitch channel exists |
| 01 | Near-region dead-band | clamp tiny `a_xyz` within 15/20 mm | 91.20% / 92.00% (500 ep) | 98.40% | removes the only active damping |
| 02 | 700-step budget | raise TRANSPORT step budget | 19.53% (25/128), 103 timeouts | 22.80% | oscillation does not decay; it is not a time shortage |
| 02 | Near-target speed limit | cap commanded speed near target | 20.20% (101/500), 394 timeouts | 22.80% | same, slows the approach without damping the spin |
| 02 | Object PD damping sweep | `--pd-kw/--pd-kp` on object `wz` | 59.38–74.22% (128 ep), 66.00% (500) | 22.80% | damps `wz` only; roll/pitch still open |
| 03 | Heavier grip 8/12/16 N | raise initial force | 50.00% / 43.75% / 29.69% | 76.60% | clamp squeeze ejects/rotates the block |
| 03 | Frozen gripper | freeze finger command after GRASP | 11.72% (15/128), 17 drops | 22.80% | grasp never re-tightens as the block slips |
| 03 | Heavier grip 2.0–5.0 N | raise force at yaw 0.10 | 78.91–91.60% (500 ep: 91.60/86.40) | 76.60% | better than that baseline, worse than 1.0 N |
| 04 | Yaw scale 0.06 → 0.10 | raise `STAGE_YAW_LIMIT` | 71.88% → 76.56% (128 ep) | 65.62% | helps, but cannot exceed the 1/N action transfer ratio |
| 04 | DAgger r2 / r4 | retrain TRANSPORT with DAgger | 66.00% / 90.20% (500 ep) | 76.60% | student ≈ teacher; DAgger moved the weights, not the mechanism |
| 05 | 1.5 N six seeds | — | 94.80% (2844/3000) | — | 145 TRANSPORT timeouts, residual `\|wz\|` 0.964 rad/s |

## The four mechanisms, stated once

### 1. The action interface has no roll/pitch channel

`franka_controller.py` maps five policy outputs to seven IsaacLab values:
`[:3] → Δxyz`, `[3] → yaw`, `[4] → grip`. `isaac_action[:, 3:5]` (roll, pitch) is
identically zero. The logged diagnostic shows it directly: at the moment of a
timeout, `cmd_droll = cmd_dpitch = 0.0000` while the object spins at
`|wz| = 1.31 rad/s`.

Consequence: a residual roll/pitch of the cube **cannot be corrected by any
policy**, learned or distilled, because the action that would correct it does not
exist. Any project that trains a teacher to "stabilize the block" is bounded by
this interface. This is why `r5` distillation stalls at the teacher's own level
(r4 teacher 91.60% vs r4 pure 90.20%) and why the residual failure at 1.0 N is
dominated by `wx`/`wy` (8 and 5 of 15 timeouts) rather than by `wz` (2 of 15).

### 2. The grasp contact is the only damping, so anything that smooths it out hurts

At 1.5 N the block rings; at 1.0 N it settles (median `|wz|` 0.964 → 0.146). The
mechanism is stored elastic energy in the finger contact, which is why the
effective knob is force and why compression (1.5 vs 1.2 mm) does nothing once the
force feedback balances.

That also explains the dead-band result: the tiny near-region `a_xyz` corrections
are not noise, they are the only active damper the block has. Clamping them
(`B1` 15 mm/0.025, `B2` 20 mm/0.030) multiplies TRANSPORT timeouts by ~6
(7 → 43 / 37) with drops staying at zero. Regression is entirely angular
non-convergence.

The same reasoning retires "raise the step budget" (700 steps: 19.53%, 103
timeouts) and "slow down near the target" (20.20%, 394 timeouts): neither adds
damping, so the oscillation simply continues until the episode ends.

### 3. Finger forces are asymmetric, and that asymmetry sets the spin direction

`diagnose_wz_timeseries.json`, one timing-out episode:

```
|obj wz| = 1.3053 rad/s   |ee wz| = 0.0191 rad/s   ratio = 0.0146
f_left  = 2.58 N          f_right = 1.53 N
wz_sign_flip_rate = 0.0   → persistent single-sign drift
```

The end effector is essentially still; the cube rotates inside the grasp. A ~1 N
left/right imbalance produces a net moment with a constant sign, so the cube
spins one way and never oscillates back through zero. Note the absolute forces:
2.58 N on one finger while the nominal grip is 1.5 N means the contact is already
asymmetric at the target force, and the imbalance does not cancel with time.

This is the honest explanation for why the force sweep is not monotone in the
naive direction — see mechanism 4.

### 4. One-factor-at-a-time sweeps contradict each other on an interacting system

Two sweeps, ten days apart, same force axis, opposite conclusions:

| Sweep | Setting | Force → success |
|---|---|---|
| `03_grasp_mechanics/grip_sweep` (yaw 0.02) | compression 0.8–1.2 mm | 8 N 50.0% → 12 N 43.8% → 16 N 29.7% (lighter worse) |
| `03_grasp_mechanics/light_grip_sweep` (yaw 0.10) | compression 2.0–2.5 mm | 2.0 N 84.4% → 3.0 N 78.9%, 5.0 N 78.9% |
| `../light_grip/` (yaw 0.10, couple on) | compression 1.5 mm | 1.5 N 94.5% → 1.2 N 98.4% → 1.0 N 99.2% → 0.8 N 96.1% (lighter better) |

Three different orderings of the same knob. The reason is that force, yaw
authority and compression interact: the yaw channel's effective transfer is
`1/N` of the command scale, so at yaw 0.02 the arm could not counter-rotate the
block at all and more squeeze only added stored energy; once yaw reached 0.10 and
the fingers were coupled symmetrically, the limiting factor flipped to stored
energy and lighter became better.

Practical rule extracted from this: **sweep force together with yaw scale and
compression, never one at a time.** The final configuration came from a joint
six-arm probe, not from a single-factor line search.

## What this archive rules out

Re-running any of the following is a known waste of GPU time:

- retraining REACH by RL from scratch (0/128; weights still at `output/rl_from_scratch/weights/reach.pt`)
- TRANSPORT direct RL (10.16%, 79 drops)
- freezing the gripper (11.72%)
- freezing `dyaw` alone (65.62%)
- `wz`-only distillation / elite filtering (66.00%)
- raising the step budget (19.53%)
- near-target speed limiting (20.20%)
- near-region `a_xyz` dead-band (91.20% / 92.00%)
- heavier grip at 8/12/16 N (29.7–50.0%)
- larger `STAGE_YAW_LIMIT` alone beyond 0.10 (helps up to the transfer ratio, then costs ALIGN)

## What the same data says is still open

- **1.1–1.2 N** has only been measured at 128 episodes (98.44% at 1.2 N, 2
  timeouts, versus 99.22% at 1.0 N, 1 timeout). The 0.78 pp gap is inside the
  noise floor, so the true optimum between 0.8 and 1.5 N is unresolved.
- **`carry_leveling`** (a roll/pitch correction channel that exists in
  `franka_controller.py` but is not passed by `eval_policy_500.py:385`) would
  give the controller the two degrees of freedom the 5-D action space lacks.
  Never tested. This is the only path that attacks mechanism 1 without changing
  the action contract.
- **Finger force balancing** — the 2.58/1.53 N asymmetry has never been
  addressed directly. It is upstream of the single-sign drift.

## Layout

```
experiments/failures/
├── README.md                     # this file
├── index.json                    # sha256 + byte count + origin path for all 61 JSONs
├── checkpoints.md                # large .pt artifacts, kept on the eval host
├── 01_action_interface/          # 14 JSONs
├── 02_criterion_and_damping/     # 17 JSONs
├── 03_grasp_mechanics/           # 13 JSONs
├── 04_policy_learning/           # 10 JSONs
└── 05_baseline_15n/              # 7 JSONs
```

Each group folder holds a `README.md` with the per-run table and a short
mechanism note. All JSONs are byte-identical copies of
`~/stage_vla/output/...`; `index.json` records the origin path and SHA256 of
each, so any number here can be re-derived by
`python report_one.py <json> <tag>`.

[`FAILURE_CAUSES_zh.md`](FAILURE_CAUSES_zh.md) is a single-document Chinese
consolidation of the root-cause analysis (four mechanisms, per-experiment
attribution table, and the list of conclusions that were later overturned).
