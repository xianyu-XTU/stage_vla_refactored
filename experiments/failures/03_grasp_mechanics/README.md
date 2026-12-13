# 03 · Grasp mechanics failures

The force axis was swept three times in three different eras and gave three
different orderings. This folder is the evidence that **grip force is not a
one-dimensional knob** — its effect depends on yaw authority and on whether the
fingers are coupled symmetrically.

Tags: `F<force in N>_C<compression in mm>_Y<yaw×100>`.

## Era 1 — heavier grip at yaw 0.02 (2026-12-10, baseline 76.60% era)

| Arm | Force | Compression | Episodes | Success | LIFT timeouts | TRANSPORT timeouts | ALIGN timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `grip_sweep/eval_F8_C008_Y002.json` | 8 N | 0.8 mm | 128 | **50.00%** (64) | 5 | 59 | 0 |
| `grip_sweep/eval_F12_C010_Y002.json` | 12 N | 1.0 mm | 128 | **43.75%** (56) | 9 | 63 | 0 |
| `grip_sweep/eval_F16_C012_Y002.json` | 16 N | 1.2 mm | 128 | **29.69%** (38) | 14 | 65 | 11 |
| `grip_sweep/eval_F12_C010_Y010.json` | 12 N | 1.0 mm, yaw 0.10 | 128 | 39.06% (50) | 15 | 60 | 3 |

Monotone collapse with force, and a second, independent collapse: **LIFT timeouts
rise with force** (5 → 9 → 14). The gripper squeezes so hard that the
grasp/release sequence itself starts failing. At 16 N the ALIGN stage also
degrades (77.5% pass rate), meaning the block is being held in a rotated pose.

This is why "just grip harder" was rejected early — at 8–16 N the failure moves
from "block rings" to "block is crushed out of pose".

## Era 2 — lighter grip at yaw 0.10 (2026-12-10, same day, later)

| Arm | Force | Compression | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|---:|---:|
| `light_grip_sweep/eval_F20_C0020_Y002.json` | 2.0 N | 2.0 mm | 128 | 84.38% (108) | 20 |
| `light_grip_sweep/eval_F30_C0025_Y002.json` | 3.0 N | 2.5 mm | 128 | 78.91% (101) | 27 |
| `light_grip_sweep/eval_F30_C0025_Y010.json` | 3.0 N | 2.5 mm, yaw 0.10 | 128 | 87.50% (112) | 12 |
| `light_grip_sweep/eval_F30_C0040_Y002.json` | 3.0 N | 4.0 mm | 128 | 71.09% (91) | 37 |
| `light_grip_sweep/eval_F50_C0025_Y002.json` | 5.0 N | 2.5 mm | 128 | 78.91% (101) | 27 |

At 2–5 N the picture inverts: 84.4% at 2.0 N beats everything in era 1, and more
force is again worse. Two days later the 500-episode runs at yaw 0.10:

| Arm | Episodes | Success | TRANSPORT timeouts |
|---|---:|---:|---:|
| `eval_LightF20C0020Y010_500.json` | 500 | 91.60% (458) | 35 |
| `eval_LightF30C0025Y010_500.json` | 500 | 86.40% (432) | 55 |

## Era 3 — the light-grip direction at 1.5 → 0.8 N (2026-12-13)

| Arm | Force | Episodes | Success | TRANSPORT drops | Notes |
|---|---:|---:|---:|---:|---|
| `light_grip_probe_v2_ep128_s69171/eval_F08_C0015.json` | 0.8 N | 128 | 96.09% (123) | **1** | 3 LIFT failures |

At 0.8 N the transport timeouts vanish entirely (99.2% pass) and the grasp starts
to fail instead: 3 LIFT failures plus 1 drop. That is the lower edge. The
1.0–1.5 N interior is documented in `../../light_grip/`.

## Frozen gripper (a different hypothesis, same folder)

| Arm | Change | Episodes | Success | TRANSPORT drops | TRANSPORT timeouts |
|---|---|---:|---:|---:|---:|
| `eval_transport_grip_128.json` | hold finger command constant after GRASP | 128 | **11.72%** (15) | **17** | 89 |

Freezing the finger means the grasp never re-tightens as the block creeps; 17
drops and 89 timeouts. Any idea of the form "the gripper is disturbing the
block, so stop moving it" lands here.

## What reconciled the contradiction

The three eras differ in two things at once: yaw scale (0.02 vs 0.10) and whether
the fingers are coupled symmetrically. The yaw channel's effective authority is
`1/N` of the commanded scale (`franka_controller.py` maps a normalised yaw command
through a fixed action scale), so at 0.02 the arm could not counter-rotate the
block at all, and extra squeeze only banked more elastic energy — hence
"more force = worse" in era 1. Once yaw reached 0.10 with symmetric coupling, the
arm could follow the block, and the limit became stored energy — hence "less
force = better" in eras 2–3.

Practical rule: **never sweep force alone.** The final configuration came from a
joint six-arm probe holding yaw and coupling fixed at their best values.

Residual asymmetry, unresolved: in a timing-out episode the two finger forces read
2.58 N and 1.53 N at a nominal 1.5 N grip (`../01_action_interface/diagnose_wz_timeseries.json`).
That imbalance, not the mean force, is the direct cause of the single-sign drift.
