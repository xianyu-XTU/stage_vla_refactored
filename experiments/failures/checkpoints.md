# Checkpoints referenced by the failure archive

None of these are committed — the largest is 52 MB and none of them is needed to
reproduce a number in this folder (each JSON already contains its own result).
They are kept on the eval host so a future investigation can inspect or continue
from them.

| Path under `~/stage_vla/output/` | Bytes | SHA256 (first 16) | What it is |
|---|---:|---|---|
| `transport_r4_weights/transport.pt` | 226921 | `C723BC840E4EA4E1` | **current baseline weight** (identical to `action/franka/weight/transport.pt`) |
| `transport_dagger_weights/transport.pt` | 226921 | `C9F17A521898E884` | DAgger r1 student |
| `transport_r2_weights/transport.pt` | 226921 | `8FF2084D38C02498` | DAgger r2 student (elite-filtered) |
| `transport_dagger.pt` | 52447213 | not computed | full DAgger r1 checkpoint |
| `transport_dagger_r2.pt` | 9947589 | not computed | full DAgger r2 checkpoint |
| `transport_dagger_r4.pt` | 47296837 | not computed | full DAgger r4 checkpoint |
| `rl_from_scratch/weights/reach.pt` | 223345 | `A8FE4E3D4ABC0773` | RL-from-scratch REACH (0/128) |
| `rl_from_scratch/weights/transport.pt` | 226921 | `36DFF3FD32F8A714` | RL-from-scratch TRANSPORT (10.16%) |
| `rl_from_scratch/snapshots/transport_entry.pt` | 404145 | `6FFA123AE7955271` | RL entry snapshot |
| `rl_from_scratch_grip/weights/transport.pt` | 226793 | `C1201E224CBBD330` | frozen-gripper TRANSPORT (11.72%) |
| `rl_from_scratch_grip/snapshots/TRANSPORT.pt` | 2671 | `21B0FDE3A5D9EC77` | frozen-gripper entry snapshot |

All eight policy files in `transport_dagger_weights/`, `transport_r2_weights/` and
`transport_r4_weights/` are full 8-policy sets; only `transport.pt` differs among
them. For the six non-TRANSPORT policies the hashes match
`action/franka/weight/manifest.json` exactly, i.e. every DAgger variant inherited
the same frozen REACH/GRASP/LIFT/ALIGN/DESCEND/RELEASE_STABILIZE/RETREAT weights.

Verify the pinned one before trusting any of the numbers above:

```bash
~/env_isaaclab/bin/python experiments/light_grip/scripts/verify_weights_sha.py action/franka/weight
```
