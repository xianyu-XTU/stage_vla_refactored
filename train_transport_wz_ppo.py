"""Warm-start Residual PPO fine-tuning from the 68.8% transport.pt with explicit |wz| penalty.

Place in ~/stage_vla/ and run with Isaac Lab Python:
  ~/env_isaaclab/bin/python train_transport_wz_ppo.py \
    --snapshot-in output/rl_from_scratch/snapshots/transport_entry.pt \
    --start-weight action/franka/weight/transport.pt \
    --num-envs 32 --updates 120 --headless
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import train_rl_from_scratch as base

    # Monkeypatch StageRLEnv._compute_reward to penalize |wz| near target in TRANSPORT
    orig_compute_reward = base.StageRLEnv._compute_reward

    def _wz_aware_reward(
        self,
        prev_state,
        state,
        full_action,
        ready,
        succeeded,
        failed,
        timed_out,
    ) -> torch.Tensor:
        reward = orig_compute_reward(
            self, prev_state, state, full_action, ready, succeeded, failed, timed_out
        )
        if self.action_name == "TRANSPORT":
            obj_pos = state["object_position"]
            sup_pos = state["support_position"]
            rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
            wz_abs = state["object_angular_velocity"][:, 2].abs()
            near_mask = (rel_xy < 0.060).float()
            # Directly penalize spinning above 0.4 rad/s and reward crisp low-spin settling
            wz_excess = torch.clamp(wz_abs - 0.40, min=0.0)
            wz_pen = -2.0 * near_mask * wz_excess
            wz_calm = 0.25 * near_mask * torch.exp(-3.0 * wz_abs)
            reward = reward + wz_pen + wz_calm
        return reward

    base.StageRLEnv._compute_reward = _wz_aware_reward

    # Inject conservative warm-start defaults if not explicitly passed
    defaults = [
        ("--stage", "TRANSPORT"),
        ("--critic-warmup", "10"),
        ("--anchor-coef", "0.05"),
        ("--tol-start-scale", "1.0"),
        ("--lr", "1e-4"),
    ]
    for flag, val in defaults:
        if flag not in sys.argv:
            sys.argv.extend([flag, val])

    base.main()


if __name__ == "__main__":
    main()
