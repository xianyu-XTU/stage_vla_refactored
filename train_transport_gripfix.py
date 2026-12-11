"""TRANSPORT 重训（夹爪冻结版）：训练期间把 action[4] 恒定强制为 -1（夹紧），
只让 PPO 学 xy 推进与靠近减速，避免像上一轮那样把夹爪维度改坏导致掉块。"""

import sys

sys.path.insert(0, "/home/xtu/stage_vla")

import train_rl_from_scratch as tr  # noqa: E402

_orig_step = tr.StageRLEnv.step


def _step_with_locked_gripper(self, full_action):
    if self.action_name == "TRANSPORT":
        full_action = full_action.clone()
        full_action[:, 4] = -1.0
    return _orig_step(self, full_action)


tr.StageRLEnv.step = _step_with_locked_gripper

sys.argv = [
    "train_rl_from_scratch.py",
    "--stage",
    "TRANSPORT",
    "--snapshot-in",
    "output/rl_from_scratch/snapshots/transport_entry.pt",
    "--num-envs",
    "64",
    "--updates",
    "300",
    "--tol-start-scale",
    "2.0",
    "--headless",
    "--output-dir",
    "output/rl_from_scratch_grip",
]

print("[GRIPFIX] gripper locked to -1 for TRANSPORT", flush=True)
tr.main()
