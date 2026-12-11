"""轻夹扫描补丁（修正版 v2）。

与附件 patch_gripper_light_env.py 的关键差异（依据真实源码 simulation/franka_gripper_action.py）：

    target_force = (self._initial_force_n + closure * cfg.residual_force_range_n)
                   .clamp(float(cfg.min_force_n), float(cfg.max_force_n))

力下限来自 `cfg.min_force_n`（类默认 5.0），**不是字面量 5.0**。附件里那套正则只匹配
`clamp(..., 5.0, 40.0)` 字面量，在真实源码里一处都匹配不到，于是 `_min_force_n` 建了却没人用，
3 N / 2 N 会被 clamp 静默抬回 5.0 N —— 与上一版“空操作”同样的坑。

本版直接改 `cfg.min_force_n` / `_initial_force_n` / `_max_compression_m`，默认不设环境变量时行为不变。

环境变量：
  STAGE_GRIP_INITIAL_FORCE  初始目标力（默认 5.0）
  STAGE_GRIP_MIN_FORCE      力下限（默认 5.0；若只设 INITIAL 且更小，自动下调）
  STAGE_GRIP_MAX_COMP       最大压缩量（默认 0.004 m）
"""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
from pathlib import Path

TARGET = Path("simulation/franka_gripper_action.py")
BACKUP = Path("simulation/franka_gripper_action.py.bak_prelightgrip2")
MARKER = "# [STAGE_LIGHT_GRIP_V2]"

INJECT = """        # [STAGE_LIGHT_GRIP_V2]
        _env_init_f = __import__("os").environ.get("STAGE_GRIP_INITIAL_FORCE")
        _env_min_f = __import__("os").environ.get("STAGE_GRIP_MIN_FORCE")
        _env_comp = __import__("os").environ.get("STAGE_GRIP_MAX_COMP")
        if _env_init_f is not None:
            self._initial_force_n = float(_env_init_f)
            self.cfg.initial_force_n = float(_env_init_f)
            if _env_min_f is None and self._initial_force_n < float(self.cfg.min_force_n):
                self.cfg.min_force_n = self._initial_force_n
        if _env_min_f is not None:
            self.cfg.min_force_n = float(_env_min_f)
        if _env_comp is not None:
            self._max_compression_m = float(_env_comp)
            self.cfg.max_compression_m = float(_env_comp)
        if any(v is not None for v in (_env_init_f, _env_min_f, _env_comp)):
            print(
                f"[LIGHT-GRIP-V2] initial={self._initial_force_n:.2f}N min={float(self.cfg.min_force_n):.2f}N "
                f"max_comp={self._max_compression_m:.4f}m",
                flush=True,
            )
"""


def apply_patch() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if MARKER in src:
        print("[SKIP] already patched")
        return
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print(f"[BACKUP] -> {BACKUP}")

    anchor = "        self._initial_force_n = float(cfg.initial_force_n)\n"
    assert src.count(anchor) == 1, f"anchor count = {src.count(anchor)}"
    patched = src.replace(anchor, anchor + INJECT, 1)
    TARGET.write_text(patched, encoding="utf-8")
    try:
        py_compile.compile(str(TARGET), doraise=True)
    except Exception:
        shutil.copy2(BACKUP, TARGET)
        raise
    print("[OK] patched + compile ok")


def revert_patch() -> None:
    shutil.copy2(BACKUP, TARGET)
    print(f"[REVERT] {BACKUP} -> {TARGET}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    revert_patch() if args.revert else apply_patch()


if __name__ == "__main__":
    main()
