"""修正版：给 simulation/franka_gripper_action.py 注入夹紧力环境变量开关。

原附件补丁有两处硬问题：
  1) 注入点写在 super().__init__ 之后，但 __init__ 里已经把 cfg 读进私有字段
     (_initial_force_n / _max_compression_m)，改 cfg 不会生效；
  2) cfg 上根本没有 target_force_n 字段（hasattr 恒为 False），所以原补丁实际是空操作。

本版直接改实例字段 _initial_force_n / _max_compression_m，并同步 cfg，
不设环境变量时行为 100% 不变。

用法（在 ~/stage_vla 下）：
  ~/env_isaaclab/bin/python patch_gripper_force_env.py          # 打补丁
  ~/env_isaaclab/bin/python patch_gripper_force_env.py --revert # 还原
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

TARGET = Path("simulation/franka_gripper_action.py")
BACKUP = Path("simulation/franka_gripper_action.py.bak_preforce")
MARKER = "# [STAGE_GRIP_ENV_OVERRIDE]"

INJECT = """        # [STAGE_GRIP_ENV_OVERRIDE]
        _env_force = __import__("os").environ.get("STAGE_GRIP_TARGET_FORCE")
        if _env_force is not None:
            self._initial_force_n = float(_env_force)
            self.cfg.initial_force_n = float(_env_force)
        _env_comp = __import__("os").environ.get("STAGE_GRIP_MAX_COMP")
        if _env_comp is not None:
            self._max_compression_m = float(_env_comp)
            self.cfg.max_compression_m = float(_env_comp)
        if _env_force is not None or _env_comp is not None:
            print(
                f"[GRIP-ENV] initial_force_n={self._initial_force_n:.2f} "
                f"max_compression_m={self._max_compression_m:.4f}",
                flush=True,
            )
"""


def apply_patch() -> None:
    src = TARGET.read_text(encoding="utf-8")
    for field in ("initial_force_n", "max_compression_m", "min_force_n", "max_force_n"):
        m = re.search(rf"{field}\s*:\s*[^=\n]+=\s*([^\n#]+)", src)
        if m:
            print(f"[DEFAULT] {field} = {m.group(1).strip()}")

    if MARKER in src:
        print("[SKIP] 补丁已存在")
        return

    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print(f"[BACKUP] {TARGET} -> {BACKUP}")

    anchor = "        self._initial_force_n = float(cfg.initial_force_n)\n"
    assert src.count(anchor) == 1, f"锚点数量异常：{src.count(anchor)}"
    src = src.replace(anchor, anchor + INJECT, 1)
    TARGET.write_text(src, encoding="utf-8")
    print(f"[OK] 已注入（未设环境变量时行为不变）")


def revert_patch() -> None:
    if not BACKUP.exists():
        raise FileNotFoundError(BACKUP)
    shutil.copy2(BACKUP, TARGET)
    print(f"[REVERT] {BACKUP} -> {TARGET}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    revert_patch() if args.revert else apply_patch()


if __name__ == "__main__":
    main()
