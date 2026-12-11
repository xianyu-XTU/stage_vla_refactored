#!/usr/bin/env python3
"""给 franka_gripper_action.py 增加 STAGE_GRIP_COUPLE 环境变量开关（默认不改行为）。
用法:
  python3 patch_grip_couple_env.py          # 打补丁
  python3 patch_grip_couple_env.py --revert # 回滚
"""
import argparse
import shutil
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "simulation" / "franka_gripper_action.py"
BACKUP = TARGET.with_suffix(".py.bak_precouple")

ANCHOR = """        if any(v is not None for v in (_env_init_f, _env_min_f, _env_comp)):
            print(
                f"[LIGHT-GRIP-V2] initial={self._initial_force_n:.2f}N min={float(self.cfg.min_force_n):.2f}N "
                f"max_comp={self._max_compression_m:.4f}m",
                flush=True,
            )
"""

ADD = """
        # [STAGE_GRIP_COUPLE_ENV]
        _env_couple = __import__("os").environ.get("STAGE_GRIP_COUPLE")
        if _env_couple is not None:
            self.cfg.couple_finger_targets = bool(int(float(_env_couple)))
            print(
                f"[GRIP-COUPLE] couple_finger_targets={self.cfg.couple_finger_targets}",
                flush=True,
            )
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    src = TARGET.read_text(encoding="utf-8")

    if args.revert:
        if not BACKUP.exists():
            print("[ERR] 没有备份文件", BACKUP)
            return 1
        shutil.copy2(BACKUP, TARGET)
        print("[OK] 已回滚:", TARGET)
        return 0

    if "[STAGE_GRIP_COUPLE_ENV]" in src:
        print("[SKIP] 补丁已存在")
        return 0
    if src.count(ANCHOR) != 1:
        print(f"[ERR] 锚点命中 {src.count(ANCHOR)} 次，需 1 次，放弃")
        return 1
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print("[BACKUP]", BACKUP)

    new = src.replace(ANCHOR, ANCHOR + ADD)
    TARGET.write_text(new, encoding="utf-8")
    print("[OK] 已打入 STAGE_GRIP_COUPLE 补丁")
    print("[CHECK] couple 引用行:", new.count("couple_finger_targets"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
