"""Promote STAGE_YAW_LIMIT=0.01 (Y001) to the locked baseline default.

- reverts the scoped-yaw hook patch (patch_stage_yaw_limit.py --revert)
- changes the controller class default YAW_LIMIT_RAD 0.02 -> 0.01
- points run_baseline_9832.sh at 0.01
- writes config/baseline_9832.json
- py_compile check

Env override STAGE_YAW_LIMIT still wins, so old sweeps remain reproducible.
"""

import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

CTRL = Path("action/franka/controller/franka_controller.py")
CTRL_BAK = Path("action/franka/controller/franka_controller.py.bak_preY001")
RUN = Path("run_baseline_9832.sh")
CFG = Path("config/baseline_9832.json")

MARK = "[STAGE_SCOPED_YAW_HOOK]"


def main() -> int:
    if CTRL_BAK.exists():
        print("backup exists: %s" % CTRL_BAK)
    else:
        shutil.copy2(CTRL, CTRL_BAK)
        print("backup -> %s (%d B)" % (CTRL_BAK, CTRL_BAK.stat().st_size))

    text = CTRL.read_text(encoding="utf-8")
    if MARK in text:
        rc = subprocess.call([sys.executable, "patch_stage_yaw_limit.py", "--revert"])
        print("revert rc=%d" % rc)
        text = CTRL.read_text(encoding="utf-8")
    if MARK in text:
        raise SystemExit("scoped-yaw hook still present after revert")

    old = "    YAW_LIMIT_RAD = 0.02\n"
    new = "    YAW_LIMIT_RAD = 0.01\n"
    if text.count(old) != 1:
        raise SystemExit("YAW_LIMIT_RAD anchor found %d times" % text.count(old))
    CTRL.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("controller YAW_LIMIT_RAD 0.02 -> 0.01")

    sh = RUN.read_text(encoding="utf-8")
    if "export STAGE_YAW_LIMIT=0.10" in sh:
        sh = sh.replace("export STAGE_YAW_LIMIT=0.10", "export STAGE_YAW_LIMIT=0.01", 1)
    else:
        raise SystemExit("run_baseline_9832.sh: yaw export line not found")
    sh = sh.replace(
        "# 标准基线复现脚本（F10_C0015 · 2500 局合并 98.32%）",
        "# 标准基线复现脚本（Y001 · F10_C0015 · yaw 0.01 · 3 种子 1486/1500 = 99.07%）",
        1,
    )
    RUN.write_text(sh, encoding="utf-8")
    print("run_baseline_9832.sh -> STAGE_YAW_LIMIT=0.01")

    cfg = {
        "name": "baseline_y001",
        "adopted": "2026-12-13",
        "episodes_reference": 500,
        "num_envs": 32,
        "pd_radius": 0.0,
        "grip": {
            "initial_force_n": 1.0,
            "min_force_n": 0.5,
            "max_compliance_m": 0.0015,
            "couple": 1,
        },
        "yaw_limit_rad": 0.01,
        "yaw_limit_env_override": "STAGE_YAW_LIMIT",
        "weights": "action/franka/weight/*.pt (r4 pure, 8 segments)",
        "reference_3seed": {
            "seeds": {"65136": [497, 500], "66760": [493, 500], "69171": [496, 500]},
            "total": [1486, 1500],
            "rate_pct": 99.07,
        },
        "previous_baseline": {
            "yaw_limit_rad": 0.10,
            "total": [1478, 1500],
            "rate_pct": 98.53,
        },
        "notes": "yaw 0.01 cuts ALIGN cumulative yaw 2.49 -> 0.19 rad with identical success rate; TRANSPORT timeouts 16 -> 10 over 1500 episodes.",
    }
    CFG.parent.mkdir(parents=True, exist_ok=True)
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote %s" % CFG)

    py_compile.compile(str(CTRL), doraise=True)
    print("py_compile ok; controller %d B" % CTRL.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
