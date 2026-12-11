#!/bin/bash
# 5x128 轻夹扫描（修正版补丁 v2），跑完自动汇总
set -uo pipefail
cd /home/xtu/stage_vla || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/env_isaaclab/bin/python
OUT=output/light_grip_sweep
mkdir -p "$OUT"

$PY patch_gripper_light_env_v2.py

run_one() {
  local tag="$1" init_f="$2" min_f="$3" comp="$4" yaw="$5"
  echo "[RUN] $tag INIT=$init_f MIN=$min_f COMP=$comp YAW=$yaw $(date '+%F %T')"
  STAGE_GRIP_INITIAL_FORCE="$init_f" STAGE_GRIP_MIN_FORCE="$min_f" \
  STAGE_GRIP_MAX_COMP="$comp" STAGE_YAW_LIMIT="$yaw" \
    $PY -u eval_policy_500.py \
      --episodes 128 --num-envs 32 --headless --seed 61081 \
      --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 --pd-kw 1.00 \
      --output-json "$OUT/eval_${tag}.json" > "/tmp/lg_${tag}.log" 2>&1
  echo "[RUN] $tag exit=$? $(date '+%F %T')"
  grep -m1 LIGHT-GRIP-V2 "/tmp/lg_${tag}.log"
  grep -E 'Full Successes' "/tmp/lg_${tag}.log"
  grep -E '^(LIFT|TRANSPORT)' "/tmp/lg_${tag}.log"
}

run_one F50_C0025_Y002 5.0 5.0 0.0025 0.02
run_one F30_C0040_Y002 3.0 1.0 0.0040 0.02
run_one F30_C0025_Y002 3.0 1.0 0.0025 0.02
run_one F20_C0020_Y002 2.0 1.0 0.0020 0.02
run_one F30_C0025_Y010 3.0 1.0 0.0025 0.10

echo "[SUMMARY]"
$PY - <<'PY'
import json
from pathlib import Path
out = Path("output/light_grip_sweep")
print(f"{'Tag':<16} | {'Overall':>8} | {'LIFT':>6} | {'Lfail':>5} | {'TRANS':>6} | {'Drop':>4} | {'TO':>3}")
for jf in sorted(out.glob("eval_*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    st = d["stages"]; lf = st["LIFT"]; tr = st["TRANSPORT"]
    print(f"{jf.stem.replace('eval_',''):<16} | {d['overall_success_rate_pct']:>7.2f}% | "
          f"{lf['pass_rate_pct']:>5.1f}% | {lf['failed']:>5d} | {tr['pass_rate_pct']:>5.1f}% | "
          f"{tr['failed']:>4d} | {tr['timed_out']:>3d}")
PY
echo "[DONE] $(date '+%F %T')"
