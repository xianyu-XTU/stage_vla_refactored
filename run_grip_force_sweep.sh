#!/bin/bash
# 4x128 夹紧力扫描（修正版补丁），完成后自动汇总
set -uo pipefail
cd /home/xtu/stage_vla || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/env_isaaclab/bin/python
OUT=output/grip_sweep
mkdir -p "$OUT"

~/env_isaaclab/bin/python patch_gripper_force_env_fixed.py

run_one() {
  local tag="$1" force="$2" comp="$3" yaw="$4"
  echo "[RUN] $tag FORCE=$force N COMP=$comp m YAW=$yaw  $(date '+%F %T')"
  STAGE_GRIP_TARGET_FORCE="$force" STAGE_GRIP_MAX_COMP="$comp" STAGE_YAW_LIMIT="$yaw" \
    $PY -u eval_policy_500.py \
      --episodes 128 --num-envs 32 --headless --seed 61081 \
      --pd-radius 0.060 --pd-kp 0.50 --pd-kd 0.10 --pd-kw 1.00 \
      --output-json "$OUT/eval_${tag}.json" > "/tmp/grip_${tag}.log" 2>&1
  echo "[RUN] $tag exit=$? $(date '+%F %T')"
  grep -A10 'EVALUATION SUMMARY' "/tmp/grip_${tag}.log" | grep -E 'Full Successes|TRANSPORT|LIFT' | head -4
}

run_one F8_C008_Y002  8.0  0.008 0.02
run_one F12_C010_Y002 12.0 0.010 0.02
run_one F16_C012_Y002 16.0 0.012 0.02
run_one F12_C010_Y010 12.0 0.010 0.10

echo "[SUMMARY]"
$PY - <<'PY'
import json
from pathlib import Path
out = Path("output/grip_sweep")
print(f"{'Tag':<14} | {'Overall':>8} | {'LIFT':>6} | {'TRANS':>6} | {'Drops':>5} | {'TO':>4}")
for jf in sorted(out.glob("eval_*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    st = d["stages"]; tr = st["TRANSPORT"]
    print(f"{jf.stem.replace('eval_',''):<14} | {d['overall_success_rate_pct']:>7.2f}% | "
          f"{st['LIFT']['pass_rate_pct']:>5.1f}% | {tr['pass_rate_pct']:>5.1f}% | "
          f"{tr['failed']:>5d} | {tr['timed_out']:>4d}")
PY
echo "[DONE] $(date '+%F %T')"
