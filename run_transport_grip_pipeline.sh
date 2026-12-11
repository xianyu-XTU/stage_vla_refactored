#!/bin/bash
# TRANSPORT 重训（夹爪冻结）-> 修夹爪输出维 -> 128 回合对比评测
LOG=/tmp/transport_grip_pipeline.log
PY="$HOME/env_isaaclab/bin/python"
cd "$HOME/stage_vla" || exit 1

note() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

wait_idle() {
  local count=0 used apps
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
    if [ "$used" -lt 2000 ] && [ "$apps" -eq 0 ]; then count=$((count + 1)); else count=0; fi
    note "gpu_used_mib=$used compute_apps=$apps idle_count=$count"
    if [ "$count" -ge 3 ]; then return 0; fi
    sleep 120
  done
}

note "grip-fix pipeline start"
wait_idle
note "step1 train TRANSPORT (gripper locked) start"
OMNI_KIT_ACCEPT_EULA=yes "$PY" -u train_transport_gripfix.py > /tmp/transport_grip_train.log 2>&1
note "step1 train done rc=$?"

WT_FILE=output/rl_from_scratch_grip/weights/transport.pt
if [ ! -f "$WT_FILE" ]; then
  note "ABORT: trained weight missing"
  exit 1
fi

note "step2 patch gripper dim"
"$PY" patch_grip_bias.py "$WT_FILE" > /tmp/patch_grip.log 2>&1
note "step2 patch done rc=$?"
tail -2 /tmp/patch_grip.log >> "$LOG"

# ---- 128 回合对比评测 ----
wait_idle
WD="$HOME/stage_vla_wt_grip"
rm -rf "$WD"; mkdir -p "$WD"
cp action/franka/weight/*.pt "$WD"/
cp "$WT_FILE" "$WD"/transport.pt
note "step3 eval128 start"
OMNI_KIT_ACCEPT_EULA=yes "$PY" -u eval_policy_500.py --episodes 128 --num-envs 32 --headless \
  --weights-dir "$WD" --output-json output/eval_transport_grip_128.json > /tmp/eval_transport_grip_128.log 2>&1
note "step3 eval128 done rc=$?"
note "pipeline finished"
