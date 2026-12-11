#!/bin/bash
# 续跑：500 回合基线已完成，从"抓 TRANSPORT 入口快照"开始
LOG=/tmp/transport_pipeline.log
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

note "resume pipeline start (step1 skipped: eval_policy_500.json exists)"

# ---- 2) 抓 TRANSPORT 入口快照 ----
wait_idle
note "step2 snapshot gen start"
OMNI_KIT_ACCEPT_EULA=yes "$PY" -u gen_transport_entry_v2.py --target-count 2048 --num-envs 64 --headless \
  > /tmp/gen_transport.log 2>&1
note "step2 snapshot gen done rc=$?"
if [ ! -f output/rl_from_scratch/snapshots/transport_entry.pt ]; then
  note "ABORT: snapshot file missing"
  exit 1
fi

# ---- 3) 只训 TRANSPORT ----
wait_idle
note "step3 train TRANSPORT start"
OMNI_KIT_ACCEPT_EULA=yes "$PY" -u train_rl_from_scratch.py \
  --stage TRANSPORT \
  --snapshot-in output/rl_from_scratch/snapshots/transport_entry.pt \
  --num-envs 64 --updates 300 --tol-start-scale 2.0 --headless \
  --output-dir output/rl_from_scratch \
  > /tmp/transport_train.log 2>&1
note "step3 train done rc=$?"

# ---- 4) 新权重对比评测（128 回合）----
wait_idle
WT="$HOME/stage_vla_wt_transport"
rm -rf "$WT"; mkdir -p "$WT"
cp action/franka/weight/*.pt "$WT"/
cp output/rl_from_scratch/weights/transport.pt "$WT"/transport.pt
note "step4 eval128 with new transport.pt start"
OMNI_KIT_ACCEPT_EULA=yes "$PY" -u eval_policy_500.py --episodes 128 --num-envs 32 --headless \
  --weights-dir "$WT" --output-json output/eval_transport_128.json > /tmp/eval_transport_128.log 2>&1
note "step4 eval128 done rc=$?"
note "pipeline finished"
