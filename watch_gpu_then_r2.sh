#!/bin/bash
# 等 GPU 空闲（显存 <2000 MiB 且无 compute app，连续 3 次）后自动开跑第二轮抑旋流水线
LOG=/tmp/r2_watch.log
echo "[WATCH] start $(date '+%F %T')" >> "$LOG"

consec=0
while true; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . )
  if [ "${mem:-9999}" -lt 2000 ] && [ "$apps" -eq 0 ]; then
    consec=$((consec+1))
  else
    consec=0
  fi
  echo "[WATCH] $(date '+%H:%M:%S') mem=${mem}MiB apps=${apps} consec=${consec}" >> "$LOG"
  if [ "$consec" -ge 3 ]; then
    echo "[WATCH] GPU free at $(date '+%F %T') -> launch round2" >> "$LOG"
    break
  fi
  sleep 60
done

cd /home/xtu/stage_vla || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
bash run_round2_improve.sh >> /tmp/r2_run.log 2>&1
echo "[WATCH] round2 finished exit=$? at $(date '+%F %T')" >> "$LOG"
