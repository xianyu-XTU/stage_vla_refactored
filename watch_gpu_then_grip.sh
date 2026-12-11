#!/bin/bash
# 等 GPU 空闲（显存<2000MiB 且无 compute app，连续 3 次）后自动跑夹紧力扫描
LOG=/tmp/grip_watch.log
echo "[WATCH] start $(date '+%F %T')" >> "$LOG"
consec=0
while true; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "${mem:-9999}" -lt 2000 ] && [ "$apps" -eq 0 ]; then consec=$((consec+1)); else consec=0; fi
  echo "[WATCH] $(date '+%H:%M:%S') mem=${mem}MiB apps=${apps} consec=${consec}" >> "$LOG"
  [ "$consec" -ge 3 ] && break
  sleep 60
done
echo "[WATCH] GPU free $(date '+%F %T') -> grip sweep" >> "$LOG"
bash /home/xtu/stage_vla/run_grip_force_sweep.sh >> /tmp/grip_sweep_driver.log 2>&1
echo "[WATCH] sweep finished exit=$? $(date '+%F %T')" >> "$LOG"
