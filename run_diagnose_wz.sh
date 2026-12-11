#!/usr/bin/env bash
set -euo pipefail

# 在 ~/stage_vla 根目录执行（约 2 分钟出结论）：
#   chmod +x run_diagnose_wz.sh
#   ./run_diagnose_wz.sh

REPO_DIR="${REPO_DIR:-$HOME/stage_vla}"
PY_BIN="${PY_BIN:-$HOME/env_isaaclab/bin/python}"

export OMNI_KIT_ACCEPT_EULA=YES
cd "${REPO_DIR}"

${PY_BIN} diagnose_wz_timeseries.py \
  --num-envs 32 \
  --tail-frames 12 \
  --max-print-envs 5 \
  --headless \
  --output-json output/diagnose_wz_timeseries.json
