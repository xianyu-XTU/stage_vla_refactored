#!/usr/bin/env bash
# 50 随机种子 × 20 回合：F10_C0015（1.0 N / 1.5 mm / couple=1 / yaw 0.10）广覆盖验证
# 设计意图：单种子 20 局噪声很大（±4.4 pp），价值在合并 1000 局的总体水位（±0.6 pp）
#           与 50 个种子的分布形态，而不是逐种子的数字。
set -uo pipefail

REPO_DIR="$HOME/stage_vla"
PY="$HOME/env_isaaclab/bin/python"
OUT="$REPO_DIR/output/ms50_F10_ep20"
EP="${EP:-20}"

export ISAACSIM_ASSET_ROOT=/home/xtu/isaac_local
export TMPDIR="$HOME/.cache/isaac_assets"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10

cd "$REPO_DIR" || exit 1
mkdir -p "$OUT"

SEEDS="60298 60499 60686 60771 61054 61678 61785 61789 61819 62261 62358 62373 62426 62724 62793 63087 63144 63913 63975 64001 64057 64198 64424 64426 64568 64673 64830 65136 65364 65443 65487 65784 65972 66423 66760 66914 67045 67567 67662 67979 68021 68135 68545 68677 68816 69059 69190 69237 69393 69776"

for s in $SEEDS; do
    j="$OUT/eval_ms_${s}.json"
    if [ -s "$j" ]; then
        echo "[SKIP] seed=$s"
        continue
    fi
    echo ">>> [RUN] seed=$s  $(date +%H:%M:%S)"
    timeout 900 "$PY" eval_policy_500.py \
        --episodes "$EP" --num-envs 32 --headless --seed "$s" --pd-radius 0 \
        --output-json "$j" > "$OUT/run_${s}.log" 2>&1
    echo "[DONE] seed=$s rc=$?  $(date +%H:%M:%S)"
done

echo "=== ALL SEEDS DONE ==="
"$PY" "$REPO_DIR/summary_ms6.py" "$OUT"
