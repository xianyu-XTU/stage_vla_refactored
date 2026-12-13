#!/usr/bin/env bash
# Roll/Pitch A/B matrix: A1 (carry leveling) x A2 (wx/wy damping) on the locked
# F10_C0015 baseline. Compatible with the repo's real JSON schema ("episodes").
#
#   RP_GROUPS=A1_LEVEL,A2_RPDAMP_003,A1A2_COMBO EPISODES=500 SEEDS="65136 66760 69171" ./run_rp_ab.sh
#   EPISODES=128 ... ./run_rp_ab.sh        # cheap screen before the 500-episode run
#
# NB: GROUPS is a bash reserved array variable (group IDs) - keep the RP_ prefix.
# Per-seed failures are recorded and the matrix keeps going (no set -e trap).

set -uo pipefail

cd "$(dirname "$0")"

SEEDS="${SEEDS:-65136 66760 69171}"
EPISODES="${EPISODES:-500}"
RP_GROUPS="${RP_GROUPS:-A1_LEVEL,A2_RPDAMP_003,A1A2_COMBO}"
NUM_ENVS="${NUM_ENVS:-32}"
PER_SEED_TIMEOUT="${PER_SEED_TIMEOUT:-3600}"

export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES

# locked F10_C0015 grip configuration
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10

PY="${PY:-$HOME/env_isaaclab/bin/python}"
ROOT="output/rp_ab_ep${EPISODES}"

apply_group() {
  unset STAGE_CARRY_LEVELING STAGE_RP_DAMP_K STAGE_RP_DAMP_SIGN STAGE_RP_DAMP_LIMIT STAGE_CARRY_LEVELING_MAX_RAD STAGE_CARRY_STAGES
  case "$1" in
    BASE_REF)
      ;;
    A1_LEVEL)
      export STAGE_CARRY_LEVELING=1
      export STAGE_CARRY_LEVELING_MAX_RAD="${STAGE_CARRY_LEVELING_MAX_RAD:-0.35}"
      ;;
    A1_LEVEL_LOW)
      # 0.02 rad cap = per-step action scale; 0.35 ejected the cube (32/32 LIFT fails)
      export STAGE_CARRY_LEVELING=1
      export STAGE_CARRY_LEVELING_MAX_RAD=0.02
      ;;
    A1_LOW_TRANSPORT)
      export STAGE_CARRY_LEVELING=1
      export STAGE_CARRY_LEVELING_MAX_RAD=0.02
      export STAGE_CARRY_STAGES=TRANSPORT
      ;;
    A2_RPDAMP_003)
      export STAGE_RP_DAMP_K=0.03
      export STAGE_RP_DAMP_SIGN="${STAGE_RP_DAMP_SIGN:--1.0}"
      export STAGE_RP_DAMP_LIMIT="${STAGE_RP_DAMP_LIMIT:-0.02}"
      ;;
    A2_RPDAMP_003_POS)
      export STAGE_RP_DAMP_K=0.03
      export STAGE_RP_DAMP_SIGN=1.0
      export STAGE_RP_DAMP_LIMIT="${STAGE_RP_DAMP_LIMIT:-0.02}"
      ;;
    A1A2_COMBO)
      export STAGE_CARRY_LEVELING=1
      export STAGE_CARRY_LEVELING_MAX_RAD="${STAGE_CARRY_LEVELING_MAX_RAD:-0.35}"
      export STAGE_RP_DAMP_K=0.03
      export STAGE_RP_DAMP_SIGN="${STAGE_RP_DAMP_SIGN:--1.0}"
      export STAGE_RP_DAMP_LIMIT="${STAGE_RP_DAMP_LIMIT:-0.02}"
      ;;
    *)
      echo "[ERR] unknown group $1" >&2
      return 1
      ;;
  esac
  return 0
}

mkdir -p "$ROOT"
: > "$ROOT/matrix_status.tsv"
printf "group\tseed\trc\tjson\n" >> "$ROOT/matrix_status.tsv"

for g in ${RP_GROUPS//,/ }; do
  apply_group "$g" || continue
  for s in $SEEDS; do
    out_dir="$ROOT/${g}_s${s}_ep${EPISODES}"
    mkdir -p "$out_dir"
    json="$out_dir/eval_${g}_s${s}.json"
    log="$out_dir/run.log"
    if [ -s "$json" ]; then
      echo "[SKIP] $g seed=$s (json exists)"
      printf "%s\t%s\t%s\t%s\n" "$g" "$s" "cached" "$json" >> "$ROOT/matrix_status.tsv"
      continue
    fi
    echo "=== $g seed=$s episodes=$EPISODES  $(date +%H:%M:%S) ==="
    timeout "$PER_SEED_TIMEOUT" "$PY" eval_policy_500.py \
      --episodes "$EPISODES" --num-envs "$NUM_ENVS" --headless --seed "$s" --pd-radius 0 \
      --output-json "$json" > "$log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || [ ! -s "$json" ]; then
      echo "[WARN] $g seed=$s rc=$rc (see $log), continuing"
    else
      echo "[DONE] $g seed=$s rc=$rc"
    fi
    printf "%s\t%s\t%s\t%s\n" "$g" "$s" "$rc" "$json" >> "$ROOT/matrix_status.tsv"
  done
done

echo
echo "=== summary ==="
"$PY" - "$ROOT" << 'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
order = ["BASE_REF", "A1_LEVEL", "A2_RPDAMP_003", "A2_RPDAMP_003_POS", "A1A2_COMBO"]
rows = {}
for p in sorted(root.glob("*/eval_*.json")):
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    grp, seed = p.parent.name.split("_s")[0], p.parent.name.split("_s")[1].split("_")[0]
    rows.setdefault(grp, []).append((seed, d))

def agg(vals):
    ok = sum(v[0] for v in vals)
    tot = sum(v[1] for v in vals)
    return ok, tot, (100.0 * ok / tot if tot else 0.0)

print(f"{'group':<18}{'seeds':>6}{'episodes':>10}{'succ':>8}{'rate%':>9}"
      f"{'LIFT_to':>9}{'TR_to':>7}{'drop':>6}{'ALIGN':>7}")
for grp in order + [k for k in rows if k not in order]:
    if grp not in rows:
        continue
    vals, lift_to, tr_to, drop, align = [], 0, 0, 0, 0
    for seed, d in rows[grp]:
        st = d.get("stages", {})
        vals.append((d.get("full_successes", 0), d.get("episodes", 0)))
        lift_to += st.get("LIFT", {}).get("timed_out", 0)
        tr_to += st.get("TRANSPORT", {}).get("timed_out", 0)
        drop += st.get("TRANSPORT", {}).get("failed", 0)
        align += st.get("ALIGN", {}).get("failed", 0) + st.get("ALIGN", {}).get("timed_out", 0)
    ok, tot, rate = agg(vals)
    print(f"{grp:<18}{len(rows[grp]):>6}{tot:>10}{ok:>8}{rate:>9.2f}"
          f"{lift_to:>9}{tr_to:>7}{drop:>6}{align:>7}")
PYEOF
