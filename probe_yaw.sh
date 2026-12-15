#!/usr/bin/env bash
cd ~/stage_vla
echo "=== controller bytes ==="
stat -c "%n %s" action/franka/controller/franka_controller.py action/franka/controller/franka_controller.py.bak_* 2>/dev/null
echo "=== to_isaac_action sig ==="
sed -n '60,110p' action/franka/controller/franka_controller.py
echo "=== baseline dir ==="
ls -la output/verify_F10_3seed_ep500 2>/dev/null | head -12
echo "=== eval json keys ==="
~/env_isaaclab/bin/python - <<'EOF'
import json
p = "output/verify_F10_3seed_ep500/eval_ms_69171.json"
d = json.load(open(p))
print(sorted(d.keys()))
print("episodes", d.get("episodes"), "success", d.get("full_successes"), "rate", d.get("overall_success_rate_pct"))
print("avg_steps_on_success", d.get("avg_steps_on_success"))
EOF
echo "=== TO_DIAG print format ==="
grep -n "TO-DIAG\|_TO_DIAG\[" eval_policy_500.py | head -20
sed -n '560,612p' eval_policy_500.py