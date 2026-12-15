#!/usr/bin/env bash
cd ~/stage_vla
D=output/fail_videos_ep500_s69171
grep -a "BATCH 1[4-6]\|Saved JSON" "$D/run.log" | tail -n 6
grep -a "FAIL-VIDEO" "$D/run.log" | tail -n 8
~/env_isaaclab/bin/python - <<'EOF'
import json
d = json.load(open("output/fail_videos_ep500_s69171/eval_replay.json"))
print("episodes", d["episodes"], "success", d["full_successes"], "rate", round(d["overall_success_rate_pct"], 2))
for k, v in d["stages"].items():
    print(" %-18s reached=%d passed=%d failed=%d timed_out=%d" % (k, v["reached"], v["passed"], v["failed"], v["timed_out"]))
EOF
EOF_MARK_UNUSED=1
du -h "$D"/videos/*.mp4