#!/usr/bin/env bash
cd ~/stage_vla
echo "=== summary md ==="
cat "output/yaw_multivalue_s69171_ep500/Yaw多档位对比实验总结.md"
echo "=== per-arm raw ==="
~/env_isaaclab/bin/python - <<'EOF'
import glob, json, os
rows = []
for p in sorted(glob.glob("output/yaw_multivalue_s69171_ep500/eval_*.json")):
    d = json.load(open(p))
    st = d["stages"]
    rows.append((os.path.basename(p)[5:-5], d["full_successes"], d["episodes"],
                 st["TRANSPORT"]["failed"], st["TRANSPORT"]["timed_out"],
                 st["LIFT"]["failed"], st["LIFT"]["timed_out"],
                 st["ALIGN"]["failed"] + st["ALIGN"]["timed_out"],
                 st["ALIGN"].get("avg_pass_steps", 0.0), d.get("avg_steps_on_success", 0.0)))
print("%-14s %5s %5s %4s %4s %4s %4s %4s %7s %7s" % ("tag","succ","eps","TRd","TRto","LFd","LFto","ALbad","ALstep","avgst"))
for r in rows:
    print("%-14s %5d %5d %4d %4d %4d %4d %4d %7.1f %7.1f" % r)
print()
print("=== baseline 3-seed ===")
tot = 0
for s in (65136, 66760, 69171):
    d = json.load(open("output/verify_F10_3seed_ep500/eval_ms_%d.json" % s))
    tot += d["full_successes"]
    print(s, d["full_successes"], "/", d["episodes"], "%.2f%%" % d["overall_success_rate_pct"])
print("baseline total", tot, "/1500 = %.2f%%" % (100.0 * tot / 1500))
EOF