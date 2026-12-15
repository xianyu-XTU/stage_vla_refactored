import json

def row(path, tag):
    d = json.load(open(path))
    st = d["stages"]
    return "%s %d/%d %.2f%% TRdrop=%d TRto=%d LIFTf=%d ALIGNbad=%d ALsteps=%.1f" % (
        tag, d["full_successes"], d["episodes"], d["overall_success_rate_pct"],
        st["TRANSPORT"]["failed"], st["TRANSPORT"]["timed_out"],
        st["LIFT"]["failed"],
        st["ALIGN"]["failed"] + st["ALIGN"]["timed_out"],
        st["ALIGN"].get("avg_pass_steps", 0.0))

for s in (65136, 66760, 69171):
    print(row("output/verify_F10_3seed_ep500/eval_ms_%d.json" % s, "BASE10 s=%d" % s))
for s in (65136, 66760, 69171):
    print(row("output/verify_yaw001_3seed_ep500/eval_ms_%d.json" % s, "Y001   s=%d" % s))
