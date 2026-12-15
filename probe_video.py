import json, sys
import numpy as np
import imageio.v2 as imageio

p = "/home/xtu/stage_vla/output/fail_videos_smoke/smoke_tr_b01_e28.mp4"
r = imageio.get_reader(p)
meta = r.get_meta_data()
frames = []
for i, f in enumerate(r):
    if i in (0, 1, 100, 300, 500) or i == 0:
        frames.append((i, np.asarray(f)))
    last = f
    n = i + 1
r.close()
print("meta:", meta)
print("nframes:", n, "shape:", np.asarray(last).shape)
for i, f in frames:
    a = np.asarray(f).astype(np.float64)
    print("frame %4d  mean=%.1f  min=%d  max=%d  nonblack_frac=%.3f" % (
        i, a.mean(), int(a.min()), int(a.max()), float((a.max(axis=2) > 20).mean())))
a = np.asarray(last).astype(np.float64)
print("last frame mean=%.1f nonzero=%.3f" % (a.mean(), float((a.max(axis=2) > 20).mean())))
print(json.dumps(json.load(open("/home/xtu/stage_vla/output/fail_videos_smoke/eval_smoke.json")), indent=1)[:1200])