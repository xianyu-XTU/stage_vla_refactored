import glob, os
import numpy as np
import imageio.v2 as imageio

src = "/home/xtu/stage_vla/output/fail_videos_ep500_s69171/videos"
dst = "/tmp/kf"
os.makedirs(dst, exist_ok=True)
for path in sorted(glob.glob(src + "/*.mp4")):
    r = imageio.get_reader(path)
    frames = []
    for f in r:
        frames.append(np.asarray(f))
    r.close()
    n = len(frames)
    name = os.path.splitext(os.path.basename(path))[0]
    picks = sorted(set([0, int(n * 0.35), int(n * 0.7), int(n * 0.9), n - 1]))
    for i in picks:
        imageio.imwrite(os.path.join(dst, "%s_f%04d.png" % (name, i)), frames[i])
    print("%-32s frames=%d dur=%.1fs picks=%s" % (name, n, n / 20.0, picks))