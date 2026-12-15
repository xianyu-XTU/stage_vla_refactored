"""Record mp4 videos of the specific failing episodes of eval_policy_500.py (env-gated).

Adds an observer camera to the eval scene and writes one mp4 per target episode.
The control loop, the success criteria and the controller are untouched: the only
behavioural change is that the app is launched with cameras enabled when
STAGE_FAIL_VIDEO_DIR is set.

Enable with:
    STAGE_FAIL_VIDEO_DIR=output/fail_videos
    STAGE_FAIL_VIDEO_TARGETS=1:28:tr_to_b01_e28,8:18:tr_to_b08_e18
    STAGE_FAIL_VIDEO_WIDTH=480
    STAGE_FAIL_VIDEO_HEIGHT=360
    STAGE_FAIL_VIDEO_FPS=20

Targets are batch:env[:label]; batch/env come from the force_diag jsonl
(seed 69171, 500 episodes, 32 envs).

Usage:
    python patch_fail_video.py            # apply + py_compile
    python patch_fail_video.py --revert   # restore backup
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

TARGET = Path("eval_policy_500.py")
BACKUP = Path("eval_policy_500.py.bak_prefailvideo")
MARK = "# [FAIL-VIDEO]"

CONFIG_ANCHOR = "_DAGGER_POOL_ACT: list = []\n"

CONFIG_BLOCK = '''_DAGGER_POOL_ACT: list = []

''' + MARK + ''' configuration (see patch_fail_video.py)
_FVID_DIR = os.environ.get("STAGE_FAIL_VIDEO_DIR", "").strip()
_FVID_TARGETS = os.environ.get("STAGE_FAIL_VIDEO_TARGETS", "").strip()
_FVID_WIDTH = int(os.environ.get("STAGE_FAIL_VIDEO_WIDTH", "480"))
_FVID_HEIGHT = int(os.environ.get("STAGE_FAIL_VIDEO_HEIGHT", "360"))
_FVID_FPS = float(os.environ.get("STAGE_FAIL_VIDEO_FPS", "20"))
_FVID_ENABLED = bool(_FVID_DIR)


def _fvid_parse_targets():
    out = []
    for item in _FVID_TARGETS.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError("bad target %r, expected batch:env[:label]" % item)
        b = int(parts[0])
        e = int(parts[1])
        label = parts[2] if len(parts) > 2 else ("b%02d_e%02d" % (b, e))
        out.append((b, e, label))
    return out


def _fvid_install(env_cfg):
    from video.isaac_video_tool import install_observer_camera

    install_observer_camera(
        env_cfg,
        width=_FVID_WIDTH,
        height=_FVID_HEIGHT,
        fps=_FVID_FPS,
    )
    print(
        "[FAIL-VIDEO] observer camera %dx%d @ %.1f fps"
        % (_FVID_WIDTH, _FVID_HEIGHT, _FVID_FPS),
        flush=True,
    )


def _fvid_begin(env, batch_idx):
    if not _FVID_ENABLED:
        return []
    from video.isaac_video_tool import IsaacVideoTool

    base = getattr(env, "unwrapped", env)
    recs = []
    for b, e, label in _fvid_parse_targets():
        if b != int(batch_idx):
            continue
        out = Path(_FVID_DIR) / ("%s_b%02d_e%02d.mp4" % (label, b, e))
        out.parent.mkdir(parents=True, exist_ok=True)
        tool = IsaacVideoTool(
            base,
            out,
            width=_FVID_WIDTH,
            height=_FVID_HEIGHT,
            fps=_FVID_FPS,
            environment_index=e,
        )
        tool.start()
        recs.append([e, tool, out, 0])
        print("[FAIL-VIDEO] recording batch %d env %d -> %s" % (b, e, out), flush=True)
    return recs


def _fvid_stop(rec, tag):
    e, tool, out, n = rec
    try:
        res = tool.stop()
        print(
            "[FAIL-VIDEO] %s %s frames=%d dur=%.1fs err=%s"
            % (tag, out.name, res.frames, res.duration_s, res.error),
            flush=True,
        )
    except Exception as exc:
        print("[FAIL-VIDEO] stop env %d failed: %s" % (e, exc), flush=True)


def _fvid_step(recs, done):
    if not recs:
        return
    live = []
    for rec in recs:
        e, tool, out, n = rec
        try:
            tool.capture("LIVE", n)
            rec[3] = n + 1
        except Exception as exc:
            print("[FAIL-VIDEO] capture env %d failed: %s" % (e, exc), flush=True)
            try:
                tool.stop()
            except Exception:
                pass
            continue
        if bool(done[e]):
            _fvid_stop(rec, "saved")
            continue
        live.append(rec)
    recs[:] = live


def _fvid_flush(recs):
    for rec in list(recs):
        _fvid_stop(rec, "saved-final")
    recs[:] = []
'''

ENV_ANCHOR = (
    "    install_finger_contact_sensors(env_cfg)\n"
    "    return gym.make(resolved_task_id, cfg=env_cfg)\n"
)

ENV_BLOCK = '''    install_finger_contact_sensors(env_cfg)
    if _FVID_ENABLED:  ''' + MARK + '''
        _fvid_install(env_cfg)
    return gym.make(resolved_task_id, cfg=env_cfg)
'''

RESET_ANCHOR = "        env.unwrapped.scene.update(dt=0.0)\n"

RESET_BLOCK = '''        env.unwrapped.scene.update(dt=0.0)
        _fvid_recs = _fvid_begin(env, batch_idx)  ''' + MARK + '''
'''

STEP_ANCHOR = "            env.step(isaac_actions)\n"

STEP_BLOCK = '''            env.step(isaac_actions)
            if _fvid_recs:  ''' + MARK + '''
                _fvid_step(_fvid_recs, done)
'''

TAIL_ANCHOR = "        total_episodes += active_count\n"

TAIL_BLOCK = '''        if _fvid_recs:  ''' + MARK + '''
            _fvid_flush(_fvid_recs)
        total_episodes += active_count
'''

APP_ANCHOR = "    app_launcher = AppLauncher(headless=args.headless)\n"

APP_BLOCK = (
    "    app_launcher = AppLauncher(headless=args.headless, "
    "enable_cameras=_FVID_ENABLED)  " + MARK + "\n"
)

EDITS = [
    ("config", CONFIG_ANCHOR, CONFIG_BLOCK),
    ("create_env", ENV_ANCHOR, ENV_BLOCK),
    ("reset", RESET_ANCHOR, RESET_BLOCK),
    ("step", STEP_ANCHOR, STEP_BLOCK),
    ("tail", TAIL_ANCHOR, TAIL_BLOCK),
    ("app", APP_ANCHOR, APP_BLOCK),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    if args.revert:
        if not BACKUP.exists():
            print("no backup at %s" % BACKUP)
            return 1
        shutil.copy2(BACKUP, TARGET)
        print("reverted %s <- %s (%d bytes)" % (TARGET, BACKUP, TARGET.stat().st_size))
        return 0

    if BACKUP.exists():
        print("backup already exists, refusing to re-apply: %s" % BACKUP)
        return 1

    text = TARGET.read_text(encoding="utf-8")
    if MARK in text:
        print("file already patched")
        return 1

    for name, anchor, block in EDITS:
        count = text.count(anchor)
        if count != 1:
            raise SystemExit("anchor %r found %d times, expected 1" % (name, count))
        text = text.replace(anchor, block, 1)

    shutil.copy2(TARGET, BACKUP)
    TARGET.write_text(text, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print("patched %s (%d bytes), backup %s (%d bytes)"
          % (TARGET, TARGET.stat().st_size, BACKUP, BACKUP.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
