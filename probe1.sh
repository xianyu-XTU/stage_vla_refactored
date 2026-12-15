#!/usr/bin/env bash
cd ~/stage_vla
echo "=== 74-92 ==="
sed -n '74,92p' eval_policy_500.py
echo "=== counts ==="
grep -c 'env.step(isaac_actions)' eval_policy_500.py
grep -c 'env.unwrapped.scene.update(dt=0.0)' eval_policy_500.py
grep -c 'AppLauncher(headless=args.headless)' eval_policy_500.py
grep -c 'return gym.make(resolved_task_id, cfg=env_cfg)' eval_policy_500.py
echo "=== prim ns ==="
grep -rn 'envs/env_' --include='*.py' . | head -5
echo "=== deps ==="
~/env_isaaclab/bin/python -c 'import imageio, imageio_ffmpeg; print("imageio", imageio.__version__, "ffmpeg", imageio_ffmpeg.__version__)'
echo "=== sim dt ==="
grep -rn 'dt = \|dt=' task/two_cube_stack.py | head -8