#!/bin/bash
# 96.2%（500 回合）配置：r4 纯权重 + 轻夹 1.5N/1.8mm + 双指对称 + yaw 0.10
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.5
export STAGE_GRIP_MIN_FORCE=1.0
export STAGE_GRIP_MAX_COMP=0.0018
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.10
exec ~/env_isaaclab/bin/python run_two_cube_stack.py "$@"
