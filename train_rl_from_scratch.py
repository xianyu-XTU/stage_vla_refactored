"""From-scratch Stage-by-Stage Reinforcement Learning (PPO) trainer for stage_vla_refactored.

Place this file in the repository root of `xianyu-XTU/stage_vla_refactored` and run with IsaacLab Python:

    # Train all 8 stages sequentially from scratch (REACH -> ... -> RETREAT)
    & "E:\\work\\IsaacLab\\_isaac_sim\\python.bat" train_rl_from_scratch.py --stage ALL --num-envs 32 --headless

    # Train a single stage (e.g. REACH)
    & "E:\\work\\IsaacLab\\_isaac_sim\\python.bat" train_rl_from_scratch.py --stage REACH --num-envs 32 --headless

    # Resume from a later stage using previously collected snapshots
    & "E:\\work\\IsaacLab\\_isaac_sim\\python.bat" train_rl_from_scratch.py --stage LIFT --snapshot-in output/rl_from_scratch/snapshots/GRASP.pt --headless

    # Deploy trained weights into action/franka/weight/ and update manifest.json
    & "E:\\work\\IsaacLab\\_isaac_sim\\python.bat" train_rl_from_scratch.py --stage ALL --deploy-to-repo --headless
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Normal

STAGE_SEQUENCE: tuple[str, ...] = (
    "REACH",
    "GRASP",
    "LIFT",
    "TRANSPORT",
    "ALIGN",
    "DESCEND",
    "RELEASE_STABILIZE",
    "RETREAT",
)

# Default training updates per stage (can be overridden via --updates)
DEFAULT_UPDATES_PER_STAGE: dict[str, int] = {
    "REACH": 300,
    "GRASP": 200,
    "LIFT": 250,
    "TRANSPORT": 300,
    "ALIGN": 350,
    "DESCEND": 250,
    "RELEASE_STABILIZE": 200,
    "RETREAT": 200,
}

# Initial exploration log_std per stage
DEFAULT_INIT_LOG_STD: dict[str, float] = {
    "REACH": -0.6,
    "GRASP": -0.8,
    "LIFT": -0.7,
    "TRANSPORT": -0.6,
    "ALIGN": -0.9,
    "DESCEND": -1.2,
    "RELEASE_STABILIZE": -1.0,
    "RETREAT": -0.8,
}

# Actions whose native networks have NO final Tanh layer (SkillMLP)
UNBOUNDED_MEAN_ACTIONS: set[str] = {"GRASP", "LIFT", "TRANSPORT", "ALIGN"}


# ---------------------------------------------------------------------------
# Dynamic symbol resolution & manifest helpers
# ---------------------------------------------------------------------------


def resolve_symbol(spec: Any) -> Any:
    """Resolve a dotted import path like 'action.franka.network.reach_network:ReachNetwork'."""
    if not isinstance(spec, str):
        return spec
    if ":" in spec:
        module_name, attr_name = spec.split(":", 1)
    else:
        module_name, attr_name = spec.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def sha256_upper(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


_BACKUP_CREATED_DIR: Path | None = None


def ensure_weight_dir_backup(repo_root: Path) -> Path | None:
    """Back up action/franka/weight/ once before any in-place deployment."""
    global _BACKUP_CREATED_DIR
    if _BACKUP_CREATED_DIR is not None:
        return _BACKUP_CREATED_DIR

    weight_dir = repo_root / "action" / "franka" / "weight"
    if not weight_dir.exists():
        return None

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = weight_dir.parent / f"weight_backup_{stamp}"
    shutil.copytree(weight_dir, backup_dir)
    _BACKUP_CREATED_DIR = backup_dir
    print(f"[BACKUP] 已备份原始权重与 manifest.json -> {backup_dir}", flush=True)
    print(f"[BACKUP] 如需回滚，可执行: rm -rf {weight_dir} && cp -a {backup_dir} {weight_dir}", flush=True)
    return backup_dir


def deploy_weight_and_update_manifest(
    repo_root: Path,
    action_name: str,
    trained_weight_path: Path,
    action_binding: dict[str, Any],
) -> Path:
    """Back up existing weights once, copy trained weight into action/franka/weight/, and sync manifest.json."""
    ensure_weight_dir_backup(repo_root)
    target_path = repo_root / "action" / action_binding["weight"]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_weight_path, target_path)

    manifest_path = repo_root / "action" / "franka" / "weight" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        weights_section = manifest.get("weights", manifest)
        if action_name in weights_section and isinstance(weights_section[action_name], dict):
            weights_section[action_name]["file"] = target_path.name
            weights_section[action_name]["size"] = target_path.stat().st_size
            weights_section[action_name]["sha256"] = sha256_upper(target_path)
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    return target_path


# ---------------------------------------------------------------------------
# Policy Actor-Critic wrapping the native stage_vla_refactored networks
# ---------------------------------------------------------------------------


def get_active_action_dim(action_name: str) -> int:
    """Return the native network output dimension for each action."""
    if action_name == "DESCEND":
        return 3
    if action_name in ("RELEASE_STABILIZE", "RETREAT"):
        return 1
    return 5


def slice_network_input(action_name: str, obs: torch.Tensor) -> torch.Tensor:
    """Match exact input slicing used by each native policy in action/franka/policy/."""
    if action_name == "DESCEND":
        return obs[:, :3]
    if action_name == "RETREAT":
        return obs[:, 5:6]
    return obs


def expand_to_full_action(action_name: str, net_out: torch.Tensor) -> torch.Tensor:
    """Expand sliced network outputs back to the 5D normalized policy action [dx, dy, dz, dyaw, grip]."""
    batch = net_out.shape[0]
    device = net_out.device
    dtype = net_out.dtype

    if action_name == "DESCEND":
        zeros = torch.zeros((batch, 1), device=device, dtype=dtype)
        neg_ones = -torch.ones((batch, 1), device=device, dtype=dtype)
        full = torch.cat([net_out, zeros, neg_ones], dim=-1)
    elif action_name == "RELEASE_STABILIZE":
        zeros = torch.zeros((batch, 4), device=device, dtype=dtype)
        full = torch.cat([zeros, net_out], dim=-1)
    elif action_name == "RETREAT":
        zeros_xy = torch.zeros((batch, 2), device=device, dtype=dtype)
        zeros_yaw = torch.zeros((batch, 1), device=device, dtype=dtype)
        ones_grip = torch.ones((batch, 1), device=device, dtype=dtype)
        full = torch.cat([zeros_xy, net_out, zeros_yaw, ones_grip], dim=-1)
    else:
        full = net_out

    return torch.clamp(full, -1.0, 1.0)


class StageActorCritic(nn.Module):
    """Gaussian Actor-Critic whose Actor mean head is the exact native network from ACTION_LIST.

    Exporting `self.actor_net.state_dict()` produces a drop-in checkpoint compatible with
    `action/franka/policy/*.py` and `project_check.py`.
    """

    def __init__(
        self,
        action_name: str,
        actor_net: nn.Module,
        obs_dim: int,
        init_log_std: float = -0.7,
    ) -> None:
        super().__init__()
        self.action_name = action_name
        self.obs_dim = obs_dim
        self.active_dim = get_active_action_dim(action_name)
        self.actor_net = actor_net
        self.log_std = nn.Parameter(torch.full((self.active_dim,), init_log_std, dtype=torch.float32))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        # Orthogonal initialization helps PPO converge faster from scratch
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Small gain on final actor and critic output layers
        actor_linears = [m for m in self.actor_net.modules() if isinstance(m, nn.Linear)]
        if actor_linears:
            nn.init.orthogonal_(actor_linears[-1].weight, gain=0.05)
        critic_linears = [m for m in self.critic.modules() if isinstance(m, nn.Linear)]
        if critic_linears:
            nn.init.orthogonal_(critic_linears[-1].weight, gain=1.0)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        net_in = slice_network_input(self.action_name, obs)
        return self.actor_net(net_in)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_distribution(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean = self.actor_mean(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.5, 0.5)).expand_as(mean)
        return Normal(mean, std), mean

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean = self.get_distribution(obs)
        raw_action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        value = self.value(obs)
        full_action = expand_to_full_action(self.action_name, raw_action)
        return raw_action, full_action, log_prob, value

    def evaluate(
        self, obs: torch.Tensor, raw_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean = self.get_distribution(obs)
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(obs)
        return log_prob, entropy, value, mean


# ---------------------------------------------------------------------------
# Vectorized IsaacLab Environment Builder (mirrors simulation/two_cube_environment.py)
# ---------------------------------------------------------------------------


def _resolve_stack_task_id(gym_mod, explicit_task_id: str | None = None) -> str:
    """Resolve the Franka IK-Rel cube-stacking task ID across Isaac Lab 3.0 and 2.x."""
    if explicit_task_id:
        return explicit_task_id

    registered = set(gym_mod.registry.keys())
    preferred = (
        "IsaacContrib-Stack-Cube-Franka-IK-Rel-v0",
        "Isaac-Stack-Cube-Franka-IK-Rel-v0",
    )
    for candidate in preferred:
        if candidate in registered:
            return candidate

    fuzzy = sorted(
        tid for tid in registered if "Stack-Cube-Franka-IK-Rel" in tid
    )
    if fuzzy:
        return fuzzy[0]

    raise RuntimeError(
        "未在 gymnasium.registry 中找到 Franka 堆叠任务 ID（期望包含 'Stack-Cube-Franka-IK-Rel'）。"
        "请确认已安装 isaaclab_tasks / isaaclab_contrib_tasks，或通过 --task-id 手动指定。"
    )


def create_vectorized_two_cube_env(
    num_envs: int,
    device: str,
    seed: int,
    task_id: str | None = None,
):
    """Create a multi-env IsaacLab 3.0/2.x two-cube environment matching simulation/two_cube_environment.py."""
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    # Isaac Lab 3.0 registers contrib manipulation tasks under isaaclab_contrib_tasks / isaaclab_tasks
    for extra_pkg in ("isaaclab_contrib_tasks", "isaaclab_contrib"):
        try:
            importlib.import_module(extra_pkg)
        except ImportError:
            pass

    from isaaclab_tasks.utils import parse_env_cfg

    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg

    resolved_task_id = _resolve_stack_task_id(gym, task_id)
    print(f"[ENV] Using registered Isaac Lab task ID: {resolved_task_id} (num_envs={num_envs})", flush=True)

    env_cfg = parse_env_cfg(
        resolved_task_id,
        device=device,
        num_envs=num_envs,
        use_fabric=True,
    )
    env_cfg.seed = seed

    # Match simulation/two_cube_environment.py physics and controller settings
    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "arm_action"):
        env_cfg.actions.arm_action.scale = 1.0
    if hasattr(env_cfg, "actions") and hasattr(env_cfg.actions, "gripper_action"):
        env_cfg.actions.gripper_action = FrankaGripperActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
        )
    if (
        hasattr(env_cfg, "scene")
        and hasattr(env_cfg.scene, "robot")
        and hasattr(env_cfg.scene.robot, "actuators")
        and "panda_hand" in env_cfg.scene.robot.actuators
    ):
        hand_actuator = env_cfg.scene.robot.actuators["panda_hand"]
        # Isaac Lab 3.0 uses joint_effort_limit (or effort_limit) and rejects conflicting effort_limit_sim
        if hasattr(hand_actuator, "joint_effort_limit"):
            if hasattr(hand_actuator, "effort_limit_sim"):
                hand_actuator.effort_limit_sim = None
            hand_actuator.joint_effort_limit = 40.0
        elif hasattr(hand_actuator, "effort_limit"):
            if hasattr(hand_actuator, "effort_limit_sim"):
                hand_actuator.effort_limit_sim = None
            hand_actuator.effort_limit = 40.0
        else:
            hand_actuator.effort_limit_sim = 40.0

    # Disable built-in episode terminations so the stage wrapper controls episode boundaries
    if hasattr(env_cfg, "terminations"):
        for attr_name in list(vars(env_cfg.terminations).keys()):
            if not attr_name.startswith("_"):
                setattr(env_cfg.terminations, attr_name, None)

    install_finger_contact_sensors(env_cfg)
    env = gym.make(resolved_task_id, cfg=env_cfg)
    return env


# ---------------------------------------------------------------------------
# Snapshot Buffer for Stage-to-Stage Curriculum Chaining
# ---------------------------------------------------------------------------


class SnapshotBuffer:
    """Stores successful terminal states of stage k-1 to seed resets of stage k."""

    def __init__(self, data: dict[str, torch.Tensor], device: torch.device) -> None:
        self.data = {k: v.to(device) for k, v in data.items()}
        self.size = int(next(iter(self.data.values())).shape[0])

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "SnapshotBuffer":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(payload, device=device)

    def sample(self, count: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (count,), device=device)
        return {k: v[idx] for k, v in self.data.items()}


def capture_sim_state(env, env_ids: torch.Tensor, prev_action: torch.Tensor) -> dict[str, torch.Tensor]:
    """Capture robot joint state and cube_1/cube_2 root states in env-local frame."""
    scene = env.unwrapped.scene
    origins = scene.env_origins[env_ids]

    robot = scene["robot"]
    joint_pos = robot.data.joint_pos[env_ids].clone()
    joint_vel = robot.data.joint_vel[env_ids].clone()

    cube_1_state = scene["cube_1"].data.root_state_w[env_ids].clone()
    cube_1_state[:, :3] -= origins

    cube_2_state = scene["cube_2"].data.root_state_w[env_ids].clone()
    cube_2_state[:, :3] -= origins

    return {
        "joint_pos": joint_pos.cpu(),
        "joint_vel": joint_vel.cpu(),
        "cube_1_state": cube_1_state.cpu(),
        "cube_2_state": cube_2_state.cpu(),
        "prev_action": prev_action[env_ids].clone().cpu(),
    }


def write_sim_state(
    env,
    env_ids: torch.Tensor,
    snapshot: dict[str, torch.Tensor],
    noise_scale: float = 0.0,
) -> None:
    """Restore robot and cube states for the specified environment indices."""
    scene = env.unwrapped.scene
    origins = scene.env_origins[env_ids]

    robot = scene["robot"]
    joint_pos = snapshot["joint_pos"].clone()
    joint_vel = snapshot["joint_vel"].clone()
    if noise_scale > 0.0:
        joint_pos[:, :7] += torch.randn_like(joint_pos[:, :7]) * (0.005 * noise_scale)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    for key, asset_name in (("cube_1_state", "cube_1"), ("cube_2_state", "cube_2")):
        root_state = snapshot[key].clone()
        root_state[:, :3] += origins
        scene[asset_name].write_root_state_to_sim(root_state, env_ids=env_ids)

    scene.write_data_to_sim()


# ---------------------------------------------------------------------------
# Stage Vectorized RL Wrapper (exact rewards, _ready, _failure aligned with TwoCubeStackConfig)
# ---------------------------------------------------------------------------


class StageRLEnv:
    """Vectorized single-stage RL wrapper using native FrankaStateReader & FrankaController."""

    def __init__(
        self,
        env,
        action_name: str,
        device: torch.device,
        snapshot_buffer: SnapshotBuffer | None = None,
        max_steps_override: int | None = None,
    ) -> None:
        from action.franka.controller.franka_controller import FrankaController
        from action.franka.observation.franka_state_reader import FrankaStateReader
        from task.two_cube_stack import TwoCubeStackConfig

        self.env = env
        self.action_name = action_name
        self.device = device
        self.num_envs = env.unwrapped.num_envs
        self.config = TwoCubeStackConfig()
        self.max_steps = max_steps_override or self.config.max_steps(action_name)
        self.snapshot_buffer = snapshot_buffer
        self.tol_scale: float = 1.0

        self.state_reader = FrankaStateReader(
            environment=env,
            stable_steps=self.config.stable_steps,
            episode_steps=self.max_steps,
            device=device,
        )
        self.controller = FrankaController(environment=env, device=device)

        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.stable_count = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.lost_grasp_count = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.prev_action = torch.zeros((self.num_envs, 5), dtype=torch.float32, device=device)
        self.lift_reference_z = torch.zeros(self.num_envs, dtype=torch.float32, device=device)
        self.initial_obj_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.last_state: dict[str, torch.Tensor] | None = None

    def _sync_reader_counters(self) -> None:
        """Keep FrankaStateReader internal counters synchronized with vectorized RL counters."""
        if hasattr(self.state_reader, "previous_action"):
            self.state_reader.previous_action = self.prev_action.clone()
        if hasattr(self.state_reader, "stable_count"):
            self.state_reader.stable_count = self.stable_count.clone()
        if hasattr(self.state_reader, "step_count"):
            self.state_reader.step_count = self.step_count.clone()

    def _build_obs(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        self._sync_reader_counters()
        if self.action_name == "REACH":
            return self.state_reader.reach_observation(state=state)
        return self.state_reader.skill_observation(state=state)

    def reset_all(self) -> torch.Tensor:
        self.env.reset()
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_buffers(all_ids)
        if self.snapshot_buffer is not None:
            snap = self.snapshot_buffer.sample(self.num_envs, self.device)
            write_sim_state(self.env, all_ids, snap, noise_scale=0.5)
            self.prev_action.copy_(snap["prev_action"])
            # Step 1 zero-velocity settle tick so sensors & kinematics refresh cleanly
            self.env.unwrapped.sim.forward()

        state = self.state_reader.read_state()
        self.lift_reference_z.copy_(state["object_position"][:, 2])
        self.initial_obj_pos.copy_(state["object_position"])
        self.last_state = state
        return self._build_obs(state)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._reset_buffers(env_ids)
        if self.snapshot_buffer is not None:
            snap = self.snapshot_buffer.sample(int(env_ids.numel()), self.device)
            write_sim_state(self.env, env_ids, snap, noise_scale=0.5)
            self.prev_action[env_ids] = snap["prev_action"]
        else:
            # Reset only the selected environments using IsaacLab internal reset
            if hasattr(self.env.unwrapped, "_reset_idx"):
                self.env.unwrapped._reset_idx(env_ids)
            else:
                self.env.reset()
        self.env.unwrapped.sim.forward()
        state = self.state_reader.read_state()
        self.lift_reference_z[env_ids] = state["object_position"][env_ids, 2]
        self.initial_obj_pos[env_ids] = state["object_position"][env_ids]

    def _reset_buffers(self, env_ids: torch.Tensor) -> None:
        self.step_count[env_ids] = 0
        self.stable_count[env_ids] = 0
        self.lost_grasp_count[env_ids] = 0
        self.prev_action[env_ids] = 0.0

    def _compute_ready_and_failure(
        self, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized version of TwoCubeStackTask._ready and _failure."""
        cfg = self.config
        obj_pos = state["object_position"]
        sup_pos = state["support_position"]
        ee_pos = state["end_effector"]
        left_tip = state["left_tip"]
        right_tip = state["right_tip"]
        grasp_target = state["grasp_target"]
        gripper_open = state["gripper_open"].bool().view(-1)
        phys_grasp = state["physical_grasp"].bool().view(-1)
        obj_speed = state["object_speed"].view(-1)
        obj_ang_speed = torch.linalg.norm(state["object_angular_velocity"], dim=-1)

        rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
        rel_z = obj_pos[:, 2] - sup_pos[:, 2]
        sep_z = cfg.stack_center_separation_m
        align_z = cfg.align_height_m

        failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        name = self.action_name

        s = self.tol_scale
        if name == "REACH":
            tip_mid = 0.5 * (left_tip + right_tip)
            tip_xy = torch.linalg.norm(tip_mid[:, :2] - grasp_target[:, :2], dim=-1)
            tip_dz = tip_mid[:, 2] - grasp_target[:, 2]
            ready = (
                (tip_xy <= cfg.pregrasp_tip_xy_m * s)
                & ((tip_dz - cfg.pregrasp_tip_height_m).abs() <= cfg.pregrasp_tip_z_tolerance_m * s)
                & gripper_open
            )
        elif name == "GRASP":
            ready = phys_grasp
        elif name == "LIFT":
            self.lost_grasp_count = torch.where(
                phys_grasp, torch.zeros_like(self.lost_grasp_count), self.lost_grasp_count + 1
            )
            failed = self.lost_grasp_count >= 2
            lifted = (obj_pos[:, 2] - self.lift_reference_z) >= cfg.lift_height_m
            ready = phys_grasp & lifted
        elif name == "TRANSPORT":
            self.lost_grasp_count = torch.where(
                phys_grasp, torch.zeros_like(self.lost_grasp_count), self.lost_grasp_count + 1
            )
            failed = self.lost_grasp_count >= 2
            ready = (
                phys_grasp
                & (rel_xy <= cfg.transport_xy_m * s)
                & (obj_speed <= cfg.transport_speed_mps)
                & (obj_ang_speed <= cfg.transport_angular_speed_radps)
            )
        elif name == "ALIGN":
            self.lost_grasp_count = torch.where(
                phys_grasp, torch.zeros_like(self.lost_grasp_count), self.lost_grasp_count + 1
            )
            failed = self.lost_grasp_count >= 2
            ready = (
                phys_grasp
                & (rel_xy <= cfg.align_xy_m * s)
                & ((rel_z - align_z).abs() <= cfg.align_height_tolerance_m * s)
                & (obj_speed <= cfg.transport_speed_mps)
            )
        elif name == "DESCEND":
            self.lost_grasp_count = torch.where(
                phys_grasp, torch.zeros_like(self.lost_grasp_count), self.lost_grasp_count + 1
            )
            failed = self.lost_grasp_count >= 2
            ready = (
                phys_grasp
                & (rel_xy <= cfg.align_xy_m * s)
                & ((rel_z - sep_z).abs() <= cfg.descend_height_tolerance_m * s)
                & (obj_speed <= cfg.transport_speed_mps)
            )
        elif name == "RELEASE_STABILIZE":
            failed = (rel_z < 0.025) | (rel_xy > 0.15)
            ready = (
                gripper_open
                & (rel_xy <= cfg.release_xy_m * s)
                & ((rel_z - sep_z).abs() <= cfg.release_height_m * s)
                & (obj_speed <= cfg.transport_speed_mps)
            )
        elif name == "RETREAT":
            failed = (rel_z < 0.025) | (rel_xy > 0.15)
            release_ok = (
                gripper_open
                & (rel_xy <= cfg.release_xy_m * s)
                & ((rel_z - sep_z).abs() <= cfg.release_height_m * s)
                & (obj_speed <= cfg.transport_speed_mps)
            )
            ee_dist = torch.linalg.norm(ee_pos - obj_pos, dim=-1)
            ee_dz = ee_pos[:, 2] - obj_pos[:, 2]
            ready = release_ok & (ee_dist >= cfg.retreat_distance_m) & (ee_dz >= cfg.retreat_height_m)
        else:
            raise ValueError(f"Unsupported stage: {name}")

        return ready, failed

    @staticmethod
    def _yaw_alignment_with_cube(
        left_tip: torch.Tensor, right_tip: torch.Tensor, obj_quat: torch.Tensor
    ) -> torch.Tensor:
        """Measure how well the gripper finger axis aligns with cube_2's local X or Y face (in [0, 1])."""
        finger_vec = left_tip[:, :2] - right_tip[:, :2]
        finger_axis = finger_vec / (torch.linalg.norm(finger_vec, dim=-1, keepdim=True) + 1e-6)
        # Support standard (w, x, y, z) quaternion from IsaacLab
        w, x, y, z = obj_quat[:, 0], obj_quat[:, 1], obj_quat[:, 2], obj_quat[:, 3]
        # Cube local X axis projected onto world XY plane
        ux = 1.0 - 2.0 * (y * y + z * z)
        uy = 2.0 * (x * y + w * z)
        cube_x = torch.stack([ux, uy], dim=-1)
        cube_x = cube_x / (torch.linalg.norm(cube_x, dim=-1, keepdim=True) + 1e-6)
        # Cube local Y axis projected onto world XY plane
        cube_y = torch.stack([-cube_x[:, 1], cube_x[:, 0]], dim=-1)
        align_x = torch.sum(finger_axis * cube_x, dim=-1).abs()
        align_y = torch.sum(finger_axis * cube_y, dim=-1).abs()
        return torch.maximum(align_x, align_y)

    def _compute_reward(
        self,
        prev_state: dict[str, torch.Tensor],
        state: dict[str, torch.Tensor],
        full_action: torch.Tensor,
        ready: torch.Tensor,
        succeeded: torch.Tensor,
        failed: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> torch.Tensor:
        """Real-world physics-grounded reward:
        - Funnel approach corridor (move over cube before descending)
        - Yaw alignment with cube faces before grasp
        - Near-target velocity/action braking to prevent overshoot during 3-step hold
        - Bilateral finger force balance during grasp & lift
        - Vertical-first retreat to avoid knocking the stacked cube
        - Strict anti-hacking economics (PBRS progress + time cost + timeout penalty + large success bonus)
        """
        cfg = self.config
        obj_pos = state["object_position"]
        sup_pos = state["support_position"]
        ee_pos = state["end_effector"]
        left_tip = state["left_tip"]
        right_tip = state["right_tip"]
        grasp_target = state["grasp_target"]
        obj_quat = state["object_quaternion"]
        gripper_open = state["gripper_open"].float().view(-1)
        phys_grasp = state["physical_grasp"].float().view(-1)
        obj_speed = state["object_speed"].view(-1)
        obj_ang_speed = torch.linalg.norm(state["object_angular_velocity"], dim=-1)
        force = state["force"]
        f_left, f_right = force[:, 0], force[:, 1]

        prev_obj_pos = prev_state["object_position"]
        prev_sup_pos = prev_state["support_position"]
        prev_ee_pos = prev_state["end_effector"]
        prev_tip_mid = 0.5 * (prev_state["left_tip"] + prev_state["right_tip"])
        prev_grasp_target = prev_state["grasp_target"]

        tip_mid = 0.5 * (left_tip + right_tip)
        rel_xy = torch.linalg.norm(obj_pos[:, :2] - sup_pos[:, :2], dim=-1)
        prev_rel_xy = torch.linalg.norm(prev_obj_pos[:, :2] - prev_sup_pos[:, :2], dim=-1)
        rel_z = obj_pos[:, 2] - sup_pos[:, 2]
        prev_rel_z = prev_obj_pos[:, 2] - prev_sup_pos[:, 2]
        sep_z = cfg.stack_center_separation_m
        align_z = cfg.align_height_m
        trans_act_sq = torch.sum(full_action[:, :3] ** 2, dim=-1)

        name = self.action_name
        if name == "REACH":
            tip_xy = torch.linalg.norm(tip_mid[:, :2] - grasp_target[:, :2], dim=-1)
            prev_tip_xy = torch.linalg.norm(prev_tip_mid[:, :2] - prev_grasp_target[:, :2], dim=-1)

            # 1) Continuous Funnel Approach Corridor: stay ~6cm above when XY is far, descend smoothly once over cube
            funnel_lift = 0.060 * torch.clamp((tip_xy - 0.015) / 0.060, 0.0, 1.0)
            prev_funnel_lift = 0.060 * torch.clamp((prev_tip_xy - 0.015) / 0.060, 0.0, 1.0)
            funnel_z_err = (tip_mid[:, 2] - (grasp_target[:, 2] + cfg.pregrasp_tip_height_m + funnel_lift)).abs()
            prev_funnel_z_err = (
                prev_tip_mid[:, 2] - (prev_grasp_target[:, 2] + cfg.pregrasp_tip_height_m + prev_funnel_lift)
            ).abs()
            true_dz_err = (tip_mid[:, 2] - grasp_target[:, 2] - cfg.pregrasp_tip_height_m).abs()

            # 2) Potential-based progress along the safe funnel trajectory (zero reward when hovering)
            progress = torch.clamp(25.0 * (prev_tip_xy - tip_xy), -0.6, 0.6) + torch.clamp(
                20.0 * (prev_funnel_z_err - funnel_z_err), -0.4, 0.4
            )

            # 3) Bounded coarse-to-fine precision + Yaw alignment with cube faces
            xy_fine = 0.15 / (1.0 + 40.0 * tip_xy)
            xy_gate = torch.exp(-30.0 * tip_xy)
            z_fine = 0.20 * xy_gate / (1.0 + 120.0 * true_dz_err)
            yaw_align = self._yaw_alignment_with_cube(left_tip, right_tip, obj_quat)
            yaw_bonus = 0.10 * xy_gate * yaw_align

            # 4) Near-target braking (prevents overshooting the 12mm x 3mm box during 3-step hold)
            near_box = ((tip_xy < 0.025) & (true_dz_err < 0.020)).float()
            brake_pen = -0.20 * near_box * trans_act_sq

            # 5) Real-world safety: keep gripper open, do not bump/displace cube_2
            gripper_pen = -0.15 * (1.0 - gripper_open)
            obj_disp = torch.linalg.norm(obj_pos - self.initial_obj_pos, dim=-1)
            knock_pen = -3.0 * torch.clamp(obj_disp - 0.004, min=0.0) - 0.5 * obj_speed
            dense = progress + xy_fine + z_fine + yaw_bonus + brake_pen + gripper_pen + knock_pen

        elif name == "GRASP":
            tip_dist = torch.linalg.norm(tip_mid - grasp_target, dim=-1)
            prev_tip_dist = torch.linalg.norm(prev_tip_mid - prev_grasp_target, dim=-1)
            d_left = torch.linalg.norm(left_tip - grasp_target, dim=-1)
            d_right = torch.linalg.norm(right_tip - grasp_target, dim=-1)

            progress = torch.clamp(25.0 * (prev_tip_dist - tip_dist), -0.6, 0.6)
            fine = 0.15 / (1.0 + 50.0 * tip_dist)
            # Bilateral contact: reward BOTH fingers pressing evenly, penalize single-finger pushing
            min_f = torch.minimum(f_left, f_right)
            f_imbalance = (f_left - f_right).abs()
            bilateral_contact = 0.30 * torch.clamp(min_f / 4.0, 0.0, 1.0) - 0.15 * torch.clamp(f_imbalance / 5.0, 0.0, 1.0)
            sym_pen = -2.0 * (d_left - d_right).abs()
            obj_disp = torch.linalg.norm(obj_pos[:, :2] - self.initial_obj_pos[:, :2], dim=-1)
            push_pen = -3.0 * torch.clamp(obj_disp - 0.005, min=0.0)
            dense = progress + fine + bilateral_contact + sym_pen + push_pen + 0.4 * phys_grasp

        elif name == "LIFT":
            lift_h = obj_pos[:, 2] - self.lift_reference_z
            prev_lift_h = prev_obj_pos[:, 2] - self.lift_reference_z
            progress = torch.clamp(35.0 * (lift_h - prev_lift_h), -0.6, 0.6) * phys_grasp
            lift_fine = 0.25 * torch.clamp(lift_h / cfg.lift_height_m, 0.0, 1.0) * phys_grasp
            # Keep lift vertical & steady without swinging the cube
            xy_drift = torch.linalg.norm(obj_pos[:, :2] - self.initial_obj_pos[:, :2], dim=-1)
            steady_pen = -1.0 * xy_drift - 0.2 * obj_ang_speed
            dense = progress + lift_fine + steady_pen

        elif name == "TRANSPORT":
            progress = torch.clamp(20.0 * (prev_rel_xy - rel_xy), -0.6, 0.6) * phys_grasp
            xy_fine = 0.20 / (1.0 + 15.0 * rel_xy) * phys_grasp
            # Maintain safe clearance above support cube during transit
            clearance_pen = -0.40 * torch.clamp(align_z - rel_z, min=0.0) * 10.0
            # Brake gently only as we enter the target zone
            near_gate = (rel_xy < cfg.transport_xy_m * 1.6).float()
            brake_r = near_gate * (0.15 * torch.exp(-8.0 * obj_speed) - 0.15 * trans_act_sq) * phys_grasp
            sway_pen = -0.15 * obj_ang_speed
            dense = progress + xy_fine + clearance_pen + brake_r + sway_pen

        elif name == "ALIGN":
            z_err = (rel_z - align_z).abs()
            prev_z_err = (prev_rel_z - align_z).abs()
            progress = (
                torch.clamp(30.0 * (prev_rel_xy - rel_xy), -0.6, 0.6)
                + torch.clamp(25.0 * (prev_z_err - z_err), -0.6, 0.6)
            ) * phys_grasp
            xy_fine = 0.15 / (1.0 + 60.0 * rel_xy) * phys_grasp
            z_fine = 0.15 / (1.0 + 60.0 * z_err) * phys_grasp
            near_gate = ((rel_xy < cfg.align_xy_m * 2.0) & (z_err < cfg.align_height_tolerance_m * 1.5)).float()
            brake_r = near_gate * (0.15 * torch.exp(-10.0 * obj_speed) - 0.20 * trans_act_sq) * phys_grasp
            dense = progress + xy_fine + z_fine + brake_r

        elif name == "DESCEND":
            z_err = (rel_z - sep_z).abs()
            prev_z_err = (prev_rel_z - sep_z).abs()
            progress = (
                torch.clamp(30.0 * (prev_rel_xy - rel_xy), -0.6, 0.6)
                + torch.clamp(35.0 * (prev_z_err - z_err), -0.6, 0.6)
            ) * phys_grasp
            xy_fine = 0.15 / (1.0 + 80.0 * rel_xy) * phys_grasp
            z_fine = 0.20 / (1.0 + 100.0 * z_err) * phys_grasp
            # Soft touchdown: penalize fast downward slam near contact height
            near_contact = (z_err < 0.015).float()
            soft_touch = near_contact * (0.15 * torch.exp(-12.0 * obj_speed) - 0.25 * trans_act_sq) * phys_grasp
            dense = progress + xy_fine + z_fine + soft_touch

        elif name == "RELEASE_STABILIZE":
            z_err = (rel_z - sep_z).abs()
            xy_fine = 0.15 / (1.0 + 40.0 * rel_xy)
            z_fine = 0.15 / (1.0 + 60.0 * z_err)
            open_bonus = 0.25 * gripper_open
            # Strong stillness requirement so opening fingers does not tip cube_2
            disturb_pen = -1.5 * obj_speed - 0.3 * obj_ang_speed
            dense = open_bonus + xy_fine + z_fine + disturb_pen

        elif name == "RETREAT":
            ee_dist = torch.linalg.norm(ee_pos - obj_pos, dim=-1)
            prev_ee_dist = torch.linalg.norm(prev_ee_pos - prev_obj_pos, dim=-1)
            ee_dz = ee_pos[:, 2] - obj_pos[:, 2]
            prev_ee_dz = prev_ee_pos[:, 2] - prev_obj_pos[:, 2]
            # Vertical-first retreat: prioritize lifting straight up before moving sideways to avoid clipping cube_2
            progress = torch.clamp(25.0 * (ee_dz - prev_ee_dz), -0.6, 0.6) + torch.clamp(
                15.0 * (ee_dist - prev_ee_dist), -0.4, 0.4
            )
            fine = 0.20 * torch.clamp(ee_dz / cfg.retreat_height_m, 0.0, 1.0) + 0.15 * torch.clamp(
                ee_dist / cfg.retreat_distance_m, 0.0, 1.0
            )
            dense = progress + fine - 1.5 * obj_speed - 0.15 * (1.0 - gripper_open)
        else:
            dense = torch.zeros(self.num_envs, device=self.device)

        # Global anti-stalling & motor-friendly regularization
        time_penalty = -0.05
        action_rate_penalty = -0.02 * torch.sum((full_action - self.prev_action) ** 2, dim=-1)
        action_mag_penalty = -0.005 * torch.sum(full_action ** 2, dim=-1)
        ready_bonus = 1.5 * ready.float()
        success_bonus = 30.0 * succeeded.float()
        fail_penalty = -15.0 * failed.float()
        timeout_penalty = -5.0 * (timed_out & (~succeeded) & (~failed)).float()

        return (
            dense
            + time_penalty
            + action_rate_penalty
            + action_mag_penalty
            + ready_bonus
            + success_bonus
            + fail_penalty
            + timeout_penalty
        )

    def step(
        self, full_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        prev_state = self.last_state
        isaac_action = self.controller.to_isaac_action(
            self.action_name, full_action, state=prev_state
        )
        self.env.step(isaac_action)

        self.step_count += 1
        state = self.state_reader.read_state()
        ready, failed = self._compute_ready_and_failure(state)

        self.stable_count = torch.where(
            ready & (~failed),
            self.stable_count + 1,
            torch.zeros_like(self.stable_count),
        )
        succeeded = self.stable_count >= self.config.stable_steps
        timed_out = self.step_count >= self.max_steps
        done = succeeded | failed | timed_out

        reward = self._compute_reward(
            prev_state if prev_state is not None else state,
            state,
            full_action,
            ready,
            succeeded,
            failed,
            timed_out,
        )
        self.prev_action.copy_(full_action)

        # Capture successful states BEFORE resetting done environments
        info = {
            "succeeded": succeeded.clone(),
            "failed": failed.clone(),
            "timed_out": timed_out.clone(),
            "done": done.clone(),
        }

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self.reset_envs(done_ids)
            state = self.state_reader.read_state()

        self.last_state = state
        next_obs = self._build_obs(state)
        return next_obs, reward, done, info


# ---------------------------------------------------------------------------
# Pure-PyTorch Vectorized PPO Trainer
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig:
    rollout_steps: int = 32
    ppo_epochs: int = 5
    mini_batches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    lr: float = 3.0e-4
    max_grad_norm: float = 1.0
    bound_reg_coef: float = 0.05


def train_single_stage(
    env,
    action_name: str,
    action_binding: dict[str, Any],
    device: torch.device,
    output_weight_path: Path,
    snapshot_buffer: SnapshotBuffer | None,
    num_updates: int,
    ppo_cfg: PPOConfig,
    tol_start_scale: float = 3.0,
) -> Path:
    """Train one action stage from scratch with PPO and save pure Actor state_dict."""
    obs_dim = int(action_binding["observation_dim"])
    network_cls = resolve_symbol(action_binding["network"])
    actor_net = network_cls()

    model = StageActorCritic(
        action_name=action_name,
        actor_net=actor_net,
        obs_dim=obs_dim,
        init_log_std=DEFAULT_INIT_LOG_STD.get(action_name, -0.7),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.lr, eps=1e-5)
    stage_env = StageRLEnv(
        env=env,
        action_name=action_name,
        device=device,
        snapshot_buffer=snapshot_buffer,
    )
    stage_env.tol_scale = max(1.0, float(tol_start_scale))

    num_envs = stage_env.num_envs
    T = ppo_cfg.rollout_steps
    active_dim = model.active_dim

    obs_buf = torch.zeros((T, num_envs, obs_dim), device=device)
    act_buf = torch.zeros((T, num_envs, active_dim), device=device)
    logp_buf = torch.zeros((T, num_envs), device=device)
    rew_buf = torch.zeros((T, num_envs), device=device)
    done_buf = torch.zeros((T, num_envs), device=device)
    val_buf = torch.zeros((T, num_envs), device=device)

    obs = stage_env.reset_all()
    best_success_rate = -1.0
    output_weight_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for update in range(1, num_updates + 1):
        # Cosine learning rate decay
        frac = 1.0 - (update - 1) / max(1, num_updates)
        lr_now = ppo_cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (1.0 - frac))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ep_success = 0
        ep_total = 0

        # 1. Rollout collection
        model.eval()
        for t in range(T):
            obs_buf[t] = obs
            raw_act, full_act, logp, val = model.act(obs, deterministic=False)
            next_obs, reward, done, info = stage_env.step(full_act)

            act_buf[t] = raw_act
            logp_buf[t] = logp
            rew_buf[t] = reward
            done_buf[t] = done.float()
            val_buf[t] = val

            ep_success += int(info["succeeded"].sum().item())
            ep_total += int(info["done"].sum().item())
            obs = next_obs

        # 2. GAE advantage estimation
        with torch.no_grad():
            last_val = model.value(obs)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(T)):
                next_non_terminal = 1.0 - done_buf[t]
                next_values = last_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + ppo_cfg.gamma * next_values * next_non_terminal - val_buf[t]
                last_gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * next_non_terminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        # Flatten batch
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, active_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_val = val_buf.reshape(-1)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # 3. PPO optimization epochs
        model.train()
        batch_size = b_obs.shape[0]
        mini_batch_size = max(1, batch_size // ppo_cfg.mini_batches)
        for _ in range(ppo_cfg.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mini_batch_size):
                mb_idx = perm[start : start + mini_batch_size]
                new_logp, entropy, new_val, mean = model.evaluate(b_obs[mb_idx], b_act[mb_idx])

                ratio = torch.exp(new_logp - b_logp[mb_idx])
                surr1 = ratio * b_adv[mb_idx]
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_eps, 1.0 + ppo_cfg.clip_eps) * b_adv[mb_idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                # Clipped value loss
                val_clipped = b_val[mb_idx] + torch.clamp(
                    new_val - b_val[mb_idx], -ppo_cfg.clip_eps, ppo_cfg.clip_eps
                )
                val_loss = 0.5 * torch.max(
                    (new_val - b_ret[mb_idx]) ** 2,
                    (val_clipped - b_ret[mb_idx]) ** 2,
                ).mean()

                entropy_loss = -entropy.mean()

                # Keep unbounded SkillMLP mean outputs near [-1, 1]
                bound_reg = torch.tensor(0.0, device=device)
                if action_name in UNBOUNDED_MEAN_ACTIONS:
                    excess = torch.relu(mean.abs() - 1.0)
                    bound_reg = (excess ** 2).mean()

                loss = (
                    policy_loss
                    + ppo_cfg.value_coef * val_loss
                    + ppo_cfg.entropy_coef * entropy_loss
                    + ppo_cfg.bound_reg_coef * bound_reg
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg.max_grad_norm)
                optimizer.step()

        # Logging, best checkpoint saving & adaptive tolerance curriculum annealing
        success_rate = ep_success / ep_total if ep_total > 0 else 0.0
        mean_rew = rew_buf.mean().item()
        if success_rate >= best_success_rate and (ep_total >= 10 or update == num_updates):
            best_success_rate = success_rate
            torch.save(model.actor_net.state_dict(), output_weight_path)

        if stage_env.tol_scale > 1.0 and ep_total >= 16 and success_rate >= 0.65:
            prev_scale = stage_env.tol_scale
            next_scale = round(prev_scale * 0.8, 3)
            stage_env.tol_scale = 1.0 if next_scale <= 1.08 else next_scale
            best_success_rate = -1.0
            print(
                f"[{action_name}] Curriculum tightened tolerance: {prev_scale:.2f}x -> {stage_env.tol_scale:.2f}x "
                f"(at upd {update}, succ={success_rate*100:.1f}%)",
                flush=True,
            )

        if update == 1 or update % 20 == 0 or update == num_updates:
            elapsed = time.time() - start_time
            std_val = torch.exp(model.log_std).mean().item()
            print(
                f"[{action_name}] upd {update:4d}/{num_updates} | tol={stage_env.tol_scale:.2f}x | "
                f"rew={mean_rew:+.3f} | succ={success_rate*100:5.1f}% ({ep_success}/{ep_total}) | "
                f"std={std_val:.3f} | lr={lr_now:.2e} | {elapsed:.1f}s",
                flush=True,
            )

    if not output_weight_path.exists():
        torch.save(model.actor_net.state_dict(), output_weight_path)

    print(
        f"[{action_name}] Training finished. Best success rate={best_success_rate*100:.1f}%, "
        f"saved weight -> {output_weight_path}",
        flush=True,
    )
    return output_weight_path


@torch.no_grad()
def collect_stage_snapshots(
    env,
    action_name: str,
    action_binding: dict[str, Any],
    weight_path: Path,
    device: torch.device,
    snapshot_in: SnapshotBuffer | None,
    snapshot_out_path: Path,
    target_count: int = 4096,
    max_rollout_steps: int = 1200,
) -> Path:
    """Roll out a trained stage deterministically and save successful terminal states."""
    obs_dim = int(action_binding["observation_dim"])
    network_cls = resolve_symbol(action_binding["network"])
    actor_net = network_cls()
    actor_net.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)

    model = StageActorCritic(action_name=action_name, actor_net=actor_net, obs_dim=obs_dim).to(device)
    model.eval()

    stage_env = StageRLEnv(
        env=env,
        action_name=action_name,
        device=device,
        snapshot_buffer=snapshot_in,
    )
    obs = stage_env.reset_all()

    collected: dict[str, list[torch.Tensor]] = {
        "joint_pos": [],
        "joint_vel": [],
        "cube_1_state": [],
        "cube_2_state": [],
        "prev_action": [],
    }
    total_saved = 0

    for _ in range(max_rollout_steps):
        _, full_act, _, _ = model.act(obs, deterministic=True)

        # Manually step so we capture the exact pre-reset terminal state on success
        isaac_action = stage_env.controller.to_isaac_action(
            action_name, full_act, state=stage_env.last_state
        )
        stage_env.env.step(isaac_action)
        stage_env.step_count += 1
        state = stage_env.state_reader.read_state()
        ready, failed = stage_env._compute_ready_and_failure(state)

        stage_env.stable_count = torch.where(
            ready & (~failed),
            stage_env.stable_count + 1,
            torch.zeros_like(stage_env.stable_count),
        )
        succeeded = stage_env.stable_count >= stage_env.config.stable_steps
        timed_out = stage_env.step_count >= stage_env.max_steps
        done = succeeded | failed | timed_out
        stage_env.prev_action.copy_(full_act)

        succ_ids = torch.nonzero(succeeded, as_tuple=False).squeeze(-1)
        if succ_ids.numel() > 0:
            snap = capture_sim_state(stage_env.env, succ_ids, stage_env.prev_action)
            for k in collected:
                collected[k].append(snap[k])
            total_saved += int(succ_ids.numel())

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            stage_env.reset_envs(done_ids)
            state = stage_env.state_reader.read_state()
        stage_env.last_state = state
        obs = stage_env._build_obs(state)

        if total_saved >= target_count:
            break

    if total_saved == 0:
        raise RuntimeError(
            f"Stage {action_name} produced 0 successful snapshots. "
            f"Increase --updates or tune reward weights before chaining to the next stage."
        )

    merged = {k: torch.cat(v, dim=0)[:target_count] for k, v in collected.items()}
    snapshot_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, snapshot_out_path)
    print(
        f"[{action_name}] Collected {merged['joint_pos'].shape[0]} snapshots -> {snapshot_out_path}",
        flush=True,
    )
    return snapshot_out_path


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train stage_vla_refactored 8-stage Franka action policies from scratch using PPO."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="ALL",
        choices=("ALL",) + STAGE_SEQUENCE,
        help="Stage to train, or ALL to train all 8 stages sequentially.",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="Optional Isaac Lab task ID override (auto-detects IsaacContrib-Stack-Cube-Franka-IK-Rel-v0 on 3.0).",
    )
    parser.add_argument("--num-envs", type=int, default=32, help="Number of parallel IsaacLab envs (32~64 recommended for 16GB RAM/VRAM).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch/IsaacLab device.")
    parser.add_argument("--seed", type=int, default=61081, help="Random seed.")
    parser.add_argument("--updates", type=int, default=0, help="Override PPO updates per stage (0 = default).")
    parser.add_argument("--rollout-steps", type=int, default=64, help="Steps per env per PPO update.")
    parser.add_argument("--lr", type=float, default=3.0e-4, help="Initial PPO learning rate.")
    parser.add_argument("--tol-start-scale", type=float, default=3.0, help="Initial tolerance curriculum multiplier (anneals down to 1.0x; set 1.0 to disable).")
    parser.add_argument("--snapshot-count", type=int, default=1024, help="Snapshots collected between stages.")
    parser.add_argument(
        "--snapshot-in",
        type=str,
        default=None,
        help="Optional initial snapshot .pt path when training a single stage >= GRASP.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/rl_from_scratch",
        help="Directory for trained weights and stage snapshots.",
    )
    parser.add_argument(
        "--deploy-to-repo",
        action="store_true",
        help="Copy trained weights to action/franka/weight/ and update manifest.json.",
    )
    parser.add_argument("--headless", action="store_true", help="Run IsaacLab headless (recommended).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Launch IsaacLab App before importing simulation/task modules
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    try:
        from action.action_list import ACTION_LIST

        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        output_dir = Path(args.output_dir)
        weights_dir = output_dir / "weights"
        snapshots_dir = output_dir / "snapshots"

        env = create_vectorized_two_cube_env(
            num_envs=args.num_envs,
            device=args.device,
            seed=args.seed,
            task_id=args.task_id,
        )
        ppo_cfg = PPOConfig(rollout_steps=args.rollout_steps, lr=args.lr)

        stages_to_run = STAGE_SEQUENCE if args.stage == "ALL" else (args.stage,)
        current_snapshot: SnapshotBuffer | None = (
            SnapshotBuffer.load(Path(args.snapshot_in), device=device) if args.snapshot_in else None
        )

        for idx, stage_name in enumerate(stages_to_run):
            binding = ACTION_LIST[stage_name]
            stage_updates = args.updates if args.updates > 0 else DEFAULT_UPDATES_PER_STAGE[stage_name]
            weight_out = weights_dir / Path(binding["weight"]).name

            print(f"\n=== Starting RL Training From Scratch: {stage_name} ({stage_updates} updates) ===", flush=True)
            trained_path = train_single_stage(
                env=env,
                action_name=stage_name,
                action_binding=binding,
                device=device,
                output_weight_path=weight_out,
                snapshot_buffer=current_snapshot,
                num_updates=stage_updates,
                ppo_cfg=ppo_cfg,
                tol_start_scale=args.tol_start_scale,
            )

            if args.deploy_to_repo:
                deployed = deploy_weight_and_update_manifest(repo_root, stage_name, trained_path, binding)
                print(f"[{stage_name}] Deployed weight & updated manifest -> {deployed}", flush=True)

            # Collect snapshots for the next stage if running sequentially
            has_next_stage = (idx + 1 < len(stages_to_run)) or (
                args.stage != "ALL" and stage_name != STAGE_SEQUENCE[-1]
            )
            if has_next_stage:
                snap_out = snapshots_dir / f"{stage_name}.pt"
                collect_stage_snapshots(
                    env=env,
                    action_name=stage_name,
                    action_binding=binding,
                    weight_path=trained_path,
                    device=device,
                    snapshot_in=current_snapshot,
                    snapshot_out_path=snap_out,
                    target_count=args.snapshot_count,
                )
                current_snapshot = SnapshotBuffer.load(snap_out, device=device)

        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()