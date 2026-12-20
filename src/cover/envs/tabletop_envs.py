"""Five MuJoCo continuous-control tabletop scenarios for CoVeR + HiL-SERL evaluation."""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from gym_hil import GymRenderingSpec
from gym_hil.controllers import opspace
from gym_hil.mujoco_gym_env import MujocoGymEnv

from cover.envs.panda_usb_insertion import PandaUSBInsertionEnv
from cover.paths import ASSETS_DIR
from cover import usb_rollouts
from cover.usb_rollouts import camera_clip_frame

# Keep existing imports from cover.envs and tabletop_envs working.
CAL_SEEDS = usb_rollouts.CAL_SEEDS
EVAL_SEEDS = usb_rollouts.EVAL_SEEDS
TRAIN_SEEDS = usb_rollouts.TRAIN_SEEDS

_HOME = np.array([0.0, 0.195, 0.0, -2.43, 0.0, 2.625, np.pi / 4], dtype=np.float64)
_CARTESIAN_MIN = np.array([0.34, -0.20, 0.018], dtype=np.float64)
_CARTESIAN_MAX = np.array([0.62, 0.20, 0.220], dtype=np.float64)
_STEP_SCALE = 0.022  # meters per step at action=+-1.0


class _TabletopBaseEnv(MujocoGymEnv):
    """Fast 20 Hz operational-space Franka tabletop environment (fixed standard lighting)."""

    def __init__(self, xml_name: str, render_spec: GymRenderingSpec):
        super().__init__(
            ASSETS_DIR / xml_name,
            control_dt=0.05,
            physics_dt=0.002,
            render_spec=render_spec,
        )
        self.model.vis.quality.offsamples = 0
        self._arm_dofs = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self._arm_controls = np.array([self.model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._gripper = self.model.actuator("fingers_actuator").id
        self._pinch = self.model.site("pinch").id

        self.data.qpos[self._arm_dofs] = _HOME
        mujoco.mj_forward(self.model, self.data)
        self._down_rot = self.data.site_xmat[self._pinch].reshape(3, 3).copy()
        self._target_pos = self.data.site_xpos[self._pinch].copy()
        self._gripper_cmd = 0.0

    def _reset_arm(self, start_xy: tuple[float, float] = (0.48, 0.0), start_z: float = 0.14, gripper: float = 0.0):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm_dofs] = _HOME
        self._gripper_cmd = float(np.clip(gripper, 0.0, 255.0))
        self.data.ctrl[self._gripper] = self._gripper_cmd
        mujoco.mj_forward(self.model, self.data)
        self._target_pos = np.array([start_xy[0], start_xy[1], start_z], dtype=np.float64)
        # Settle arm cleanly onto initial hover pose
        for _ in range(12):
            self.data.ctrl[self._arm_controls] = opspace(
                model=self.model,
                data=self.data,
                site_id=self._pinch,
                dof_ids=self._arm_dofs,
                pos=self._target_pos,
                ori=self._down_rot,
                joint=_HOME,
                pos_gains=(900.0, 900.0, 900.0),
                ori_gains=(400.0, 400.0, 400.0),
                gravity_comp=True,
            )
            self.data.ctrl[self._gripper] = self._gripper_cmd
            mujoco.mj_step(self.model, self.data, nstep=5)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _reset_arm_holding(self, body_joint: str, start_xy: tuple[float, float], start_z: float = 0.105):
        """Reset arm open at start_z, place cube between fingers, and close gripper with real friction."""
        self._reset_arm(start_xy, start_z, gripper=0.0)
        self._gripper_cmd = 240.0
        for step_idx in range(10):
            if step_idx < 5:
                pinch_pos = self.data.site_xpos[self._pinch].copy()
                self.data.joint(body_joint).qpos[:3] = pinch_pos
                self.data.joint(body_joint).qpos[3:] = (1, 0, 0, 0)
                j_dof = self.model.joint(body_joint).dofadr[0]
                self.data.qvel[j_dof : j_dof + 6] = 0.0
            self.data.ctrl[self._arm_controls] = opspace(
                model=self.model,
                data=self.data,
                site_id=self._pinch,
                dof_ids=self._arm_dofs,
                pos=self._target_pos,
                ori=self._down_rot,
                joint=_HOME,
                pos_gains=(900.0, 900.0, 900.0),
                ori_gains=(400.0, 400.0, 400.0),
                gravity_comp=True,
            )
            self.data.ctrl[self._gripper] = self._gripper_cmd
            mujoco.mj_step(self.model, self.data, nstep=5)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _drive_step(self, dpos: np.ndarray, grasp_cmd: float | None):
        self._target_pos = np.clip(self._target_pos + np.clip(dpos, -1.0, 1.0) * _STEP_SCALE, _CARTESIAN_MIN, _CARTESIAN_MAX)
        if grasp_cmd is not None:
            if grasp_cmd > 0.2:
                self._gripper_cmd = 240.0
            elif grasp_cmd < -0.2:
                self._gripper_cmd = 0.0
        for _ in range(5):
            self.data.ctrl[self._arm_controls] = opspace(
                model=self.model,
                data=self.data,
                site_id=self._pinch,
                dof_ids=self._arm_dofs,
                pos=self._target_pos,
                ori=self._down_rot,
                joint=_HOME,
                pos_gains=(900.0, 900.0, 900.0),
                ori_gains=(400.0, 400.0, 400.0),
                gravity_comp=True,
            )
            self.data.ctrl[self._gripper] = self._gripper_cmd
            mujoco.mj_step(self.model, self.data, nstep=5)
        mujoco.mj_forward(self.model, self.data)

    def _camera(self, name: str) -> np.ndarray:
        if self._viewer is None:
            self._viewer = mujoco.Renderer(self.model, self._render_specs.height, self._render_specs.width)
        self._viewer.update_scene(self.data, camera=name)
        return self._viewer.render()

    def render_views(self) -> dict[str, np.ndarray]:
        return {name: self._camera(name) for name in ("front", "side")}

    def render(self) -> np.ndarray:
        return self._camera("front")


class PandaPickCubeTaskEnv(_TabletopBaseEnv):
    """Pick up a purple cube and lift it >= 8 cm above the tabletop."""

    def __init__(self, render_spec: GymRenderingSpec = GymRenderingSpec(height=128, width=128)):
        super().__init__("tabletop_pick.xml", render_spec)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32)
        self._z_init = 0.02

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._reset_arm((0.48, 0.0), 0.14, gripper=0.0)
        bx_lo, bx_hi = options.get("bx_range", (0.44, 0.52)) if options else (0.44, 0.52)
        by_lo, by_hi = options.get("by_range", (-0.05, 0.05)) if options else (-0.05, 0.05)
        bx = float(self.np_random.uniform(bx_lo, bx_hi))
        by = float(self.np_random.uniform(by_lo, by_hi))
        self.data.joint("block").qpos[:3] = (bx, by, 0.02)
        self.data.joint("block").qpos[3:] = (1, 0, 0, 0)
        mujoco.mj_forward(self.model, self.data)
        self._z_init = float(self.data.sensor("block_pos").data[2])
        return self._obs(), self.metrics()

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        self._drive_step(a[:3], float(a[3]))
        info = self.metrics()
        return self._obs(), float(info["is_success"]), False, False, info

    def _obs(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        qvel = np.clip(self.data.qvel[self._arm_dofs], -2.0, 2.0)
        return np.r_[(blk - tcp) * 10.0, tcp * 5.0, qvel, self._gripper_cmd / 255.0, (blk[2] - self._z_init) * 10.0].astype(np.float32)

    def metrics(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        dist = float(np.linalg.norm(blk - tcp))
        lift = float(blk[2] - self._z_init)
        succ = bool(lift >= 0.080 and dist < 0.055)
        return {
            "is_success": succ,
            "tcp": tcp.copy(),
            "block": blk.copy(),
            "lift_m": lift,
            "dist_m": dist,
            "gripper": self._gripper_cmd,
            "target_pos": self._target_pos.copy(),
        }


class PandaPushCubeTaskEnv(_TabletopBaseEnv):
    """Push a red cube across the tabletop onto a green target pad."""

    def __init__(self, render_spec: GymRenderingSpec = GymRenderingSpec(height=128, width=128)):
        super().__init__("tabletop_push.xml", render_spec)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32)
        self._pad_id = self.model.body("goal_pad").mocapid[0]

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._reset_arm((0.40, 0.0), 0.08, gripper=240.0)
        bx = float(self.np_random.uniform(0.41, 0.49))
        by = float(self.np_random.uniform(-0.08, 0.08))
        dx = float(self.np_random.uniform(0.06, 0.10))
        dy = float(self.np_random.uniform(-0.06, 0.06))
        gx = float(np.clip(bx + dx, 0.48, 0.59))
        gy = float(np.clip(by + dy, -0.14, 0.14))
        self.data.joint("block").qpos[:3] = (bx, by, 0.022)
        self.data.joint("block").qpos[3:] = (1, 0, 0, 0)
        self.data.mocap_pos[self._pad_id, :2] = (gx, gy)
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), self.metrics()

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        self._drive_step(a[:3], None)
        info = self.metrics()
        return self._obs(), float(info["is_success"]), False, False, info

    def _obs(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        goal = self.data.sensor("goal_pos").data
        qvel = np.clip(self.data.qvel[self._arm_dofs], -2.0, 2.0)
        return np.r_[(blk - tcp) * 10.0, (goal - blk) * 10.0, tcp * 5.0, qvel].astype(np.float32)

    def metrics(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        goal = self.data.sensor("goal_pos").data
        xy_dist = float(np.linalg.norm(blk[:2] - goal[:2]))
        succ = bool(xy_dist <= 0.042 and blk[2] <= 0.045)
        return {
            "is_success": succ,
            "tcp": tcp.copy(),
            "block": blk.copy(),
            "goal": goal.copy(),
            "xy_dist_m": xy_dist,
            "target_pos": self._target_pos.copy(),
        }


class PandaPlaceInBinTaskEnv(_TabletopBaseEnv):
    """Pick up a blue cube and place it inside a yellow open-top bin."""

    def __init__(self, render_spec: GymRenderingSpec = GymRenderingSpec(height=128, width=128)):
        super().__init__("tabletop_bin.xml", render_spec)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (19,), dtype=np.float32)
        self._bin_id = self.model.body("bin").mocapid[0]

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        sx_lo, sx_hi = options.get("sx_range", (0.43, 0.52)) if options else (0.43, 0.52)
        sy_lo, sy_hi = options.get("sy_range", (-0.09, -0.03)) if options else (-0.09, -0.03)
        bx_lo, bx_hi = options.get("bin_x_range", (0.43, 0.52)) if options else (0.43, 0.52)
        by_lo, by_hi = options.get("bin_y_range", (0.04, 0.10)) if options else (0.04, 0.10)
        sx = float(self.np_random.uniform(sx_lo, sx_hi))
        sy = float(self.np_random.uniform(sy_lo, sy_hi))
        bin_x = float(self.np_random.uniform(bx_lo, bx_hi))
        bin_y = float(self.np_random.uniform(by_lo, by_hi))
        self.data.mocap_pos[self._bin_id, :2] = (bin_x, bin_y)
        self._reset_arm_holding("block", (sx, sy), start_z=0.105)
        self.data.mocap_pos[self._bin_id, :2] = (bin_x, bin_y)
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), self.metrics()

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        self._drive_step(a[:3], float(a[3]))
        info = self.metrics()
        return self._obs(), float(info["is_success"]), False, False, info

    def _obs(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        bin_c = self.data.sensor("bin_pos").data
        qvel = np.clip(self.data.qvel[self._arm_dofs], -2.0, 2.0)
        return np.r_[(blk - tcp) * 10.0, (bin_c - blk) * 10.0, tcp * 5.0, qvel, self._gripper_cmd / 255.0].astype(np.float32)

    def metrics(self):
        tcp = self.data.site_xpos[self._pinch]
        blk = self.data.sensor("block_pos").data
        bin_c = self.data.sensor("bin_pos").data
        in_xy = abs(float(blk[0] - bin_c[0])) <= 0.042 and abs(float(blk[1] - bin_c[1])) <= 0.042
        released = bool(self._gripper_cmd < 100.0 or np.linalg.norm(blk - tcp) > 0.045)
        succ = bool(in_xy and blk[2] <= 0.055 and released)
        return {
            "is_success": succ,
            "tcp": tcp.copy(),
            "block": blk.copy(),
            "bin": bin_c.copy(),
            "in_xy": in_xy,
            "released": released,
            "gripper": self._gripper_cmd,
            "target_pos": self._target_pos.copy(),
        }


class PandaStackCubeTaskEnv(_TabletopBaseEnv):
    """Pick up a red cube and stack it stably on top of a blue base cube."""

    def __init__(self, render_spec: GymRenderingSpec = GymRenderingSpec(height=128, width=128)):
        super().__init__("tabletop_stack.xml", render_spec)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (19,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        sx_lo, sx_hi = options.get("sx_range", (0.43, 0.52)) if options else (0.43, 0.52)
        sy_lo, sy_hi = options.get("sy_range", (-0.08, -0.03)) if options else (-0.08, -0.03)
        bx_lo, bx_hi = options.get("bx_range", (0.43, 0.52)) if options else (0.43, 0.52)
        by_lo, by_hi = options.get("by_range", (0.04, 0.09)) if options else (0.04, 0.09)
        sx = float(self.np_random.uniform(sx_lo, sx_hi))
        sy = float(self.np_random.uniform(sy_lo, sy_hi))
        bx = float(self.np_random.uniform(bx_lo, bx_hi))
        by = float(self.np_random.uniform(by_lo, by_hi))
        self._reset_arm_holding("top_block", (sx, sy), start_z=0.105)
        self.data.joint("base_block").qpos[:3] = (bx, by, 0.022)
        self.data.joint("base_block").qpos[3:] = (1, 0, 0, 0)
        b_dof = self.model.joint("base_block").dofadr[0]
        self.data.qvel[b_dof : b_dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), self.metrics()

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        self._drive_step(a[:3], float(a[3]))
        info = self.metrics()
        return self._obs(), float(info["is_success"]), False, False, info

    def _obs(self):
        tcp = self.data.site_xpos[self._pinch]
        top_b = self.data.sensor("top_pos").data
        base_b = self.data.sensor("base_pos").data
        qvel = np.clip(self.data.qvel[self._arm_dofs], -2.0, 2.0)
        return np.r_[(top_b - tcp) * 10.0, (base_b - top_b) * 10.0, tcp * 5.0, qvel, self._gripper_cmd / 255.0].astype(np.float32)

    def metrics(self):
        tcp = self.data.site_xpos[self._pinch]
        top_b = self.data.sensor("top_pos").data
        base_b = self.data.sensor("base_pos").data
        xy_d = float(np.linalg.norm(top_b[:2] - base_b[:2]))
        dz = float(top_b[2] - base_b[2])
        released = bool(self._gripper_cmd < 100.0 or tcp[2] > top_b[2] + 0.03)
        succ = bool(xy_d <= 0.033 and 0.030 <= dz <= 0.052 and released)
        return {
            "is_success": succ,
            "tcp": tcp.copy(),
            "top": top_b.copy(),
            "base": base_b.copy(),
            "xy_dist_m": xy_d,
            "dz_m": dz,
            "released": released,
            "gripper": self._gripper_cmd,
            "target_pos": self._target_pos.copy(),
        }


TASK_SPECS = {
    "usb_insertion": {
        "env_id": "cover/PandaUSBInsertion-v0",
        "horizon": 25,
        "action_dim": 3,
        "state_dim": 14,
        "episodes": 65,
        "updates": 40,
        "target_entropy": None,
        "temp_init": 0.02,
        "discount": 0.96,
        "instruction": "insert the USB plug completely into the socket",
    },
    "pick_cube": {
        "horizon": 30,
        "action_dim": 4,
        "state_dim": 16,
        "episodes": 85,
        "updates": 40,
        "target_entropy": -8.0,
        "temp_init": 0.01,
        "discount": 0.97,
        "instruction": "pick up the purple cube and lift it high above the table",
    },
    "push_cube": {
        "horizon": 30,
        "action_dim": 3,
        "state_dim": 17,
        "episodes": 75,
        "updates": 40,
        "target_entropy": None,
        "temp_init": 0.02,
        "discount": 0.96,
        "instruction": "push the red cube onto the green target pad",
    },
    "place_in_bin": {
        "horizon": 25,
        "action_dim": 4,
        "state_dim": 18,
        "episodes": 65,
        "updates": 35,
        "target_entropy": -8.0,
        "temp_init": 0.01,
        "discount": 0.97,
        "instruction": "pick up the blue cube and place it inside the yellow box",
    },
    "stack_cube": {
        "horizon": 25,
        "action_dim": 4,
        "state_dim": 18,
        "episodes": 100,
        "updates": 45,
        "target_entropy": -8.0,
        "temp_init": 0.01,
        "discount": 0.97,
        "instruction": "pick up the red cube and stack it on top of the blue cube",
    },
}


def make_task_env(task: str, render_size: int = 128):
    spec = GymRenderingSpec(width=render_size, height=render_size)
    if task == "usb_insertion":
        env = PandaUSBInsertionEnv(render_spec=spec, image_obs=False)
        env.model.vis.quality.offsamples = 0
        if env._viewer is not None:
            env._viewer.close()
            env._viewer = None
        return gym.wrappers.TimeLimit(env, max_episode_steps=120)
    cls = {
        "pick_cube": PandaPickCubeTaskEnv,
        "push_cube": PandaPushCubeTaskEnv,
        "place_in_bin": PandaPlaceInBinTaskEnv,
        "stack_cube": PandaStackCubeTaskEnv,
    }[task]
    return cls(render_spec=spec)


def obs_vec_from_step(task: str, raw_obs, info: dict, prev_act: np.ndarray, step: int, horizon: int) -> np.ndarray:
    if task == "usb_insertion":
        sock = np.asarray(raw_obs["environment_state"], dtype=np.float32)
        ap = np.asarray(raw_obs["agent_pos"], dtype=np.float32)
        rel = (ap[-3:] - np.array([0.0, 0.0, 0.021], dtype=np.float32) - sock) * 100.0
        qvel = np.clip(ap[7:14], -2.0, 2.0)
        return np.r_[rel, qvel, prev_act, step / horizon].astype(np.float32)
    return np.r_[np.asarray(raw_obs, dtype=np.float32), step / horizon].astype(np.float32)


def expert_action(task: str, info: dict, step: int, rng: np.random.Generator) -> np.ndarray:
    """Continuous expert controller per scenario with mild exploration noise."""
    if task == "usb_insertion":
        off = info["offset_mm"]
        dep = info["depth_mm"]
        if np.linalg.norm(off) > 0.25 and dep < 1.0:
            d = np.array([-off[0], -off[1], -2.5 - dep])
        else:
            d = np.array([-off[0], -off[1], 12.5 - dep])
        return np.clip((d + rng.normal(0.0, 0.15, size=3)) / 2.0, -1.0, 1.0).astype(np.float32)

    if task == "pick_cube":
        tcp, blk, g = info["tcp"], info["block"], info["gripper"]
        xy_err = float(np.linalg.norm(blk[:2] - tcp[:2]))
        z_err = float(abs(blk[2] - tcp[2]))
        if xy_err > 0.015 and tcp[2] > 0.08:
            goal = np.array([blk[0], blk[1], 0.09])
            gr = -1.0
        elif xy_err > 0.014 or z_err > 0.014:
            if g > 100 and z_err > 0.02:
                goal = np.array([blk[0], blk[1], 0.09])
                gr = -1.0
            else:
                goal = np.array([blk[0], blk[1], 0.022])
                gr = -1.0
        elif g < 150:
            goal = np.array([blk[0], blk[1], 0.022])
            gr = 1.0
        else:
            goal = np.array([blk[0], blk[1], 0.145])
            gr = 1.0
        d = (goal - info["target_pos"]) / _STEP_SCALE + rng.normal(0.0, 0.08, size=3)
        return np.append(np.clip(d, -1.0, 1.0), gr).astype(np.float32)

    if task == "push_cube":
        tcp, blk, gpos = info["tcp"], info["block"], info["goal"]
        vec = gpos[:2] - blk[:2]
        dist = float(np.linalg.norm(vec))
        if info.get("is_success"):
            goal = np.array([tcp[0], tcp[1], 0.075])
            d = (goal - info["target_pos"]) / _STEP_SCALE + rng.normal(0.0, 0.04, size=3)
            return np.clip(d, -1.0, 1.0).astype(np.float32)
        dir_xy = vec / max(dist, 1e-6)
        behind = blk[:2] - dir_xy * 0.042
        behind_err = float(np.linalg.norm(tcp[:2] - behind))
        # Stay lifted slightly until positioned behind the block, then drop and push through goal
        align = float(np.dot((blk[:2] - tcp[:2]) / max(float(np.linalg.norm(blk[:2] - tcp[:2])), 1e-6), dir_xy))
        if tcp[2] > 0.045 and behind_err > 0.025:
            goal = np.array([behind[0], behind[1], 0.065])
        elif tcp[2] > 0.036 and align > 0.65:
            goal = np.array([behind[0], behind[1], 0.024])
        elif align < 0.45 and float(np.linalg.norm(tcp[:2] - blk[:2])) < 0.06:
            # Lift up to go around cleanly
            goal = np.array([behind[0], behind[1], 0.075])
        else:
            push_pt = blk[:2] + dir_xy * min(0.045, dist + 0.015)
            goal = np.array([push_pt[0], push_pt[1], 0.024])
        d = (goal - info["target_pos"]) / _STEP_SCALE + rng.normal(0.0, 0.08, size=3)
        return np.clip(d, -1.0, 1.0).astype(np.float32)

    # place_in_bin and stack_cube start pre-grasped: transport -> descend -> release
    tcp = info["tcp"]
    obj = info["block"] if task == "place_in_bin" else info["top"]
    dest = info["bin"] if task == "place_in_bin" else info["base"]
    g = info["gripper"]
    drop_z = 0.048 if task == "place_in_bin" else 0.068
    transit_z = 0.105

    d_xy_dest = float(np.linalg.norm(obj[:2] - dest[:2]))
    holding = bool(g > 150 and float(np.linalg.norm(obj - tcp)) < 0.040)

    if holding:
        if d_xy_dest > 0.014:
            goal = np.array([dest[0], dest[1], transit_z])
            gr = 1.0
        elif obj[2] > drop_z + 0.012:
            goal = np.array([dest[0], dest[1], drop_z])
            gr = 1.0
        else:
            goal = np.array([dest[0], dest[1], drop_z + 0.015])
            gr = -1.0
    elif info.get("is_success"):
        goal = np.array([dest[0], dest[1], transit_z])
        gr = -1.0
    elif d_xy_dest <= (0.040 if task == "place_in_bin" else 0.030) and obj[2] >= (0.008 if task == "place_in_bin" else 0.05):
        goal = np.array([tcp[0], tcp[1], transit_z])
        gr = -1.0
    else:
        grasp_z = 0.021
        if float(np.linalg.norm(obj[:2] - tcp[:2])) > 0.014:
            goal = np.array([obj[0], obj[1], 0.10])
            gr = -1.0
        elif abs(tcp[2] - grasp_z) > 0.012:
            goal = np.array([obj[0], obj[1], grasp_z])
            gr = -1.0
        else:
            goal = np.array([obj[0], obj[1], grasp_z])
            gr = 1.0

    d = (goal - info["target_pos"]) / _STEP_SCALE + rng.normal(0.0, 0.06, size=3)
    return np.append(np.clip(d, -1.0, 1.0), gr).astype(np.float32)


def two_view_frame(task: str, env_wrapper) -> np.ndarray:
    env = env_wrapper.unwrapped if hasattr(env_wrapper, "unwrapped") else env_wrapper
    return camera_clip_frame(env)
