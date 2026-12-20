"""Pre-grasped tabletop USB-A insertion with collision-based seating."""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from gym_hil.controllers import opspace
from gym_hil.mujoco_gym_env import GymRenderingSpec, MujocoGymEnv

from cover.paths import ASSETS_DIR

_HOME = np.array([0, 0.195, 0, -2.43, 0, 2.625, np.pi / 4])
_RENDER_SPEC = GymRenderingSpec(height=192, width=192, camera_id="front")
_OVERVIEW_WIDTH = 576
_OVERVIEW_HEIGHT = 384
_SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])


class PandaUSBInsertionEnv(MujocoGymEnv):
    """Actions increment the tip's two lateral targets and insertion depth by up to 2 mm.

    The arm tracks targets with operational-space torques. The plug is welded to the
    hand. Positive depth is inside the socket. Success remains observable throughout
    the episode, including after a withdrawal. Gym's TimeLimit sets the episode horizon.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, render_spec: GymRenderingSpec = _RENDER_SPEC, render_mode="rgb_array", image_obs=False):
        super().__init__(
            ASSETS_DIR / "usb_insertion.xml",
            control_dt=0.04,
            physics_dt=0.002,
            render_spec=render_spec,
        )
        self.image_obs = image_obs
        self.render_mode = render_mode
        self._overview_viewer = None
        self._overview_camera = mujoco.MjvCamera()
        self._overview_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._overview_camera.lookat[:] = (0.24, 0.0, 0.33)
        self._overview_camera.azimuth = 110
        self._overview_camera.elevation = -27
        self._overview_camera.distance = 1.20
        self._arm_dofs = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self._arm_controls = np.array([self.model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._gripper = self.model.actuator("fingers_actuator").id
        self._pinch = self.model.site("pinch").id
        self._tip = self.model.site("plug_tip").id
        self._mouth = self.model.site("socket_mouth").id
        self._socket = self.model.body("socket").mocapid[0]
        self._tip_length = self.model.site("plug_tip").pos[2]
        self._plug_geoms = {self.model.geom(n).id for n in ("plug_housing", "plug_shell")}
        self._port_geoms = {
            self.model.geom(n).id for n in ("port_left", "port_right", "port_near", "port_far", "port_backstop")
        }
        self._shell_corners = _SIGNS * self.model.geom("plug_shell").size[:2]
        self._aperture = np.array([
            self.model.geom_pos[self.model.geom("port_right").id, 0] - self.model.geom("port_right").size[0],
            self.model.geom_pos[self.model.geom("port_far").id, 1] - self.model.geom("port_far").size[1],
        ])
        self._backstop = self.model.geom("port_backstop").pos[2] - self.model.geom("port_backstop").size[2]
        self._target_mm = np.zeros(3)
        self.action_space = spaces.Box(-1, 1, (3,), dtype=np.float32)
        obs = {"agent_pos": spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32)}
        if image_obs:
            img = spaces.Box(0, 255, (render_spec.height, render_spec.width, 3), np.uint8)
            obs["pixels"] = spaces.Dict({"front": img, "side": img})
        else:
            obs["environment_state"] = spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm_dofs] = _HOME
        mujoco.mj_forward(self.model, self.data)
        plug = self.data.joint("plug_free").qpos
        plug[:3] = self.data.site_xpos[self._pinch]
        plug[3:] = self.data.body("base").xquat
        # The same hand posture starts all episodes; translate the fixture under it.
        if options and ("jitter_x_range" in options or "jitter_y_range" in options):
            xr = options.get("jitter_x_range", (-0.004, 0.004))
            yr = options.get("jitter_y_range", (-0.004, 0.004))
            jitter_xy = np.array(
                [float(self.np_random.uniform(*xr)), float(self.np_random.uniform(*yr))],
                dtype=np.float64,
            )
        else:
            jitter_xy = self.np_random.uniform(-.004, .004, size=2)
        self.data.mocap_pos[self._socket, :2] = plug[:2] + jitter_xy
        self.data.ctrl[self._gripper] = 230
        mujoco.mj_forward(self.model, self.data)
        mouth = self.data.site_xpos[self._mouth]
        rotation = self.data.site_xmat[self._mouth].reshape(3, 3)
        self._target_mm = 1000 * (rotation.T @ (self.data.site_xpos[self._tip] - mouth))
        return self._observation(), self.metrics()

    def drive_to(self, offset_mm, depth_mm):
        """Advance one 40 ms control tick toward an absolute socket-relative target."""
        target = np.array([*offset_mm, depth_mm], dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("Specify two finite lateral offsets and a finite depth in millimeters.")
        self._target_mm = np.clip(target, [-35, -35, -30], [35, 35, 18])
        rotation = self.data.site_xmat[self._mouth].reshape(3, 3)
        tip_target = self.data.site_xpos[self._mouth] + rotation @ (self._target_mm / 1000)
        pinch_target = tip_target - rotation[:, 2] * self._tip_length
        for _ in range(4):
            self.data.ctrl[self._arm_controls] = opspace(
                model=self.model, data=self.data, site_id=self._pinch, dof_ids=self._arm_dofs,
                pos=pinch_target, ori=rotation, joint=_HOME, pos_gains=(900., 900., 900.),
                ori_gains=(400., 400., 400.), gravity_comp=True,
            )
            mujoco.mj_step(self.model, self.data, nstep=5)
        mujoco.mj_forward(self.model, self.data)
        info = self.metrics()
        return self._observation(), float(info["is_success"]), False, False, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,):
            raise ValueError("USB insertion actions have three components.")
        target = self._target_mm + 2 * np.clip(action, -1, 1)
        return self.drive_to(target[:2], target[2])

    def metrics(self):
        """Measure tip depth and aperture containment from the simulated plug and socket sites."""
        mouth = self.data.site_xpos[self._mouth]
        socket_rot = self.data.site_xmat[self._mouth].reshape(3, 3)
        tip = socket_rot.T @ (self.data.site_xpos[self._tip] - mouth)
        plug_rot = socket_rot.T @ self.data.site_xmat[self._tip].reshape(3, 3)
        # Check all four longitudinal edges at both the tip and the port entrance.
        # This rejects a rotated shell corner striking the rim despite a centered tip.
        tip_corners = tip + self._shell_corners @ plug_rot[:, :2].T
        axis = plug_rot[:, 2]
        aligned = False
        if axis[2] > 0.99:
            mouth_corners = tip_corners - tip_corners[:, 2:3] * axis / axis[2]
            cross_sections = np.concatenate((tip_corners[:, :2], mouth_corners[:, :2]))
            aligned = bool(np.all(np.abs(cross_sections) <= self._aperture + .00015))
        depth_mm = float(tip[2] * 1000)
        outcome = "other"
        if aligned and 2.0 <= depth_mm <= self._backstop * 1000 + 0.3:
            outcome = "full" if depth_mm >= 9.0 else "shallow"
        contact = any(
            (c.geom1 in self._plug_geoms and c.geom2 in self._port_geoms)
            or (c.geom2 in self._plug_geoms and c.geom1 in self._port_geoms)
            for c in self.data.contact
        )
        return {
            "outcome": outcome, "depth_mm": depth_mm, "offset_mm": (1000 * tip[:2]).copy(),
            "is_success": outcome == "full", "plug_port_contact": contact,
            "socket_xy": mouth[:2].copy(),
        }

    def _observation(self):
        state = np.r_[self.data.qpos[self._arm_dofs], self.data.qvel[self._arm_dofs],
                      self.data.ctrl[self._gripper], self.data.site_xpos[self._pinch]].astype(np.float32)
        if self.image_obs:
            return {"agent_pos": state, "pixels": self.render_views()}
        return {"agent_pos": state, "environment_state": self.data.site_xpos[self._mouth].astype(np.float32)}

    def _camera(self, name):
        if self._viewer is None:
            self._viewer = mujoco.Renderer(self.model, self._render_specs.height, self._render_specs.width)
        self._viewer.update_scene(self.data, camera=name)
        return self._viewer.render()

    def render_views(self):
        """Return synchronized close-up RGB observations from two exterior cameras."""
        return {name: self._camera(name) for name in ("front", "side")}

    def render_overview(self) -> np.ndarray:
        """Render the whole arm for the operator window."""
        if self._overview_viewer is None:
            visual = self.model.vis.global_
            offwidth, offheight = visual.offwidth, visual.offheight
            visual.offwidth = max(offwidth, _OVERVIEW_WIDTH)
            visual.offheight = max(offheight, _OVERVIEW_HEIGHT)
            try:
                self._overview_viewer = mujoco.Renderer(self.model, width=_OVERVIEW_WIDTH, height=_OVERVIEW_HEIGHT)
            finally:
                visual.offwidth, visual.offheight = offwidth, offheight
        self._overview_viewer.update_scene(self.data, camera=self._overview_camera)
        return self._overview_viewer.render()

    def render(self):
        return self._camera("front")

    def close(self) -> None:
        try:
            if self._overview_viewer is not None:
                self._overview_viewer.close()
        finally:
            self._overview_viewer = None
            super().close()
