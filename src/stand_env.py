import numpy as np
import mujoco


class TitanX1Env:
    def __init__(
        self,
        xml_path="assets/titan_x1.xml",
        frame_skip=5,
        max_steps=1000,
        action_scale=0.30,
        use_walk_module=True,
    ):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.dt = self.model.opt.timestep * self.frame_skip  # 0.02s
        self.action_scale = action_scale
        self.step_count = 0

        # Body & sensor IDs
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.r_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.l_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.gyro_adr = self._sensor_adr("imu_gyro")
        self.accel_adr = self._sensor_adr("imu_accel")
        self.r_touch_adr = self._sensor_adr("r_foot_touch")
        self.l_touch_adr = self._sensor_adr("l_foot_touch")

        self.act_idx = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self.model.nu)
        }
        self.init_qpos = self.model.qpos0.copy()
        self.target_height = float(self.init_qpos[2])  # 0.945 m
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.prev_action = np.zeros(self.model.nu, dtype=np.float64)

        # ---- MODULAR PLUG-IN LOADER ----
        self.walk_module = None
        if use_walk_module:
            try:
                from src.walk_module import WalkModule
                self.walk_module = WalkModule(self.act_idx, self.dt)
                print("[TitanX1Env] WalkModule ATTACHED -> Mode: Human-Like Walking")
            except ImportError:
                print("[TitanX1Env] No WalkModule found -> Mode: Standalone Standing & Balance")

        self.obs_dim = len(self._get_obs())
        self.act_dim = self.model.nu

    def _sensor_adr(self, name):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return self.model.sensor_adr[sid]

    def _get_com_and_support(self):
        """Advanced physics: Whole-body Center of Mass vs. Feet Support Polygon."""
        # Exact whole-body CoM from MuJoCo subtree_com (pelvis is root body)
        com = self.data.subtree_com[self.pelvis_id].copy()
        r_foot_pos = self.data.xpos[self.r_foot_id].copy()
        l_foot_pos = self.data.xpos[self.l_foot_id].copy()

        r_contact = self.data.sensordata[self.r_touch_adr] > 1.0
        l_contact = self.data.sensordata[self.l_touch_adr] > 1.0

        # Active support center shifts dynamically to whichever foot is planted
        if r_contact and l_contact:
            support_center = 0.5 * (r_foot_pos + l_foot_pos)
        elif r_contact:
            support_center = r_foot_pos
        elif l_contact:
            support_center = l_foot_pos
        else:
            support_center = 0.5 * (r_foot_pos + l_foot_pos)

        # Horizontal CoM offset relative to the active support polygon (meters)
        com_err_xy = com[:2] - support_center[:2]
        return com, support_center, com_err_xy, r_contact, l_contact

    def _get_capture_point_err(self, com, support_center):
        """Linear Inverted Pendulum (LIPM) Capture Point: where CoM must be to stop safely."""
        omega = np.sqrt(9.81 / max(com[2], 0.3))
        com_vel_xy = self.data.qvel[:2]
        capture_pt = com[:2] + com_vel_xy / omega
        return capture_pt - support_center[:2]

    def reset(self, noise_scale=0.004):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos + np.random.uniform(-noise_scale, noise_scale, size=self.model.nq)
        quat = self.data.qpos[3:7]
        self.data.qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-8)
        self.data.qvel[:] = np.random.uniform(-noise_scale, noise_scale, size=self.model.nv)
        self.prev_action[:] = 0.0
        self.step_count = 0

        if self.walk_module is not None:
            self.walk_module.reset()

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def _get_obs(self):
        z_pos = np.array([self.data.qpos[2]])
        quat = self.data.qpos[3:7]
        joint_pos = self.data.qpos[7:]
        joint_vel = self.data.qvel[6:]
        root_vel = self.data.qvel[:6]
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3]
        r_touch = np.array([min(self.data.sensordata[self.r_touch_adr], 200.0) / 100.0])
        l_touch = np.array([min(self.data.sensordata[self.l_touch_adr], 200.0) / 100.0])

        _, _, com_err_xy, _, _ = self._get_com_and_support()

        parts = [
            z_pos, quat, joint_pos, root_vel, joint_vel,
            gyro, accel, r_touch, l_touch, com_err_xy, self.prev_action
        ]
        # Plug in walking module's phase clock only if attached
        if self.walk_module is not None:
            parts.append(self.walk_module.get_obs())

        return np.clip(np.concatenate(parts), -10.0, 10.0).astype(np.float32)

    def _upright_score(self):
        return float(self.data.xmat[self.pelvis_id, 8])

    def step(self, action):
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float64)
        smooth_action = 0.7 * raw_action + 0.3 * self.prev_action

        # Base PD target is 0 (upright neutral) unless WalkModule is attached
        if self.walk_module is not None:
            ref_ctrl = self.walk_module.get_reference_ctrl(self.model.nu)
        else:
            ref_ctrl = np.zeros(self.model.nu, dtype=np.float64)

        target_ctrl = np.clip(ref_ctrl + smooth_action * self.action_scale, self.ctrl_low, self.ctrl_high)
        self.data.ctrl[:] = target_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        if self.walk_module is not None:
            self.walk_module.step()

        # ---- CORE PHYSICS & BALANCE METRICS ----
        com, support_center, com_err_xy, r_contact, l_contact = self._get_com_and_support()
        cp_err_xy = self._get_capture_point_err(com, support_center)
        height = float(self.data.qpos[2])
        upright = self._upright_score()
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        ang_vel = self.data.qvel[3:6]

        # ---- BASE STANDING & BALANCE REWARD (Always Active) ----
        alive_bonus = 1.0
        upright_reward = 2.0 * np.exp(-8.0 * (1.0 - max(0.0, upright)))
        height_reward = 1.2 * np.exp(-25.0 * ((height - self.target_height) ** 2))
        # Reward keeping CoM & LIPM Capture Point over the support polygon
        com_reward = 1.0 * np.exp(-18.0 * float(np.sum(np.square(com_err_xy))))
        cp_reward = 0.8 * np.exp(-12.0 * float(np.sum(np.square(cp_err_xy))))

        wobble_penalty = 0.03 * min(float(np.sum(np.square(ang_vel))), 4.0)
        smooth_penalty = 0.04 * float(np.sum(np.square(raw_action - self.prev_action)))

        reward = (
            alive_bonus
            + upright_reward
            + height_reward
            + com_reward
            + cp_reward
            - wobble_penalty
            - smooth_penalty
        )

        # ---- OPTIONAL WALKING REWARD (Added only if WalkModule is attached) ----
        if self.walk_module is not None:
            reward += self.walk_module.compute_reward(
                ctrl=self.data.ctrl,
                ref_ctrl=ref_ctrl,
                vx=vx,
                vy=vy,
                upright=upright,
                r_contact=r_contact,
                l_contact=l_contact,
            )
        else:
            # In pure standing mode, penalize horizontal drift
            reward -= 0.15 * min(vx ** 2 + vy ** 2, 1.0)

        self.prev_action = smooth_action.copy()
        self.step_count += 1
        fell = height < 0.72 or upright < 0.68
        done = fell or (self.step_count >= self.max_steps)

        info = {"height": height, "upright": upright, "vx": vx, "fell": fell}
        return self._get_obs(), float(reward), done, info
