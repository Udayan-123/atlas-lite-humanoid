import numpy as np
import mujoco


class TitanX1Env:
    def __init__(
        self,
        xml_path="assets/titan_x1.xml",
        frame_skip=5,
        max_steps=1200,
        action_scale=0.32,
        use_walk_module=True,
        use_avoidance_module=True,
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

        # ---- PLUG-IN 1: WALK MODULE ----
        self.walk_module = None
        if use_walk_module:
            try:
                from src.walk_module import WalkModule
                self.walk_module = WalkModule(self.act_idx, self.dt)
                print("[TitanX1Env] WalkModule ATTACHED")
            except ImportError:
                print("[TitanX1Env] WalkModule not found -> Standing base")

        # ---- PLUG-IN 2: AVOIDANCE & STRAFE MODULE ----
        self.avoidance_module = None
        if use_avoidance_module:
            try:
                from src.avoidance_module import AvoidanceModule
                self.avoidance_module = AvoidanceModule(self.model, self.data, self.act_idx)
                print("[TitanX1Env] AvoidanceModule ATTACHED (LiDAR + Strafe)")
            except ImportError:
                print("[TitanX1Env] AvoidanceModule not found -> No LiDAR/Strafe")

        self.obs_dim = len(self._get_obs())
        self.act_dim = self.model.nu

    def _sensor_adr(self, name):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return self.model.sensor_adr[sid]

    def _get_com_and_support(self):
        com = self.data.subtree_com[self.pelvis_id].copy()
        r_foot_pos = self.data.xpos[self.r_foot_id].copy()
        l_foot_pos = self.data.xpos[self.l_foot_id].copy()
        r_contact = self.data.sensordata[self.r_touch_adr] > 1.0
        l_contact = self.data.sensordata[self.l_touch_adr] > 1.0

        if r_contact and l_contact:
            support_center = 0.5 * (r_foot_pos + l_foot_pos)
        elif r_contact:
            support_center = r_foot_pos
        elif l_contact:
            support_center = l_foot_pos
        else:
            support_center = 0.5 * (r_foot_pos + l_foot_pos)

        return com, support_center, com[:2] - support_center[:2], r_contact, l_contact

    def _get_capture_point_err(self, com, support_center):
        omega = np.sqrt(9.81 / max(com[2], 0.3))
        capture_pt = com[:2] + self.data.qvel[:2] / omega
        return capture_pt - support_center[:2]

    def reset(self, noise_scale=0.005):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos + np.random.uniform(-noise_scale, noise_scale, size=self.model.nq)
        quat = self.data.qpos[3:7]
        self.data.qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-8)
        self.data.qvel[:] = np.random.uniform(-noise_scale, noise_scale, size=self.model.nv)
        self.prev_action[:] = 0.0
        self.step_count = 0

        if self.walk_module is not None:
            self.walk_module.reset()
        if self.avoidance_module is not None:
            self.avoidance_module.reset()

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
        if self.walk_module is not None:
            parts.append(self.walk_module.get_obs())
        if self.avoidance_module is not None:
            parts.append(self.avoidance_module.get_obs())

        return np.clip(np.concatenate(parts), -10.0, 10.0).astype(np.float32)

    def _upright_score(self):
        return float(self.data.xmat[self.pelvis_id, 8])

    def step(self, action):
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float64)
        smooth_action = 0.72 * raw_action + 0.28 * self.prev_action

        # Compose reference pose from attached modules
        ref_ctrl = np.zeros(self.model.nu, dtype=np.float64)
        if self.walk_module is not None:
            ref_ctrl += self.walk_module.get_reference_ctrl(self.model.nu)
        if self.avoidance_module is not None:
            ref_ctrl += self.avoidance_module.get_strafe_offset(self.model.nu)

        target_ctrl = np.clip(ref_ctrl + smooth_action * self.action_scale, self.ctrl_low, self.ctrl_high)
        self.data.ctrl[:] = target_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        if self.walk_module is not None:
            self.walk_module.step()

        com, support_center, com_err_xy, r_contact, l_contact = self._get_com_and_support()
        cp_err_xy = self._get_capture_point_err(com, support_center)
        height = float(self.data.qpos[2])
        upright = self._upright_score()
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        ang_vel = self.data.qvel[3:6]

        # ---- CORE STANDING & BALANCE REWARD ----
        alive_bonus = 1.0
        upright_reward = 2.0 * np.exp(-8.0 * (1.0 - max(0.0, upright)))
        height_reward = 1.2 * np.exp(-25.0 * ((height - self.target_height) ** 2))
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
            reward -= 0.15 * min(vx ** 2 + vy ** 2, 1.0)

        if self.avoidance_module is not None:
            reward += self.avoidance_module.compute_reward(vx=vx, vy=vy, upright=upright)

        self.prev_action = smooth_action.copy()
        self.step_count += 1
        fell = height < 0.72 or upright < 0.68
        done = fell or (self.step_count >= self.max_steps)

        return self._get_obs(), float(reward), done, {"height": height, "upright": upright, "vx": vx, "vy": vy, "fell": fell}

