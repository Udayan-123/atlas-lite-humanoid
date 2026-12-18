import numpy as np
import mujoco


class TitanX1Env:
    def __init__(self, xml_path="assets/titan_x1.xml", frame_skip=5, max_steps=1000, action_scale=0.35):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.action_scale = action_scale
        self.step_count = 0

        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.gyro_adr = self._sensor_adr("imu_gyro")
        self.accel_adr = self._sensor_adr("imu_accel")
        self.r_touch_adr = self._sensor_adr("r_foot_touch")
        self.l_touch_adr = self._sensor_adr("l_foot_touch")

        self.init_qpos = self.model.qpos0.copy()
        self.target_height = float(self.init_qpos[2])  # 0.945 m
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.prev_action = np.zeros(self.model.nu, dtype=np.float64)

        self.obs_dim = len(self._get_obs())
        self.act_dim = self.model.nu

    def _sensor_adr(self, name):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return self.model.sensor_adr[sid]

    def reset(self, noise_scale=0.005):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos + np.random.uniform(-noise_scale, noise_scale, size=self.model.nq)
        quat = self.data.qpos[3:7]
        self.data.qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-8)
        self.data.qvel[:] = np.random.uniform(-noise_scale, noise_scale, size=self.model.nv)
        self.prev_action[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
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

        obs = np.concatenate(
            [z_pos, quat, joint_pos, root_vel, joint_vel, gyro, accel, r_touch, l_touch, self.prev_action]
        )
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _upright_score(self):
        return float(self.data.xmat[self.pelvis_id, 8])

    def step(self, action):
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float64)
        # Smooth PD targets around upright neutral pose (prevents twitching)
        smooth_action = 0.7 * raw_action + 0.3 * self.prev_action
        target_ctrl = np.clip(smooth_action * self.action_scale, self.ctrl_low, self.ctrl_high)
        self.data.ctrl[:] = target_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        height = float(self.data.qpos[2])
        upright = self._upright_score()
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        ang_vel = self.data.qvel[3:6]

        # ---- WALKING + STABILITY REWARD ----
        alive_bonus = 1.0
        upright_reward = 1.8 * np.exp(-6.0 * (1.0 - max(0.0, upright)))
        height_reward = 1.2 * np.exp(-20.0 * ((height - self.target_height) ** 2))
        # Reward steady forward walking speed up to 1.0 m/s
        forward_reward = 2.0 * float(np.clip(vx, 0.0, 1.0))
        # Small bounded smoothness / drift penalties
        lateral_penalty = 0.15 * min(vy ** 2, 1.0)
        wobble_penalty = 0.03 * min(float(np.sum(np.square(ang_vel))), 4.0)
        smooth_penalty = 0.04 * float(np.sum(np.square(raw_action - self.prev_action)))

        reward = (
            alive_bonus
            + upright_reward
            + height_reward
            + forward_reward
            - lateral_penalty
            - wobble_penalty
            - smooth_penalty
        )

        self.prev_action = smooth_action.copy()
        self.step_count += 1
        fell = height < 0.65 or upright < 0.55
        done = fell or (self.step_count >= self.max_steps)

        return self._get_obs(), float(reward), done, {"height": height, "upright": upright, "vx": vx, "fell": fell}


