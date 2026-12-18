import numpy as np
import mujoco


class AtlasLiteEnv:
    def __init__(self, xml_path="assets/atlas_lite.xml", frame_skip=5, max_steps=1000):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.step_count = 0

        # Cached IDs and sensor addresses
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.gyro_adr = self._sensor_adr("imu_gyro")
        self.accel_adr = self._sensor_adr("imu_accel")
        self.r_touch_adr = self._sensor_adr("r_foot_touch")
        self.l_touch_adr = self._sensor_adr("l_foot_touch")

        # Initial upright reference state
        self.init_qpos = self.model.qpos0.copy()
        self.init_qvel = np.zeros(self.model.nv, dtype=np.float64)

        self.obs_dim = len(self._get_obs())
        self.act_dim = self.model.nu  # 19 actuators in atlas_lite.xml

    def _sensor_adr(self, name):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return self.model.sensor_adr[sid]

    def reset(self, noise_scale=0.01):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos + np.random.uniform(
            -noise_scale, noise_scale, size=self.model.nq
        )
        # Keep root quaternion normalized
        quat = self.data.qpos[3:7]
        self.data.qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-8)
        self.data.qvel[:] = np.random.uniform(
            -noise_scale, noise_scale, size=self.model.nv
        )
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self._get_obs()

    def _get_obs(self):
        # Pelvis height + orientation quat (skip global x, y for translation invariance)
        z_pos = np.array([self.data.qpos[2]])
        quat = self.data.qpos[3:7]
        joint_pos = self.data.qpos[7:]
        joint_vel = self.data.qvel[6:]
        root_vel = self.data.qvel[:6]

        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3]
        r_touch = np.array([self.data.sensordata[self.r_touch_adr]])
        l_touch = np.array([self.data.sensordata[self.l_touch_adr]])

        obs = np.concatenate(
            [z_pos, quat, joint_pos, root_vel, joint_vel, gyro, accel, r_touch, l_touch]
        )
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _upright_score(self):
        # Rotation matrix entry R[2, 2] = torso Z-axis projected onto world Z
        return float(self.data.xmat[self.pelvis_id, 8])

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float64)
        x_before = float(self.data.qpos[0])

        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        x_after = float(self.data.qpos[0])
        dt = self.model.opt.timestep * self.frame_skip
        forward_vel = (x_after - x_before) / dt
        height = float(self.data.qpos[2])
        upright = self._upright_score()

        # Reward: stay alive & upright + walk forward - small energy penalty
        alive_bonus = 1.0
        upright_reward = 0.8 * max(0.0, upright)
        forward_reward = 1.5 * forward_vel
        ctrl_cost = 0.05 * float(np.sum(np.square(action)))
        reward = alive_bonus + upright_reward + forward_reward - ctrl_cost

        self.step_count += 1
        fell = height < 0.58 or upright < 0.4
        done = fell or (self.step_count >= self.max_steps)

        info = {
            "height": height,
            "forward_vel": forward_vel,
            "upright": upright,
            "fell": fell,
        }
        return self._get_obs(), float(reward), done, info

