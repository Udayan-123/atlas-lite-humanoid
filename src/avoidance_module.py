import numpy as np
import mujoco


class AvoidanceModule:
    def __init__(self, model, data, act_idx, max_range=5.0, strafe_hip_roll=0.14):
        """
        Independent plug-in for 9-ray LiDAR obstacle avoidance & sideways strafing.
        Delete this file anytime to disable LiDAR and strafing cleanly.
        """
        self.model = model
        self.data = data
        self.act_idx = act_idx
        self.max_range = max_range
        self.strafe_hip_roll = strafe_hip_roll

        self.lidar_names = ["rf_l4", "rf_l3", "rf_l2", "rf_l1", "rf_0", "rf_r1", "rf_r2", "rf_r3", "rf_r4"]
        self.lidar_adrs = [
            model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, n)]
            for n in self.lidar_names
        ]
        self.obs1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_1")
        self.obs2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_2")

    def reset(self, randomize=True):
        if randomize and self.obs1_id >= 0 and self.obs2_id >= 0:
            self.model.geom_pos[self.obs1_id, 0] = np.random.uniform(2.0, 3.2)
            self.model.geom_pos[self.obs1_id, 1] = np.random.uniform(-0.8, 1.0)
            self.model.geom_pos[self.obs2_id, 0] = np.random.uniform(3.4, 4.8)
            self.model.geom_pos[self.obs2_id, 1] = np.random.uniform(-1.1, 0.9)

    def get_obs(self):
        dists = []
        for adr in self.lidar_adrs:
            val = float(self.data.sensordata[adr])
            if val < 0.0 or val > self.max_range:
                val = self.max_range
            dists.append(val / self.max_range)
        return np.array(dists, dtype=np.float64)

    def get_strafe_offset(self, act_dim):
        """
        Adds a gentle lateral hip-roll / ankle-roll strafe bias away from close
        forward obstacles so the robot steps sideways around them.
        """
        offset = np.zeros(act_dim, dtype=np.float64)
        lidar = self.get_obs()
        front_min = float(np.min(lidar[3:6]))

        if front_min < 0.35:
            left_clear = float(np.mean(lidar[0:4]))
            right_clear = float(np.mean(lidar[5:9]))
            direction = 1.0 if left_clear > right_clear else -1.0
            strength = (0.35 - front_min) / 0.35
            bias = direction * self.strafe_hip_roll * strength

            offset[self.act_idx["p_r_hip_r"]] = bias
            offset[self.act_idx["p_l_hip_r"]] = bias
            offset[self.act_idx["p_r_ank_r"]] = -bias
            offset[self.act_idx["p_l_ank_r"]] = -bias
            offset[self.act_idx["p_waist_yaw"]] = 0.12 * direction * strength

        return offset

    def compute_reward(self, vx, vy, upright):
        lidar = self.get_obs()
        front_min = float(np.min(lidar[3:6]))
        left_clear = float(np.mean(lidar[0:4]))
        right_clear = float(np.mean(lidar[5:9]))

        # Penalize walking into obstacles closer than ~0.9m (0.18 * 5m)
        obstacle_penalty = 0.0
        if front_min < 0.18:
            obstacle_penalty = 2.0 * (0.18 - front_min) / 0.18

        # Reward active sideways strafing toward the clearer side when blocked
        strafe_reward = 0.0
        if front_min < 0.35:
            desired_dir = 1.0 if left_clear > right_clear else -1.0
            strafe_reward = 0.6 * float(np.clip(vy * desired_dir, -0.5, 0.7)) * max(0.0, upright)

        return strafe_reward - obstacle_penalty
