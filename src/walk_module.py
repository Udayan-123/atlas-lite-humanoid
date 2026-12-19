import numpy as np


class WalkModule:
    def __init__(self, act_idx, dt, gait_freq=1.05):
        """Pure plug-in human-like forward bipedal gait."""
        self.act_idx = act_idx
        self.dt = dt
        self.gait_freq = gait_freq
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    def step(self):
        self.phase = (self.phase + self.gait_freq * self.dt) % 1.0

    def get_obs(self):
        return np.array([
            np.sin(2.0 * np.pi * self.phase),
            np.cos(2.0 * np.pi * self.phase),
        ], dtype=np.float64)

    def get_reference_ctrl(self, act_dim):
        ref = np.zeros(act_dim, dtype=np.float64)
        s = np.sin(2.0 * np.pi * self.phase)
        c = np.cos(2.0 * np.pi * self.phase)

        # Lateral weight shift onto stance leg
        sway = 0.08 * c
        ref[self.act_idx["p_r_hip_r"]] = sway
        ref[self.act_idx["p_l_hip_r"]] = sway
        ref[self.act_idx["p_r_ank_r"]] = -sway
        ref[self.act_idx["p_l_ank_r"]] = -sway

        # Bolder forward stride
        ref[self.act_idx["p_r_hip_p"]] = -0.36 * s
        ref[self.act_idx["p_l_hip_p"]] = +0.36 * s

        # Higher swing-leg knee lift
        ref[self.act_idx["p_r_knee"]] = 0.56 * max(0.0, s)
        ref[self.act_idx["p_l_knee"]] = 0.56 * max(0.0, -s)

        # Ankle leveling during swing
        ref[self.act_idx["p_r_ank_p"]] = -0.18 * max(0.0, s)
        ref[self.act_idx["p_l_ank_p"]] = -0.18 * max(0.0, -s)

        # Opposite arm swing
        ref[self.act_idx["p_r_sh_p"]] = +0.26 * s
        ref[self.act_idx["p_l_sh_p"]] = -0.26 * s

        return ref

    def compute_reward(self, ctrl, ref_ctrl, vx, vy, upright, r_contact, l_contact):
        joint_err = float(np.sum(np.square(ctrl - ref_ctrl)))
        gait_track_reward = 1.2 * np.exp(-2.2 * joint_err)
        single_support_reward = 0.65 if (r_contact ^ l_contact) else 0.0
        forward_reward = 2.8 * float(np.clip(vx, 0.0, 0.95)) * max(0.0, upright ** 2)
        return gait_track_reward + single_support_reward + forward_reward
