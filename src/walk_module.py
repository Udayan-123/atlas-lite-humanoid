import numpy as np


class WalkModule:
    def __init__(self, act_idx, dt, gait_freq=0.85):
        """
        Plug-in Human-Like Bipedal Locomotion Module.
        - Lateral hip/ankle sway shifts CoM over the stance leg before lifting the swing leg.
        - Alternating hip pitch + swing-leg knee lift + ankle leveling mimics natural gait.
        - Opposite shoulder swing cancels torso yaw angular momentum.
        """
        self.act_idx = act_idx
        self.dt = dt
        self.gait_freq = gait_freq
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    def step(self):
        self.phase = (self.phase + self.gait_freq * self.dt) % 1.0

    def get_obs(self):
        # 2D phase clock so the policy knows exact left/right stride timing
        return np.array([
            np.sin(2.0 * np.pi * self.phase),
            np.cos(2.0 * np.pi * self.phase),
        ], dtype=np.float64)

    def get_reference_ctrl(self, act_dim):
        ref = np.zeros(act_dim, dtype=np.float64)
        s = np.sin(2.0 * np.pi * self.phase)
        c = np.cos(2.0 * np.pi * self.phase)

        # 1. Lateral weight shift (CoM sway onto planted foot)
        sway = 0.08 * c
        ref[self.act_idx["p_r_hip_r"]] = sway
        ref[self.act_idx["p_l_hip_r"]] = sway
        ref[self.act_idx["p_r_ank_r"]] = -sway
        ref[self.act_idx["p_l_ank_r"]] = -sway

        # 2. Alternating hip pitch (right forward when s > 0, left forward when s < 0)
        ref[self.act_idx["p_r_hip_p"]] = -0.28 * s
        ref[self.act_idx["p_l_hip_p"]] = +0.28 * s

        # 3. Swing-leg knee lift (clears floor cleanly)
        ref[self.act_idx["p_r_knee"]] = 0.48 * max(0.0, s)
        ref[self.act_idx["p_l_knee"]] = 0.48 * max(0.0, -s)

        # 4. Ankle pitch leveling during swing (prevents toe snagging)
        ref[self.act_idx["p_r_ank_p"]] = -0.16 * max(0.0, s)
        ref[self.act_idx["p_l_ank_p"]] = -0.16 * max(0.0, -s)

        # 5. Opposite arm swing (cancels torso yaw angular momentum)
        ref[self.act_idx["p_r_sh_p"]] = +0.20 * s
        ref[self.act_idx["p_l_sh_p"]] = -0.20 * s

        return ref

    def compute_reward(self, ctrl, ref_ctrl, vx, vy, upright, r_contact, l_contact):
        # Reward tracking the human stride reference
        joint_err = float(np.sum(np.square(ctrl - ref_ctrl)))
        gait_track_reward = 1.2 * np.exp(-2.5 * joint_err)

        # Reward true single-support stepping (one foot planted, one lifted)
        single_support_reward = 0.6 if (r_contact ^ l_contact) else 0.0

        # Upright-gated forward walking speed (kills the face-plant dive loophole)
        forward_reward = 1.6 * float(np.clip(vx, 0.0, 0.65)) * max(0.0, upright ** 2)

        # Penalize drifting sideways
        lateral_penalty = 0.15 * min(vy ** 2, 1.0)

        return gait_track_reward + single_support_reward + forward_reward - lateral_penalty
