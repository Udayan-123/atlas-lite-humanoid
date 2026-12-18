import sys
import time
import torch
import mujoco
import mujoco.viewer

from src.env import AtlasLiteEnv
from src.policy import ActorCritic


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "weights/policy.pt"
    print(f"Loading checkpoint: {ckpt_path}")

    env = AtlasLiteEnv("assets/atlas_lite.xml", frame_skip=5, max_steps=2000)
    policy = ActorCritic(env.obs_dim, env.act_dim, hidden_dim=256)
    policy.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    policy.eval()

    obs = env.reset(noise_scale=0.0)
    dt = env.model.opt.timestep * env.frame_skip

    with mujoco.viewer.launch_passive(
        env.model, env.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -12
        viewer.cam.distance = 3.2
        viewer.cam.lookat[:] = [0.0, 0.0, 0.9]

        while viewer.is_running():
            t0 = time.time()
            with torch.no_grad():
                action, _, _ = policy.get_action(
                    torch.from_numpy(obs), deterministic=True
                )
            obs, _, done, _ = env.step(action.numpy())
            viewer.sync()

            if done:
                obs = env.reset(noise_scale=0.0)

            sleep_t = dt - (time.time() - t0)
            if sleep_t > 0:
                time.sleep(sleep_t)


if __name__ == "__main__":
    main()

