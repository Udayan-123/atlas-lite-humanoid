import sys
import time
import numpy as np
import torch
import mujoco
import mujoco.viewer
from src.stand_env import TitanX1Env
from train import ActorCritic


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "weights/best_policy.pt"
    env = TitanX1Env(xml_path="assets/titan_x1.xml")
    policy = ActorCritic(env.obs_dim, env.act_dim)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(ckpt["model"])
    mean, var = ckpt["mean"], ckpt["var"]
    policy.eval()

    it = ckpt.get("iter", "?")
    ret = ckpt.get("return", None)
    ret_str = f"{ret:.2f}" if isinstance(ret, (int, float)) else "?"
    print(f"Loaded {ckpt_path} | Iter: {it} | Return: {ret_str}")

    obs = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            n_obs = np.clip((obs - mean) / (np.sqrt(var) + 1e-8), -5.0, 5.0).astype(np.float32)
            with torch.no_grad():
                dist, _ = policy(torch.tensor(n_obs).unsqueeze(0))
                action = dist.mean.squeeze(0).numpy()
            obs, _, done, _ = env.step(action)
            if done:
                obs = env.reset()
            viewer.sync()
            time.sleep(env.model.opt.timestep * env.frame_skip)


if __name__ == "__main__":
    main()

