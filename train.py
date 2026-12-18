import os
import time
import numpy as np
import torch
import torch.nn as nn

from src.env import AtlasLiteEnv
from src.policy import ActorCritic


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        next_non_terminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def train():
    device = torch.device("cpu")
    os.makedirs("weights", exist_ok=True)

    env = AtlasLiteEnv("assets/atlas_lite.xml", frame_skip=5, max_steps=1000)
    policy = ActorCritic(env.obs_dim, env.act_dim, hidden_dim=256).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    # PPO Hyperparameters
    total_iterations = 400
    steps_per_iter = 2048
    epochs = 10
    batch_size = 256
    clip_eps = 0.2
    vf_coef = 0.5
    ent_coef = 0.01

    obs = env.reset()
    ep_return = 0.0
    ep_len = 0
    recent_returns = []
    start_time = time.time()

    for it in range(1, total_iterations + 1):
        obs_buf = np.zeros((steps_per_iter, env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((steps_per_iter, env.act_dim), dtype=np.float32)
        logp_buf = np.zeros(steps_per_iter, dtype=np.float32)
        rew_buf = np.zeros(steps_per_iter, dtype=np.float32)
        val_buf = np.zeros(steps_per_iter, dtype=np.float32)
        done_buf = np.zeros(steps_per_iter, dtype=np.float32)

        for t in range(steps_per_iter):
            obs_t = torch.from_numpy(obs).to(device)
            with torch.no_grad():
                action_t, logp_t, val_t = policy.get_action(obs_t)

            action = action_t.cpu().numpy()
            next_obs, reward, done, info = env.step(action)

            obs_buf[t] = obs
            act_buf[t] = action
            logp_buf[t] = logp_t.item()
            rew_buf[t] = reward
            val_buf[t] = val_t.item()
            done_buf[t] = float(done)

            ep_return += reward
            ep_len += 1
            obs = next_obs

            if done:
                recent_returns.append(ep_return)
                ep_return = 0.0
                ep_len = 0
                obs = env.reset()

        with torch.no_grad():
            _, _, last_val = policy.forward(torch.from_numpy(obs).to(device))
            last_val = last_val.item()

        adv_buf, ret_buf = compute_gae(rew_buf, val_buf, done_buf, last_val)
        adv_buf = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

        # Convert to tensors
        obs_all = torch.from_numpy(obs_buf).to(device)
        act_all = torch.from_numpy(act_buf).to(device)
        logp_old_all = torch.from_numpy(logp_buf).to(device)
        adv_all = torch.from_numpy(adv_buf).to(device)
        ret_all = torch.from_numpy(ret_buf).to(device)

        # PPO Update
        indices = np.arange(steps_per_iter)
        for _ in range(epochs):
            np.random.shuffle(indices)
            for start in range(0, steps_per_iter, batch_size):
                idx = indices[start : start + batch_size]
                logp, entropy, values = policy.evaluate_actions(
                    obs_all[idx], act_all[idx]
                )
                ratio = torch.exp(logp - logp_old_all[idx])
                surr1 = ratio * adv_all[idx]
                surr2 = (
                    torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_all[idx]
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((values - ret_all[idx]) ** 2).mean()
                ent_loss = -entropy.mean()

                loss = policy_loss + vf_coef * value_loss + ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        # Logging & Checkpointing
        if it % 10 == 0 or it == 1:
            avg_ret = np.mean(recent_returns[-20:]) if recent_returns else 0.0
            elapsed = time.time() - start_time
            print(
                f"Iter {it:3d}/{total_iterations} | "
                f"Steps {it * steps_per_iter:7d} | "
                f"AvgReturn {avg_ret:7.2f} | "
                f"Elapsed {elapsed:6.1f}s"
            )
            torch.save(policy.state_dict(), "weights/policy.pt")
            if it % 50 == 0 or it == 1:
                torch.save(policy.state_dict(), f"weights/policy_iter_{it:04d}.pt")

    print("Training complete! Saved weights to weights/policy.pt")


if __name__ == "__main__":
    train()

