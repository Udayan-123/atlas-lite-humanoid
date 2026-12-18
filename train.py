import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from src.stand_env import TitanX1Env


class RunningNorm:
    def __init__(self, shape, eps=1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean += delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + delta ** 2 * self.count * batch_count / tot) / tot
        self.count = tot

    def normalize(self, x):
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -5.0, 5.0).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, x):
        mean = torch.tanh(self.actor(x))
        std = torch.exp(self.log_std.clamp(-2.0, 0.5))
        return Normal(mean, std), self.critic(x).squeeze(-1)


def main():
    os.makedirs("weights", exist_ok=True)
    env = TitanX1Env(xml_path="assets/titan_x1.xml")
    policy = ActorCritic(env.obs_dim, env.act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    obs_norm = RunningNorm(env.obs_dim)

    total_iters = 400
    steps_per_iter = 2048
    gamma, lam = 0.99, 0.95
    clip_eps = 0.2
    ent_coef = 0.003

    obs = env.reset()
    t0 = time.time()

    for it in range(1, total_iters + 1):
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        ep_rets, cur_ret = [], 0.0

        for _ in range(steps_per_iter):
            obs_norm.update(obs[None, :])
            n_obs = obs_norm.normalize(obs)
            t_obs = torch.tensor(n_obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                dist, val = policy(t_obs)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)

            next_obs, rew, done, _ = env.step(act.squeeze(0).numpy())
            obs_buf.append(n_obs)
            act_buf.append(act.squeeze(0).numpy())
            logp_buf.append(logp.item())
            rew_buf.append(rew)
            val_buf.append(val.item())
            done_buf.append(float(done))
            cur_ret += rew

            if done:
                ep_rets.append(cur_ret)
                cur_ret = 0.0
                obs = env.reset()
            else:
                obs = next_obs

        # GAE
        with torch.no_grad():
            last_n_obs = torch.tensor(obs_norm.normalize(obs), dtype=torch.float32).unsqueeze(0)
            last_val = policy(last_n_obs)[1].item()
        adv = np.zeros(steps_per_iter, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(steps_per_iter)):
            nv = last_val if t == steps_per_iter - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * nv * mask - val_buf[t]
            last_gae = delta + gamma * lam * mask * last_gae
            adv[t] = last_gae
        ret = adv + np.array(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        t_obs_b = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        t_act_b = torch.tensor(np.array(act_buf), dtype=torch.float32)
        t_logp_b = torch.tensor(np.array(logp_buf), dtype=torch.float32)
        t_adv_b = torch.tensor(adv, dtype=torch.float32)
        t_ret_b = torch.tensor(ret, dtype=torch.float32)

        idx = np.arange(steps_per_iter)
        for _ in range(6):
            np.random.shuffle(idx)
            for s in range(0, steps_per_iter, 256):
                b = idx[s : s + 256]
                dist, val = policy(t_obs_b[b])
                new_logp = dist.log_prob(t_act_b[b]).sum(-1)
                ratio = torch.exp(new_logp - t_logp_b[b])
                p1 = ratio * t_adv_b[b]
                p2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv_b[b]
                loss = (
                    -torch.min(p1, p2).mean()
                    + 0.5 * nn.functional.mse_loss(val, t_ret_b[b])
                    - ent_coef * dist.entropy().sum(-1).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        if it == 1 or it % 10 == 0:
            avg_r = float(np.mean(ep_rets)) if ep_rets else cur_ret
            print(f"Iter {it:3d}/{total_iters} | Steps {it*steps_per_iter:7d} | AvgReturn {avg_r:7.2f} | Elapsed {time.time()-t0:6.1f}s")

        if it % 50 == 0:
            ckpt = {
                "model": policy.state_dict(),
                "mean": obs_norm.mean,
                "var": obs_norm.var,
            }
            torch.save(ckpt, f"weights/policy_iter_{it:04d}.pt")
            torch.save(ckpt, "weights/policy.pt")


if __name__ == "__main__":
    main()

