# Titan-X1 — MuJoCo Bipedal Humanoid (RL Research Log)

Working repo for training a bipedal humanoid (`TitanX1Env`) from scratch in MuJoCo using custom PPO. Goal is emergent human-like locomotion and obstacle avoidance without hardcoding joint trajectories.

- **Pretrained Checkpoints (Hugging Face):** [Itereonox/titan-x1-ppo](https://huggingface.co/Itereonox/titan-x1-ppo) (`iter_0200`, `best_policy` at Iter `16,894`, and `iter_20000`)


## Demo — Overnight Run (v0.3)



https://github.com/user-attachments/assets/0475ca29-2d80-49c9-91ee-8a1978b62400


---

## Current Architecture (v0.3)

Kept the environment modular so capabilities can be plugged in or ablated without breaking the core physics loop:

- `src/stand_env.py` — Core MuJoCo sim, balance/upright rewards, and module loader.
- `src/walk_module.py` — Forward gait tracking (`gait_freq = 1.05 Hz`), hip/knee swing, and forward velocity reward (`2.8`).
- `src/avoidance_module.py` — 9-ray chest LiDAR, randomized obstacle box spawning (`obs_1`, `obs_2`) per reset, and sideways strafing rewards when rays detect obstacles.
- `train.py` — From-scratch PPO trainer (`ActorCritic`: 128→128 Tanh MLP, `RunningNorm` observation clipping `[-5, 5]`, GAE γ=0.99, λ=0.95, clip `0.2`, entropy `0.0025`). Infinite `while True` loop with `Ctrl+C` clean exit, linear LR decay, rolling 50-iter snapshots, and auto-save on new `best_policy.pt`.
- `eval.py` — MuJoCo passive viewer using deterministic policy mean (`dist.mean`). Defaults to `weights/best_policy.pt` and prints saved iter + return.

*(Checkpoints live in `weights/` and are gitignored. Each `.pt` is ~228 KB.)*

### Legacy / Unused Files (Safe to Ignore)
Kept for reference from earlier versions—none of these are imported or used by the current `v0.3` pipeline:
- `src/env.py` — Old monolithic environment (replaced by `src/stand_env.py` + modules).
- `src/policy.py` — Old `256`-unit `ActorCritic` class (current `train.py` defines its own `128→128` `ActorCritic`).
- `view_atlas.py` — Standalone PD-hold viewer for inspecting `titan_x1.xml` and printing raw chest LiDAR rays.
- `assets/atlas_lite.xml` — Earlier humanoid MJCF (replaced by `assets/titan_x1.xml`).


---

## Changelog

- **v0.1 (`fd5a8a7`)** — Initial `atlas_lite` 3D humanoid MJCF and viewer.
- **v0.2 (`6aee94a`)** — Fixed env caching, `view_atlas` path, added PPO snapshot checkpoints.
- **v0.3 (current)** — Attached `WalkModule` + `AvoidanceModule` (9-ray chest LiDAR + randomized boxes + strafing). Replaced fixed 400-iter `train.py` with infinite crash-safe overnight loop, linear LR decay (`2.5e-4 → 5e-5` over 2000 iters), `best_policy.pt` tracking, and updated `eval.py` metadata printout.

---

## Experiment Log — Overnight Run (Dec 19, 2026)

### Setup
- **Hardware:** Local CPU, Windows
- **Batch:** `steps_per_iter = 2048`, 6 PPO epochs, minibatch 256
- **LR schedule:** Linear decay `2.5e-4 → 5.0e-5` over first 2000 iters, held flat at `5.0e-5` after
- **Throughput:** ~3.4s/iter early on, averaged **~2.15s/iter** over the full overnight run (42,973s total ≈ 11.9 hrs)
- **Disk usage:** 50-iter snapshots at ~228 KB each (~90 MB total for 20k iters)

### Training Progression

| Iter | Steps | AvgReturn | Best | LR | Notes |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 2,048 | 378.30 | — | 2.50e-04 | Both modules attached cleanly |
| 50 | 102,400 | 585.96 | 631.54 | 2.45e-04 | Pushes forward, falls over (no ankle/hip recovery yet) |
| 200 | 409,600 | 1,467.22 | 2,752.36 | 2.30e-04 | First real LiDAR reaction: leans/strafes sideways around boxes, holds balance longer, falls late |
| 240 | 491,520 | 7,221.96 | 4,952.67 | 2.26e-04 | Early lucky spike (see quirks below) |
| 320–430 | ~655k–880k | 2,215–3,811 | 7,221.96 | ~2.1e-04 | Big oscillation dip; LR still high |
| 550 | 1,126,400 | 7,316.37 | 7,310.34 | 1.95e-04 | Floor lifted into 3,100–5,600 band |
| 19,990 | 40,939,520 | 6,548.87 | 8,184.22 | 5.00e-05 | Much tighter variance at low LR |
| 20,000 | 40,960,000 | 6,720.21 | 8,184.22 | 5.00e-05 | Stopped cleanly at Iter 20,003 |

### Visual Eval Notes (`eval.py`)
- **`policy_iter_20000.pt` (AvgReturn 6,720):** Very composed, upright torso, natural arm swing, clean alternating stride. Chest LiDAR rays visibly sweep floor ahead.
- **`best_policy.pt` (Iter 16894 / Return 8,184.22 logged on load):** Smoothly approaches gray obstacle boxes, holds center of mass upright, and navigates around them without tipping. Much cleaner recovery than the Iter 200 strafe attempts.

---

## Known Quirks / Observations

1. **Single-episode noise in `best_policy.pt`:** Early on (e.g., Iter 240 at `7221.96`), a 2048-step rollout only contains ~1–2 full episodes. One lucky box layout + exploration noise can overwrite `best_policy.pt` even if the deterministic `dist.mean` policy falls in `eval.py` (Iter 250 actually looked better visually than Iter 240). Always eyeball rolling checkpoints, not just the scalar return.
2. **High-LR PPO waves:** With `lr_decay_iters = 2000`, anything before Iter ~1000 swings wildly between `2200` and `7200`. Variance settles down substantially once LR hits the `5e-5` floor.

---

## Running & Evaluating

Clone the repo and install dependencies (`torch`, `mujoco`, `numpy`, plus `imageio`, `imageio-ffmpeg`, and `pillow` if you want to render comparison videos):

```bash
# Train from scratch (Ctrl+C saves weights/policy_interrupted.pt cleanly)
python train.py

# Watch a trained checkpoint interactively in the MuJoCo viewer
python eval.py
python eval.py weights/policy_iter_20000.pt

# Generate a 2x3 multi-view comparison MP4 (saved to videos/comparison_sheet.mp4)
python record_eval.py weights/policy_iter_20000.pt weights/best_policy.pt
```
**(Note: `weights/` is gitignored here, so either run `train.py` to generate your own checkpoints or grab the trained ones directly from [Itereonox/titan-x1-ppo on Hugging Face](https://huggingface.co/Itereonox/titan-x1-ppo).)**




