import os
import sys
import numpy as np
import torch
import mujoco
import imageio
from PIL import Image, ImageDraw, ImageFont
from src.stand_env import TitanX1Env
from train import ActorCritic


def get_font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def get_robot_pos(env):
    for name in ("torso", "pelvis", "base", "trunk", "root"):
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid > 0:
            return env.data.xpos[bid].copy()
    if env.model.nbody > 1:
        return env.data.xpos[1].copy()
    return np.array([0.0, 0.0, 1.0])


def record_three_views(ckpt_path, duration_s=10.0, fps=30, panel_w=640, panel_h=360):
    env = TitanX1Env(xml_path="assets/titan_x1.xml")
    policy = ActorCritic(env.obs_dim, env.act_dim)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(ckpt["model"])
    mean, var = ckpt["mean"], ckpt["var"]
    policy.eval()

    meta = {
        "path": os.path.basename(ckpt_path),
        "iter": ckpt.get("iter", "?"),
        "return": ckpt.get("return", None),
        "size_kb": os.path.getsize(ckpt_path) / 1024.0,
    }
    ret_str = f"{meta['return']:.2f}" if isinstance(meta["return"], (int, float)) else "?"
    print(f"Recording {meta['path']} | Iter: {meta['iter']} | Return: {ret_str} | Size: {meta['size_kb']:.1f} KB")

    renderer = mujoco.Renderer(env.model, height=panel_h, width=panel_w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    steps_per_frame = max(1, int(round(1.0 / (env.model.opt.timestep * env.frame_skip * fps))))
    total_frames = int(duration_s * fps)

    views = ("side_2d", "angle_3d", "smart_track")
    clips = {}

    for mode in views:
        obs = env.reset()
        smooth_lookat = get_robot_pos(env)
        frames = []

        for f in range(total_frames):
            for _ in range(steps_per_frame):
                n_obs = np.clip((obs - mean) / (np.sqrt(var) + 1e-8), -5.0, 5.0).astype(np.float32)
                with torch.no_grad():
                    dist, _ = policy(torch.tensor(n_obs).unsqueeze(0))
                    action = dist.mean.squeeze(0).numpy()
                obs, _, done, _ = env.step(action)
                if done:
                    obs = env.reset()

            target = get_robot_pos(env)
            smooth_lookat = 0.85 * smooth_lookat + 0.15 * target
            cam.lookat[:] = smooth_lookat
            cam.lookat[2] = max(0.75, smooth_lookat[2])

            t = f / fps
            if mode == "side_2d":
                cam.azimuth, cam.elevation, cam.distance = 90.0, 0.0, 3.8
            elif mode == "angle_3d":
                cam.azimuth, cam.elevation, cam.distance = 135.0, -28.0, 4.6
            elif mode == "smart_track":
                cam.azimuth = 120.0 + 45.0 * np.sin(2.0 * np.pi * t / duration_s)
                cam.elevation = -18.0 - 8.0 * np.cos(2.0 * np.pi * t / duration_s)
                cam.distance = 3.6

            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render())

        clips[mode] = frames
        print(f"  -> captured {mode} ({len(frames)} frames)")

    return meta, clips


def draw_header_bar(canvas_w, h, title, subtitle, bg=(18, 20, 26), accent=(90, 170, 255)):
    img = Image.new("RGB", (canvas_w, h), bg)
    draw = ImageDraw.Draw(img)
    f_title = get_font(26)
    f_sub = get_font(18)

    draw.rectangle([20, 14, 28, h - 14], fill=accent)
    draw.text((42, 12), title, fill=(245, 247, 250), font=f_title)
    draw.text((42, 46), subtitle, fill=(175, 185, 200), font=f_sub)
    return np.array(img)


def draw_label_strip(canvas_w, h, labels, panel_w, gap, pad, bg=(26, 29, 36)):
    img = Image.new("RGB", (canvas_w, h), bg)
    draw = ImageDraw.Draw(img)
    f_lbl = get_font(16)
    for i, lbl in enumerate(labels):
        x = pad + i * (panel_w + gap)
        draw.text((x + 8, 6), lbl, fill=(215, 220, 230), font=f_lbl)
    return np.array(img)


def main():
    ckpt_top = sys.argv[1] if len(sys.argv) > 1 else "weights/policy_iter_20000.pt"
    ckpt_bot = sys.argv[2] if len(sys.argv) > 2 else "weights/best_policy.pt"
    duration_s = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0

    fps = 30
    panel_w, panel_h = 640, 360
    pad = 16
    gap = 12
    header_h = 78
    label_h = 30
    divider_h = 4

    canvas_w = pad * 2 + panel_w * 3 + gap * 2
    canvas_h = header_h + label_h + panel_h + pad + divider_h + header_h + label_h + panel_h + pad

    meta_top, clips_top = record_three_views(ckpt_top, duration_s, fps, panel_w, panel_h)
    meta_bot, clips_bot = record_three_views(ckpt_bot, duration_s, fps, panel_w, panel_h)

    def fmt_ret(m):
        return f"{m['return']:.2f}" if isinstance(m["return"], (int, float)) else "?"

    top_header = draw_header_bar(
        canvas_w, header_h,
        title=f"Iter {meta_top['iter']}  |  Return: {fmt_ret(meta_top)}",
        subtitle=f"Checkpoint: {meta_top['path']} ({meta_top['size_kb']:.1f} KB)   •   Titan-X1 Modular PPO",
        accent=(90, 170, 255),
    )
    bot_header = draw_header_bar(
        canvas_w, header_h,
        title=f"Best Policy (Iter {meta_bot['iter']})  |  Return: {fmt_ret(meta_bot)}",
        subtitle=f"Checkpoint: {meta_bot['path']} ({meta_bot['size_kb']:.1f} KB)   •   All-Time Peak Checkpoint",
        accent=(80, 220, 140),
    )
    labels = [
        "1. 2D Side View (Gait & Posture)",
        "2. Upper 3D Angle (LiDAR & Boxes)",
        "3. Smart Tracking View (Smooth Orbit)",
    ]
    lbl_strip = draw_label_strip(canvas_w, label_h, labels, panel_w, gap, pad)

    os.makedirs("videos", exist_ok=True)
    out_path = os.path.join("videos", "comparison_sheet.mp4")

    total_frames = int(duration_s * fps)
    out_frames = []
    bg_color = np.array([18, 20, 26], dtype=np.uint8)
    line_color = np.array([105, 115, 135], dtype=np.uint8)

    y_top_hdr = 0
    y_top_lbl = y_top_hdr + header_h
    y_top_vid = y_top_lbl + label_h
    y_div = y_top_vid + panel_h + pad
    y_bot_hdr = y_div + divider_h
    y_bot_lbl = y_bot_hdr + header_h
    y_bot_vid = y_bot_lbl + label_h

    views = ("side_2d", "angle_3d", "smart_track")
    for f in range(total_frames):
        canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:] = bg_color

        # Top row: Iter 20,000
        canvas[y_top_hdr:y_top_hdr + header_h, :] = top_header
        canvas[y_top_lbl:y_top_lbl + label_h, :] = lbl_strip
        for i, mode in enumerate(views):
            x = pad + i * (panel_w + gap)
            canvas[y_top_vid:y_top_vid + panel_h, x:x + panel_w] = clips_top[mode][f]

        # Middle divider
        canvas[y_div:y_div + divider_h, pad:canvas_w - pad] = line_color

        # Bottom row: Best Policy
        canvas[y_bot_hdr:y_bot_hdr + header_h, :] = bot_header
        canvas[y_bot_lbl:y_bot_lbl + label_h, :] = lbl_strip
        for i, mode in enumerate(views):
            x = pad + i * (panel_w + gap)
            canvas[y_bot_vid:y_bot_vid + panel_h, x:x + panel_w] = clips_bot[mode][f]

        out_frames.append(canvas)

    imageio.mimsave(out_path, out_frames, fps=fps, macro_block_size=1)
    print(f"\n[DONE] Saved comparison sheet -> {out_path} ({canvas_w}x{canvas_h}, {duration_s}s)")


if __name__ == "__main__":
    main()
