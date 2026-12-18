import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("assets/atlas_lite.xml")
data = mujoco.MjData(model)

# Simple proportional hold so the robot stands upright while you inspect it
kp = 0.6
kd = 0.08
rf_ids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, n)
    for n in [
        "rf_l4", "rf_l3", "rf_l2", "rf_l1", "rf_0",
        "rf_r1", "rf_r2", "rf_r3", "rf_r4",
    ]
]
rf_addrs = [model.sensor_adr[i] for i in rf_ids]

with mujoco.viewer.launch_passive(
    model, data, show_left_ui=False, show_right_ui=False
) as viewer:
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -12
    viewer.cam.distance = 3.2
    viewer.cam.lookat[:] = [0.0, 0.0, 0.9]

    step = 0
    while viewer.is_running():
        t0 = time.time()

        # PD hold at default pose (qpos[7:] skips root freejoint pos+quat)
        q_err = -data.qpos[7:]
        qd_err = -data.qvel[6:]
        data.ctrl[:] = np.clip(kp * q_err + kd * qd_err, -1.0, 1.0)

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 125 == 0:
            rays = [round(float(data.sensordata[a]), 2) for a in rf_addrs]
            print("Chest LiDAR (m):", rays)

        step += 1
        sleep_t = model.opt.timestep - (time.time() - t0)
        if sleep_t > 0:
            time.sleep(sleep_t)

