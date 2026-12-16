"""Load the frozen scene XML (no rebuilding) and animate the 6 joints."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "assets", "cad_arm.xml"))
data = mujoco.MjData(model)
print("loaded cad_arm.xml: njnt=%d ngeom=%d" % (model.njnt, model.ngeom))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.06, 0.02, 0.18]
viewer.cam.distance = 0.85
viewer.cam.azimuth = 135
viewer.cam.elevation = 8
print("viewer open")
q0 = np.zeros(6)
q_cur = q0.copy()
seq = [(0, 25), (1, 20), (2, 20), (3, 30), (4, 20), (5, 25)]
while viewer.is_running():
    for j, deg in seq:
        qg = q0.copy(); qg[j] = np.deg2rad(deg)
        for a in np.linspace(0, 1, 60):
            data.qpos[:6] = (1 - a) * q_cur + a * qg
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = qg.copy(); time.sleep(0.4)
        for a in np.linspace(0, 1, 40):
            data.qpos[:6] = (1 - a) * q_cur
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
        q_cur = q0.copy()
    if not viewer.is_running(): break
viewer.close()
