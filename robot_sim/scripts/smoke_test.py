"""Smoke test: load Panda, step physics, render RGB-D, test occlusion ray."""
import os
import numpy as np
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "assets", "mujoco_menagerie-main",
                   "franka_emika_panda", "scene.xml")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

model = mujoco.MjModel.from_xml_path(XML)
data = mujoco.MjData(model)

print("nq=%d nv=%d nu=%d nbody=%d ngeom=%d" %
      (model.nq, model.nv, model.nu, model.nbody, model.ngeom))
print("timestep=%.4f" % model.opt.timestep)
print("cameras:", [model.camera(i).name for i in range(model.ncam)])
print("actuators:", [model.actuator(i).name for i in range(model.nu)])

# random controls for 200 steps
rng = np.random.default_rng(0)
for _ in range(200):
    data.ctrl[:] = rng.uniform(-1, 1, model.nu) * 0.5
    mujoco.mj_step(model, data)
print("after 200 steps, qpos[:7] =", np.round(data.qpos[:7], 3))
print("ee site:", [model.site(i).name for i in range(model.nsite)][:6])

# render RGB + depth
renderer = mujoco.Renderer(model, height=256, width=256)
renderer.update_scene(data)
rgb = renderer.render().copy()

depth = None
try:
    renderer.enable_depth_rendering()
    renderer.update_scene(data)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
except Exception as e:
    print("depth rendering failed:", e)

cv2.imwrite(os.path.join(OUT, "smoke_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
if depth is not None:
    d = depth.astype(np.float32)
    d = (255 * (1 - np.clip(d / np.percentile(d, 95), 0, 1))).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "smoke_depth.png"), d)
    print("depth range: %.3f .. %.3f m" % (depth.min(), depth[depth > 0].max()))

# occlusion ray test from a point above towards the robot base
pnt = np.array([0.0, 0.0, 1.5])
vec = np.array([0.0, 0.0, -1.0])
dist = 3.0
geomid = np.zeros(1, dtype=np.int32)
hit_dist = mujoco.mj_ray(model, data, pnt, vec, None, 1, -1, geomid)
print("ray hit geom=%d at %.3f m" % (geomid[0], hit_dist))
print("RGB saved:", os.path.join(OUT, "smoke_rgb.png"))
print("OK")
