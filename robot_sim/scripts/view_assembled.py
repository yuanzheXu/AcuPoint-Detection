"""Viewer: assembled Dummy (real STL parts) + head with ears + hand."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))

LINKS = ["l1", "l2", "l3", "a4", "a5", "l6"]
LINKDIR = os.path.join(ROOT, "assets", "dummy", "link_meshes")
for f in sorted(os.listdir(LINKDIR)):
    if not f.endswith(".stl"):
        continue
    name = f[:-4]
    mm = spec.add_mesh()
    mm.name = name
    mm.file = "link_meshes/" + f
    gg = spec.add_geom() if False else None
    if name.startswith("world_"):
        g = spec.worldbody.add_geom()
    else:
        body = name.split("_")[0]
        if body not in LINKS:
            continue
        g = spec.body(body).add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = name
    g.contype = 0
    g.conaffinity = 0
    g.rgba = [0.16, 0.16, 0.18, 1.0] if name.startswith("world_") else [0.86, 0.88, 0.92, 1.0]

# head
HEAD = np.array([0.26, 0.0, 0.26])
hm = spec.add_mesh(); hm.name = "head"; hm.file = "../head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD.tolist()
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1.0]
hs = spec.worldbody.add_body(); hs.pos = [HEAD[0], 0, 0.13]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
gs.size = [0.03, 0.13, 0]; gs.rgba = [0.4, 0.4, 0.45, 1]

# hand (lies flat, palm up)
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "../hand/hand.obj"
hb2 = spec.worldbody.add_body(); hb2.name = "hand"; hb2.pos = [-0.02, 0.30, 0.045]
hb2.quat = [0, 0, 0, 1]
hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
hg2.rgba = [0.88, 0.75, 0.66, 1.0]

l6 = spec.body("l6")
d435 = spec.add_mesh(); d435.name = "d435"; d435.file = "../camera/d435.stl"
d435.scale = [0.001, 0.001, 0.001]
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.012]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.12, 0.12, 0.14, 1.0]
pg = l6.add_geom(); pg.type = mujoco.mjtGeom.mjGEOM_BOX
pg.size = [0.015, 0.010, 0.008]; pg.pos = [0.0, -0.032, 0.012]
pg.quat = [0.0, 1.0, 0.0, 0.0]
pg.contype = 0; pg.conaffinity = 0; pg.rgba = [0.25, 0.25, 0.28, 1.0]
cam = l6.add_camera(); cam.name = "ee_cam"; cam.pos = [0, 0, 0.045]
cam.quat = [0, 1, 0, 0]; cam.fovy = 70.0
st = l6.add_site(); st.name = "cam_site"; st.pos = [0, 0, 0.045]; st.quat = [0, 1, 0, 0]

model = spec.compile()
data = mujoco.MjData(model)
Q0 = np.deg2rad([-90.0, 0.0, 90.0, 0.0, 0.0, 0.0])
data.qpos[:6] = Q0
data.ctrl[:6] = Q0
mujoco.mj_forward(model, data)

if os.environ.get("RENDER_ONLY"):
    r = mujoco.Renderer(model, 480, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.20]
    cam.distance = 1.5
    cam.azimuth = 140
    cam.elevation = 10
    r.update_scene(data, camera=cam)
    img = r.render().copy()
    cv2.imwrite(os.path.join(ROOT, "outputs", "assembled_preview.png"),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("render saved")
    raise SystemExit

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.0, 0.0, 0.20]
viewer.cam.distance = 1.5
viewer.cam.azimuth = 140
viewer.cam.elevation = 10

print("viewer open: assembled dummy + head + hand")
q_cur = Q0.copy()
seq = [(1, 12), (2, -15), (4, 12), (0, 15), (1, -12), (2, 15)]
while viewer.is_running():
    for j, deg in seq:
        q_goal = Q0.copy()
        q_goal[j] += np.deg2rad(deg)
        for a in np.linspace(0, 1, 70):
            data.ctrl[:6] = (1 - a) * q_cur + a * q_goal
            for _ in range(6):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 50)
            if not viewer.is_running():
                break
        q_cur = q_goal.copy()
        for _ in range(20):
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 50)
        if not viewer.is_running():
            break
        # return
        for a in np.linspace(0, 1, 50):
            data.ctrl[:6] = (1 - a) * q_cur + a * Q0
            for _ in range(6):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 50)
        q_cur = Q0.copy()
    if not viewer.is_running():
        break
viewer.close()
print("closed")
