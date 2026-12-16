"""Firmware-validated kinematics + Unity meshes attached at the CAD pose."""
import os
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm_z")
LINK = os.path.join(ROOT, "assets", "fw_visual")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(LINK, exist_ok=True)

# firmware pose that matches the CAD assembly (initPose with J1=-90 or 0?)
Q_REF = np.deg2rad([0.0, 0.0, 90.0, 0.0, 0.0, 0.0])

ATTACH = {
    "l1": ["dummy_j1"],
    "l2": ["dummy_j2_j3"],
    "l3": ["dummy_j4"],
    "a4": ["dummy_j5"],
    "a5": ["dummy_j6"],
}

spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
model0 = spec.compile()
data0 = mujoco.MjData(model0)
data0.qpos[:6] = Q_REF
mujoco.mj_forward(model0, data0)
tool = data0.site_xpos[mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_SITE, "tool")]
print("tool at q_ref", np.round(tool, 3))

for body, groups in ATTACH.items():
    bid = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, body)
    p = data0.xpos[bid].copy()
    R = data0.xmat[bid].reshape(3, 3).copy()
    for grp in groups:
        g = trimesh.load(os.path.join(MESH, grp + ".stl"))
        vl = (np.array(g.vertices, float) - p) @ R
        fn = body + "_" + grp + ".stl"
        trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
        mm = spec.add_mesh(); mm.name = body + "_" + grp
        mm.file = "fw_visual/" + fn
        gg = spec.body(body).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
        gg.meshname = body + "_" + grp; gg.contype = 0; gg.conaffinity = 0
        gg.rgba = [0.86, 0.88, 0.92, 1]
        print("attached", grp, "->", body)

# base mesh in world
b = trimesh.load(os.path.join(MESH, "dummy_base_board.stl"))
trimesh.Trimesh(vertices=np.array(b.vertices), faces=b.faces, process=False).export(
    os.path.join(LINK, "world_base.stl"))
mm = spec.add_mesh(); mm.name = "world_base"; mm.file = "fw_visual/world_base.stl"
gg = spec.worldbody.add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
gg.meshname = "world_base"; gg.contype = 0; gg.conaffinity = 0
gg.rgba = [0.18, 0.18, 0.2, 1]

# D435 on the tool (l6), lighter colour
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.012]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]

m = spec.compile()
d = mujoco.MjData(m)
print("nmesh %d ngeom %d" % (m.nmesh, m.ngeom))

r = mujoco.Renderer(m, 480, 480)
for k, dq in enumerate([np.zeros(6), np.deg2rad([20, 15, -15, 25, 15, 20])]):
    d.qpos[:6] = Q_REF + dq
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.0, 0.0, 0.22]
    cam.distance = 1.0; cam.azimuth = 145; cam.elevation = 10
    r.update_scene(d, camera=cam); _ = r.render()
    r.update_scene(d, camera=cam); img = r.render().copy()
    cv2.imwrite(os.path.join(OUT, "fwvis_%d.png" % k), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(k, round(float(img.mean()), 2))
