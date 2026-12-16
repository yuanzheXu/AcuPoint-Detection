"""Attach the real Dummy STL parts to the firmware-validated kinematic chain."""
import os
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "dummy", "meshes")
LINK = os.path.join(ROOT, "assets", "dummy", "link_meshes")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(LINK, exist_ok=True)

RX = np.array([[1,0,0],[0,0,-1],[0,1,0]], float)
A = np.array([0.015, -0.035, 0.1265])
Q_REF = np.deg2rad([-90.0, 0.0, 90.0, 0.0, 0.0, 0.0])

ATTACH = {
    "l1": ["j1.stl"],
    "l2": ["j2j3.stl", "shell_a.stl", "shell_b.stl"],
    "l3": ["j4.stl", "j4_flange.stl", "j5_flange.stl"],
    "a4": ["j5a.stl"],
    "a5": ["j5b.stl", "shell_c.stl"],
    "l6": ["j6.stl"],
}
STATIC = ["base.stl", "base_plate.stl"]

spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))
model = spec.compile()
data = mujoco.MjData(model)
data.qpos[:6] = Q_REF
mujoco.mj_forward(model, data)


def bid(n):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)


for body_name, files in ATTACH.items():
    i = bid(body_name)
    p, R = data.xpos[i].copy(), data.xmat[i].reshape(3, 3).copy()
    for f in files:
        mi = trimesh.load(os.path.join(MESH, f))
        v = (np.array(mi.vertices, float) * 0.001) @ RX.T + A
        vl = (v - p) @ R
        name = body_name + "_" + f[:-4]
        trimesh.Trimesh(vertices=vl, faces=mi.faces, process=False).export(
            os.path.join(LINK, name + ".stl"))
        mm = spec.add_mesh()
        mm.name = name
        mm.file = "link_meshes/" + name + ".stl"
        gg = spec.body(body_name).add_geom()
        gg.type = mujoco.mjtGeom.mjGEOM_MESH
        gg.meshname = name
        gg.contype = 0
        gg.conaffinity = 0
        gg.rgba = [0.86, 0.88, 0.92, 1.0]

for f in STATIC:
    mi = trimesh.load(os.path.join(MESH, f))
    v = (np.array(mi.vertices, float) * 0.001) @ RX.T + A
    name = "world_" + f[:-4]
    trimesh.Trimesh(vertices=v, faces=mi.faces, process=False).export(
        os.path.join(LINK, name + ".stl"))
    mm = spec.add_mesh()
    mm.name = name
    mm.file = "link_meshes/" + name + ".stl"
    gg = spec.worldbody.add_geom()
    gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = name
    gg.contype = 0
    gg.conaffinity = 0
    gg.rgba = [0.16, 0.16, 0.18, 1.0]

# head
hm = spec.add_mesh()
hm.name = "head"
hm.file = "../head/head.obj"
hb = spec.worldbody.add_body()
hb.name = "head"
hb.pos = [0.26, 0.0, 0.26]
hg = hb.add_geom()
hg.type = mujoco.mjtGeom.mjGEOM_MESH
hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1.0]

m = spec.compile()
d = mujoco.MjData(m)
print("compiled: nmesh %d ngeom %d" % (m.nmesh, m.ngeom))

r = mujoco.Renderer(m, height=480, width=480)
for k, dq in enumerate([np.zeros(6), np.deg2rad([30, 20, -20, 0, 10, 0])]):
    d.qpos[:6] = Q_REF + dq
    mujoco.mj_forward(m, d)
    cam = mujoco.MjViewCamera() if False else mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.10, 0.25]
    cam.distance = 1.15
    cam.azimuth = 140
    cam.elevation = -15
    r.update_scene(d, camera=cam)
    img = r.render().copy()
    cv2.imwrite(os.path.join(OUT, "real_arm_%d.png" % k), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("saved real_arm_%d.png" % k)
