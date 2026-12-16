"""Build the arm from measured CAD joint axes/centres (Unity frame, y-up, mm)."""
import os
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm")
LINK = os.path.join(ROOT, "assets", "cad_arm")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(LINK, exist_ok=True)

# measured joint centres (mm, Unity y-up) and snapped axes
JOINTS = [
    ("j1", (-6.3, 80.0, -9.0),   (0, 1, 0), "dummy_j1"),
    ("j2", (-22.3, 104.0, -18.9), (1, 0, 0), "dummy_j2_j3"),
    ("j3", (24.2, 257.5, -32.0), (1, 0, 0), "dummy_j4"),
    ("j4", (0.0, 307.2, -23.2),  (0, 0, 1), "dummy_j5"),
    ("j5", (7.1, 307.0, -149.9), (1, 0, 0), "dummy_j6"),
    ("j6", (6.0, 307.0, -200.0), (0, 0, 1), None),
]
LIMITS = [(-3.14, 3.30), (-2.97, 2.97), (-1.31, 1.68), (0.0, 3.14), (-3.14, 3.14), (-1.75, 2.09)]

def decimate(g, limit=120000, vox=0.8):
    if len(g.faces) <= limit:
        return g
    v = np.round(np.array(g.vertices, float) / vox).astype(np.int64)
    key = v[:, 0] * 1000003 + v[:, 1] * 1009 + v[:, 2]
    _, idx = np.unique(key, return_inverse=True)
    nv = np.zeros((idx.max() + 1, 3))
    np.add.at(nv, idx, np.array(g.vertices, float) / vox)
    nv /= np.bincount(idx).astype(float)[:, None]
    nv *= vox
    f = idx[np.array(g.faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return trimesh.Trimesh(vertices=nv, faces=f, process=False)


spec = mujoco.MjSpec()
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False
spec.option.gravity = [0, 0, -9.81]
R_UP = np.array([[1,0,0],[0,0,-1],[0,1,0]], float)  # y-up -> z-up

b = decimate(trimesh.load(os.path.join(MESH, "dummy_base_board.stl")))
trimesh.Trimesh(vertices=(b.vertices @ R_UP.T) / 1000.0, faces=b.faces, process=False).export(
    os.path.join(LINK, "world_base.stl"))
mm0 = spec.add_mesh(); mm0.name = "world_base"; mm0.file = "cad_arm/world_base.stl"
g0 = spec.worldbody.add_geom(); g0.type = mujoco.mjtGeom.mjGEOM_MESH
g0.meshname = "world_base"; g0.contype = 0; g0.conaffinity = 0; g0.rgba = [0.18, 0.18, 0.2, 1]

parent = "world"
prev = np.zeros(3)
for i, (name, c, axis, grp) in enumerate(JOINTS):
    c = (R_UP @ np.array(c, float)) / 1000.0
    pos = c - prev if i > 0 else c
    jb = spec.worldbody.add_body() if parent == "world" else spec.body(parent).add_body()
    jb.name = name; jb.pos = pos.tolist()
    j = jb.add_joint(); j.name = "joint_" + name; j.axis = (R_UP @ np.array(axis, float)).tolist(); j.range = list(LIMITS[i])
    mg = jb.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.002, 0, 0]; mg.contype = 0; mg.conaffinity = 0; mg.rgba = [0.2, 0.2, 0.2, 1]
    lb = jb.add_body(); lb.name = "l" + name[1:]
    parent = lb.name; prev = c

model0 = spec.compile(); data0 = mujoco.MjData(model0); mujoco.mj_forward(model0, data0)
for i, (name, c, axis, grp) in enumerate(JOINTS):
    if grp is None:
        continue
    link = "l" + name[1:]
    bid = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, link)
    p = data0.xpos[bid].copy(); R = data0.xmat[bid].reshape(3, 3).copy()
    g = decimate(trimesh.load(os.path.join(MESH, grp + ".stl")))
    v = (np.array(g.vertices, float) @ R_UP.T) / 1000.0
    vl = (v - p) @ R
    fn = link + "_" + grp + ".stl"
    trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
    mm = spec.add_mesh(); mm.name = link + "_" + grp; mm.file = "cad_arm/" + fn
    gg = spec.body(link).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = link + "_" + grp; gg.contype = 0; gg.conaffinity = 0
    gg.rgba = [0.86, 0.88, 0.92, 1]

m = spec.compile(); d = mujoco.MjData(m)
print("nmesh %d ngeom %d njnt %d" % (m.nmesh, m.ngeom, m.njnt))
r = mujoco.Renderer(m, 480, 480)
for k, q in enumerate([np.zeros(6), np.deg2rad([0, 20, -15, 30, 20, 25])]):
    d.qpos[:6] = q; mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.0, 0.18, 0.0]
    cam.distance = 0.9; cam.azimuth = 135; cam.elevation = 10
    r.update_scene(d, camera=cam); _ = r.render()
    r.update_scene(d, camera=cam); img = r.render().copy()
    cv2.imwrite(os.path.join(OUT, "cadarm_%d.png" % k), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(k, round(float(img.mean()), 2))
open(os.path.join(ROOT, "assets", "cad_arm.xml"), "w", encoding="utf-8").write(spec.to_xml())
