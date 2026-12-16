"""Rebuild Dummy arm: joint body + link body, axes explicit in parent frame."""
import os
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm_z")
LINK = os.path.join(ROOT, "assets", "unity_arm_link2")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(LINK, exist_ok=True)

# (joint name, parent link, joint pos, link quat, joint axis, mesh group)
# z-up frame; q3 = R_y(-90) is the elbow neutral bend
CHAIN = [
    ("j1", "world", (0.000, 0.000, 0.109), (1, 0, 0, 0), (0, 0, 1), "dummy_j1"),
    ("j2", "l1",    (0.035, 0.000, 0.000), (1, 0, 0, 0), (0, 1, 0), "dummy_j2_j3"),
    ("j3", "l2",    (0.000, 0.000, 0.146), (0.70710678, 0, 0.70710678, 0), (0, 1, 0), "dummy_j4"),
    ("j4", "l3",    (-0.052, 0.000, 0.000), (1, 0, 0, 0), (0, 0, 1), "dummy_j5"),
    ("j5", "l4",    (0.000, 0.000, 0.115), (1, 0, 0, 0), (0, 1, 0), "dummy_j6"),
    ("j6", "l5",    (0.000, 0.000, 0.072), (1, 0, 0, 0), (0, 0, 1), None),
]
LIMITS = {"j1": (-3.14159, 3.29867), "j2": (-2.96706, 2.96706), "j3": (-1.309, 1.67552),
          "j4": (0.0, 3.14159), "j5": (-3.14159, 3.14159), "j6": (-1.74533, 2.0944)}

spec = mujoco.MjSpec()
spec.compiler.degree = False
spec.meshdir = os.path.join(ROOT, "assets")

m0 = spec.add_mesh(); m0.name = "dummy_base_board"; m0.file = "unity_arm_z/dummy_base_board.stl"
bg = spec.worldbody.add_geom(); bg.type = mujoco.mjtGeom.mjGEOM_MESH
bg.meshname = "dummy_base_board"; bg.contype = 0; bg.conaffinity = 0; bg.rgba = [0.18, 0.18, 0.2, 1]

parent = "world"
for name, _, pos, quat, axis, grp in CHAIN:
    jb = spec.worldbody.add_body() if parent == "world" else spec.body(parent).add_body()
    jb.name = name
    jb.pos = list(pos)
    j = jb.add_joint()
    j.name = "joint_" + name
    j.axis = list(axis)
    j.range = list(LIMITS[name])
    mg = jb.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.002, 0, 0]; mg.contype = 0; mg.conaffinity = 0; mg.rgba = [0.2, 0.2, 0.2, 1]

    lb = jb.add_body()
    lb.name = "l" + name[1:]
    lb.quat = list(quat)
    parent = lb.name

model0 = spec.compile()
data0 = mujoco.MjData(model0)
mujoco.mj_forward(model0, data0)
tool = data0.xpos[mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, "l6")]
print("tool default", np.round(tool, 3))

for name, _, pos, quat, axis, grp in CHAIN:
    if grp is None:
        continue
    link = "l" + name[1:]
    bid = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, link)
    p = data0.xpos[bid].copy(); R = data0.xmat[bid].reshape(3, 3).copy()
    g = trimesh.load(os.path.join(MESH, grp + ".stl"))
    vl = (np.array(g.vertices, float) - p) @ R
    fn = link + "_" + grp + ".stl"
    trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
    mm = spec.add_mesh(); mm.name = link + "_" + grp; mm.file = "unity_arm_link2/" + fn
    gg = spec.body(link).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = link + "_" + grp; gg.contype = 0; gg.conaffinity = 0
    gg.rgba = [0.86, 0.88, 0.92, 1]

m = spec.compile()
d = mujoco.MjData(m)
print("nmesh %d ngeom %d" % (m.nmesh, m.ngeom))

r = mujoco.Renderer(m, 480, 480)
for k, q in enumerate([[0, 0, 0, 0, 0, 0], [0, -0.3, 0.3, 0.4, 0.3, 0.5]]):
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.04, 0.0, 0.16]
    cam.distance = 1.0; cam.azimuth = 145; cam.elevation = 10
    r.update_scene(d, camera=cam); _ = r.render()
    r.update_scene(d, camera=cam); img = r.render().copy()
    print(k, round(float(img.mean()), 2))
    cv2.imwrite(os.path.join(OUT, "arm2_%d.png" % k), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
