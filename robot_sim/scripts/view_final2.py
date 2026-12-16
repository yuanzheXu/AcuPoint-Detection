"""Viewer with the corrected two-body arm chain + head + hand + D435."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import trimesh
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK = os.path.join(ROOT, "assets", "unity_arm_link2")

CHAIN = [
    ("j1", "world", (0.000, 0.000, 0.109), (1, 0, 0, 0), (0, 0, 1), "dummy_j1"),
    ("j2", "l1",    (0.035, 0.000, 0.000), (1, 0, 0, 0), (1, 0, 0), "dummy_j2_j3"),
    ("j3", "l2",    (0.000, 0.000, 0.146), (0.70710678, 0, 0.70710678, 0), (1, 0, 0), None),
    ("j4", "l3",    (-0.052, 0.000, 0.000), (1, 0, 0, 0), (0, -1, 0), "dummy_j4"),
    ("j5", "l4",    (0.000, 0.000, 0.115), (1, 0, 0, 0), (0, 0, 1), "dummy_j5"),
    ("j6", "l5",    (0.000, 0.000, 0.072), (1, 0, 0, 0), (1, 0, 0), None),
]
LIMITS = {"j1": (-3.14159, 3.29867), "j2": (-2.96706, 2.96706), "j3": (-1.309, 1.67552),
          "j4": (0.0, 3.14159), "j5": (-3.14159, 3.14159), "j6": (-1.74533, 2.0944)}

spec = mujoco.MjSpec()
spec.compiler.degree = False
spec.meshdir = os.path.join(ROOT, "assets")
spec.option.timestep = 0.002

m0 = spec.add_mesh(); m0.name = "dummy_base_board"; m0.file = "unity_arm_z/dummy_base_board.stl"
bg = spec.worldbody.add_geom(); bg.type = mujoco.mjtGeom.mjGEOM_MESH
bg.meshname = "dummy_base_board"; bg.contype = 0; bg.conaffinity = 0; bg.rgba = [0.18, 0.18, 0.2, 1]

parent = "world"
for name, pname, pos, quat, axis, grp in CHAIN:
    jb = spec.worldbody.add_body() if parent == "world" else spec.body(parent).add_body()
    jb.name = name
    jb.pos = list(pos)
    j = jb.add_joint(); j.name = "joint_" + name; j.axis = list(axis); j.range = list(LIMITS[name])
    mg = jb.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.002, 0, 0]; mg.contype = 0; mg.conaffinity = 0; mg.rgba = [0.2, 0.2, 0.2, 1]
    lb = jb.add_body(); lb.name = "l" + name[1:]; lb.quat = list(quat)
    parent = lb.name

model0 = spec.compile(); data0 = mujoco.MjData(model0); mujoco.mj_forward(model0, data0)
for name, pname, pos, quat, axis, grp in CHAIN:
    if grp is None:
        continue
    link = "l" + name[1:]
    fn = link + "_" + grp + ".stl"
    mm = spec.add_mesh(); mm.name = link + "_" + grp; mm.file = "unity_arm_link2/" + fn
    gg = spec.body(link).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = link + "_" + grp; gg.contype = 0; gg.conaffinity = 0
    gg.rgba = [0.86, 0.88, 0.92, 1]

# wrist hand group shares l5 so the wrist stays connected
bid5 = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, "l5")
p5 = data0.xpos[bid5].copy(); R5 = data0.xmat[bid5].reshape(3, 3).copy()
g6 = trimesh.load(os.path.join(ROOT, "assets", "unity_arm_z", "dummy_j6.stl"))
vl6 = (np.array(g6.vertices, float) - p5) @ R5
trimesh.Trimesh(vertices=vl6, faces=g6.faces, process=False).export(os.path.join(LINK, "l5_dummy_j6.stl"))
mm6 = spec.add_mesh(); mm6.name = "l5_dummy_j6"; mm6.file = "unity_arm_link2/l5_dummy_j6.stl"
gg6 = spec.body("l5").add_geom(); gg6.type = mujoco.mjtGeom.mjGEOM_MESH
gg6.meshname = "l5_dummy_j6"; gg6.contype = 0; gg6.conaffinity = 0
gg6.rgba = [0.86, 0.88, 0.92, 1]

# head
HEAD = np.array([0.30, 0.0, 0.16])
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD.tolist()
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [HEAD[0], 0, 0.08]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.08, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

# hand, dorsum up
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
hb2 = spec.worldbody.add_body(); hb2.name = "hand"
hb2.pos = [-0.04, 0.26, 0.045]
hb2.quat = [0.0, 0.0, 1.0, 0.0]
hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
hg2.rgba = [0.88, 0.75, 0.66, 1]

# second hand, palm up (for LU10 / HT7)
hb3 = spec.worldbody.add_body(); hb3.name = "hand_palm"
hb3.pos = [-0.04, 0.64, 0.045]
hb3.quat = [1.0, 0.0, 0.0, 0.0]
hg3 = hb3.add_geom(); hg3.type = mujoco.mjtGeom.mjGEOM_MESH; hg3.meshname = "hand"
hg3.rgba = [0.88, 0.75, 0.66, 1]

# D435 on l6
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.012]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.12, 0.12, 0.14, 1]

model = spec.compile(); data = mujoco.MjData(model)
print("nmesh %d ngeom %d" % (model.nmesh, model.ngeom))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.10, 0.40, 0.12]
viewer.cam.distance = 2.2
viewer.cam.azimuth = 135
viewer.cam.elevation = 15
print("viewer open")
q_cur = np.zeros(6)
seq = [(0, 25), (1, 20), (2, 20), (3, 25), (4, 20), (5, 30)]
while viewer.is_running():
    for j, deg in seq:
        q_goal = np.zeros(6); q_goal[j] = np.deg2rad(deg)
        for a in np.linspace(0, 1, 60):
            data.qpos[:6] = (1 - a) * q_cur + a * q_goal
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = q_goal.copy(); time.sleep(0.5)
        for a in np.linspace(0, 1, 40):
            data.qpos[:6] = (1 - a) * q_cur
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
        q_cur = np.zeros(6)
    if not viewer.is_running(): break
viewer.close()
