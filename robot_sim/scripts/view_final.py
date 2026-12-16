"""Final scene: Unity-exported Dummy arm + head (ears) + hand + D435."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK = os.path.join(ROOT, "assets", "unity_arm_link")

CHAIN = [
    ("j1", "world", (0.000, 0.000, 0.109), (1, 0, 0, 0), (0, 0, 1), "dummy_j1"),
    ("j2", "j1",    (0.035, 0.000, 0.000), (1, 0, 0, 0), (0, -1, 0), "dummy_j2_j3"),
    ("j3", "j2",    (0.000, 0.000, 0.146), (0.70710678, 0, 0.70710678, 0), (0, -1, 0), "dummy_j4"),
    ("j4", "j3",    (-0.052, 0.000, 0.000), (1, 0, 0, 0), (0, 0, 1), "dummy_j5"),
    ("j5", "j4",    (0.000, 0.000, 0.115), (1, 0, 0, 0), (0, -1, 0), "dummy_j6"),
    ("j6", "j5",    (0.000, 0.000, 0.072), (1, 0, 0, 0), (0, 0, 1), None),
]
LIMITS = {"j1": (-3.14159, 3.29867), "j2": (-2.96706, 2.96706), "j3": (-1.309, 1.67552),
          "j4": (0.0, 3.14159), "j5": (-3.14159, 3.14159), "j6": (-1.74533, 2.0944)}

spec = mujoco.MjSpec()
spec.meshdir = os.path.join(ROOT, "assets")
spec.option.timestep = 0.002

m0 = spec.add_mesh(); m0.name = "dummy_base_board"; m0.file = "unity_arm_z/dummy_base_board.stl"
bg = spec.worldbody.add_geom(); bg.type = mujoco.mjtGeom.mjGEOM_MESH
bg.meshname = "dummy_base_board"; bg.contype = 0; bg.conaffinity = 0; bg.rgba = [0.18, 0.18, 0.2, 1]

for name, parent, pos, quat, axis, grp in CHAIN:
    body = spec.worldbody.add_body() if parent == "world" else spec.body(parent).add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)
    j = body.add_joint()
    j.name = "joint_" + name
    j.axis = list(axis)
    j.range = list(LIMITS[name])
    mg = body.add_geom()
    mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.003, 0, 0]
    mg.contype = 0
    mg.conaffinity = 0
    mg.rgba = [0.2, 0.2, 0.2, 1]

model0 = spec.compile()
data0 = mujoco.MjData(model0)
mujoco.mj_forward(model0, data0)
toolp = data0.xpos[mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, "j6")]
print("tool default pos", np.round(toolp, 3))

for name, parent, pos, quat, axis, grp in CHAIN:
    if grp is None:
        continue
    bid = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, name)
    p = data0.xpos[bid].copy(); R = data0.xmat[bid].reshape(3, 3).copy()
    import trimesh
    g = trimesh.load(os.path.join(ROOT, "assets", "unity_arm_z", grp + ".stl"))
    vl = (np.array(g.vertices, float) - p) @ R
    fn = name + "_" + grp + ".stl"
    trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
    mm = spec.add_mesh(); mm.name = name + "_" + grp; mm.file = "unity_arm_link/" + fn
    gg = spec.body(name).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = name + "_" + grp; gg.contype = 0; gg.conaffinity = 0
    gg.rgba = [0.86, 0.88, 0.92, 1]

# head
HEAD = np.array([0.28, 0.0, 0.16])
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD.tolist()
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [HEAD[0], 0, 0.08]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.08, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

# hand: dorsum up (rotate 180 about long axis y)
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
hb2 = spec.worldbody.add_body(); hb2.name = "hand"
hb2.pos = [-0.02, 0.30, 0.045]
hb2.quat = [0.0, 0.0, 1.0, 0.0]
hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
hg2.rgba = [0.88, 0.75, 0.66, 1]

# D435 on the tool
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
j6 = spec.body("j6")
dg = j6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.012]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.12, 0.12, 0.14, 1]

model = spec.compile()
data = mujoco.MjData(model)
print("final nmesh %d ngeom %d" % (model.nmesh, model.ngeom))

if os.environ.get("RENDER_ONLY"):
    r = mujoco.Renderer(model, 480, 480)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.12, 0.05, 0.16]
    cam.distance = 1.05; cam.azimuth = 140; cam.elevation = 10
    r.update_scene(data, camera=cam); _ = r.render()
    r.update_scene(data, camera=cam); img = r.render().copy()
    cv2.imwrite(os.path.join(ROOT, "outputs", "final_scene.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("render saved", img.mean())
    raise SystemExit

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.12, 0.09, 0.16]
viewer.cam.distance = 1.7
viewer.cam.azimuth = 140
viewer.cam.elevation = 10
print("viewer open")
q_cur = np.zeros(6)
seq = [(0, 20), (1, -18), (2, 20), (3, 25), (4, -18), (5, 30)]
while viewer.is_running():
    for j, deg in seq:
        q_goal = np.zeros(6); q_goal[j] = np.deg2rad(deg)
        for a in np.linspace(0, 1, 70):
            data.qpos[:6] = (1 - a) * q_cur + a * q_goal
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = q_goal.copy()
        time.sleep(0.6)
        for a in np.linspace(0, 1, 50):
            data.qpos[:6] = (1 - a) * q_cur
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
        q_cur = np.zeros(6)
    if not viewer.is_running(): break
viewer.close()
