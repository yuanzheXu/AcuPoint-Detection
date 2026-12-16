"""Tracking with the connected Unity chain (measured axes) + head/hands + camera."""
import os
import time
import numpy as np
import trimesh
import mujoco
import mujoco.viewer
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm_z")
LINK = os.path.join(ROOT, "assets", "unity_arm_link2")

CHAIN = [
    ("j1", "world", (0.000, 0.000, 0.109), (1, 0, 0, 0), (0, 0, 1), "dummy_j1"),
    ("j2", "l1",    (0.035, 0.000, 0.000), (1, 0, 0, 0), (1, 0, 0), "dummy_j2_j3"),
    ("j3", "l2",    (0.000, 0.000, 0.146), (0.70710678, 0, 0.70710678, 0), (1, 0, 0), None),
    ("j4", "l3",    (-0.052, 0.000, 0.000), (1, 0, 0, 0), (0, -1, 0), "dummy_j4"),
    ("j5", "l4",    (0.000, 0.000, 0.115), (1, 0, 0, 0), (0, 0, 1), "dummy_j5"),
    ("j6", "l5",    (0.000, 0.000, 0.072), (1, 0, 0, 0), (0, 0, 1), None),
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
    jb.name = name; jb.pos = list(pos)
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
# hand group shares l5
mm6 = spec.add_mesh(); mm6.name = "l5_dummy_j6"; mm6.file = "unity_arm_link2/l5_dummy_j6.stl"
gg6 = spec.body("l5").add_geom(); gg6.type = mujoco.mjtGeom.mjGEOM_MESH
gg6.meshname = "l5_dummy_j6"; gg6.contype = 0; gg6.conaffinity = 0; gg6.rgba = [0.86, 0.88, 0.92, 1]

# head
HEAD = np.array([0.28, 0.0, 0.10])
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD.tolist()
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [HEAD[0], 0, 0.05]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.05, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

# hands
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
for nm, pos, qu in [("hand_d", (-0.08, 0.22, 0.045), [0, 0, 1, 0]),
                    ("hand_p", (0.10, 0.22, 0.045), [1, 0, 0, 0])]:
    hb2 = spec.worldbody.add_body(); hb2.name = nm; hb2.pos = list(pos); hb2.quat = qu
    hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
    hg2.rgba = [0.88, 0.75, 0.66, 1]

# camera on l6
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l5")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.084]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.0, 0.084]; cs.quat = [0.0, 1.0, 0.0, 0.0]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

PTS = [
    ("Yintang", HEAD + np.array([-0.066, 0.00, 0.13]), np.array([-0.6, 0.8, 0.0])),
    ("TaiyangL", HEAD + np.array([-0.055, 0.07, 0.12]), np.array([-0.9, 0.4, 0.0])),
    ("EarL", HEAD + np.array([-0.005, 0.10, 0.10]), np.array([-0.8, 0.6, 0.0])),
    ("LI4", np.array([-0.05, 0.30, 0.075]), np.array([0.0, -0.3, 1.0])),
    ("LU10", np.array([0.13, 0.30, 0.070]), np.array([0.0, -0.3, 1.0])),
]
DIST = 0.15


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=600):
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        ep = pd - data.site_xpos[sid]
        R = data.site_xmat[sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) +
                    np.cross(R[:, 2], Rd[:, 2]))
        if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
            break
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        J = np.vstack([jp, jr])[:, :6]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6),
                                   np.concatenate([ep, 0.1 * er]))
        q = np.clip(q + np.clip(dq, -0.12, 0.12), lo, hi)
    return q


rng = np.random.default_rng(0)
plans = []
for name, p, n in PTS:
    n = n / np.linalg.norm(n)
    cp = p + DIST * n
    Rd = look_at_R(-n)
    best, be = None, 9
    for k in range(16):
        q = ik(cp, Rd, np.zeros(6) if k == 0 else rng.uniform(lo, hi))
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        e = np.linalg.norm(data.site_xpos[sid] - cp)
        if e < be:
            best, be = q, e
    plans.append((name, best, be))
    print("%-9s cam err %.4f m" % (name, be))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.08, 0.20, 0.15]
viewer.cam.distance = 1.7
viewer.cam.azimuth = 135
viewer.cam.elevation = 15
print("viewer open, tracking")
data.qpos[:6] = plans[0][1]
q_cur = plans[0][1].copy()
while viewer.is_running():
    for name, q_goal, err in plans:
        for a in np.linspace(0, 1, 70):
            data.qpos[:6] = (1 - a) * q_cur + a * q_goal
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = q_goal.copy()
        for _ in range(20):
            mujoco.mj_forward(model, data); viewer.sync(); time.sleep(1 / 50)
        if not viewer.is_running(): break
    if not viewer.is_running(): break
viewer.close()
