"""Arm tracks acupoints on head / hands: camera aims at each point via IK."""
import os
import time
import numpy as np
import trimesh
import mujoco
import mujoco.viewer
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm_z")
LINK = os.path.join(ROOT, "assets", "fw_visual")
Q_REF = np.deg2rad([0.0, 0.0, 90.0, 0.0, 0.0, 0.0])
ATTACH = {"l1": ["dummy_j1"], "l2": ["dummy_j2_j3"], "l3": ["dummy_j4"],
          "a4": ["dummy_j5"], "a5": ["dummy_j6"]}

spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
model0 = spec.compile(); data0 = mujoco.MjData(model0)
data0.qpos[:6] = Q_REF; mujoco.mj_forward(model0, data0)

for body, groups in ATTACH.items():
    bid = mujoco.mj_name2id(model0, mujoco.mjtObj.mjOBJ_BODY, body)
    p = data0.xpos[bid].copy(); R = data0.xmat[bid].reshape(3, 3).copy()
    for grp in groups:
        g = trimesh.load(os.path.join(MESH, grp + ".stl"))
        vl = (np.array(g.vertices, float) - p) @ R
        fn = body + "_" + grp + ".stl"
        trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
        mm = spec.add_mesh(); mm.name = body + "_" + grp; mm.file = "fw_visual/" + fn
        gg = spec.body(body).add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
        gg.meshname = body + "_" + grp; gg.contype = 0; gg.conaffinity = 0
        gg.rgba = [0.86, 0.88, 0.92, 1]

b = trimesh.load(os.path.join(MESH, "dummy_base_board.stl"))
mm = spec.add_mesh(); mm.name = "world_base"; mm.file = "fw_visual/world_base.stl"
gg = spec.worldbody.add_geom(); gg.type = mujoco.mjtGeom.mjGEOM_MESH
gg.meshname = "world_base"; gg.contype = 0; gg.conaffinity = 0; gg.rgba = [0.18, 0.18, 0.2, 1]

# head
HEAD = np.array([0.24, 0.0, 0.18])
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD.tolist()
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [HEAD[0], 0, 0.09]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.09, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

# hands
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
for nm, pos, qu in [("hand_d", (-0.08, 0.22, 0.045), [0, 0, 1, 0]),
                    ("hand_p", (0.10, 0.22, 0.045), [1, 0, 0, 0])]:
    hb2 = spec.worldbody.add_body(); hb2.name = nm; hb2.pos = list(pos); hb2.quat = qu
    hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
    hg2.rgba = [0.88, 0.75, 0.66, 1]

# camera + site on l6
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.012]; dg.quat = [0.0, 1.0, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.0, 0.012]; cs.quat = [0.0, 1.0, 0.0, 0.0]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

# acupoints: (name, position, approach normal)
PTS = [
    ("Yintang", HEAD + np.array([-0.066, 0.00, 0.15]), np.array([-1.0, 0.0, 0.2])),
    ("TaiyangL", HEAD + np.array([-0.055, 0.07, 0.12]), np.array([-0.8, 0.6, 0.1])),
    ("EarL", HEAD + np.array([-0.005, 0.10, 0.10]), np.array([-0.7, 0.7, 0.0])),
    ("LI4", np.array([-0.05, 0.30, 0.075]), np.array([0.0, -0.3, 1.0])),
    ("LU10", np.array([0.13, 0.30, 0.070]), np.array([0.0, -0.3, 1.0])),
]
DIST = 0.16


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
                                   np.concatenate([ep, 0.4 * er]))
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
        q = ik(cp, Rd, Q_REF if k == 0 else rng.uniform(lo, hi))
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        e = np.linalg.norm(data.site_xpos[sid] - cp)
        if e < be:
            best, be = q, e
    plans.append((name, best, be))
    print("%-9s cam err %.4f m" % (name, be))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.08, 0.25, 0.15]
viewer.cam.distance = 1.7
viewer.cam.azimuth = 135
viewer.cam.elevation = 15
print("viewer open, tracking acupoints")
data.qpos[:6] = plans[0][1]; data.ctrl[:6] = plans[0][1]
q_cur = plans[0][1].copy()
while viewer.is_running():
    for name, q_goal, err in plans:
        for a in np.linspace(0, 1, 70):
            data.ctrl[:6] = (1 - a) * q_cur + a * q_goal
            for _ in range(6):
                mujoco.mj_step(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = q_goal.copy()
        for _ in range(30):
            mujoco.mj_step(model, data); viewer.sync(); time.sleep(1 / 50)
        if not viewer.is_running(): break
    if not viewer.is_running(): break
viewer.close()
