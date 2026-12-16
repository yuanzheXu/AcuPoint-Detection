"""Load the verified CAD arm, add head/hands/camera, track acupoints by IK."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False

# head: bottom at z=0.24, face -y
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"
hb.pos = [0.0, 0.24, 0.24]
hb.quat = [0.70710678, 0.0, 0.0, 0.70710678]   # face -x -> -y
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [0.0, 0.24, 0.12]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.12, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

# hands
hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
for nm, pos, qu in [("hand_d", (0.07, 0.26, 0.045), [0, 0, 1, 0]),
                    ("hand_p", (-0.08, 0.26, 0.045), [1, 0, 0, 0])]:
    hb2 = spec.worldbody.add_body(); hb2.name = nm; hb2.pos = list(pos); hb2.quat = qu
    hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
    hg2.rgba = [0.88, 0.75, 0.66, 1]

# camera + site at the tool (l6)
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.0, 0.0]; dg.quat = [0.70710678, 0.70710678, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.0, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
print("njnt", model.njnt, "ngeom", model.ngeom)

PTS = [
    ("Yintang", np.array([0.00, 0.145, 0.37]), np.array([0.0, -1.0, 0.1])),
    ("TaiyangL", np.array([0.06, 0.155, 0.34]), np.array([0.3, -0.9, 0.0])),
    ("EarL", np.array([0.08, 0.19, 0.33]), np.array([0.6, -0.8, 0.0])),
    ("LI4", np.array([0.07, 0.30, 0.08]), np.array([0.0, -0.3, 1.0])),
    ("LU10", np.array([-0.08, 0.30, 0.07]), np.array([0.0, -0.3, 1.0])),
]
DIST = 0.14


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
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
                                   np.concatenate([ep, 0.3 * er]))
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
viewer.cam.lookat[:] = [0.0, 0.24, 0.22]
viewer.cam.distance = 1.1
viewer.cam.azimuth = 140
viewer.cam.elevation = 10
print("viewer open, tracking")
q_cur = plans[0][1].copy()
data.qpos[:6] = q_cur
while viewer.is_running():
    for name, q_goal, err in plans:
        for a in np.linspace(0, 1, 70):
            data.qpos[:6] = (1 - a) * q_cur + a * q_goal
            mujoco.mj_forward(model, data)
            viewer.sync(); time.sleep(1 / 50)
            if not viewer.is_running(): break
        q_cur = q_goal.copy()
        for _ in range(25):
            mujoco.mj_forward(model, data); viewer.sync(); time.sleep(1 / 50)
        if not viewer.is_running(): break
    if not viewer.is_running(): break
viewer.close()
