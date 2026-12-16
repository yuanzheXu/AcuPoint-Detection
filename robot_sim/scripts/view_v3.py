"""Viewer with the firmware-validated kinematics: Dummy arm reaching face/ear points."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))

HEAD = np.array([0.26, 0.0, 0.26])
HEAD_H = 0.202

head = spec.worldbody.add_body()
head.name = "head"
head.pos = HEAD.tolist()
g = head.add_geom()
g.type = mujoco.mjtGeom.mjGEOM_MESH
g.meshname = "head"
g.rgba = [0.86, 0.72, 0.62, 1.0]

stand = spec.worldbody.add_body()
stand.pos = [HEAD[0], 0.0, HEAD_H / 2]
gs = stand.add_geom()
gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
gs.size = [0.028, HEAD_H / 2, 0]
gs.rgba = [0.4, 0.4, 0.45, 1.0]

# attach a head mesh asset to the spec
mesh = spec.add_mesh()
mesh.name = "head"
mesh.file = "../head/head.obj"

CENTER = HEAD + np.array([0.0, 0.0, HEAD_H * 0.5])
# face -x, ears +-y
PTS = {
    "Yintang": (np.array([-0.060, 0.000, 0.130]), np.array([-1.0, 0.0, 0.25])),
    "TaiyangR": (np.array([-0.050, -0.070, 0.110]), np.array([-0.8, -0.6, 0.1])),
    "TaiyangL": (np.array([-0.050, 0.070, 0.110]), np.array([-0.8, 0.6, 0.1])),
    "EarR": (np.array([-0.005, -0.100, 0.090]), np.array([-0.8, -0.6, 0.0])),
    "EarL": (np.array([-0.005, 0.100, 0.090]), np.array([-0.8, 0.6, 0.0])),
}
for name, (off, _n) in PTS.items():
    m = head.add_geom()
    m.type = mujoco.mjtGeom.mjGEOM_SPHERE
    m.size = [0.004, 0, 0]
    m.rgba = [1.0, 0.05, 0.05, 1.0]
    m.pos = (HEAD + off - HEAD).tolist()

l6 = spec.body("l6")
cam = l6.add_camera()
cam.name = "ee_cam"
cam.pos = [0.0, 0.0, 0.045]
cam.quat = [0.0, 1.0, 0.0, 0.0]
cam.fovy = 70.0
site = l6.add_site()
site.name = "cam_site"
site.pos = [0.0, 0.0, 0.045]
site.quat = [0.0, 1.0, 0.0, 0.0]

model = spec.compile()
data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]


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
                                   np.concatenate([ep, 0.5 * er]))
        q = np.clip(q + np.clip(dq, -0.12, 0.12), lo, hi)
    return q


rng = np.random.default_rng(0)
plans = []
for name, (off, ndir) in PTS.items():
    p = HEAD + off
    n = np.array(ndir, float); n /= np.linalg.norm(n)
    cp = p + 0.15 * n
    Rd = look_at_R(-n)
    best, be = None, 9
    for k in range(10):
        q = ik(cp, Rd, np.zeros(6) if k == 0 else rng.uniform(lo, hi))
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        e = np.linalg.norm(data.site_xpos[sid] - cp)
        if e < be:
            best, be = q, e
    plans.append((name, best, be))
    print("IK %-9s err %.4f m" % (name, be))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.20, 0.0, 0.28]
viewer.cam.distance = 0.95
viewer.cam.azimuth = 140
viewer.cam.elevation = -15

data.qpos[:6] = plans[0][1]
data.ctrl[:6] = plans[0][1]
q_cur = plans[0][1].copy()
print("viewer open")
while viewer.is_running():
    for name, q_goal, err in plans:
        for a in np.linspace(0, 1, 80):
            data.ctrl[:6] = (1 - a) * q_cur + a * q_goal
            for _ in range(8):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 45)
            if not viewer.is_running():
                break
        q_cur = q_goal.copy()
        for _ in range(25):
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 45)
        if not viewer.is_running():
            break
viewer.close()
print("closed")
