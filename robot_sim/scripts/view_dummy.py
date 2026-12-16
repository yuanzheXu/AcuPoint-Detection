"""Live MuJoCo viewer: Dummy V2 arm visiting acupoints on the head."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml")

spec = mujoco.MjSpec.from_file(XML)

HEAD_C = np.array([0.36, 0.0, 0.28])
HEAD_R = 0.09

head = spec.worldbody.add_body()
head.name = "head"
head.pos = HEAD_C.tolist()
g = head.add_geom()
g.type = mujoco.mjtGeom.mjGEOM_SPHERE
g.size = [HEAD_R, 0, 0]
g.rgba = [0.85, 0.70, 0.60, 1.0]

stand = spec.worldbody.add_body()
stand.pos = [HEAD_C[0], 0.0, 0.095]
gs = stand.add_geom()
gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
gs.size = [0.025, 0.095, 0]
gs.rgba = [0.4, 0.4, 0.45, 1.0]

def surf(d):
    d = np.array(d, float); d /= np.linalg.norm(d)
    return HEAD_C + HEAD_R * d

ACUPOINTS = {
    "A": surf([-1.0, 0.0, 0.0]),
    "B": surf([-1.0, 0.45, 0.30]),
    "C": surf([-1.0, -0.45, 0.30]),
    "D": surf([-0.9, 0.0, 0.55]),
    "E": surf([-1.0, 0.0, -0.40]),
}
for name, p in ACUPOINTS.items():
    m = head.add_geom()
    m.type = mujoco.mjtGeom.mjGEOM_SPHERE
    m.size = [0.004, 0, 0]
    m.rgba = [1.0, 0.05, 0.05, 1.0]
    m.pos = (p - HEAD_C).tolist()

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


def look_at_R(forward, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(forward, float); z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(p_des, R_des, q0, iters=800):
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        ep = p_des - data.site_xpos[sid]
        R = data.site_xmat[sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1]) +
                    np.cross(R[:, 2], R_des[:, 2]))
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
for name, p in ACUPOINTS.items():
    n = (p - HEAD_C) / HEAD_R
    cam_p = p + 0.16 * n
    R_des = look_at_R(-n)
    best, be = None, 1e9
    for k in range(8):
        q0 = np.zeros(6) if k == 0 else rng.uniform(-1.2, 1.2, 6)
        q = ik(cam_p, R_des, q0)
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        e = np.linalg.norm(data.site_xpos[sid] - cam_p)
        if e < be:
            best, be = q, e
    plans.append((name, best, be))
    print("IK %s: err %.4f m" % (name, be))

viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.28, 0.0, 0.22]
viewer.cam.distance = 0.95
viewer.cam.azimuth = 130
viewer.cam.elevation = -18

data.qpos[:6] = plans[0][1]
data.ctrl[:6] = plans[0][1]
q_cur = plans[0][1].copy()

print("viewer open, looping through acupoints. close the window to stop.")
while viewer.is_running():
    for name, q_goal, err in plans:
        for a in np.linspace(0, 1, 90):
            data.ctrl[:6] = (1 - a) * q_cur + a * q_goal
            for _ in range(8):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 45)
            if not viewer.is_running():
                break
        q_cur = q_goal.copy()
        for _ in range(30):
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1 / 45)
        if not viewer.is_running():
            break

viewer.close()
print("closed")
