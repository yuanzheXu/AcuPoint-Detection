"""Moving head: the arm keeps its camera aimed at the (moving) target via per-step IK."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False

# moving head on a mocap body
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"
hb.mocap = True
hb.pos = [0.0, 0.42, 0.30]
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hg.contype = 0; hg.conaffinity = 0

# camera + site
dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"; dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.045, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
mid = model.body("head").mocapid[0]
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
print("mocap id", mid, "njnt", model.njnt)

BASE = np.array([0.0, 0.40, 0.18])
FACE_LOCAL = np.array([-0.056, 0.0, 0.11])   # face centre in head local frame
NORMAL_LOCAL = np.array([-1.0, 0.0, 0.0])    # face outward normal in head local
DIST = 0.24


def qrot(q, v):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ v


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=80):
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        ep = pd - data.site_xpos[sid]
        R = data.site_xmat[sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) +
                    np.cross(R[:, 2], Rd[:, 2]))
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 2e-3:
            break
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        J = np.vstack([jp, jr])[:, :6]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6),
                                   np.concatenate([ep, 0.5 * er]))
        q = np.clip(q + np.clip(dq, -0.08, 0.08), lo, hi)
    return q


viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.0, 0.30, 0.25]
viewer.cam.distance = 1.1
viewer.cam.azimuth = 135
viewer.cam.elevation = 10
print("viewer open: head moves, arm follows")

q = np.zeros(6)
t = 0.0
dt = 1 / 50
errs = []
while viewer.is_running():
    # head motion: small lateral/vertical bob + yaw
    pos = BASE + np.array([0.05 * np.sin(0.6 * t), 0.0, 0.03 * np.sin(0.9 * t)])
    yaw = np.pi / 2 + 0.45 * np.sin(0.5 * t)
    quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    data.mocap_pos[mid] = pos
    data.mocap_quat[mid] = quat
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    # target camera pose
    face = pos + qrot(quat, FACE_LOCAL)
    n = qrot(quat, NORMAL_LOCAL)
    cam_target = face + DIST * n
    Rd = look_at_R(-n)
    q = ik(cam_target, Rd, q)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    err = np.linalg.norm(data.site_xpos[sid] - cam_target)
    errs.append(err)
    viewer.sync()
    time.sleep(dt)
    t += dt
    if int(t * 50) % 150 == 0 and len(errs) > 5:
        print("t=%.1fs  aim err %.1f mm" % (t, 1000 * np.mean(errs[-50:])))
viewer.close()
