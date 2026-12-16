"""Baseline: visual servo with an occluding card. Shows it freezes when the face is hidden."""
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False

hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.mocap = True
hb.pos = [0.0, 0.42, 0.30]
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.70, 0.58, 1]; hg.contype = 0; hg.conaffinity = 0

cb = spec.worldbody.add_body(); cb.name = "card"; cb.pos = [0.02, 0.20, 0.26]
cb.mocap = True
cg = cb.add_geom(); cg.type = mujoco.mjtGeom.mjGEOM_BOX
cg.size = [0.075, 0.004, 0.13]; cg.contype = 1; cg.conaffinity = 1
cg.rgba = [0.32, 0.32, 0.36, 1]

dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0
cm = l6.add_camera(); cm.name = "ee_cam"; cm.pos = [0.0, 0.075, 0.0]
cm.quat = [0.70710678, 0.70710678, 0.0, 0.0]; cm.fovy = 60.0
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.075, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]

lt = spec.worldbody.add_light(); lt.pos = [0.3, 0.1, 0.8]; lt.diffuse = [1, 1, 1]
lt2 = spec.worldbody.add_light(); lt2.pos = [-0.3, 0.2, 0.6]; lt2.diffuse = [0.5, 0.5, 0.5]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
mid = model.body("head").mocapid[0]
cmid = model.body("card").mocapid[0]
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

W, H = 320, 240
fy = (H / 2) / np.tan(np.deg2rad(60.0) / 2); fx = fy; cx, cy = W / 2, H / 2
renderer = mujoco.Renderer(model, H, W)
BASE = np.array([0.0, 0.40, 0.18])


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=60):
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        ep = pd - data.site_xpos[sid]
        R = data.site_xmat[sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) +
                    np.cross(R[:, 2], Rd[:, 2]))
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        J = np.vstack([jp, jr])[:, :6]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, 0.6 * er]))
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return q


def perceive():
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="ee_cam")
    rgb = renderer.render().copy().astype(np.float32) / 255.0
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="ee_cam")
    depth = renderer.render().copy().astype(np.float32)
    renderer.disable_depth_rendering()
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r > 0.15) & (r - b > 0.03) & (r - g > 0.005)
    ys, xs = np.nonzero(mask)
    if len(xs) < 40:
        return None, rgb
    u, v = float(xs.mean()), float(ys.mean())
    zs = depth[ys, xs]; zs = zs[np.isfinite(zs) & (zs > 0.02)]
    if len(zs) < 20:
        return None, rgb
    Z = float(np.median(zs))
    pc = np.array([(u - cx) / fx * Z, -(v - cy) / fy * Z, -Z])
    R = data.cam_xmat[cid].reshape(3, 3)
    return (u, v, Z, data.cam_xpos[cid] + R @ pc), rgb


viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.0, 0.30, 0.22]; viewer.cam.distance = 1.0
viewer.cam.azimuth = 130; viewer.cam.elevation = 10
print("servo + card: watch it freeze when the face is hidden")

data.mocap_pos[mid] = BASE
data.mocap_quat[mid] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
mujoco.mj_forward(model, data)
q = ik(np.array([0.0, 0.09, 0.29]), look_at_R(np.array([0.0, 1.0, 0.02])), np.zeros(6))
data.qpos[:6] = q; mujoco.mj_forward(model, data)
t = 0.0; k = 0; lost = 0; total = 0
while viewer.is_running():
    phase = t % 6.0
    card_x = 0.02 if 2.0 < phase < 4.5 else 0.30
    data.mocap_pos[cmid] = [card_x, 0.20, 0.26]
    data.mocap_quat[cmid] = [1, 0, 0, 0]
    pos = BASE + np.array([0.07 * np.sin(0.6 * t), 0.0, 0.05 * np.sin(0.9 * t)])
    yaw = np.pi / 2 + 0.5 * np.sin(0.5 * t)
    data.mocap_pos[mid] = pos
    data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    det, rgb = perceive()
    total += 1
    if det is not None:
        u, v, Z, P = det
        C = data.cam_xpos[cid].copy()
        d = P - C; d /= np.linalg.norm(d)
        q = ik(P - np.clip(Z, 0.18, 0.42) * d, look_at_R(d), q)
        vis = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.circle(vis, (int(u), int(v)), 8, (0, 255, 0), 2)
        cv2.putText(vis, "TRACKING", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        lost += 1
        vis = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(vis, "TARGET LOST - FROZEN", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(ROOT, "outputs", "occl_live.png"), vis)
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    viewer.sync(); time.sleep(1 / 30)
    t += 1 / 30; k += 1
    if k % 60 == 0:
        print("t=%.0fs  lost %d/%d (%.0f%%)" % (t, lost, total, 100 * lost / total))
viewer.close()
