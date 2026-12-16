"""Random head motion + acupoint marker: the camera cursor must stay on the acupoint."""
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

# head with an acupoint marker (Yintang, head-local)
hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.mocap = True
hb.pos = [0.0, 0.42, 0.30]
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.70, 0.58, 1]; hg.contype = 0; hg.conaffinity = 0
AP_LOCAL = np.array([-0.066, 0.0, 0.145])
mg = hb.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
mg.size = [0.006, 0, 0]; mg.pos = AP_LOCAL.tolist(); mg.rgba = [1.0, 0.05, 0.05, 1]
mg.contype = 0; mg.conaffinity = 0

dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0
cm = l6.add_camera(); cm.name = "ee_cam"; cm.pos = [0.0, 0.075, 0.0]
cm.quat = [0.70710678, 0.70710678, 0.0, 0.0]; cm.fovy = 55.0
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.075, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
lt = spec.worldbody.add_light(); lt.pos = [0.3, 0.1, 0.8]; lt.diffuse = [1, 1, 1]
lt2 = spec.worldbody.add_light(); lt2.pos = [-0.3, 0.2, 0.6]; lt2.diffuse = [0.5, 0.5, 0.5]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
mid = model.body("head").mocapid[0]
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

W, H = 320, 240
FOVY = 55.0
fy = (H / 2) / np.tan(np.deg2rad(FOVY) / 2); fx = fy; cx, cy = W / 2, H / 2
renderer = mujoco.Renderer(model, H, W)
BASE = np.array([0.0, 0.40, 0.18])


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=50):
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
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
    mask = (r > 0.4) & (g < 0.35) & (b < 0.35)     # red acupoint marker
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None, rgb
    u, v = float(xs.mean()), float(ys.mean())
    zs = depth[ys, xs]; zs = zs[np.isfinite(zs) & (zs > 0.02)]
    Z = float(np.median(zs)) if len(zs) else 0.3
    pc = np.array([(u - cx) / fx * Z, -(v - cy) / fy * Z, -Z])
    R = data.cam_xmat[cid].reshape(3, 3)
    return (u, v, Z, data.cam_xpos[cid] + R @ pc), rgb


rng = np.random.default_rng(7)
viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.0, 0.30, 0.22]; viewer.cam.distance = 1.0
viewer.cam.azimuth = 130; viewer.cam.elevation = 10
print("random head motion + acupoint cursor")

offset = np.zeros(3); vel = np.zeros(3); yaw = np.pi / 2; yaw_v = 0.0
data.mocap_pos[mid] = BASE
data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
mujoco.mj_forward(model, data)
q = ik(np.array([0.0, 0.10, 0.29]), look_at_R(np.array([0.0, 1.0, 0.02])), np.zeros(6))
data.qpos[:6] = q
errs = []
t = 0.0
k = 0
while viewer.is_running():
    # random smooth head motion
    vel = 0.85 * vel + 0.35 * rng.normal(0, 1, 3) * 0.02
    offset = np.clip(offset + vel, -0.06, 0.06)
    yaw_v = 0.9 * yaw_v + 0.35 * rng.normal(0, 0.06)
    yaw = np.pi / 2 + np.clip(yaw - np.pi / 2 + yaw_v, -0.5, 0.5)
    data.mocap_pos[mid] = BASE + offset
    data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[:6] = q; mujoco.mj_forward(model, data)

    det, rgb = perceive()
    vis = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    # cursor = image centre
    cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 26, 2)
    if det is not None:
        u, v, Z, P = det
        errs.append(np.hypot(u - cx, v - cy))
        cv2.circle(vis, (int(u), int(v)), 5, (0, 0, 255), -1)
        C = data.cam_xpos[cid].copy()
        d = P - C; d /= np.linalg.norm(d)
        q = ik(P - np.clip(Z, 0.16, 0.40) * d, look_at_R(d), q)
        cv2.putText(vis, "LOCKED  err=%.0fpx  Z=%.2fm" % (np.hypot(u - cx, v - cy), Z),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    else:
        cv2.putText(vis, "ACUPOINT LOST", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(ROOT, "outputs", "ap_live.png"), vis)
    if k % 20 == 0:
        cv2.imwrite(os.path.join(ROOT, "outputs", "ap_%03d.png" % k), vis)
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    viewer.sync(); time.sleep(1 / 30)
    t += 1 / 30; k += 1
    if k % 60 == 0 and errs:
        print("t=%.0fs  cursor err %.1f px (mean last 60)  seen %d/%d" % (
            t, np.mean(errs[-60:]), len(errs), k))
viewer.close()
