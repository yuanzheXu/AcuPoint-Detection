"""Vision-only tracking: controller sees ONLY rendered RGB-D, never the true head pose."""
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
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

W, H = 320, 240
FOVY = 60.0
fy = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
fx = fy
cx, cy = W / 2, H / 2
renderer = mujoco.Renderer(model, H, W)
renderer.enable_depth_rendering()

BASE = np.array([0.0, 0.40, 0.18])
D_DES = 0.26          # desired stand-off distance (from apparent size/depth)


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=40):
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
                                   np.concatenate([ep, 0.6 * er]))
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return q


def perceive():
    """Render RGB-D from the EE camera and localise the head from pixels only."""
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
        return None, rgb, mask
    u, v = float(xs.mean()), float(ys.mean())
    zs = depth[ys, xs]
    zs = zs[np.isfinite(zs) & (zs > 0.02)]
    if len(zs) < 20:
        return None, rgb, mask
    Z = float(np.median(zs))
    # back-project pixel through camera intrinsics
    pc = np.array([(u - cx) / fx * Z, -(v - cy) / fy * Z, -Z])
    R = data.cam_xmat[cid].reshape(3, 3)
    P = data.cam_xpos[cid] + R @ pc
    return (u, v, Z, P, len(xs)), rgb, mask


viewer = mujoco.viewer.launch_passive(model, data)
viewer.cam.lookat[:] = [0.0, 0.30, 0.22]
viewer.cam.distance = 1.0
viewer.cam.azimuth = 130
viewer.cam.elevation = 10
print("vision-only tracker: controller never reads the true head pose")

data.mocap_pos[mid] = BASE
data.mocap_quat[mid] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
mujoco.mj_forward(model, data)
q = ik(np.array([0.0, 0.08, 0.29]), look_at_R(np.array([0.0, 1.0, 0.02])), np.zeros(6))
data.qpos[:6] = q
mujoco.mj_forward(model, data)
t = 0.0
dt = 1 / 30
k = 0
errs = []
while viewer.is_running():
    # ---- head moves (the controller is NOT told this) ----
    pos = BASE + np.array([0.06 * np.sin(0.6 * t), 0.0, 0.04 * np.sin(0.9 * t)])
    yaw = np.pi / 2 + 0.5 * np.sin(0.5 * t)
    data.mocap_pos[mid] = pos
    data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)

    # ---- perceive from pixels only ----
    det, rgb, mask = perceive()
    if det is not None:
        u, v, Z, P, area = det
        errs.append(np.hypot((u - cx) / fx, (v - cy) / fy))
        C = data.cam_xpos[cid].copy()
        d = P - C; dist = np.linalg.norm(d); d /= dist
        # keep the target centred and at the desired stand-off in depth
        tgt_dist = float(np.clip(Z, 0.18, 0.42))
        C_new = P - tgt_dist * d
        Rd = look_at_R(d)
        q_prev = q.copy()
        q = ik(C_new, Rd, q, iters=120)
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        res = np.linalg.norm(data.site_xpos[sid] - C_new)
        # overlay for the log
        vis = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.circle(vis, (int(u), int(v)), 8, (0, 255, 0), 2)
        cv2.putText(vis, "Z=%.2fm px_err=%.0f" % (Z, np.hypot(u - cx, v - cy)),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(ROOT, "outputs", "vision_live.png"), vis)
        if k % 15 == 0:
            cv2.imwrite(os.path.join(ROOT, "outputs", "vision_%03d.png" % k), vis)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    viewer.sync()
    time.sleep(dt)
    t += dt
    k += 1
    if k % 30 == 0 and errs:
        print("t=%.1fs  px_err %.0f  ik_res %.3f m  dq %.2f  q %s" % (
            t, 1000*np.mean(errs[-30:]), res if 'res' in dir() else -1,
            np.linalg.norm(q-q_prev) if 'q_prev' in dir() else -1, np.round(q,2)))
viewer.close()
