"""v2: Dummy V2 arm + head + EE camera/projector. IK reach + projection + occlusion."""
import os
import numpy as np
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

spec = mujoco.MjSpec.from_file(XML)

HEAD_C = np.array([0.42, 0.0, 0.30])
HEAD_R = 0.09
head = spec.worldbody.add_body()
head.name = "head"
head.pos = HEAD_C.tolist()
g = head.add_geom()
g.type = mujoco.mjtGeom.mjGEOM_SPHERE
g.size = [HEAD_R, 0, 0]
g.rgba = [0.85, 0.70, 0.60, 1.0]

stand = spec.worldbody.add_body()
stand.pos = [HEAD_C[0], 0.0, 0.105]
gs = stand.add_geom()
gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
gs.size = [0.025, 0.105, 0]
gs.rgba = [0.4, 0.4, 0.45, 1.0]

def surf(direction):
    d = np.array(direction, float); d /= np.linalg.norm(d)
    return HEAD_C + HEAD_R * d

ACUPOINTS = {
    "A": surf([-1.0, 0.0, 0.0]),
    "B": surf([-1.0, 0.4, 0.3]),
    "C": surf([-1.0, -0.4, 0.3]),
    "D": surf([-0.9, 0.0, 0.5]),
    "E": surf([-1.0, 0.0, -0.35]),
}
for name, p in ACUPOINTS.items():
    m = head.add_geom()
    m.type = mujoco.mjtGeom.mjGEOM_SPHERE
    m.size = [0.004, 0, 0]
    m.rgba = [0.9, 0.1, 0.1, 1.0]
    m.pos = (p - HEAD_C).tolist()

l6 = spec.body("l6")
CAM_RES = (640, 480)
PROJ_RES = (854, 480)

cam = l6.add_camera()
cam.name = "ee_cam"
cam.pos = [0.0, 0.0, 0.045]
cam.quat = [0.0, 1.0, 0.0, 0.0]
cam.fovy = 70.0

proj = l6.add_camera()
proj.name = "ee_proj"
proj.pos = [0.0, -0.05, 0.045]
proj.quat = [0.0, 1.0, 0.0, 0.0]
proj.fovy = 55.0

site = l6.add_site()
site.name = "cam_site"
site.pos = [0.0, 0.0, 0.045]
site.quat = [0.0, 1.0, 0.0, 0.0]

model = spec.compile()
data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_proj")
head_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")

def look_at_R(forward, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(forward, float); z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)

def ik(p_des, R_des, q0, iters=600):
    lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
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
                                   np.concatenate([ep, er]))
        q = np.clip(q + np.clip(dq, -0.15, 0.15), lo, hi)
    return q

target = ACUPOINTS["A"]
n = (target - HEAD_C) / HEAD_R
cam_p = target + 0.20 * n
R_des = look_at_R(-n)

best, best_err = None, 1e9
rng = np.random.default_rng(0)
for k in range(24):
    q0 = np.zeros(6) if k == 0 else rng.uniform(-1.2, 1.2, 6)
    q = ik(cam_p, R_des, q0)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    err = np.linalg.norm(data.site_xpos[sid] - cam_p)
    if err < best_err:
        best, best_err = q, err
print("IK best pos err = %.4f m  (24 restarts)" % best_err)

data.qpos[:6] = best
data.ctrl[:6] = best
for _ in range(1200):
    mujoco.mj_step(model, data)
print("after servo: err = %.4f m" % np.linalg.norm(data.site_xpos[sid] - cam_p))

def intrinsics(res, fovy):
    W, H = res
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    return f, f, W / 2, H / 2

def project(p, xpos, xmat, K):
    fx, fy, cx, cy = K
    R = xmat.reshape(3, 3)
    pc = R.T @ (p - xpos)
    dep = -pc[2]
    if dep <= 0:
        return None, dep
    return np.array([fx * pc[0] / dep + cx, fy * (-pc[1]) / dep + cy]), dep

Kc, Kp = intrinsics(CAM_RES, 70.0), intrinsics(PROJ_RES, 55.0)
cam_pos, cam_mat = data.cam_xpos[cid].copy(), data.cam_xmat[cid].copy()
proj_pos, proj_mat = data.cam_xpos[pid].copy(), data.cam_xmat[pid].copy()

results = {}
print("\nname  cam_px        proj_px       depth  visible")
for name, p in ACUPOINTS.items():
    uvc, dep = project(p, cam_pos, cam_mat, Kc)
    uvp, _ = project(p, proj_pos, proj_mat, Kp)
    vec = p - proj_pos; dist = np.linalg.norm(vec)
    gid = np.zeros(1, dtype=np.int32)
    hit = mujoco.mj_ray(model, data, proj_pos, vec / dist, None, 1, -1, gid)
    vis = gid[0] >= 0 and model.geom_bodyid[gid[0]] == head_body
    results[name] = (uvc, uvp, dep, vis)
    print("%s  %s  %s  %.3f  %s" % (name, np.round(uvc, 1), np.round(uvp, 1), dep, vis))

renderer = mujoco.Renderer(model, height=CAM_RES[1], width=CAM_RES[0])
renderer.update_scene(data, camera="ee_cam")
img = renderer.render().copy()
for name, (uvc, uvp, dep, vis) in results.items():
    if uvc is None:
        continue
    u, v = int(round(uvc[0])), int(round(uvc[1]))
    col = (0, 255, 0) if vis else (0, 0, 255)
    cv2.circle(img, (u, v), 7, col, 2)
    cv2.putText(img, name, (u + 9, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(OUT, "demo_v2_dummy.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("\nsaved:", os.path.join(OUT, "demo_v2_dummy.png"))
