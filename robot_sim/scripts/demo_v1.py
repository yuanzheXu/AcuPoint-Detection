"""v1: Panda + head sphere + EE camera/projector, IK to an acupoint, projection + occlusion."""
import os
import numpy as np
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "assets", "mujoco_menagerie-main",
                   "franka_emika_panda", "scene.xml")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------- build scene ----------
spec = mujoco.MjSpec.from_file(XML)

HEAD_C = np.array([0.80, 0.0, 0.55])
HEAD_R = 0.11

head = spec.worldbody.add_body()
head.name = "head"
head.pos = HEAD_C.tolist()
g = head.add_geom()
g.type = mujoco.mjtGeom.mjGEOM_SPHERE
g.size = [HEAD_R, 0, 0]
g.rgba = [0.85, 0.70, 0.60, 1.0]
g.contype = 1
g.conaffinity = 1

stand = spec.worldbody.add_body()
stand.name = "stand"
stand.pos = [HEAD_C[0], HEAD_C[1], 0.22]
gs = stand.add_geom()
gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
gs.size = [0.03, 0.22, 0]
gs.rgba = [0.4, 0.4, 0.45, 1.0]

# acupoints on the front hemisphere
def surf(direction):
    d = np.array(direction, float)
    d /= np.linalg.norm(d)
    return HEAD_C + HEAD_R * d

ACUPOINTS = {
    "A": surf([-1.0, 0.0, 0.0]),
    "B": surf([-1.0, 0.35, 0.25]),
    "C": surf([-1.0, -0.35, 0.25]),
    "D": surf([-0.9, 0.0, 0.45]),
    "E": surf([-1.0, 0.0, -0.30]),
}
for name, p in ACUPOINTS.items():
    m = head.add_geom()
    m.type = mujoco.mjtGeom.mjGEOM_SPHERE
    m.size = [0.005, 0, 0]
    m.rgba = [0.9, 0.1, 0.1, 1.0]
    m.pos = (p - HEAD_C).tolist()

# EE camera + projector (both look along hand +z, camera convention -z => rotate 180 about x)
hand = spec.body("hand")
CAM_RES = (640, 480)
PROJ_RES = (854, 480)

cam = hand.add_camera()
cam.name = "ee_cam"
cam.pos = [0.0, 0.0, 0.10]
cam.quat = [0.0, 1.0, 0.0, 0.0]
cam.fovy = 55.0

proj = hand.add_camera()
proj.name = "ee_proj"
proj.pos = [0.0, -0.09, 0.10]
proj.quat = [0.0, 1.0, 0.0, 0.0]
proj.fovy = 50.0

model = spec.compile()
data = mujoco.MjData(model)
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
proj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_proj")
head_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head")

# use a site to run IK on the camera pose
# (site must exist as well; add to hand)
site = hand.add_site()
site.name = "cam_site"
site.pos = [0.0, 0.0, 0.10]
site.quat = [0.0, 1.0, 0.0, 0.0]
model = spec.compile()  # recompile to include the site
data = mujoco.MjData(model)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
proj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_proj")
head_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")

# ---------- IK ----------
def look_at_R(forward, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(forward, float)          # camera z is backwards
    z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)

def ik(site_id, p_des, R_des, q0, iters=400):
    lo = model.jnt_range[:7, 0].copy()
    hi = model.jnt_range[:7, 1].copy()
    q = q0.copy()
    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        ep = p_des - data.site_xpos[site_id]
        R = data.site_xmat[site_id].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) +
                    np.cross(R[:, 1], R_des[:, 1]) +
                    np.cross(R[:, 2], R_des[:, 2]))
        if np.linalg.norm(ep) < 5e-5 and np.linalg.norm(er) < 5e-4:
            break
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, site_id)
        J = np.vstack([jp, jr])[:, :7]
        lam = 1e-3
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6),
                                   np.concatenate([ep, er]))
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return q

# ---------- place arm ----------
home = model.key_qpos[0][:7] if model.nkey > 0 else np.zeros(7)
target = ACUPOINTS["A"]
n = (target - HEAD_C) / HEAD_R              # outward normal
cam_p = target + 0.35 * n                  # 35 cm in front of the surface
R_des = look_at_R(-n)                      # camera looks toward the head

q = ik(site_id, cam_p, R_des, home.copy())
data.qpos[:7] = q
data.ctrl[:7] = q
for _ in range(800):
    mujoco.mj_step(model, data)

p_now = data.site_xpos[site_id].copy()
R_now = data.site_xmat[site_id].reshape(3, 3)
print("IK pos err  = %.5f m" % np.linalg.norm(p_now - cam_p))
print("IK rot err  = %.5f" % np.linalg.norm(0.5 * (
    np.cross(R_now[:, 0], R_des[:, 0]) + np.cross(R_now[:, 1], R_des[:, 1]) +
    np.cross(R_now[:, 2], R_des[:, 2]))))

# ---------- projection ----------
def intrinsics(res, fovy_deg):
    W, H = res
    fy = (H / 2) / np.tan(np.deg2rad(fovy_deg) / 2)
    fx = fy
    return fx, fy, W / 2, H / 2

def project(p_world, cam_xpos, cam_xmat, K):
    fx, fy, cx, cy = K
    R = cam_xmat.reshape(3, 3)
    p_cam = R.T @ (p_world - cam_xpos)
    depth = -p_cam[2]
    if depth <= 0:
        return None, depth
    u = fx * p_cam[0] / depth + cx
    v = fy * (-p_cam[1]) / depth + cy
    return np.array([u, v]), depth

K_cam = intrinsics(CAM_RES, 55.0)
K_proj = intrinsics(PROJ_RES, 50.0)

cam_pos, cam_mat = data.cam_xpos[cam_id].copy(), data.cam_xmat[cam_id].copy()
proj_pos, proj_mat = data.cam_xpos[proj_id].copy(), data.cam_xmat[proj_id].copy()

print("\nname   cam_px          proj_px         depth   visible")
results = {}
for name, p in ACUPOINTS.items():
    uv_c, d = project(p, cam_pos, cam_mat, K_cam)
    uv_p, _ = project(p, proj_pos, proj_mat, K_proj)
    # occlusion: ray from projector to the point
    vec = p - proj_pos
    dist = np.linalg.norm(vec)
    gid = np.zeros(1, dtype=np.int32)
    hit = mujoco.mj_ray(model, data, proj_pos, vec / dist, None, 1, -1, gid)
    # visible iff the first thing the projector ray hits belongs to the head
    visible = gid[0] >= 0 and model.geom_bodyid[gid[0]] == head_body_id
    results[name] = (uv_c, uv_p, d, visible, hit, dist)
    print("%s  %s  %s  %.3f  %s (hit %.3f / %.3f)" % (
        name, np.round(uv_c, 1) if uv_c is not None else None,
        np.round(uv_p, 1) if uv_p is not None else None,
        d, visible, hit, dist))

# ---------- render from EE camera ----------
renderer = mujoco.Renderer(model, height=CAM_RES[1], width=CAM_RES[0])
renderer.update_scene(data, camera="ee_cam")
img = renderer.render().copy()

for name, (uv_c, uv_p, d, visible, hit, dist) in results.items():
    if uv_c is None:
        continue
    u, v = int(round(uv_c[0])), int(round(uv_c[1]))
    color = (0, 255, 0) if visible else (0, 0, 255)
    cv2.circle(img, (u, v), 7, color, 2)
    cv2.putText(img, name, (u + 9, v - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1, cv2.LINE_AA)

cv2.circle(img, (int(K_cam[2]), int(K_cam[3])), 3, (255, 0, 0), -1)
cv2.imwrite(os.path.join(OUT, "demo_v1.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("\nsaved:", os.path.join(OUT, "demo_v1.png"))
print("final hand qpos:", np.round(data.qpos[:7], 3))
