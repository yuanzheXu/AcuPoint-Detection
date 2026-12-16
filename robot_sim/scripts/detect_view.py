"""Pick an observation pose that frames a region, render the camera image,
and show where the acupoints fall in it (pseudo-detection ground truth)."""
import os
import numpy as np
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False

hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"
hb.pos = [0.0, 0.42, 0.30]
hb.quat = [0.70710678, 0.0, 0.0, 0.70710678]
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hg.rgba = [0.86, 0.72, 0.62, 1]
hs = spec.worldbody.add_body(); hs.pos = [0.0, 0.42, 0.15]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.15, 0]
gs.rgba = [0.4, 0.4, 0.45, 1]

hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
for nm, pos, qu in [("hand_d", (0.07, 0.26, 0.045), [0, 0, 1, 0]),
                    ("hand_p", (-0.08, 0.26, 0.045), [1, 0, 0, 0])]:
    hb2 = spec.worldbody.add_body(); hb2.name = nm; hb2.pos = list(pos); hb2.quat = qu
    hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
    hg2.rgba = [0.88, 0.75, 0.66, 1]

dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435.stl"
dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, 0.70710678, 0.0, 0.0]
dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.45, 0.47, 0.5, 1]
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.045, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
cm = l6.add_camera(); cm.name = "ee_cam"; cm.pos = [0.0, 0.045, 0.0]
cm.quat = [0.70710678, 0.70710678, 0.0, 0.0]; cm.fovy = 60.0

# lighting + background for photo-like renders
lt = spec.worldbody.add_light()
lt.pos = [0.4, 0.0, 1.0]; lt.diffuse = [1.0, 1.0, 1.0]; lt.ambient = [0.5, 0.5, 0.5]
lt2 = spec.worldbody.add_light()
lt2.pos = [-0.4, 0.1, 0.8]; lt2.diffuse = [0.6, 0.6, 0.6]; lt2.ambient = [0.2, 0.2, 0.2]
spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
spec.visual.headlight.diffuse = [0.8, 0.8, 0.8]
bgb = spec.worldbody.add_body(); bgb.pos = [0.0, 0.9, 0.3]
bgg = bgb.add_geom(); bgg.type = mujoco.mjtGeom.mjGEOM_PLANE
bgg.size = [3, 3, 0.05]; bgg.quat = [0.70710678, 0.70710678, 0.0, 0.0]
bgg.rgba = [0.72, 0.72, 0.74, 1]

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
RES = (640, 480)


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(pd, Rd, q0, iters=500):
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
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return q


def intrinsics(res, fovy):
    W, H = res
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    return f, f, W / 2, H / 2


def project(p, xpos, xmat, K):
    fx, fy, cx, cy = K
    pc = xmat.reshape(3, 3).T @ (p - xpos)
    dep = -pc[2]
    if dep <= 0:
        return None, dep
    return np.array([fx * pc[0] / dep + cx, fy * (-pc[1]) / dep + cy]), dep


# regions: (name, centre, radius, acupoints[(name, pos, normal)])
HEAD_C = np.array([0.0, 0.42, 0.34])
REGIONS = [
    ("head", HEAD_C, 0.11, [
        ("Yintang", np.array([0.00, 0.361, 0.429]), np.array([0.0, -1.0, 0.1])),
        ("TaiyangL", np.array([0.026, 0.381, 0.422]), np.array([0.2, -0.95, 0.0])),
        ("EarL", np.array([0.048, 0.424, 0.439]), np.array([1.0, 0.0, 0.0])),
    ]),
    ("hand_dorsum", np.array([0.07, 0.30, 0.07]), 0.08, [
        ("LI4", np.array([0.07, 0.30, 0.08]), np.array([0.0, -0.3, 1.0])),
        ("TE3", np.array([0.07, 0.35, 0.08]), np.array([0.0, -0.3, 1.0])),
    ]),
    ("hand_palm", np.array([-0.08, 0.30, 0.07]), 0.08, [
        ("LU10", np.array([-0.08, 0.30, 0.07]), np.array([0.0, -0.3, 1.0])),
        ("HT7", np.array([-0.08, 0.35, 0.07]), np.array([0.0, -0.3, 1.0])),
    ]),
]

def visible_pts(cam_pos, pts, target_bodies):
    vis = 0
    for _, p, _n in pts:
        vec = p - cam_pos; dist = np.linalg.norm(vec)
        gid = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(model, data, cam_pos, vec / dist, None, 1, -1, gid)
        if gid[0] < 0:
            vis += 1
        elif model.geom_bodyid[gid[0]] in target_bodies:
            vis += 1
        elif hit >= dist - 2e-3:
            vis += 1
    return vis


K = intrinsics(RES, 60.0)
r = mujoco.Renderer(model, RES[1], RES[0])

VIEWS = [
    ("head", np.array([0.0, 0.12, 0.30]), np.array([0.0, 0.42, 0.34]), REGIONS[0][3]),
    ("hand_dorsum", np.array([0.07, 0.05, 0.18]), np.array([0.07, 0.30, 0.08]), REGIONS[1][3]),
    ("hand_palm", np.array([-0.08, 0.05, 0.18]), np.array([-0.08, 0.30, 0.07]), REGIONS[2][3]),
]
for name, cam_p, look, pts in VIEWS:
    d = (look - cam_p); d /= np.linalg.norm(d)
    Rd = look_at_R(d)
    best, be = None, 9
    for k in range(12):
        q = ik(cam_p, Rd, np.zeros(6) if k == 0 else np.random.uniform(lo, hi))
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        e = np.linalg.norm(data.site_xpos[sid] - cam_p)
        if e < be:
            best, be = q, e
    data.qpos[:6] = best; mujoco.mj_forward(model, data)
    r.update_scene(data, camera="ee_cam"); _ = r.render()
    r.update_scene(data, camera="ee_cam"); img = r.render().copy()
    cam_pos = data.cam_xpos[cid].copy(); cam_mat = data.cam_xmat[cid].copy()
    print("== %s  IK err %.3f m" % (name, be))
    for pname, p, n in pts:
        uv, dep = project(p, cam_pos, cam_mat, K)
        if uv is None:
            print("   %-9s behind" % pname); continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        vis = 0 <= u < RES[0] and 0 <= v < RES[1]
        print("   %-9s px=(%4d,%4d) depth=%.3f in_frame=%s" % (pname, u, v, dep, vis))
        if vis:
            cv2.circle(img, (u, v), 8, (0, 255, 0), 2)
            cv2.putText(img, pname, (u + 10, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    out = os.path.join(ROOT, "outputs", "detect_%s.png" % name)
    cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("   saved", out)
