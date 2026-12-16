"""2D detections + depth raycast -> 3D, then projector pixels + occlusion."""
import os
import json
import numpy as np
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "outputs", "scene_blender.json")))
DET = json.load(open(os.path.join(ROOT, "outputs", "detect.json")))


def head_world():
    g = trimesh.load(os.path.join(ROOT, "assets", "head", "head.obj"))
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # Rz(90)
    v = np.array(g.vertices) @ R.T + np.array([0.0, 0.42, 0.30])
    return v, np.array(g.faces)


V, F = head_world()
v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
e1, e2 = v1 - v0, v2 - v0


def ray_hits(origin, dirs):
    """Moller-Trumbore for all rays vs all triangles; returns nearest t or inf."""
    out = []
    for d in dirs:
        d = d / np.linalg.norm(d)
        p = np.cross(d, e2)
        det = np.einsum('ij,ij->i', e1, p)
        ok = np.abs(det) > 1e-9
        inv = np.zeros_like(det); inv[ok] = 1.0 / det[ok]
        tv = origin - v0
        u = np.einsum('ij,ij->i', tv, p) * inv
        q = np.cross(tv, e1)
        vv = np.einsum('j,ij->i', d, q) * inv
        t = np.einsum('ij,ij->i', e2, q) * inv
        good = ok & (u >= 0) & (u <= 1) & (vv >= 0) & (u + vv <= 1) & (t > 1e-6)
        out.append(t[good].min() if good.any() else np.inf)
    return np.array(out)


def K(res, fovy):
    W, H = res
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    return f, f, W / 2, H / 2


def pixel_ray(u, v, pos, mat, kk):
    fx, fy, cx, cy = kk
    pc = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    d = mat @ pc
    return d / np.linalg.norm(d)


def project(p, pos, mat, kk):
    fx, fy, cx, cy = kk
    pc = mat.T @ (p - pos)
    dep = -pc[2]
    if dep <= 0:
        return None, dep
    return np.array([fx * pc[0] / dep + cx, fy * (-pc[1]) / dep + cy]), dep


cam_pos = np.array(CFG["camera_pos"]); cam_mat = np.array(CFG["camera_mat"])
proj_pos = np.array(CFG["proj_pos"]); proj_mat = np.array(CFG["proj_mat"])
Kc = K((CFG["width"], CFG["height"]), CFG["fovy_deg"])
Kp = K((CFG["proj_width"], CFG["proj_height"]), CFG["proj_fovy_deg"])

print("name   det_px        hit3d(mm)              depth  proj_px        visible")
rows = []
for p in DET["points"]:
    u, v = p["x"] * CFG["width"], p["y"] * CFG["height"]
    d = pixel_ray(u, v, cam_pos, cam_mat, Kc)
    t = ray_hits(cam_pos, [d])[0]
    if not np.isfinite(t):
        print("%-6s no hit" % p["code"]); continue
    P = cam_pos + t * d
    uv_p, _ = project(P, proj_pos, proj_mat, Kp)
    # projector occlusion
    vec = P - proj_pos; dist = np.linalg.norm(vec)
    tp = ray_hits(proj_pos, [vec])[0]
    vis = (not np.isfinite(tp)) or (tp >= dist - 2e-3)
    rows.append({"code": p["code"], "conf": p["conf"], "px": [float(u), float(v)],
                 "P3d": P.tolist(), "proj_px": None if uv_p is None else uv_p.tolist(),
                 "visible": bool(vis)})
    print("%-6s (%5.0f,%5.0f)  (%7.1f,%7.1f,%7.1f)  %.3f  %s  %s" % (
        p["code"], u, v, P[0]*1000, P[1]*1000, P[2]*1000, t,
        "None" if uv_p is None else "(%5.1f,%5.1f)" % (uv_p[0], uv_p[1]), vis))

json.dump(rows, open(os.path.join(ROOT, "outputs", "backproject.json"), "w"), indent=1)
print("saved backproject.json  (%d points)" % len(rows))
