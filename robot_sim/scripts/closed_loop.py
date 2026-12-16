"""Closed-loop projection: perturb projector calibration, iterate pixel correction."""
import os
import json
import numpy as np
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "outputs", "scene_blender.json")))
BP = json.load(open(os.path.join(ROOT, "outputs", "backproject.json")))

g = trimesh.load(os.path.join(ROOT, "assets", "head", "head.obj"))
Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
V = np.array(g.vertices) @ Rz.T + np.array([0.0, 0.42, 0.30])
F = np.array(g.faces)
v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
e1, e2 = v1 - v0, v2 - v0


def ray_hit(origin, d):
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
    if not good.any():
        return None
    i = np.argmin(np.where(good, t, np.inf))
    return origin + t[i] * d


def K(res, fovy):
    W, H = res
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    return f, f, W / 2, H / 2


def project(p, pos, mat, kk):
    fx, fy, cx, cy = kk
    pc = mat.T @ (p - pos)
    dep = -pc[2]
    if dep <= 0:
        return None, dep
    return np.array([fx * pc[0] / dep + cx, fy * (-pc[1]) / dep + cy]), dep


def ray_from_pixel(u, v, pos, mat, kk):
    fx, fy, cx, cy = kk
    pc = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    return mat @ pc


def rot(axis, ang):
    axis = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * (Kx @ Kx)


Kp = K((CFG["proj_width"], CFG["proj_height"]), CFG["proj_fovy_deg"])
P_true = np.array(CFG["proj_pos"]); Rp_true = np.array(CFG["proj_mat"])
# calibration error: 1.5 deg rotation + 4 mm translation
Rp_assumed = rot(np.array([0.3, 1.0, 0.2]), np.deg2rad(1.5)) @ Rp_true
P_assumed = P_true + np.array([0.004, -0.002, 0.003])

print("name    init_err(mm)  it1     it2     it3")
summary = []
for row in BP:
    if not row["visible"] or row["proj_px"] is None:
        continue
    P = np.array(row["P3d"])
    uv, _ = project(P, P_assumed, Rp_assumed, Kp)
    if uv is None:
        continue
    errs = []
    for it in range(4):
        d = ray_from_pixel(uv[0], uv[1], P_true, Rp_true, Kp)
        Pdot = ray_hit(P_true, d)
        if Pdot is None:
            errs.append(float('nan')); break
        err = np.linalg.norm(P - Pdot) * 1000
        errs.append(err)
        if err < 0.05:
            break
        # Jacobian step: 3D error -> projector pixel delta
        pc = Rp_true.T @ (Pdot - P_true); dep = -pc[2]
        fx, fy, _, _ = Kp
        du = fx / dep * ((P - Pdot) @ Rp_true[:, 0])
        dv = -fy / dep * ((P - Pdot) @ Rp_true[:, 1])
        uv = uv + np.array([du, dv])
    print("%-6s  %8.2f    %6.2f  %6.2f  %6.2f" % (row["code"], errs[0] if errs else -1,
          errs[1] if len(errs) > 1 else -1, errs[2] if len(errs) > 2 else -1,
          errs[3] if len(errs) > 3 else -1))
    summary.append({"code": row["code"], "errors_mm": errs})

json.dump(summary, open(os.path.join(ROOT, "outputs", "closed_loop.json"), "w"), indent=1)
