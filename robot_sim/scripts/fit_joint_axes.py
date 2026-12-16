"""Fit cylinder axes at each part interface (CAD assembly frame, mm, y-up)."""
import os
import numpy as np
import trimesh
from scipy.spatial import cKDTree

M = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "unity_arm")
NAMES = ["dummy_base_board", "dummy_j1", "dummy_j2_j3", "dummy_j4", "dummy_j5", "dummy_j6"]
G = {n: trimesh.load(os.path.join(M, n + ".stl")) for n in NAMES}


def fit_circle_2d(p):
    # Kasa + Gauss-Newton refine
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    b = (p ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c0 = sol
    r = np.sqrt(c0 + cx * cx + cy * cy)
    for _ in range(30):
        d = p - [cx, cy]
        dist = np.linalg.norm(d, axis=1)
        res = dist - r
        J = np.c_[-d[:, 0] / dist, -d[:, 1] / dist, -np.ones(len(p))]
        dx, *_ = np.linalg.lstsq(J, -res, rcond=None)
        cx, cy, r = cx + dx[0], cy + dx[1], r + dx[2]
    return np.array([cx, cy]), r


def interface_axis(a, b, tol=3.0):
    va = np.array(a.vertices, float)
    vb = np.array(b.vertices, float)
    tree = cKDTree(vb)
    d, _ = tree.query(va, k=1)
    sel = d < tol
    if sel.sum() < 100:
        return None
    P = va[sel]
    N = a.vertex_normals[sel]
    # axis = min-variance direction of interface normals
    C = np.cov(N.T)
    w, v = np.linalg.eigh(C)
    ax = v[:, 0]
    inl = np.abs(N @ ax) < 0.12
    if inl.sum() < 50:
        return None
    Pi = P[inl]
    # build plane basis perpendicular to ax
    u = np.cross(ax, [1.0, 0, 0])
    if np.linalg.norm(u) < 1e-3:
        u = np.cross(ax, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    vv = np.cross(ax, u)
    uv = np.stack([Pi @ u, Pi @ vv], 1)
    c2, r = fit_circle_2d(uv)
    resid = np.abs(np.linalg.norm(uv - c2, axis=1) - r)
    c = u * c2[0] + vv * c2[1] + ax * np.dot(Pi.mean(0) - (u * c2[0] + vv * c2[1]), ax)
    # recenter along axis to the mean of interface points
    c = c + ax * np.dot(Pi.mean(0) - c, ax)
    return ax, c, r, inl.sum(), resid.mean(), w


pairs = list(zip(NAMES[:-1], NAMES[1:]))
for a, b in pairs:
    res = interface_axis(G[a], G[b])
    if res is None:
        print("%-18s|%-16s no fit" % (a, b))
        continue
    ax, c, r, n, res, w = res
    print("%-18s|%-16s axis=(%6.3f,%6.3f,%6.3f) point=(%7.1f,%7.1f,%7.1f)mm r=%5.1fmm n=%4d resid=%.2f" %
          (a, b, ax[0], ax[1], ax[2], c[0], c[1], c[2], r, n, res))
