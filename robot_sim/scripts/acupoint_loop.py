"""End-to-end: Blender render -> our acupoint keypoint model -> arm centres the chosen point."""
import os
import sys
import json
import subprocess
import numpy as np
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
BLENDER = r"C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
PY_WEB = r"D:/acupoint_web/venv/Scripts/python.exe"
TARGET = sys.argv[1] if len(sys.argv) > 1 else "Yintang"
POSES = [(0.0, 0.0, 0.0, 0.0), (-0.05, 0.0, 0.02, -0.25), (0.04, 0.0, -0.02, 0.25)]


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def build(hp, hy):
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
    spec.meshdir = os.path.join(ROOT, "assets"); spec.compiler.degree = False
    hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
    hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = list(hp)
    hb.quat = [np.cos(hy / 2), 0.0, 0.0, np.sin(hy / 2)]
    hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
    hg.contype = 0; hg.conaffinity = 0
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
    return spec


def ik(model, data, sid, pd, Rd, q0, iters=80):
    lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
    q = np.clip(q0.copy(), lo, hi)
    for _ in range(iters):
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        ep = pd - data.site_xpos[sid]
        R = data.site_xmat[sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        J = np.vstack([jp, jr])[:, :6]
        q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6),
                          np.concatenate([ep, 0.5 * er])), -0.1, 0.1), lo, hi)
    return q


def render(spec, q, tag):
    model = spec.compile(); data = mujoco.MjData(model)
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    obj = os.path.join(OUT, "ap_%s.obj" % tag)
    voff = 0; lines = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        midx = model.geom_dataid[g]
        if midx < 0:
            continue
        a = model.mesh_vertadr[midx]; n = model.mesh_vertnum[midx]
        fa = model.mesh_faceadr[midx]; fn = model.mesh_facenum[midx]
        v = np.array(model.mesh_vert[a:a + n], float)
        fv = np.array(model.mesh_face[fa:fa + fn], int)
        vw = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        lines.append("g %s" % ("head" if bn == "head" else "arm"))
        for p in vw:
            lines.append("v %.6f %.6f %.6f" % tuple(p))
        for tri in fv:
            lines.append("f %d %d %d" % (tri[0] + 1 + voff, tri[1] + 1 + voff, tri[2] + 1 + voff))
        voff += n
    open(obj, "w").write("\n".join(lines))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
    cfg = {"camera_pos": data.cam_xpos[cid].tolist(), "camera_mat": data.cam_xmat[cid].reshape(3, 3).tolist(),
           "fovy_deg": 55.0, "width": 640, "height": 480}
    cj = os.path.join(OUT, "ap_%s.json" % tag); json.dump(cfg, open(cj, "w"))
    png = os.path.join(OUT, "ap_%s.png" % tag)
    subprocess.run([BLENDER, "--background", "--python", os.path.join(ROOT, "scripts", "blender_render.py"),
                    "--", obj, cj, png], check=True, capture_output=True)
    return png, model, data


def detect(png, tag):
    dj = os.path.join(OUT, "ap_%s_det.json" % tag)
    subprocess.run([PY_WEB, os.path.join(ROOT, "scripts", "detect_acupoint.py"), png, dj],
                   check=True, capture_output=True)
    return json.load(open(dj))


q = None
tiles = []
results = []
for pi, (dx, dz, dyaw, _u) in enumerate(POSES):
    hp = np.array([dx, 0.40, 0.18 + dz])
    hy = np.pi / 2 + dyaw
    spec = build(hp, hy)
    model = spec.compile(); data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
    if q is None:
        q = ik(model, data, sid, np.array([0.0, 0.10, 0.29]),
               look_at_R(np.array([0.0, 1.0, 0.02])), np.zeros(6))
    for it in range(2):
        png, model, data = render(spec, q, "p%d_%d" % (pi, it))
        det = detect(png, "p%d_%d" % (pi, it))
        img = cv2.imread(png)
        match = [p for p in det["points"] if p["code"] == TARGET]
        if not match:
            print("pose %d it %d: %s not detected" % (pi, it, TARGET))
            tiles.append(cv2.resize(img, (320, 240))); continue
        p = match[0]
        ax, ay = p["x"], p["y"]
        err = np.hypot((ax - 0.5) * 640, (ay - 0.5) * 480)
        results.append((pi, it, err, p["conf"]))
        for pp in det["points"]:
            col = (0, 255, 0) if pp["code"] == TARGET else (160, 160, 160)
            cv2.circle(img, (int(pp["x"] * 640), int(pp["y"] * 480)), 5, col, -1)
        cv2.drawMarker(img, (320, 240), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.putText(img, "pose %d it %d  %s err %.0fpx conf %.2f" % (pi, it, TARGET, err, p["conf"]),
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        print("pose %d it %d: %s err %.0f px conf %.2f" % (pi, it, TARGET, err, p["conf"]))
        cv2.imwrite(os.path.join(OUT, "apl_frame_p%d_%d.png" % (pi, it)), img)
        tiles.append(cv2.resize(img, (320, 240)))
        # correct
        cp = data.cam_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")].copy()
        R = data.cam_xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")].reshape(3, 3)
        f = (480 / 2) / np.tan(np.deg2rad(55) / 2)
        Z = 0.28
        P = cp + R @ np.array([(ax * 640 - 320) / f * Z, -(ay * 480 - 240) / f * Z, -Z])
        d = P - cp; d /= np.linalg.norm(d)
        q = ik(model, data, sid, P - 0.26 * d, look_at_R(d), q)

rows = []
for i in range(0, len(tiles), 3):
    row = tiles[i:i + 3]
    while len(row) < 3:
        row.append(np.zeros_like(tiles[0]))
    rows.append(np.hstack(row))
cv2.imwrite(os.path.join(OUT, "apl_sheet.png"), np.vstack(rows))
print("saved apl_sheet.png")
