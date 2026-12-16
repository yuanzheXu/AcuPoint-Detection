"""Real-model loop: Blender render -> face detector -> acupoint from bbox -> arm corrects."""
import os
import sys
import json
import subprocess
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
BLENDER = r"C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
PY_WEB = r"D:/acupoint_web/venv/Scripts/python.exe"

# acupoints defined in face-bbox relative coordinates (x, y) in [0,1]
AP_BBOX = {
    "Yintang": (0.50, 0.26),
    "TaiyangL": (0.16, 0.40),
    "TaiyangR": (0.84, 0.40),
    "JingmingL": (0.34, 0.43),
    "JingmingR": (0.66, 0.43),
}
TARGET = sys.argv[1] if len(sys.argv) > 1 else "Yintang"


def build(head_pos, head_yaw):
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
    spec.meshdir = os.path.join(ROOT, "assets")
    spec.compiler.degree = False
    hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
    hb = spec.worldbody.add_body(); hb.name = "head"; hb.mocap = True
    hb.pos = list(head_pos)
    hb.quat = [np.cos(head_yaw / 2), 0.0, 0.0, np.sin(head_yaw / 2)]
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


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def ik(model, data, sid, pd, Rd, q0, iters=80):
    lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]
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
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, 0.5 * er]))
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return q


def export_and_render(spec, q, tag):
    model = spec.compile(); data = mujoco.MjData(model)
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    # write OBJ
    obj = os.path.join(OUT, "rl_%s.obj" % tag)
    voff = 0; lines = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        midx = model.geom_dataid[g]
        if midx < 0:
            continue
        a = model.mesh_vertadr[midx]; n = model.mesh_vertnum[midx]
        fadr = model.mesh_faceadr[midx]; fnum = model.mesh_facenum[midx]
        v = np.array(model.mesh_vert[a:a + n], float)
        fv = np.array(model.mesh_face[fadr:fadr + fnum], int)
        vw = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        grp = "head" if bn == "head" else ("arm" if bn not in ("world",) else "base")
        lines.append("g %s" % grp)
        for p in vw:
            lines.append("v %.6f %.6f %.6f" % tuple(p))
        for tri in fv:
            lines.append("f %d %d %d" % (tri[0] + 1 + voff, tri[1] + 1 + voff, tri[2] + 1 + voff))
        voff += n
    open(obj, "w").write("\n".join(lines))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
    cfg = {"camera_pos": data.cam_xpos[cid].tolist(), "camera_mat": data.cam_xmat[cid].reshape(3, 3).tolist(),
           "fovy_deg": 55.0, "width": 640, "height": 480}
    cjson = os.path.join(OUT, "rl_%s.json" % tag)
    json.dump(cfg, open(cjson, "w"))
    png = os.path.join(OUT, "rl_%s.png" % tag)
    subprocess.run([BLENDER, "--background", "--python", os.path.join(ROOT, "scripts", "blender_render.py"),
                    "--", obj, cjson, png], check=True, capture_output=True)
    return png, model, data


def detect(png, tag):
    dj = os.path.join(OUT, "rl_%s_det.json" % tag)
    subprocess.run([PY_WEB, os.path.join(ROOT, "scripts", "detect_render.py"), png, "face", dj],
                   check=True, capture_output=True)
    return json.load(open(dj))


# ---- experiment ----
rng = np.random.default_rng(3)
head_pos = np.array([0.0, 0.40, 0.18])
head_yaw = np.pi / 2 + rng.uniform(-0.35, 0.35)
spec = build(head_pos, head_yaw)
model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

# initial guess: stand in front of the face
face = head_pos + np.array([0.0, -0.06, 0.10])
q = ik(model, data, sid, np.array([0.0, 0.10, 0.29]), look_at_R(np.array([0.0, 1.0, 0.02])), np.zeros(6))

print("target:", TARGET, " initialized q:", np.round(q, 2))
hist = []
for it in range(3):
    png, model, data = export_and_render(spec, q, "it%d" % it)
    det = detect(png, "it%d" % it)
    if not det["points"] or det.get("score") is None:
        print("it%d: no face detected" % it); break
    if det.get("bbox"):
        x0, y0, x1, y1 = det["bbox"]
    else:
        us = [p["x"] for p in det["points"]]; vs = [p["y"] for p in det["points"]]
        x0, x1 = min(us), max(us); y0, y1 = min(vs), max(vs)
    bx, by = AP_BBOX[TARGET]
    ax = x0 + bx * (x1 - x0); ay = y0 + by * (y1 - y0)
    err_px = np.hypot((ax - 0.5) * 640, (ay - 0.5) * 480)
    hist.append(err_px)
    print("it%d: face score %.3f  %s at (%.2f,%.2f)  err %.0f px" % (it, det["score"], TARGET, ax, ay, err_px))
    # correct: rotate the camera so the acupoint moves to the centre
    cam_pos = data.cam_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")].copy()
    R = data.cam_xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")].reshape(3, 3)
    # ray through the acupoint pixel
    Zguess = 0.28
    f = (480 / 2) / np.tan(np.deg2rad(55) / 2)
    pc = np.array([(ax * 640 - 320) / f * Zguess, -(ay * 480 - 240) / f * Zguess, -Zguess])
    P = cam_pos + R @ pc
    d = P - cam_pos; d /= np.linalg.norm(d)
    q = ik(model, data, sid, P - 0.26 * d, look_at_R(d), q)

print("errors px:", [round(x) for x in hist])
