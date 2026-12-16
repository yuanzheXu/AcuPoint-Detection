"""Render two document-quality hero shots in Blender: arm alone, and arm + head + hands."""
import os
import json
import subprocess
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
BLENDER = r"C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"


def look_at(pos, target, up=np.array([0.0, 0.0, 1.0])):
    z = -(target - pos); z = z / np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y = y / np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def build(with_head):
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
    spec.meshdir = os.path.join(ROOT, "assets"); spec.compiler.degree = False
    if with_head:
        hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
        hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = [0.0, 0.40, 0.18]
        hb.quat = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
        hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
        hg.contype = 0; hg.conaffinity = 0
        hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
        for nm, pos, qu in [("hand_d", (0.26, 0.30, 0.045), [0, 0, 1, 0]),
                            ("hand_p", (-0.26, 0.30, 0.045), [1, 0, 0, 0])]:
            b = spec.worldbody.add_body(); b.name = nm; b.pos = list(pos); b.quat = qu
            g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = "hand"
            g.contype = 0; g.conaffinity = 0
    dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"
    l6 = spec.body("l6")
    dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
    dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
    dg.contype = 0; dg.conaffinity = 0
    cb = spec.worldbody.add_body(); cb.name = "viewcam"
    return spec


def render(with_head, cam_pos, target, tag, q):
    spec = build(with_head)
    cam_pos = np.array(cam_pos, float); target = np.array(target, float)
    R = look_at(cam_pos, target)
    R = R.copy(); R[:, 0] *= -1; R[:, 1] *= -1
    cb = spec.body("viewcam"); cb.pos = cam_pos.tolist()
    cq = _quat_from_R(R)
    cb.quat = cq
    cm = cb.add_camera(); cm.name = "view"; cm.pos = [0, 0, 0]; cm.quat = [0, 0, 0, 1]; cm.fovy = 40.0
    lt = spec.worldbody.add_light(); lt.pos = [0.5, 0.0, 0.9]; lt.diffuse = [1, 1, 1]
    lt2 = spec.worldbody.add_light(); lt2.pos = [-0.4, 0.3, 0.6]; lt2.diffuse = [0.5, 0.5, 0.5]
    model = spec.compile(); data = mujoco.MjData(model)
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    # export OBJ
    obj = os.path.join(OUT, "hero_%s.obj" % tag)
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
        grp = "head" if bn == "head" else ("hand" if bn.startswith("hand") else "arm")
        lines.append("g %s" % grp)
        for p in vw:
            lines.append("v %.6f %.6f %.6f" % tuple(p))
        for tri in fv:
            lines.append("f %d %d %d" % (tri[0] + 1 + voff, tri[1] + 1 + voff, tri[2] + 1 + voff))
        voff += n
    open(obj, "w").write("\n".join(lines))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "view")
    cfg = {"camera_pos": data.cam_xpos[cid].tolist(), "camera_mat": data.cam_xmat[cid].reshape(3, 3).tolist(),
           "fovy_deg": 40.0, "width": 900, "height": 700}
    cj = os.path.join(OUT, "hero_%s.json" % tag); json.dump(cfg, open(cj, "w"))
    png = os.path.join(OUT, "hero_%s.png" % tag)
    subprocess.run([BLENDER, "--background", "--python", os.path.join(ROOT, "scripts", "blender_render.py"),
                    "--", obj, cj, png], check=True, capture_output=True)
    print("saved", png)


def _quat_from_R(R):
    import numpy as np
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return [float(w), float(x), float(y), float(z)]


q_nice = np.deg2rad([0.0, 35.0, -25.0, 40.0, 20.0, 0.0])
render(False, (0.62, -0.42, 0.52), (0.03, 0.15, 0.18), "arm", q_nice)
render(True, (0.80, -0.55, 0.55), (0.06, 0.22, 0.16), "scene", q_nice)
