"""Export the scene at the head observation pose to OBJ + camera JSON for Blender."""
import os
import json
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
spec.meshdir = os.path.join(ROOT, "assets")
spec.compiler.degree = False

hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = [0.0, 0.42, 0.30]
hb.quat = [0.70710678, 0.0, 0.0, 0.70710678]
hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
hs = spec.worldbody.add_body(); hs.pos = [0.0, 0.42, 0.15]
gs = hs.add_geom(); gs.type = mujoco.mjtGeom.mjGEOM_CYLINDER; gs.size = [0.03, 0.15, 0]

hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
for nm, pos, qu in [("hand_d", (0.30, 0.30, 0.045), [0, 0, 1, 0]),
                    ("hand_p", (-0.30, 0.30, 0.045), [1, 0, 0, 0])]:
    hb2 = spec.worldbody.add_body(); hb2.name = nm; hb2.pos = list(pos); hb2.quat = qu
    hg2 = hb2.add_geom(); hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"

dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"; dm.scale = [0.001, 0.001, 0.001]
l6 = spec.body("l6")
dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
cm = l6.add_camera(); cm.name = "ee_cam"; cm.pos = [0.0, 0.045, 0.0]
cm.quat = [0.70710678, 0.70710678, 0.0, 0.0]; cm.fovy = 60.0
pj = l6.add_camera(); pj.name = "proj_cam"; pj.pos = [0.09, 0.045, 0.0]
pj.quat = [0.70710678, 0.70710678, 0.0, 0.0]; pj.fovy = 50.0

model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site") if False else None
cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ee_cam")
pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "proj_cam")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

# reuse the head observation pose from detect_view
cam_p = np.array([0.0, 0.12, 0.30])
look = np.array([0.0, 0.42, 0.34])


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


d = look - cam_p; d /= np.linalg.norm(d)
Rd = look_at_R(d)
# IK on the camera site
cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.045, 0.0]
cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
model = spec.compile(); data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
q = np.zeros(6)
for _ in range(800):
    data.qpos[:6] = q; mujoco.mj_forward(model, data)
    ep = cam_p - data.site_xpos[sid]
    R = data.site_xmat[sid].reshape(3, 3)
    er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))
    if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
        break
    jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, sid)
    J = np.vstack([jp, jr])[:, :6]
    q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6),
               np.concatenate([ep, er])), -0.1, 0.1), lo, hi)
data.qpos[:6] = q; mujoco.mj_forward(model, data)
print("pose", np.round(np.rad2deg(q), 1), "cam err", round(float(np.linalg.norm(data.site_xpos[sid] - cam_p)), 4))

# write OBJ with groups
obj_path = os.path.join(ROOT, "outputs", "scene_blender.obj")
voff = 0
lines = []
for g in range(model.ngeom):
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    mid = model.geom_dataid[g]
    if mid < 0:
        continue
    a = model.mesh_vertadr[mid]; n = model.mesh_vertnum[mid]
    v = np.array(model.mesh_vert[a:a + n], float)
    fadr = model.mesh_faceadr[mid]; fnum = model.mesh_facenum[mid]
    f = np.array(model.mesh_face[fadr:fadr + fnum], int)
    # apply geom transform
    vw = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
    bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
    mname = model.mesh(mid).name
    grp = "head" if bn == "head" else ("hand" if bn.startswith("hand") else ("base" if bn in ("world",) else "arm"))
    lines.append("g %s" % grp)
    for p in vw:
        lines.append("v %.6f %.6f %.6f" % (p[0], p[1], p[2]))
    for tri in f:
        lines.append("f %d %d %d" % (tri[0] + 1 + voff, tri[1] + 1 + voff, tri[2] + 1 + voff))
    voff += n
open(obj_path, "w").write("\n".join(lines))

cam_pos = data.cam_xpos[cid].copy()
cam_mat = data.cam_xmat[cid].reshape(3, 3).copy()
proj_pos = data.cam_xpos[pid].copy() if pid >= 0 else cam_pos + np.array([0.09, 0, 0])
proj_mat = data.cam_xmat[pid].reshape(3, 3).copy() if pid >= 0 else cam_mat
json.dump({
    "camera_pos": cam_pos.tolist(),
    "camera_mat": cam_mat.tolist(),
    "fovy_deg": 60.0,
    "width": 640, "height": 480,
    "proj_pos": proj_pos.tolist(),
    "proj_mat": proj_mat.tolist(),
    "proj_fovy_deg": 50.0,
    "proj_width": 854, "proj_height": 480,
    "q": data.qpos[:6].tolist(),
    "acupoints": {
        "Yintang": [0.0, 0.361, 0.429],
        "TaiyangL": [0.026, 0.381, 0.422],
        "EarL": [0.048, 0.424, 0.439],
    },
}, open(os.path.join(ROOT, "outputs", "scene_blender.json"), "w"), indent=1)
print("saved obj + json")
