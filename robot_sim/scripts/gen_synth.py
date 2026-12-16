"""Generate synthetic head images with 5 acupoint labels (YOLO-pose format)."""
import os
import sys
import json
import subprocess
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "synth")
IMG = os.path.join(OUT, "images")
LBL = os.path.join(OUT, "labels")
os.makedirs(IMG, exist_ok=True)
os.makedirs(LBL, exist_ok=True)
BLENDER = r"C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
W, H = 640, 480
FOVY = 55.0
ACUPOINTS = [
    ("Yintang", np.array([-0.058, 0.000, 0.145])),
    ("TaiyangL", np.array([-0.045, 0.052, 0.132])),
    ("TaiyangR", np.array([-0.045, -0.052, 0.132])),
    ("JingmingL", np.array([-0.052, 0.022, 0.140])),
    ("JingmingR", np.array([-0.052, -0.022, 0.140])),
]
rng = np.random.default_rng(11)


def build(head_yaw, cam_pos, cam_R):
    spec = mujoco.MjSpec()
    spec.meshdir = os.path.join(ROOT, "assets"); spec.compiler.degree = False
    hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
    hb = spec.worldbody.add_body(); hb.name = "head"
    hb.pos = [0.0, 0.0, 0.0]
    hb.quat = [np.cos(head_yaw / 2), 0.0, 0.0, np.sin(head_yaw / 2)]
    hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
    hg.contype = 0; hg.conaffinity = 0
    cb = spec.worldbody.add_body(); cb.name = "cam"; cb.pos = cam_pos.tolist()
    # camera looks along -z; build a quat from the rotation matrix
    from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(cam_R).as_quat()  # x,y,z,w
    cb.quat = [q[3], q[0], q[1], q[2]]
    cm = cb.add_camera(); cm.name = "synth_cam"; cm.pos = [0, 0, 0]
    cm.quat = [0, 0, 0, 1]; cm.fovy = FOVY
    return spec


def look_at(pos, target, up=np.array([0.0, 0.0, 1.0])):
    z = -(target - pos); z /= np.linalg.norm(z)
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def render_one(i):
    # random head yaw and camera orbit around the face
    hy = rng.uniform(-0.6, 0.6)
    az = rng.uniform(-0.7, 0.7)
    el = rng.uniform(-0.35, 0.35)
    dist = rng.uniform(0.26, 0.40)
    center = np.array([0.0, 0.0, 0.10])
    d = np.array([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)])
    cam_pos = center + dist * d
    R = look_at(cam_pos, center)
    R = R.copy(); R[:, 0] *= -1; R[:, 1] *= -1   # 180 deg roll to match Blender
    spec = build(hy, cam_pos, R)
    model = spec.compile(); data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # export single-mesh OBJ
    gid = None
    for g in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOm if False else mujoco.mjtObj.mjOBJ_BODY,
                             model.geom_bodyid[g]) == "head":
            gid = g; break
    midx = model.geom_dataid[gid]
    a = model.mesh_vertadr[midx]; n = model.mesh_vertnum[midx]
    fa = model.mesh_faceadr[midx]; fn = model.mesh_facenum[midx]
    v = np.array(model.mesh_vert[a:a + n], float)
    fv = np.array(model.mesh_face[fa:fa + fn], int)
    vw = v @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    obj = os.path.join(OUT, "tmp.obj")
    with open(obj, "w") as f:
        f.write("g head\n")
        for p in vw:
            f.write("v %.6f %.6f %.6f\n" % tuple(p))
        for tri in fv:
            f.write("f %d %d %d\n" % (tri[0] + 1, tri[1] + 1, tri[2] + 1))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "synth_cam")
    cfg = {"camera_pos": data.cam_xpos[cid].tolist(), "camera_mat": data.cam_xmat[cid].reshape(3, 3).tolist(),
           "fovy_deg": FOVY, "width": W, "height": H}
    cj = os.path.join(OUT, "tmp.json"); json.dump(cfg, open(cj, "w"))
    png = os.path.join(IMG, "%04d.png" % i)
    subprocess.run([BLENDER, "--background", "--python", os.path.join(ROOT, "scripts", "blender_render.py"),
                    "--", obj, cj, png], check=True, capture_output=True)
    # labels: project the 5 acupoints
    f = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
    qrot = np.array([np.cos(hy / 2), 0.0, 0.0, np.sin(hy / 2)])
    from scipy.spatial.transform import Rotation as Rot
    Rh = Rot.from_quat([qrot[1], qrot[2], qrot[3], qrot[0]]).as_matrix()
    pts = []
    for name, pl in ACUPOINTS:
        P = Rh @ pl
        pc = data.cam_xmat[cid].reshape(3, 3).T @ (P - data.cam_xpos[cid])
        dep = -pc[2]
        if dep <= 0:
            pts.append((0.5, 0.5, 0)); continue
        u = f * pc[0] / dep + W / 2
        v = f * (-pc[1]) / dep + H / 2
        vis = 1 if (0 <= u < W and 0 <= v < H) else 0
        pts.append((u / W, v / H, vis))
    # bbox from the head mesh projection
    vm = (vw - data.cam_xpos[cid]) @ data.cam_xmat[cid].reshape(3, 3)
    dep = -vm[:, 2]
    ok = dep > 0
    us = f * vm[ok, 0] / dep[ok] + W / 2
    vs = f * (-vm[ok, 1]) / dep[ok] + H / 2
    if len(us) == 0:
        return False
    x0, x1 = us.min() / W, us.max() / W
    y0, y1 = vs.min() / H, vs.max() / H
    kp = " ".join("%.4f %.4f %d" % p for p in pts)
    with open(os.path.join(LBL, "%04d.txt" % i), "w") as f2:
        f2.write("0 %.4f %.4f %.4f %.4f %s\n" % ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, kp))
    return True


if __name__ == '__main__':
  ok = 0
  for i in range(N):
      try:
          if render_one(i):
              ok += 1
      except Exception as e:
          print("fail", i, e)
      if (i + 1) % 20 == 0:
          print("%d/%d done" % (i + 1, N))
  print("generated", ok)
