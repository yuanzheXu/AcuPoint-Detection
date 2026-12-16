"""Export per-acupoint robot poses (6 joint angles) for face and hand points.

Face 3D points come from outputs/backproject.json, mapped from the fixed
camera/projector scene (head at [0, 0.42, 0.30]) into the arm scene used by
acupoint_loop.py (head at [0, 0.40, 0.18]).  Hand points are re-backprojected
from outputs/detect_hand.json onto the hand mesh in the scene_hand setup.

The end-effector camera is placed in front of each acupoint, along the line
from the observation stance, and aimed at the point.  A damped least-squares
IK (multi-seed, standoff sweep) solves the six joint angles on the CAD arm
(assets/cad_arm.xml).  Every row records the IK residual so the table stays
honest.

Writes outputs/acupoint_poses.csv and outputs/acupoint_poses.json.
"""
import os
import json
import csv
import numpy as np
import mujoco
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

HEAD_POSE = np.array([0.0, 0.40, 0.18])          # arm scene (acupoint_loop.py)
HEAD_POSE_BP = np.array([0.0, 0.42, 0.30])       # backproject scene
FACE_ANCHOR = np.array([0.0, 0.10, 0.29])        # observation camera (acupoint_loop.py)
FACE_STANDOFFS = [0.18, 0.20, 0.22]
HAND_ANCHOR = np.array([0.0838, 0.1986, 0.2165])  # scene_hand.json camera_pos
HAND_STANDOFFS = [0.12, 0.14, 0.16]
HAND_POSE = np.array([0.10, 0.24, 0.045])
HAND_QUAT = [0.0, 0.0, 1.0, 0.0]


def look_at_R(f, up=np.array([0.0, 0.0, 1.0])):
    z = -np.array(f, float); z /= np.linalg.norm(z)
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    y = up - np.dot(up, z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def build_spec():
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
    spec.meshdir = os.path.join(ROOT, "assets")
    spec.compiler.degree = False

    hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
    hb = spec.worldbody.add_body(); hb.name = "head"; hb.pos = HEAD_POSE.tolist()
    hb.quat = [0.70710678, 0.0, 0.0, 0.70710678]
    hg = hb.add_geom(); hg.name = "head_geom"
    hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
    hg.contype = 0; hg.conaffinity = 0

    hm2 = spec.add_mesh(); hm2.name = "hand"; hm2.file = "hand/hand.obj"
    hb2 = spec.worldbody.add_body(); hb2.name = "hand_d"; hb2.pos = HAND_POSE.tolist()
    hb2.quat = HAND_QUAT
    hg2 = hb2.add_geom(); hg2.name = "hand_geom"
    hg2.type = mujoco.mjtGeom.mjGEOM_MESH; hg2.meshname = "hand"
    hg2.contype = 0; hg2.conaffinity = 0

    dm = spec.add_mesh(); dm.name = "d435"; dm.file = "camera/d435_hd.stl"; dm.scale = [0.001] * 3
    l6 = spec.body("l6")
    dg = l6.add_geom(); dg.type = mujoco.mjtGeom.mjGEOM_MESH; dg.meshname = "d435"
    dg.pos = [0.0, 0.045, 0.0]; dg.quat = [0.70710678, -0.70710678, 0.0, 0.0]
    dg.contype = 0; dg.conaffinity = 0
    cm = l6.add_camera(); cm.name = "ee_cam"; cm.pos = [0.0, 0.075, 0.0]
    cm.quat = [0.70710678, 0.70710678, 0.0, 0.0]; cm.fovy = 55.0
    cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.075, 0.0]
    cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
    return spec


class Arm:
    def __init__(self):
        self.model = build_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
        self.lo, self.hi = self.model.jnt_range[:6, 0], self.model.jnt_range[:6, 1]

    def residual(self, q, p_des, R_des):
        self.data.qpos[:6] = q; mujoco.mj_forward(self.model, self.data)
        ep = p_des - self.data.site_xpos[self.sid]
        R = self.data.site_xmat[self.sid].reshape(3, 3)
        er = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1])
                    + np.cross(R[:, 2], R_des[:, 2]))
        return np.concatenate([ep, 0.2 * er])

    def errors(self, q, p_des, R_des):
        self.data.qpos[:6] = q; mujoco.mj_forward(self.model, self.data)
        ep = np.linalg.norm(p_des - self.data.site_xpos[self.sid]) * 1000.0
        R = self.data.site_xmat[self.sid].reshape(3, 3)
        er = np.rad2deg(np.arccos(np.clip(np.sum(R * R_des), -1, 1)))
        return float(ep), float(er)

    def solve(self, P, anchor, standoffs, seeds):
        d = P - anchor; d /= np.linalg.norm(d)
        R_des = look_at_R(d)
        best = None
        for s in standoffs:
            cam = P - s * d
            for q0 in seeds:
                sol = least_squares(self.residual, q0, args=(cam, R_des),
                                    bounds=(self.lo, self.hi), max_nfev=2500)
                ep, er = self.errors(sol.x, cam, R_des)
                score = ep + 10.0 * er
                if best is None or score < best[0]:
                    best = (score, sol.x.copy(), cam, s, ep, er, d)
        _, q, cam, s, ep, er, d = best
        return {"q": q, "cam": cam, "standoff": s, "ep": ep, "er": er, "dir": d}


def mesh_world(model, data, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    mid = model.geom_dataid[gid]
    a = model.mesh_vertadr[mid]; n = model.mesh_vertnum[mid]
    fa = model.mesh_faceadr[mid]; fn = model.mesh_facenum[mid]
    v = np.array(model.mesh_vert[a:a + n], float)
    f = np.array(model.mesh_face[fa:fa + fn], int)
    v = v @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    return v, f


def raycaster(v, f):
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = v1 - v0, v2 - v0

    def hit(origin, d):
        d = d / np.linalg.norm(d)
        p = np.cross(d, e2)
        det = np.einsum('ij,ij->i', e1, p)
        ok = np.abs(det) > 1e-9
        inv = np.zeros_like(det); inv[ok] = 1.0 / det[ok]
        tv = origin - v0
        u = np.einsum('ij,ij->i', tv, p) * inv
        qq = np.cross(tv, e1)
        vv = np.einsum('j,ij->i', d, qq) * inv
        t = np.einsum('ij,ij->i', e2, qq) * inv
        good = ok & (u >= 0) & (u <= 1) & (vv >= 0) & (u + vv <= 1) & (t > 1e-6)
        return origin + t[good].min() * d if good.any() else None

    def pixel_ray(u, vv, pos, mat, kk):
        fx, fy, cx, cy = kk
        pc = np.array([(u - cx) / fx, -(vv - cy) / fy, -1.0])
        return mat @ pc
    return hit, pixel_ray


def K(res, fovy):
    W, H = res
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    return f, f, W / 2, H / 2


def main():
    arm = Arm()
    model, data = arm.model, arm.data

    rng = np.random.default_rng(0)
    q_sb = np.array(json.load(open(os.path.join(OUT, "scene_blender.json")))["q"])
    seeds = [np.zeros(6), q_sb] + [rng.uniform(arm.lo * 0.7, arm.hi * 0.7) for _ in range(4)]

    rows = []
    bp = json.load(open(os.path.join(OUT, "backproject.json")))
    delta = HEAD_POSE - HEAD_POSE_BP
    P_face = np.array([r["P3d"] for r in bp]) + delta
    for r, P in zip(bp, P_face):
        rec = arm.solve(P, FACE_ANCHOR, FACE_STANDOFFS, seeds)
        rec.update({"group": "face", "source": "backproject.json", "code": r["code"],
                    "name": "", "conf": r["conf"], "px": r["px"], "P": P,
                    "visible": bool(r["visible"])})
        rows.append(rec)

    cfg = json.load(open(os.path.join(OUT, "scene_blender.json")))
    for nm, p in cfg.get("acupoints", {}).items():
        P = np.array(p) + delta
        rec = arm.solve(P, FACE_ANCHOR, FACE_STANDOFFS, seeds)
        rec.update({"group": "face_named", "source": "scene_blender.json", "code": nm,
                    "name": nm, "conf": None, "px": None, "P": P, "visible": True})
        rows.append(rec)

    # hand 2D detections -> raycast onto the hand mesh
    sc = json.load(open(os.path.join(OUT, "scene_hand.json")))
    hhand, fhand = mesh_world(model, data, "hand_geom")
    hit, pixel_ray = raycaster(hhand, fhand)
    kk = K((sc["width"], sc["height"]), sc["fovy_deg"])
    cam_pos = np.array(sc["camera_pos"]); cam_mat = np.array(sc["camera_mat"])
    det = json.load(open(os.path.join(OUT, "detect_hand.json")))
    q_hand = np.array(sc["q"])
    hand_seeds = [q_hand, np.zeros(6)] + [rng.uniform(arm.lo * 0.6, arm.hi * 0.6) for _ in range(4)]
    for p in det["points"]:
        u = p["x"] * sc["width"]; vv = p["y"] * sc["height"]
        P = hit(cam_pos, pixel_ray(u, vv, cam_pos, cam_mat, kk))
        if P is None:
            rows.append({"group": "hand", "source": "detect_hand.json", "code": p["code"],
                         "name": "", "conf": p["conf"],
                         "px": [p["x"] * sc["width"], p["y"] * sc["height"]],
                         "P": None, "q": None, "cam": None, "standoff": None,
                         "ep": None, "er": None, "dir": None, "visible": False})
            continue
        rec = arm.solve(P, HAND_ANCHOR, HAND_STANDOFFS, hand_seeds)
        rec.update({"group": "hand", "source": "detect_hand.json", "code": p["code"],
                    "name": "", "conf": p["conf"],
                    "px": [p["x"] * sc["width"], p["y"] * sc["height"]],
                    "P": P, "visible": True})
        rows.append(rec)

    cols = ["group", "source", "code", "name", "conf", "px_u", "px_v",
            "x_mm", "y_mm", "z_mm", "dir_x", "dir_y", "dir_z",
            "standoff_mm", "cam_x_mm", "cam_y_mm", "cam_z_mm",
            "q1_deg", "q2_deg", "q3_deg", "q4_deg", "q5_deg", "q6_deg",
            "ik_pos_err_mm", "ik_rot_err_deg", "within_limits", "visible"]
    csv_path = os.path.join(OUT, "acupoint_poses.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            if r["q"] is None:
                w.writerow([r["group"], r["source"], r["code"], r["name"], r["conf"],
                            "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
                            "", "", "", "", "", "", r["visible"]])
                continue
            qd = np.rad2deg(r["q"])
            inside = bool(np.all(r["q"] >= arm.lo - 1e-6) and np.all(r["q"] <= arm.hi + 1e-6))
            w.writerow([r["group"], r["source"], r["code"], r["name"],
                        "" if r["conf"] is None else r["conf"],
                        "" if r["px"] is None else round(r["px"][0], 2),
                        "" if r["px"] is None else round(r["px"][1], 2),
                        *np.round(r["P"] * 1000, 2), *np.round(r["dir"], 4),
                        round(r["standoff"] * 1000, 1),
                        *np.round(r["cam"] * 1000, 2),
                        *np.round(qd, 3), round(r["ep"], 3), round(r["er"], 4),
                        inside, r["visible"]])

    meta = {
        "arm_model": "assets/cad_arm.xml",
        "head_pose_mm": (HEAD_POSE * 1000).round(2).tolist(),
        "face_anchor_mm": (FACE_ANCHOR * 1000).round(2).tolist(),
        "face_standoffs_mm": [s * 1000 for s in FACE_STANDOFFS],
        "hand_anchor_mm": (HAND_ANCHOR * 1000).round(2).tolist(),
        "hand_standoffs_mm": [s * 1000 for s in HAND_STANDOFFS],
        "joint_limits_deg": [np.rad2deg(arm.lo).round(2).tolist(),
                             np.rad2deg(arm.hi).round(2).tolist()],
        "units": {"xyz": "mm, world frame, z-up, arm base at origin",
                  "camera": "mm, end-effector camera position",
                  "q": "deg, joint_j1..joint_j6",
                  "ik_pos_err": "mm (camera position residual)",
                  "ik_rot_err": "deg (camera orientation residual)"},
        "note": "standoff chosen per point from the sweep to minimise IK residual; "
                "camera aims along dir toward the acupoint",
        "rows": [],
    }
    for r in rows:
        d = {"group": r["group"], "source": r["source"], "code": r["code"],
             "conf": r["conf"], "visible": r["visible"]}
        if r["q"] is not None:
            d.update({"xyz_mm": (r["P"] * 1000).round(3).tolist(),
                      "approach_dir": r["dir"].round(5).tolist(),
                      "standoff_mm": round(r["standoff"] * 1000, 1),
                      "cam_xyz_mm": (r["cam"] * 1000).round(3).tolist(),
                      "q_deg": np.rad2deg(r["q"]).round(4).tolist(),
                      "ik_pos_err_mm": round(r["ep"], 3),
                      "ik_rot_err_deg": round(r["er"], 4)})
        meta["rows"].append(d)
    json.dump(meta, open(os.path.join(OUT, "acupoint_poses.json"), "w"), indent=1,
              ensure_ascii=False)

    print("%-10s %-8s %8s %8s %8s %6s %6s %6s %6s %6s %6s %6s %6s" % (
        "group", "code", "x_mm", "y_mm", "z_mm", "q1", "q2", "q3", "q4", "q5",
        "q6", "err_mm", "rot"))
    for r in rows:
        if r["q"] is None:
            print("%-10s %-8s   (no mesh hit)" % (r["group"], r["code"])); continue
        qd = np.rad2deg(r["q"])
        print("%-10s %-8s %8.1f %8.1f %8.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.2f %6.2f" % (
            r["group"], r["code"], *(r["P"] * 1000)[:3], *qd[:6], r["ep"], r["er"]))
    print("saved", csv_path)


if __name__ == "__main__":
    main()
