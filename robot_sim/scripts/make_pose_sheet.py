"""Render a contact sheet: the arm pose recorded for every acupoint.

Reads outputs/acupoint_poses.csv and renders the CAD arm + head + hand in
MuJoCo (no Blender needed).  Writes outputs/pose_sheet.png.
"""
import os
import csv
import sys
import numpy as np
import mujoco
import cv2
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_acupoint_poses import build_spec, look_at_R  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
W, H = 360, 270


def main():
    spec = build_spec()
    for name, rgba in [("l1_dummy_j1", (0.80, 0.82, 0.86, 1)),
                       ("l2_dummy_j2_j3", (0.80, 0.82, 0.86, 1)),
                       ("l3_dummy_j4", (0.72, 0.75, 0.80, 1)),
                       ("l4_dummy_j5", (0.72, 0.75, 0.80, 1)),
                       ("l5_dummy_j6", (0.72, 0.75, 0.80, 1))]:
        pass
    # tint body geoms
    for body in spec.bodies:
        for g in body.geoms:
            if g.meshname and (g.meshname.startswith("l") or g.meshname == "world_base"):
                g.rgba = [0.78, 0.80, 0.84, 1]
    for body in spec.bodies:
        if body.name == "head":
            for g in body.geoms:
                g.rgba = [0.86, 0.70, 0.58, 1]
        if body.name == "hand_d":
            for g in body.geoms:
                g.rgba = [0.88, 0.74, 0.62, 1]

    # ground + light + fixed view camera
    spec.worldbody.add_geom().type = mujoco.mjtGeom.mjGEOM_PLANE
    spec.worldbody.geoms[-1].size = [2, 2, 0.1]
    spec.worldbody.geoms[-1].rgba = [0.55, 0.55, 0.56, 1]
    spec.worldbody.geoms[-1].contype = 0
    spec.worldbody.geoms[-1].conaffinity = 0
    lt = spec.worldbody.add_light(); lt.pos = [0.4, -0.2, 0.9]
    lt.diffuse = [1, 1, 1]; lt.ambient = [0.35, 0.35, 0.35]
    lt2 = spec.worldbody.add_light(); lt2.pos = [-0.5, 0.4, 0.7]
    lt2.diffuse = [0.5, 0.5, 0.5]
    view_pos = np.array([0.56, -0.52, 0.62])
    view_look = np.array([0.02, 0.22, 0.20])
    d = view_look - view_pos; d /= np.linalg.norm(d)
    R = look_at_R(d)
    qq = Rotation.from_matrix(R).as_quat()  # x y z w
    cam = spec.worldbody.add_camera(); cam.name = "view"
    cam.pos = view_pos.tolist()
    cam.quat = [qq[3], qq[0], qq[1], qq[2]]
    cam.fovy = 42.0

    model = spec.compile(); data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)

    rows = []
    with open(os.path.join(OUT, "acupoint_poses.csv"), newline="") as f:
        for row in csv.DictReader(f):
            if row.get("q1_deg"):
                rows.append(row)

    tiles = []
    for row in rows:
        q = np.deg2rad([float(row["q%d_deg" % i]) for i in range(1, 7)])
        data.qpos[:6] = q; mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="view")
        img = renderer.render()[:, :, ::-1].copy()
        label = "%s  %s" % (row["group"], row["code"])
        cv2.rectangle(img, (0, 0), (W, 26), (28, 28, 30), -1)
        cv2.putText(img, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)
        err = row["ik_pos_err_mm"]
        cv2.putText(img, "IK %.2f mm" % float(err), (W - 118, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 210, 190), 1, cv2.LINE_AA)
        tiles.append(img)

    cols = 5
    while len(tiles) % cols:
        tiles.append(np.full((H, W, 3), 245, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(OUT, "pose_sheet.png"), grid)
    print("saved outputs/pose_sheet.png  (%d poses)" % len(rows))


if __name__ == "__main__":
    main()
