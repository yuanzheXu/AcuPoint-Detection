"""Build the articulated Dummy from Unity anchors + exported meshes."""
import os
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "unity_arm_z")
LINK = os.path.join(ROOT, "assets", "unity_arm_link")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(LINK, exist_ok=True)

# anchor chain in z-up metres: (body, parent, pos, quat, axis, mesh group)
CHAIN = [
    ("j1", "world", (0.000, 0.000, 0.109), (1, 0, 0, 0), (0, 0, 1), "dummy_j1"),
    ("j2", "j1",    (0.035, 0.000, 0.000), (1, 0, 0, 0), (0, -1, 0), "dummy_j2_j3"),
    ("j3", "j2",    (0.000, 0.000, 0.146), (0.70710678, 0, 0.70710678, 0), (0, -1, 0), "dummy_j4"),
    ("j4", "j3",    (-0.052, 0.000, 0.000), (1, 0, 0, 0), (0, 0, 1), "dummy_j5"),
    ("j5", "j4",    (0.000, 0.000, 0.115), (1, 0, 0, 0), (0, -1, 0), "dummy_j6"),
    ("j6", "j5",    (0.000, 0.000, 0.072), (1, 0, 0, 0), (0, 0, 1), None),
]

spec = mujoco.MjSpec()
spec.meshdir = os.path.join(ROOT, "assets")
spec.option.timestep = 0.002
spec.option.gravity = [0, 0, -9.81]
# base
bg = spec.worldbody.add_geom()
bg.type = mujoco.mjtGeom.mjGEOM_MESH
bg.meshname = "dummy_base_board"
bg.contype = 0
bg.conaffinity = 0
bg.rgba = [0.18, 0.18, 0.2, 1]
m0 = spec.add_mesh(); m0.name = "dummy_base_board"; m0.file = "unity_arm_z/dummy_base_board.stl"

LIMITS = {
    "j1": (-3.14159, 3.29867),
    "j2": (-2.96706, 2.96706),
    "j3": (-1.30900, 1.67552),
    "j4": (0.0, 3.14159),
    "j5": (-3.14159, 3.14159),
    "j6": (-1.74533, 2.09440),
}
for name, parent, pos, quat, axis, grp in CHAIN:
    body = spec.worldbody.add_body() if parent == "world" else spec.body(parent).add_body()
    body.name = name
    body.pos = list(pos)
    body.quat = list(quat)
    j = body.add_joint()
    j.name = "joint_" + name
    j.axis = list(axis)
    j.range = list(LIMITS[name])
    j.type = mujoco.mjtJoint.mjJNT_HINGE

# compile once to get default-pose body frames, then attach meshes
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("compiled, nu joints:", model.njnt)

for name, parent, pos, quat, axis, grp in CHAIN:
    if grp is None:
        continue
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    p = data.xpos[bid].copy()
    R = data.xmat[bid].reshape(3, 3).copy()
    g = trimesh.load(os.path.join(MESH, grp + ".stl"))
    v = np.array(g.vertices, float)
    vl = (v - p) @ R
    fn = name + "_" + grp + ".stl"
    trimesh.Trimesh(vertices=vl, faces=g.faces, process=False).export(os.path.join(LINK, fn))
    mm = spec.add_mesh(); mm.name = name + "_" + grp; mm.file = "unity_arm_link/" + fn
    gg = spec.body(name).add_geom()
    gg.type = mujoco.mjtGeom.mjGEOM_MESH
    gg.meshname = name + "_" + grp
    gg.contype = 0
    gg.conaffinity = 0
    gg.rgba = [0.86, 0.88, 0.92, 1]
    print("attached", grp, "->", name)

m = spec.compile()
d = mujoco.MjData(m)
print("final: nmesh %d ngeom %d" % (m.nmesh, m.ngeom))

# actuators
# (add after compile via spec is not possible; keep kinematic pose control manual)
r = mujoco.Renderer(m, 480, 480)
for k, q in enumerate([[0, 0, 0, 0, 0, 0], [0.3, -0.3, 0.4, 0.5, 0.4, 0.6]]):
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.03, 0.0, 0.16]
    cam.distance = 1.0; cam.azimuth = 140; cam.elevation = 10
    r.update_scene(d, camera=cam); img = r.render().copy()
    print("render", k, img.mean())
    cv2.imwrite(os.path.join(OUT, "unity_arm_pose%d.png" % k), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
