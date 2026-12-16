"""Build meshes for the Dummy arm (STL, assembly coords) and the head, render a static check."""
import os, shutil
import numpy as np
import trimesh
import mujoco
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = r"D:/Dummy_V2/4.Model/Dummy V2 版本 视频款/3D打印STL文件"
MESH = os.path.join(ROOT, "assets", "dummy", "meshes")
HEAD_DIR = os.path.join(ROOT, "assets", "head")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(MESH, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

PARTS = {
    "J1.stl": "j1.stl",
    "J2J3.stl": "j2j3.stl",
    "J4.stl": "j4.stl",
    "J4法兰盘.stl": "j4_flange.stl",
    "J5A.stl": "j5a.stl",
    "J5B.stl": "j5b.stl",
    "J5法兰盘.stl": "j5_flange.stl",
    "J6.stl": "j6.stl",
    "基座.stl": "base.stl",
    "基座底板.stl": "base_plate.stl",
    "外壳A.stl": "shell_a.stl",
    "外壳B.stl": "shell_b.stl",
    "外壳C.stl": "shell_c.stl",
}
for src, dst in PARTS.items():
    s = os.path.join(SRC, src)
    if os.path.exists(s):
        shutil.copyfile(s, os.path.join(MESH, dst))

# ---- head: glb -> obj, scale inches->m, y-up -> z-up, face toward -x, feet at z=0 ----
scene = trimesh.load(os.path.join(HEAD_DIR, "LeePerrySmith.glb"), force="scene")
g = scene.geometry["LeePerrySmith"]
v = np.array(g.vertices, float) * 0.0254
# Rx(+90): y-up -> z-up ; then Rz(-90): face +z -> -x
Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
Rz = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
v = v @ (Rz @ Rx).T
v -= np.array([0.0, 0.0, v[:, 2].min()])
g2 = trimesh.Trimesh(vertices=v, faces=g.faces, process=False)
g2.export(os.path.join(HEAD_DIR, "head.obj"))
print("head size (m):", np.round(g2.extents, 3), "min z", round(v[:, 2].min(), 4))
hs = g2.extents
HEAD_H = hs[2]

# ---- static scene xml ----
def mesh_assets():
    return "\n".join(
        '    <mesh name="%s" file="dummy/meshes/%s.stl" scale="0.001 0.001 0.001"/>'
        % (n[:-4], n[:-4]) for n in sorted(os.listdir(MESH)) if n.endswith(".stl"))

head_z = 0.30
xml = f"""<mujoco model="dummy_static">
  <compiler angle="radian" meshdir="." autolimits="true"/>
  <asset>
{mesh_assets()}
    <mesh name="head" file="head/head.obj"/>
  </asset>
  <worldbody>
    <light pos="1 0 1.5" dir="-1 0 -1"/>
    <light pos="-1 0 1" dir="1 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.25 0.27 0.3 1"/>
    <body name="arm" pos="0 0.075 0.085">
      <geom type="mesh" mesh="base" rgba="0.15 0.15 0.17 1"/>
      <geom type="mesh" mesh="base_plate" rgba="0.15 0.15 0.17 1"/>
      <geom type="mesh" mesh="j1" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="j2j3" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="j4" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="j4_flange" rgba="0.25 0.25 0.28 1"/>
      <geom type="mesh" mesh="j5a" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="j5b" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="j5_flange" rgba="0.25 0.25 0.28 1"/>
      <geom type="mesh" mesh="j6" rgba="0.88 0.89 0.92 1"/>
      <geom type="mesh" mesh="shell_a" rgba="0.35 0.55 0.85 1"/>
      <geom type="mesh" mesh="shell_b" rgba="0.35 0.55 0.85 1"/>
      <geom type="mesh" mesh="shell_c" rgba="0.35 0.55 0.85 1"/>
    </body>
    <body name="head" pos="0.36 0 {head_z}">
      <geom type="mesh" mesh="head" rgba="0.86 0.72 0.62 1"/>
    </body>
    <body name="stand" pos="0.36 0 0">
      <geom type="cylinder" size="0.03 {head_z/2:.3f}" pos="0 0 {head_z/2:.3f}" rgba="0.4 0.4 0.45 1"/>
    </body>
  </worldbody>
</mujoco>
"""
xml_path = os.path.join(ROOT, "assets", "scene_static.xml")
open(xml_path, "w", encoding="utf-8").write(xml)

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("nmesh", model.nmesh, "ngeom", model.ngeom)

r = mujoco.Renderer(model, height=480, width=480)
for i, (az, el, dist, look) in enumerate([
        (145, -12, 1.15, [0.25, 0.0, 0.25]),
        (90, -10, 1.05, [0.25, 0.0, 0.25]),
        (0, -5, 1.0, [0.30, 0.0, 0.28])]):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = look
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    r.update_scene(data, camera=cam)
    img = r.render().copy()
    cv2.imwrite(os.path.join(OUT, "static_%d.png" % i), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("saved static_0..2.png")
