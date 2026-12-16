"""Attach real Dummy STL parts to the DH link bodies and write an articulated MJCF."""
import os
import numpy as np
import trimesh
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH = os.path.join(ROOT, "assets", "dummy", "meshes")
LINKMESH = os.path.join(ROOT, "assets", "dummy", "link_meshes")
os.makedirs(LINKMESH, exist_ok=True)

A = np.array([0.015, 0.075, 0.085])  # assembly -> world offset (m)
Q_REF = np.deg2rad([81.3, 99.0, -49.5, 180.0, 49.6, 98.7])

model = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml"))
data = mujoco.MjData(model)
data.qpos[:6] = Q_REF
mujoco.mj_forward(model, data)


def bid(n):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)


links = ["l1", "l2", "l3", "l4", "l5", "l6"]
frames = [data.xpos[bid(n)].copy() for n in links]
frames_mat = [data.xmat[bid(n)].reshape(3, 3).copy() for n in links]
segments = []
prev = np.zeros(3)
for i, n in enumerate(links):
    segments.append((n, prev.copy(), frames[i].copy()))
    prev = frames[i]

parts = [f for f in sorted(os.listdir(MESH)) if f.endswith(".stl")]
static = ["base.stl", "base_plate.stl"]
assign = {
    "l1": ["j1.stl"],
    "l2": ["j2j3.stl", "shell_a.stl", "shell_b.stl"],
    "l3": [],
    "l4": ["j4.stl", "j4_flange.stl"],
    "l5": ["j5a.stl", "j5b.stl", "j5_flange.stl", "shell_c.stl"],
    "l6": ["j6.stl"],
}
for k, v in assign.items():
    print(k, "->", v)

# transform vertices into link-local frames
for link, files in assign.items():
    if link not in links:
        continue
    i = links.index(link)
    p, R = frames[i], frames_mat[i]
    for f in files:
        mi = trimesh.load(os.path.join(MESH, f))
        v = np.array(mi.vertices) * 0.001 + A
        vl = (v - p) @ R
        trimesh.Trimesh(vertices=vl, faces=mi.faces, process=False).export(
            os.path.join(LINKMESH, link + "_" + f))

# base parts local to world (minus A already applied)
for f in static:
    mi = trimesh.load(os.path.join(MESH, f))
    v = np.array(mi.vertices) * 0.001 + A
    trimesh.Trimesh(vertices=v, faces=mi.faces, process=False).export(
        os.path.join(LINKMESH, "world_" + f))

# write articulated xml
def meshes_for(link):
    return [f for f in sorted(os.listdir(LINKMESH)) if f.startswith(link + "_") and f.endswith(".stl")]


xml = """<mujoco model="dummy_real">
  <compiler angle="radian" meshdir="../dummy/link_meshes" autolimits="true"/>
  <asset>
%s
  </asset>
  <worldbody>
    <light pos="1 0 1.5" dir="-1 0 -1"/>
    <light pos="-1 0 1" dir="1 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.25 0.27 0.3 1"/>
%s
    <body name="j1" pos="0 0 0">
      <joint name="joint1" type="hinge" axis="0 0 1" range="-3.14159265 3.14159265" damping="0.1" armature="0.002"/>
      <body name="l1" pos="0.035 0 0.1265" quat="0.70710678 -0.70710678 0 0">
%s
        <body name="j2" pos="0 0 0">
          <joint name="joint2" type="hinge" axis="0 0 1" range="-2.96706 2.96706" damping="0.1" armature="0.002"/>
          <body name="l2" pos="0 -0.146 0" quat="0.70710678 0 0 -0.70710678">
%s
            <body name="j3" pos="0 0 0">
              <joint name="joint3" type="hinge" axis="0 0 1" range="-1.30900 1.67552" damping="0.1" armature="0.002"/>
              <body name="l3" pos="0 0 0.052" quat="0.5 0.5 0.5 0.5">
%s
                <body name="j4" pos="0 0 0">
                  <joint name="joint4" type="hinge" axis="0 0 1" range="0 3.14159265" damping="0.1" armature="0.002"/>
                  <body name="l4" pos="0 0 0.117" quat="0.70710678 -0.70710678 0 0">
%s
                    <body name="j5" pos="0 0 0">
                      <joint name="joint5" type="hinge" axis="0 0 1" range="-3.14159265 3.14159265" damping="0.1" armature="0.002"/>
                      <body name="l5" pos="0 0 0" quat="0.70710678 0.70710678 0 0">
%s
                        <body name="j6" pos="0 0 0">
                          <joint name="joint6" type="hinge" axis="0 0 1" range="-1.74533 2.09440" damping="0.1" armature="0.002"/>
                          <body name="l6" pos="0 0 0.0755" quat="1 0 0 0">
%s
                            <site name="tool" pos="0 0 0" size="0.005" rgba="1 0 0 1"/>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="joint1" kp="60" kv="2"/>
    <position name="a2" joint="joint2" kp="60" kv="2"/>
    <position name="a3" joint="joint3" kp="40" kv="1.5"/>
    <position name="a4" joint="joint4" kp="15" kv="0.6"/>
    <position name="a5" joint="joint5" kp="15" kv="0.6"/>
    <position name="a6" joint="joint6" kp="8"  kv="0.4"/>
  </actuator>
</mujoco>
"""

all_assets = []
def add_assets(prefix):
    out = []
    for f in meshes_for(prefix):
        name = f[:-4]
        all_assets.append('    <mesh name="%s" file="%s"/>' % (name, f))
        out.append('      <geom type="mesh" mesh="%s" contype="0" conaffinity="0" rgba="0.86 0.88 0.92 1"/>' % name)
    return "\n".join(out)

world_static = []
for f in sorted(os.listdir(LINKMESH)):
    if f.startswith("world_") and f.endswith(".stl"):
        name = f[:-4]
        all_assets.append('    <mesh name="%s" file="%s"/>' % (name, f))
        world_static.append('    <geom type="mesh" mesh="%s" contype="0" conaffinity="0" rgba="0.16 0.16 0.18 1"/>' % name)

geoms = {l: add_assets(l) for l in links}
xml = xml % ("\n".join(all_assets), "\n".join(world_static),
             geoms["l1"], geoms["l2"], geoms["l3"], geoms["l4"], geoms["l5"], geoms["l6"])
path = os.path.join(ROOT, "assets", "dummy", "dummy_real.xml")
open(path, "w", encoding="utf-8").write(xml)
print("wrote", path)
m = mujoco.MjModel.from_xml_path(path)
print("compiled: nmesh=%d ngeom=%d nu=%d" % (m.nmesh, m.ngeom, m.nu))
