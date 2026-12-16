"""Export the articulated Dummy arm from DummyStudio's Unity assets, with hierarchy."""
import os
import numpy as np
import UnityPy
import trimesh
import mujoco
import cv2

SRC = r"D:/Dummy_V2/3.Software/DummyStudio/DummyStudio_Data"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "unity_arm")
os.makedirs(OUT, exist_ok=True)

env = UnityPy.load(SRC)


def qmat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


tr = {}
children = {}
for o in env.objects:
    if o.type.name == "Transform":
        t = o.read()
        try:
            nm = t.m_GameObject.read().m_Name
        except Exception:
            nm = "?"
        fid = t.m_Father.path_id if t.m_Father else 0
        tr[o.path_id] = (nm, fid, np.array([t.m_LocalPosition.x, t.m_LocalPosition.y, t.m_LocalPosition.z]),
                         (t.m_LocalRotation.x, t.m_LocalRotation.y, t.m_LocalRotation.z, t.m_LocalRotation.w))
        children.setdefault(fid, []).append(o.path_id)

WORLD = {}


def world(tid):
    if tid in WORLD:
        return WORLD[tid]
    nm, fid, p, q = tr[tid]
    if fid and fid in tr:
        pp, pq = world(fid)
        wp = pp + qmat(pq) @ p
        wq = qmul(pq, q)
    else:
        wp, wq = p, q
    WORLD[tid] = (wp, wq)
    return WORLD[tid]


def ancestor_group(tid):
    cur = tid
    best = None
    while cur and cur in tr:
        nm = tr[cur][0]
        if nm.startswith("dummy_"):
            best = nm
        cur = tr[cur][1]
    return best or "other"


# map mesh gameobject -> (transform id, mesh path id)
mesh_objs = []
for o in env.objects:
    if o.type.name == "GameObject":
        go = o.read()
        mid = None
        for c in go.m_Components:
            try:
                cc = c.read()
                if cc.__class__.__name__ == "MeshFilter":
                    mid = cc.m_Mesh.path_id
            except Exception:
                pass
        if mid is not None:
            mesh_objs.append((go.m_Transform.path_id, mid))

meshes = {o.path_id: o.read() for o in env.objects if o.type.name == "Mesh"}
groups = {}
for tid, mid in mesh_objs:
    grp = ancestor_group(tid)
    p, q = world(tid)
    R = qmat(q)
    obj = meshes[mid].export()
    verts, faces = [], []
    for line in obj.splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    if not verts:
        continue
    v = np.array(verts) @ R.T + p
    groups.setdefault(grp, []).append((np.array(verts), np.array(faces), p.copy(), R.copy()))
    print("%-22s tid=%d verts=%d" % (grp, tid, len(verts)))

# merge per group and export one STL in local group frame
for grp, items in groups.items():
    allv, allf = [], []
    base = items[0][2]
    off = 0
    for v, f, p, R in items:
        allv.append(v)
        allf.append(f + off)
        off += len(v)
    v = np.vstack(allv)
    f = np.vstack(allf)
    trimesh.Trimesh(vertices=v, faces=f, process=False).export(
        os.path.join(OUT, grp + ".stl"), file_type="stl")
print("groups:", list(groups.keys()))

# anchors (Unity local frame, mm)
ANCH = [("j1", 0, (0, 109, 0), (0, 0, 0, 1)),
        ("j2", 1, (35, 0, 0), (0, 0, 0, 1)),
        ("j3", 2, (0, 146, 0), (0, 0, -0.7071068, 0.7071068)),
        ("j4", 3, (-52, 0, 0), (0, 0, 0, 1)),
        ("j5", 4, (0, 115, 0), (0, 0, 0, 1)),
        ("j6", 5, (0, 72, 0), (0, 0, 0, 1))]
print("anchors:")
for n, i, p, q in ANCH:
    print("  ", n, p, q)
