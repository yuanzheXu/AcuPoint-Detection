"""Compare the MuJoCo model against the firmware's own SolveFK, ported line by line."""
import os
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "assets", "dummy", "dummy_v2.xml")

L_BASE, D_BASE = 0.1265, 0.035
L_ARM, L_FOREARM, D_ELBOW, L_WRIST = 0.146, 0.117, 0.052, 0.0755
HOME = np.deg2rad([0.0, -90.0, 90.0, 0.0, 0.0, 0.0])
ALPHA = np.deg2rad([-90.0, 0.0, 90.0, -90.0, 90.0, 0.0])

L1_base = np.array([D_BASE, -L_BASE, 0.0])
L2_arm = np.array([L_ARM, 0.0, 0.0])
L3_elbow = np.array([-D_ELBOW, 0.0, L_FOREARM])
L6_wrist = np.array([0.0, 0.0, L_WRIST])


def fk_firmware(q_deg):
    """Exact port of DOF6Kinematic::SolveFK."""
    q = np.deg2rad(np.asarray(q_deg, float)) + HOME
    R = []
    for i in range(6):
        cq, sq = np.cos(q[i]), np.sin(q[i])
        ca, sa = np.cos(ALPHA[i]), np.sin(ALPHA[i])
        R.append(np.array([[cq, -ca * sq, sa * sq],
                           [sq,  ca * cq, -sa * cq],
                           [0.0, sa,       ca]]))
    R02 = R[0] @ R[1]
    R03 = R02 @ R[2]
    R06 = R03 @ R[3] @ R[4] @ R[5]
    p = R[0] @ L1_base + R02 @ L2_arm + R03 @ L3_elbow + R06 @ L6_wrist
    return p, R06


model = mujoco.MjModel.from_xml_path(XML)
data = mujoco.MjData(model)
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool")
lo, hi = model.jnt_range[:6, 0], model.jnt_range[:6, 1]

rng = np.random.default_rng(1)
ep, er = [], []
for _ in range(500):
    q = rng.uniform(lo, hi)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    p, R = fk_firmware(np.rad2deg(q))
    ep.append(np.linalg.norm(data.site_xpos[sid] - p))
    er.append(np.linalg.norm(data.site_xmat[sid].reshape(3, 3) - R))

print("position err: max %.3e  mean %.3e m" % (max(ep), np.mean(ep)))
print("rotation err: max %.3e  mean %.3e" % (max(er), np.mean(er)))

data.qpos[:6] = 0.0
mujoco.mj_forward(model, data)
p0, _ = fk_firmware(np.zeros(6))
print("q=0 tool:", np.round(data.site_xpos[sid], 4), " firmware:", np.round(p0, 4))

# workspace sampling
pts = []
for _ in range(20000):
    q = rng.uniform(lo, hi)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    pts.append(data.site_xpos[sid].copy())
pts = np.array(pts)
r = np.linalg.norm(pts[:, :2], axis=1)
print("horizontal reach: max %.3f m  p95 %.3f m" % (r.max(), np.percentile(r, 95)))
print("z range: %.3f .. %.3f m" % (pts[:, 2].min(), pts[:, 2].max()))
