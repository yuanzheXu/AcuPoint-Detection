"""Gymnasium env: arm tracks a moving head; train with SAC."""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = np.array([0.0, 0.40, 0.18])
FACE_LOCAL = np.array([-0.056, 0.0, 0.11])
NORMAL_LOCAL = np.array([-1.0, 0.0, 0.0])
DIST = 0.24


def build(with_actuators=True):
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "cad_arm.xml"))
    spec.meshdir = os.path.join(ROOT, "assets")
    spec.compiler.degree = False
    hm = spec.add_mesh(); hm.name = "head"; hm.file = "head/head.obj"
    hb = spec.worldbody.add_body(); hb.name = "head"; hb.mocap = True
    hb.pos = [0.0, 0.42, 0.30]
    hg = hb.add_geom(); hg.type = mujoco.mjtGeom.mjGEOM_MESH; hg.meshname = "head"
    hg.contype = 0; hg.conaffinity = 0
    hc = hb.add_geom(); hc.type = mujoco.mjtGeom.mjGEOM_SPHERE
    hc.size = [0.09, 0, 0]; hc.pos = [0.0, 0.0, 0.09]
    hc.contype = 1; hc.conaffinity = 1; hc.rgba = [0, 0, 0, 0]
    l6 = spec.body("l6")
    cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.045, 0.0]
    cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
    mg = l6.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.01, 0, 0]; mg.density = 600; mg.contype = 0; mg.conaffinity = 0
    # collision capsules along the links (R_UP already applied in cad_arm.xml)
    import itertools
    centers = np.array([[-6.3, 9.0, 80.0], [-22.3, 18.9, 104.0], [24.2, 32.0, 257.5],
                        [0.0, 23.2, 307.2], [7.1, 149.9, 307.0], [6.0, 200.0, 307.0]]) / 1000.0
    for i in range(5):
        b = spec.body("l%d" % (i + 1))
        cg = b.add_geom()
        cg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        seg = centers[i + 1] - centers[i]
        cg.fromto = [0, 0, 0, seg[0], seg[1], seg[2]]
        cg.size = [0.018, 0, 0]
        cg.contype = 1; cg.conaffinity = 1; cg.rgba = [0, 0, 0, 0]
    if with_actuators:
        for i, jn in enumerate(["joint_j1", "joint_j2", "joint_j3", "joint_j4", "joint_j5", "joint_j6"]):
            a = spec.add_actuator()
            a.name = "a%d" % (i + 1)
            a.target = jn
            a.trntype = mujoco.mjtTrn.mjTRN_JOINT
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            a.gainprm = [80.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            a.biasprm = [0.0, -80.0, -8.0, 0, 0, 0, 0, 0, 0, 0]
            a.ctrlrange = list(spec.joint(jn).range)
    m = spec.compile()
    m.opt.timestep = 0.005
    m.dof_armature[:] = 0.02
    m.dof_damping[:] = 0.5
    return m


def qrot(q, v):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ v


class AcuTrackEnv(gym.Env):
    def __init__(self):
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
        self.mid = self.model.body("head").mocapid[0]
        self.lo = self.model.jnt_range[:6, 0].copy()
        self.hi = self.model.jnt_range[:6, 1].copy()
        self.nsub = 3
        self.t = 0.0
        self.action_space = spaces.Box(-1, 1, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (18,), np.float32)

    def _head(self):
        pos = BASE + np.array([0.05 * np.sin(0.6 * self.t), 0.0, 0.03 * np.sin(0.9 * self.t)])
        yaw = np.pi / 2 + 0.45 * np.sin(0.5 * self.t)
        quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.data.mocap_pos[self.mid] = pos
        self.data.mocap_quat[self.mid] = quat
        return pos, quat

    def _target(self, pos, quat):
        face = pos + qrot(quat, FACE_LOCAL)
        n = qrot(quat, NORMAL_LOCAL)
        return face + DIST * n, face, n

    def _obs(self, cam_target, n):
        return np.concatenate([cam_target, n, self.data.qpos[:6], self.data.qvel[:6]]).astype(np.float32)

    def _reward(self, a):
        pos, quat = self._head()
        ct, face, n = self._target(pos, quat)
        mujoco.mj_forward(self.model, self.data)
        ep = np.linalg.norm(self.data.site_xpos[self.sid] - ct)
        R = self.data.site_xmat[self.sid].reshape(3, 3)
        er = np.linalg.norm(np.cross(R[:, 2], n))
        return 1.5 * np.exp(-8 * ep) + 0.5 * np.exp(-4 * er) - 0.02 * float(np.sum(a ** 2))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0.0
        self.data.qpos[:6] = 0.0
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        pos, quat = self._head()
        ct, face, n = self._target(pos, quat)
        mujoco.mj_forward(self.model, self.data)
        return self._obs(ct, n), {}

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.data.ctrl[:] = self.lo + (a + 1) * 0.5 * (self.hi - self.lo)
        for _ in range(self.nsub):
            mujoco.mj_step(self.model, self.data)
        self.t += self.nsub * self.model.opt.timestep
        r = self._reward(a)
        pos, quat = self._head()
        ct, face, n = self._target(pos, quat)
        done = self.t >= 6.0
        return self._obs(ct, n), r, done, False, {}


if __name__ == "__main__":
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback

    env = AcuTrackEnv()
    print("obs", env.observation_space.shape, "act", env.action_space.shape)
    model = SAC("MlpPolicy", env, verbose=1, learning_rate=3e-4, buffer_size=200000,
                batch_size=256, gamma=0.99, tau=0.005, train_freq=2, gradient_steps=1, device="cuda")
    cb = CheckpointCallback(save_freq=20000, save_path=os.path.join(ROOT, "runs", "rl_track"),
                            name_prefix="sac")
    model.learn(total_timesteps=200000, callback=cb)
    model.save(os.path.join(ROOT, "runs", "rl_track", "sac_final"))
    print("saved sac_final")
