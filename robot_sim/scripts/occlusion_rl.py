"""Occlusion tracking: a card blocks the face; agent must move to re-acquire."""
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
CARD_POS = [0.0, 0.20, 0.26]
CARD_SIZE = [0.07, 0.004, 0.12]


def qrot(q, v):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ v


def build():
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
    # occluding card
    cb = spec.worldbody.add_body(); cb.name = "card"
    cb.pos = CARD_POS
    cg = cb.add_geom(); cg.type = mujoco.mjtGeom.mjGEOM_BOX
    cg.size = CARD_SIZE; cg.contype = 1; cg.conaffinity = 1
    cg.rgba = [0.35, 0.35, 0.38, 1]
    l6 = spec.body("l6")
    cs = l6.add_site(); cs.name = "cam_site"; cs.pos = [0.0, 0.075, 0.0]
    cs.quat = [0.70710678, 0.70710678, 0.0, 0.0]
    mg = l6.add_geom(); mg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    mg.size = [0.01, 0, 0]; mg.density = 600; mg.contype = 0; mg.conaffinity = 0
    centers = np.array([[-6.3, 9.0, 80.0], [-22.3, 18.9, 104.0], [24.2, 32.0, 257.5],
                        [0.0, 23.2, 307.2], [7.1, 149.9, 307.0], [6.0, 200.0, 307.0]]) / 1000.0
    for i in range(5):
        b = spec.body("l%d" % (i + 1))
        cag = b.add_geom(); cag.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        seg = centers[i + 1] - centers[i]
        cag.fromto = [0, 0, 0, seg[0], seg[1], seg[2]]
        cag.size = [0.018, 0, 0]; cag.contype = 1; cag.conaffinity = 1; cag.rgba = [0, 0, 0, 0]
    for i, jn in enumerate(["joint_j1", "joint_j2", "joint_j3", "joint_j4", "joint_j5", "joint_j6"]):
        a = spec.add_actuator(); a.name = "a%d" % (i + 1); a.target = jn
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


class OcclTrackEnv(gym.Env):
    def __init__(self):
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cam_site")
        self.mid = self.model.body("head").mocapid[0]
        self.card_id = self.model.body("card").id
        self.lo = self.model.jnt_range[:6, 0].copy()
        self.hi = self.model.jnt_range[:6, 1].copy()
        self.nsub = 3
        self.t = 0.0
        self.last_seen = np.zeros(3)
        self.time_since_seen = 100.0
        self.action_space = spaces.Box(-1, 1, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (16,), np.float32)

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

    def _visible(self, face):
        cam = self.data.site_xpos[self.sid]
        vec = face - cam; dist = np.linalg.norm(vec)
        if dist < 1e-6:
            return True
        gid = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(self.model, self.data, cam, vec / dist, None, 1, -1, gid)
        if gid[0] < 0:
            return True
        body = self.model.geom_bodyid[gid[0]]
        if body == self.card_id:
            return False
        if hit >= dist - 2e-3:
            return True
        # something else (arm, stand) blocks the view
        return body == self.model.body("head").id

    def _ik(self, ct, face):
        q = np.clip(np.zeros(6), self.lo, self.hi)
        d = ct - face
        d /= np.linalg.norm(d)
        for _ in range(150):
            self.data.qpos[:6] = q
            mujoco.mj_forward(self.model, self.data)
            ep = ct - self.data.site_xpos[self.sid]
            R = self.data.site_xmat[self.sid].reshape(3, 3)
            z = d
            er = np.cross(R[:, 2], z)
            jp = np.zeros((3, self.model.nv)); jr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jp, jr, self.sid)
            J = np.vstack([jp, jr])[:, :6]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, 0.6 * er]))
            q = np.clip(q + np.clip(dq, -0.1, 0.1), self.lo, self.hi)
        return q

    def _obs(self):
        return np.concatenate([self.last_seen, [1.0 if self.time_since_seen < 1e-3 else 0.0],
                               self.data.qpos[:6], self.data.qvel[:6]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0.0
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        pos, quat = self._head()
        ct0, face0, n0 = self._target(pos, quat)
        self.data.qpos[:6] = self._ik(ct0 + 0.0, face0)
        mujoco.mj_forward(self.model, self.data)
        ct, face, n = self._target(pos, quat)
        mujoco.mj_forward(self.model, self.data)
        self.last_seen = ct.copy()
        self.time_since_seen = 0.0
        return self._obs(), {}

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.data.ctrl[:] = self.lo + (a + 1) * 0.5 * (self.hi - self.lo)
        for _ in range(self.nsub):
            mujoco.mj_step(self.model, self.data)
        self.t += self.nsub * self.model.opt.timestep
        pos, quat = self._head()
        ct, face, n = self._target(pos, quat)
        mujoco.mj_forward(self.model, self.data)
        vis = self._visible(face)
        aim = np.linalg.norm(self.data.site_xpos[self.sid] - ct)
        R = self.data.site_xmat[self.sid].reshape(3, 3)
        ori = np.linalg.norm(np.cross(R[:, 2], n))
        if vis:
            self.last_seen = ct.copy()
            self.time_since_seen = 0.0
            r = 1.5 * np.exp(-8 * aim) + 0.5 * np.exp(-4 * ori) - 0.02 * float(np.sum(a ** 2))
        else:
            self.time_since_seen += self.nsub * self.model.opt.timestep
            # encourage moving toward where the target was last seen
            d = np.linalg.norm(self.data.site_xpos[self.sid] - self.last_seen)
            r = 0.3 * np.exp(-3 * d) - 0.05 - 0.02 * float(np.sum(a ** 2))
        done = self.t >= 6.0
        return self._obs(), r, done, False, {"visible": vis, "aim": aim}


if __name__ == "__main__":
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    env = OcclTrackEnv()
    print("obs", env.observation_space.shape)
    model = SAC("MlpPolicy", env, verbose=1, learning_rate=3e-4, buffer_size=300000,
                batch_size=256, gamma=0.99, tau=0.005, train_freq=2, device="cuda")
    cb = CheckpointCallback(save_freq=20000, save_path=os.path.join(ROOT, "runs", "rl_occl"),
                            name_prefix="sac")
    model.learn(total_timesteps=200000, callback=cb)
    model.save(os.path.join(ROOT, "runs", "rl_occl", "sac_final"))
    print("saved sac_final")
