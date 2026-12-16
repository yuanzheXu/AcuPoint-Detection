"""Evaluate the trained SAC policy against a zero-action baseline and an IK oracle."""
import os
import sys
import numpy as np
import mujoco
from stable_baselines3 import SAC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_rl import AcuTrackEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = AcuTrackEnv()
model = SAC.load(os.path.join(ROOT, "runs", "rl_track", "sac_final"), env=env, device="cuda")


def run(policy, episodes=3):
    stats = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        ep_r = 0.0
        errs = []
        done = False
        while not done:
            if policy == "rl":
                a, _ = model.predict(obs, deterministic=True)
            elif policy == "zero":
                a = np.zeros(6)
            else:  # ik oracle
                d = env.data
                pos, quat = env._head()
                ct, face, n = env._target(pos, quat)
                mujoco.mj_forward(env.model, d)
                q = d.qpos[:6].copy()
                lo, hi = env.lo, env.hi
                for _ in range(60):
                    d.qpos[:6] = q
                    mujoco.mj_forward(env.model, d)
                    ep_ = ct - d.site_xpos[env.sid]
                    R = d.site_xmat[env.sid].reshape(3, 3)
                    er = 0.5 * (np.cross(R[:, 0], n) + np.cross(R[:, 1], n) + np.cross(R[:, 2], n))
                    jp = np.zeros((3, env.model.nv)); jr = np.zeros((3, env.model.nv))
                    mujoco.mj_jacSite(env.model, d, jp, jr, env.sid)
                    J = np.vstack([jp, jr])[:, :6]
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep_, er]))
                    q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
                d.qpos[:6] = q
                a = (q - lo) / (hi - lo) * 2 - 1   # map to action space so the env executes it
            obs, r, done, trunc, _ = env.step(a)
            ep_r += r
            # measure true aim error
            pos, quat = env._head()
            ct, face, n = env._target(pos, quat)
            mujoco.mj_forward(env.model, env.data)
            errs.append(np.linalg.norm(env.data.site_xpos[env.sid] - ct))
        stats.append({"reward": ep_r, "aim_mm_mean": 1000 * np.mean(errs), "aim_mm_final": 1000 * np.mean(errs[-60:])})
    return stats


for name in ["zero", "rl", "ik"]:
    s = run(name)
    print("%-5s reward %7.1f  aim mean %7.1f mm  final60 %7.1f mm" % (
        name, np.mean([x["reward"] for x in s]), np.mean([x["aim_mm_mean"] for x in s]),
        np.mean([x["aim_mm_final"] for x in s])))
