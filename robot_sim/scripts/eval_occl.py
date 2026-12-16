"""Evaluate the occlusion policy: visibility fraction, re-acquisition, aim error."""
import os
import sys
import numpy as np
from stable_baselines3 import SAC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from occlusion_rl import OcclTrackEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = OcclTrackEnv()
model = SAC.load(os.path.join(ROOT, "runs", "rl_occl", "sac_final"), env=env, device="cuda")


def run(policy, eps=3):
    vis_frac, aims, reacq = [], [], []
    for ep in range(eps):
        obs, _ = env.reset(seed=ep)
        v = 0; n = 0; lost_run = 0; max_lost = 0; seen_aim = []
        done = False
        while not done:
            if policy == "rl":
                a, _ = model.predict(obs, deterministic=True)
            else:
                a = np.zeros(6)
            obs, r, done, trunc, info = env.step(a)
            n += 1
            if info["visible"]:
                v += 1; seen_aim.append(info["aim"])
                lost_run = 0
            else:
                lost_run += 1
                max_lost = max(max_lost, lost_run)
        vis_frac.append(v / n)
        aims.append(np.mean(seen_aim) if seen_aim else 0.3)
        reacq.append(max_lost)
    return np.mean(vis_frac), np.mean(aims), np.mean(reacq)


for name in ["zero", "rl"]:
    vf, aim, ml = run(name)
    print("%-5s visible %.0f%%  aim(visible) %.0f mm  longest loss %d steps" % (
        name, 100 * vf, 1000 * aim, ml))
