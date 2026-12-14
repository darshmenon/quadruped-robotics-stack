"""Go2-W goal driving: legs held in the standing pose, policy sets left/right wheel speed, reach a random goal upright."""
import os, numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces
HERE = os.path.dirname(os.path.abspath(__file__))
TH, CA = 1.0, -1.8

class Go2WGoalEnv(gym.Env):
    def __init__(self, max_steps=800, goal_range=(1.0, 2.5)):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "go2w_sim.xml")); self.d = mujoco.MjData(self.m)
        self.names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, int(self.m.actuator_trnid[i][0])) for i in range(self.m.nu)]
        self.left = [i for i, n in enumerate(self.names) if n.startswith(("FL", "RL")) and "foot" in n]
        self.right = [i for i, n in enumerate(self.names) if n.startswith(("FR", "RR")) and "foot" in n]
        self.pose = np.array([0 if "hip" in n else TH if "thigh" in n else CA if "calf" in n else 0 for n in self.names], float)
        self.max_steps, self.goal_range = max_steps, goal_range
        self.action_space = spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), np.float32)

    def _body(self, v): return self.d.xmat[1].reshape(3, 3).T @ v
    def _obs(self):
        d = self.d; g = self._body(self.goal - d.qpos[:3]); gd = np.linalg.norm(g[:2])
        return np.concatenate([self._body(d.qvel[:3]), self._body(d.qvel[3:6]), self._body(np.array([0, 0, -1.0])),
                               [g[0], g[1]], [gd]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed); mujoco.mj_resetData(self.m, self.d); d = self.d
        d.qpos[2] = 0.45
        for i, n in enumerate(self.names):
            if "foot" not in n: d.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[i][0]]] = self.pose[i]
        r = self.np_random.uniform(*self.goal_range); a = self.np_random.uniform(-np.pi, np.pi)
        self.goal = np.array([r * np.cos(a), r * np.sin(a), 0.0]); self.t = 0; self.af = np.zeros(2)
        for _ in range(100): self._apply(np.zeros(2)); mujoco.mj_step(self.m, d)
        self.prev = np.linalg.norm((self.goal - d.qpos[:3])[:2]); return self._obs(), {}

    def _apply(self, a):
        c = self.pose.copy(); v, w = float(a[0]), 0.35 * float(a[1])   # action = (forward, turn); turn is limited because hard spins tip the body
        for i in self.left: c[i] = 14.0 * np.clip(v - w, -1, 1)
        for i in self.right: c[i] = 14.0 * np.clip(v + w, -1, 1)
        self.d.ctrl[:] = c

    def step(self, a):
        a = np.clip(a, -1, 1); self.af = 0.5 * self.af + 0.5 * a; a = self.af; self._apply(a)
        for _ in range(10): mujoco.mj_step(self.m, self.d)
        self.t += 1; dist = np.linalg.norm((self.goal - self.d.qpos[:3])[:2]); up = self.d.xmat[1][8]
        # progress + speed toward the goal; no step or action penalty (those made PPO settle into standing still)
        vg = self._body(self.d.qvel[:3]); gb = self._body(self.goal - self.d.qpos[:3]); gb[2] = 0; gb /= (np.linalg.norm(gb) + 1e-6)
        r = 5.0 * (self.prev - dist) + 0.5 * float(np.clip(vg[:2] @ gb[:2], -1.0, 1.0)); self.prev = dist
        reached = dist < 0.25; fell = up < 0.6 or self.d.qpos[2] < 0.15
        if reached: r += 10.0
        if fell: r -= 10.0
        return self._obs(), r, bool(reached or fell), self.t >= self.max_steps, {"dist": dist, "reached": reached, "fell": fell}
