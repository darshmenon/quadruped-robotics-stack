"""Left-right mirror maps for the Go2 legs-only observation and action.

Layouts are read from training/envs/go2_mujoco_env.py:
  obs  = [ang_vel(3), gravity(3), cmd(3), dof_pos(12), dof_vel(12), prev_action(12)]
         (+ gait_feat(5) + clocks(4) when gait_conditioned), joints leg-major
         (FL, FR, RL, RR) x (hip, thigh, calf), relative to DEFAULT_QPOS.
  act  = 12 joint offsets in ACTUATOR order [4 hips, 4 thighs, 4 calves], legs FL FR RL RR.
Mirror = swap FL<->FR and RL<->RR, negate hip abduction, roll rate, yaw rate,
gravity y, command vy and yaw. Pitch, thigh and calf are unchanged. It is an
involution. The DEFAULT_QPOS hips are +-0.1 and thigh/calf match across sides, so
offsets from default mirror exactly. The arm observation is not covered.
"""
import numpy as np

_LEG_SWAP = np.array([1, 0, 3, 2])

# obs, joints leg-major: index = leg * 3 + joint
_OBS_JOINT_PERM = np.array([_LEG_SWAP[i // 3] * 3 + i % 3 for i in range(12)])
_OBS_JOINT_SIGN = np.array([-1.0 if i % 3 == 0 else 1.0 for i in range(12)])
# act, actuator order: index = type * 4 + leg
_ACT_PERM = np.array([(i // 4) * 4 + _LEG_SWAP[i % 4] for i in range(12)])
_ACT_SIGN = np.array([-1.0 if i < 4 else 1.0 for i in range(12)])

LEGS_ONLY_OBS = 45
GAIT_OBS = 9


def mirror_action(act: np.ndarray) -> np.ndarray:
    act = np.asarray(act)
    assert act.shape[-1] == 12, "legs-only action only"
    return act[..., _ACT_PERM] * _ACT_SIGN


def _mirror_joints(x: np.ndarray) -> np.ndarray:
    return x[..., _OBS_JOINT_PERM] * _OBS_JOINT_SIGN


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs)
    n = obs.shape[-1]
    assert n in (LEGS_ONLY_OBS, LEGS_ONLY_OBS + GAIT_OBS), "legs-only obs only"
    out = obs.copy()
    out[..., 0] = -obs[..., 0]            # roll rate
    out[..., 2] = -obs[..., 2]            # yaw rate
    out[..., 4] = -obs[..., 4]            # gravity y
    out[..., 7] = -obs[..., 7]            # cmd vy
    out[..., 8] = -obs[..., 8]            # cmd yaw
    out[..., 9:21] = _mirror_joints(obs[..., 9:21])
    out[..., 21:33] = _mirror_joints(obs[..., 21:33])
    out[..., 33:45] = mirror_action(obs[..., 33:45])
    if n > LEGS_ONLY_OBS:
        # gait_feat (freq, phase, offset, bound, swing) is left-right neutral;
        # the four foot clocks follow their feet.
        out[..., 50:54] = obs[..., 50:54][..., _LEG_SWAP]
    return out


def mirror_stacked_obs(obs: np.ndarray, frame_dim: int) -> np.ndarray:
    """Mirror an ObsHistoryWrapper vector: ``history`` frames of ``frame_dim`` each.

    Apply to RAW observations. VecNormalize stats are per-dimension and are not
    mirror-symmetric, so unnormalize -> mirror -> renormalize when used in a loss.
    """
    obs = np.asarray(obs)
    assert obs.shape[-1] % frame_dim == 0
    frames = obs.reshape(*obs.shape[:-1], -1, frame_dim)
    return mirror_obs(frames).reshape(obs.shape)


def mirror_privileged_lin_vel(v: np.ndarray) -> np.ndarray:
    """Critic-only privileged base velocity (vx, vy, vz): vy flips."""
    v = np.asarray(v).copy()
    v[..., 1] = -v[..., 1]
    return v
