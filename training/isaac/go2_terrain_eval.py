"""Count falls of a Go2 policy per terrain type and difficulty in Isaac Lab (headless, no video).

Every env gets a fixed forward command and runs until it falls or times out; the first end of each env is scored.
  python go2_terrain_eval.py --checkpoint ~/isaac/go2_pretrained/rough_model_7850.pt --vx 0.5 --headless
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/isaac/IsaacLab/scripts/reinforcement_learning/rsl_rl"))
import cli_args  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Isaac-Velocity-Rough-Unitree-Go2-Play-v0")
ap.add_argument("--num_envs", type=int, default=240)
ap.add_argument("--vx", type=float, default=0.5)
ap.add_argument("--wz", type=float, default=0.0)
ap.add_argument("--rows", type=int, default=5, help="difficulty levels")
ap.add_argument("--out", default="")
cli_args.add_rsl_rl_args(ap)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
agent = cli_args.parse_rsl_rl_cfg(args.task, args)
tg = cfg.scene.terrain.terrain_generator
names = list(tg.sub_terrains)
for n in names:
    tg.sub_terrains[n].proportion = 1.0 / len(names)
tg.num_rows, tg.num_cols, tg.curriculum = args.rows, len(names), True  # row r has difficulty r/(rows-1)
cfg.scene.terrain.max_init_terrain_level = args.rows - 1
cfg.curriculum.terrain_levels = None
cfg.observations.policy.enable_corruption = False
c = cfg.commands.base_velocity
c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = (args.vx,) * 2, (0.0, 0.0), (args.wz,) * 2
c.heading_command, c.rel_standing_envs, c.resampling_time_range = False, 0.0, (1e6, 1e6)
cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)  # face along +x of the patch

env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(retrieve_file_path(args.checkpoint))
policy = runner.get_inference_policy(device=env.unwrapped.device)

u = env.unwrapped
terr = u.scene.terrain
types, levels = terr.terrain_types.cpu().numpy(), terr.terrain_levels.cpu().numpy()
n = u.num_envs
obs, _ = env.get_observations()
start = u.scene["robot"].data.root_pos_w[:, :2].clone()
last = start.clone()
done_at = np.full(n, -1)
fell = np.zeros(n, bool)
dt = u.step_dt
for step in range(int(21 / dt)):
    with torch.inference_mode():
        obs, _, dones, ex = env.step(policy(obs))
    pos = u.scene["robot"].data.root_pos_w[:, :2]
    live = torch.tensor(done_at < 0, device=pos.device)
    # the reset has already moved a finished env; keep the pose from before it
    last = torch.where(live[:, None] & ~dones[:, None].bool(), pos, last)
    d = dones.cpu().numpy().astype(bool) & (done_at < 0)
    to = ex["time_outs"].cpu().numpy().astype(bool)
    fell[d & ~to] = True
    done_at[d] = step
    if (done_at >= 0).all():
        break
dist = (last - start).norm(dim=1).cpu().numpy()
t_alive = np.where(done_at >= 0, done_at * dt, 21.0)

rows = []
print(f"\nGo2 terrain eval: checkpoint {os.path.basename(args.checkpoint)}, vx {args.vx}, wz {args.wz}, {n} robots")
print(f"{'terrain':24s} " + " ".join(f"lvl{l}" .rjust(9) for l in range(args.rows)) + "   total")
for ti, name in enumerate(names):
    cells = []
    for l in range(args.rows):
        m = (types == ti) & (levels == l)
        cells.append(f"{int((~fell[m]).sum())}/{int(m.sum())}".rjust(9))
        rows.append(dict(terrain=name, level=l, n=int(m.sum()), survived=int((~fell[m]).sum()), mean_dist=float(dist[m].mean()) if m.any() else None))
    mt = types == ti
    print(f"{name:24s} " + " ".join(cells) + f"   {int((~fell[mt]).sum())}/{int(mt.sum())}")
print(f"{'ALL':24s} survived {int((~fell).sum())}/{n}, mean distance {dist.mean():.2f} m, mean time alive {t_alive.mean():.1f} s")
if args.out:
    json.dump(dict(args=vars(args) | {"device": None}, rows=rows, survived=int((~fell).sum()), n=n), open(args.out, "w"), indent=1, default=str)
env.close()
app.close()
