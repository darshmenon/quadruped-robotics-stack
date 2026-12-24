"""Go2 rough-terrain policy on the rosnav rough_terrain world (heightmap + 45 rocks + 25 trees) in Isaac Lab.

8 robots, each on its own copy of the 100 m terrain, follow a waypoint route from the true pose. Robot 0 is filmed.
  python go2_rocks_world.py --checkpoint ~/isaac/go2_pretrained/rough_model_7850.pt --headless --video_length 3000
"""
import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.expanduser("~/isaac/IsaacLab/scripts/reinforcement_learning/rsl_rl"))
import cli_args  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

REPO = "/home/asimov/quadruped-dog-rl"
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Isaac-Velocity-Rough-Unitree-Go2-Play-v0")
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--vx", type=float, default=0.5)
ap.add_argument("--route", default="3,0 5,3 0,5 0,0 10,0 20,5 30,10 35,0 25,-15 10,-20 0,-10 0,0")
ap.add_argument("--max_seconds", type=float, default=300.0)
ap.add_argument("--video_length", type=int, default=0, help="steps of robot 0 to film (0 = no video)")
ap.add_argument("--out", default=os.path.expanduser("~/isaac/go2_eval/rocks_run"))
cli_args.add_rsl_rl_args(ap)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.video_length:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from isaaclab.terrains import SubTerrainBaseCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401

SIZE, RELIEF, N = 100.0, 3.0, 257
PNG = f"{REPO}/training/terrain/rosnav/models/rough_terrain/materials/textures/height.png"
SDF = f"{REPO}/training/envs/go2_gz_world_rough_rocks.sdf"
H = np.array(Image.open(PNG), dtype=float) / 255.0 * RELIEF  # image row 0 is +y, as Gazebo draws it


def ground(x, y):
    c = min(max((x / SIZE + 0.5) * (N - 1), 0), N - 1 - 1e-6)
    r = min(max((0.5 - y / SIZE) * (N - 1), 0), N - 1 - 1e-6)
    i, j, fr, fc = int(r), int(c), r - int(r), c - int(c)
    return (H[i, j] * (1 - fr) * (1 - fc) + H[i, j + 1] * (1 - fr) * fc + H[i + 1, j] * fr * (1 - fc) + H[i + 1, j + 1] * fr * fc)


def props():
    s = open(SDF).read()
    out = []
    for kind, body in re.findall(r'<model name="(rock|tree)_\d+">(.*?)</model>', s, re.S):
        px, py, pz = map(float, re.search(r"<pose>(\S+) (\S+) (\S+)", body).groups())
        if kind == "rock":
            out.append((kind, px, py, pz, float(re.search(r"<radius>([\d.]+)", body).group(1)), 0.0))
        else:
            r, ln = map(float, re.search(r"<radius>([\d.]+)</radius><length>([\d.]+)", body).groups())
            off = float(re.search(r"<collision name=\"c\"><pose>0 0 (\S+)", body).group(1))
            out.append((kind, px, py, pz + off, r, ln))
    return out


PROPS = props()
TEX = np.array(Image.open(f"{REPO}/training/terrain/rosnav/models/rough_terrain/materials/textures/diffuse.png").convert("RGB"), dtype=float) / 255.0
FACE_COLORS = []  # per-face RGB of one terrain patch, in the order of the meshes below


def rocks_world(difficulty, cfg):
    xs = np.linspace(-SIZE / 2, SIZE / 2, N)
    ys = np.linspace(SIZE / 2, -SIZE / 2, N)  # row 0 = +y
    X, Y = np.meshgrid(xs, ys)
    verts = np.stack([X + SIZE / 2, Y + SIZE / 2, H], -1).reshape(-1, 3)
    idx = np.arange(N * N).reshape(N, N)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    meshes = [trimesh.Trimesh(verts, faces, process=False)]
    # ground colour: rosnav's own diffuse texture sampled at each face centre
    cen = verts[faces].mean(1)
    tu = np.clip(((cen[:, 0] / SIZE) * (TEX.shape[1] - 1)).astype(int), 0, TEX.shape[1] - 1)
    tv = np.clip(((1.0 - cen[:, 1] / SIZE) * (TEX.shape[0] - 1)).astype(int), 0, TEX.shape[0] - 1)
    FACE_COLORS.clear()
    FACE_COLORS.append(np.clip(TEX[tv, tu] * 0.62, 0, 1))  # the scene light washes colours out
    for kind, px, py, pz, r, ln in PROPS:
        if kind == "rock":
            m = trimesh.creation.icosphere(subdivisions=2, radius=r)
        else:
            m = trimesh.creation.cylinder(radius=r, height=ln, sections=12)
        m.apply_translation([px + SIZE / 2, py + SIZE / 2, pz])
        meshes.append(m)
        col = np.array([0.26, 0.25, 0.24]) if kind == "rock" else np.array([0.22, 0.14, 0.07])
        FACE_COLORS.append(np.tile(col, (len(m.faces), 1)))
    return meshes, np.array([SIZE / 2, SIZE / 2, ground(0, 0)])


@configclass
class RocksCfg(SubTerrainBaseCfg):
    function = rocks_world
    size = (SIZE, SIZE)


def clearance(route):
    """Closest distance (m) of each straight leg to a rock or tree surface."""
    out, p0 = [], (0.0, 0.0)
    for p1 in route:
        pts = [(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t) for t in np.linspace(0, 1, 60)]
        out.append(min(math.hypot(x - q[1], y - q[2]) - q[4] for x, y in pts for q in PROPS))
        p0 = p1
    return out


route = [tuple(map(float, w.split(","))) for w in args.route.split()]
print("leg clearance to props (m):", [round(c, 1) for c in clearance(route)], flush=True)

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
tg = cfg.scene.terrain.terrain_generator
if tg is None:  # flat task (blind policy): it uses a plane, so give it the same generator the rough task has
    import copy
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
    tg = copy.deepcopy(ROUGH_TERRAINS_CFG)
    cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "generator", tg
tg.sub_terrains = {"rocks": RocksCfg(proportion=1.0)}
tg.size, tg.border_width, tg.num_rows, tg.num_cols, tg.curriculum, tg.use_cache = (SIZE, SIZE), 0.0, 1, args.num_envs, True, False
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
cfg.observations.policy.enable_corruption = False
cfg.episode_length_s = args.max_seconds + 10
cfg.events.reset_base.params["pose_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.4, 0.4)}
cfg.viewer.resolution = (1280, 720)
cfg.scene.terrain.visual_material = None
c = cfg.commands.base_velocity
c.debug_vis = False  # no command arrows in the film
c.heading_command, c.rel_standing_envs, c.resampling_time_range = False, 0.0, (1e6, 1e6)

env = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if args.video_length else None)

def paint_terrain():
    """Bind a material that shows per-face colours (ground texture, grey rocks, brown trunks) to the terrain mesh."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "/World/ground" in str(p.GetPath())]
    one = np.concatenate(FACE_COLORS)
    for m in meshes:
        nf = len(UsdGeom.Mesh(m).GetFaceVertexCountsAttr().Get())
        rem = nf % len(one)  # the generator adds a thin border (a few faces) after the last patch
        cols = np.concatenate([np.tile(one, (nf // len(one), 1)), np.tile(one[:1], (rem, 1))]) if rem <= 16 else None
        print(f"terrain mesh {m.GetPath()}: {nf} faces, colours {'ok' if cols is not None else 'MISMATCH'}", flush=True)
        if cols is None:
            continue
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
        pv.Set(Vt.Vec3fArray.FromNumpy(cols.astype(np.float32)))
        mat = UsdShade.Material.Define(stage, "/World/Looks/TerrainColour")
        sh = UsdShade.Shader.Define(stage, "/World/Looks/TerrainColour/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        rd = UsdShade.Shader.Define(stage, "/World/Looks/TerrainColour/Colour")
        rd.CreateIdAttr("UsdPrimvarReader_float3")
        rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(m).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


ffm = None
if args.video_length:  # stream frames to ffmpeg instead of keeping them in RAM (RecordVideo ran out of memory)
    import subprocess
    os.makedirs(args.out + "_video", exist_ok=True)
    ffm = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                            "-r", "50", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                            args.out + "_video/film.mp4"], stdin=subprocess.PIPE)
env = RslRlVecEnvWrapper(env, clip_actions=cli_args.parse_rsl_rl_cfg(args.task, args).clip_actions)
agent = cli_args.parse_rsl_rl_cfg(args.task, args)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(retrieve_file_path(args.checkpoint))
policy = runner.get_inference_policy(device=env.unwrapped.device)

u = env.unwrapped
if args.video_length:
    paint_terrain()
n, dev, dt = u.num_envs, u.device, u.step_dt
robot = u.scene["robot"]
org = u.scene.env_origins[:, :2].clone()
cmd = u.command_manager.get_term("base_velocity").vel_command_b
wps = torch.tensor(route, device=dev)
wp = torch.zeros(n, dtype=torch.long, device=dev)
finished = np.full(n, -1.0)
fell = np.zeros(n, bool)
reached_t = [[] for _ in range(n)]
path0 = []
cam = None
obs, _ = env.get_observations()
for step in range(int(args.max_seconds / dt)):
    pos = robot.data.root_pos_w[:, :2] - org
    q = robot.data.root_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    tgt = wps[wp.clamp(max=len(route) - 1)]
    near = (tgt - pos).norm(dim=1) < 0.45
    for i in torch.nonzero(near & (wp < len(route))).flatten().tolist():
        if finished[i] < 0 and not fell[i]:
            reached_t[i].append(round(step * dt, 1))
    wp = wp + (near & (wp < len(route))).long()
    arrived = wp >= len(route)
    tgt = wps[wp.clamp(max=len(route) - 1)]
    err = torch.atan2(tgt[:, 1] - pos[:, 1], tgt[:, 0] - pos[:, 0]) - yaw
    err = torch.atan2(torch.sin(err), torch.cos(err))
    cmd[:, 0] = torch.where(arrived, 0.0, args.vx * torch.clamp(torch.cos(err), min=0) * (err.abs() < 1.0))
    cmd[:, 1] = 0.0
    cmd[:, 2] = torch.where(arrived, 0.0, torch.clamp(1.5 * err, -0.8, 0.8))
    for i in torch.nonzero(arrived).flatten().tolist():
        if finished[i] < 0 and not fell[i]:
            finished[i] = step * dt
    if args.video_length and step < args.video_length + 50:  # smoothed follow camera for robot 0
        p0 = robot.data.root_pos_w[0].cpu().numpy()
        cam = p0 if cam is None else cam + (1 - math.exp(-dt / 0.6)) * (p0 - cam)
        u.sim.set_camera_view(eye=cam + np.array([-2.6, -2.6, 1.6]), target=cam + np.array([0, 0, 0.1]))
    path0.append((step * dt, *pos[0].tolist(), float(robot.data.root_pos_w[0, 2] - org.new_zeros(1)[0])))
    with torch.inference_mode():
        obs, _, dones, ex = env.step(policy(obs))
    if ffm is not None and step < args.video_length:
        fr = env.unwrapped.render()
        if fr is not None and fr.shape[:2] == (720, 1280):
            ffm.stdin.write(np.ascontiguousarray(fr[..., :3]).tobytes())
    d = dones.cpu().numpy().astype(bool)
    newly = d & (finished < 0) & ~fell
    to = ex["time_outs"].cpu().numpy().astype(bool)
    for i in np.nonzero(newly & ~to)[0]:
        fell[i] = True
        finished[i] = step * dt
        print(f"robot {i} FELL at {step * dt:.1f} s after {len(reached_t[i])} waypoints, gz pos {pos[i].tolist()}", flush=True)
    if ((finished >= 0)).all():
        break
    if step % 500 == 0:
        print(f"t={step * dt:5.0f} s waypoints {wp.tolist()} fell {int(fell.sum())}", flush=True)

res = [dict(robot=i, waypoints=len(reached_t[i]), of=len(route), fell=bool(fell[i]), finished_s=float(finished[i]), times=reached_t[i]) for i in range(n)]
print("\nrobot  waypoints  result")
for r in res:
    print(f"{r['robot']:5d}  {r['waypoints']:2d}/{r['of']}   {'FELL at %.0f s' % r['finished_s'] if r['fell'] else ('finished route in %.0f s' % r['finished_s'] if r['finished_s'] >= 0 else 'still walking at the time limit')}")
print(f"survived {int((~fell).sum())}/{n}; route {len(route)} waypoints, {sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip([(0, 0)] + route, route)):.0f} m")
json.dump(dict(route=route, results=res), open(args.out + ".json", "w"), indent=1)
np.savetxt(args.out + "_path0.csv", np.array(path0), delimiter=",", header="t,x,y,z", comments="")
if ffm is not None:
    ffm.stdin.close()
    ffm.wait()
env.close()
app.close()
