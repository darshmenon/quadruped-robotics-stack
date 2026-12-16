"""One Go2 walks an uneven-terrain course in Isaac Lab: rough ground, stairs up and down, uneven blocks, a slope up and down.
Single lane, one robot, smooth follow camera, frames streamed to ffmpeg.
  python go2_uneven_course.py --checkpoint rough_model_7850.pt --headless --out course.mp4
"""
import argparse
import json
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.expanduser("~/isaac/IsaacLab/scripts/reinforcement_learning/rsl_rl"))
import cli_args  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Isaac-Velocity-Rough-Unitree-Go2-Play-v0")
ap.add_argument("--vx", type=float, default=0.5)
ap.add_argument("--seconds", type=float, default=100.0)
ap.add_argument("--no_video", action="store_true")
ap.add_argument("--out", default=os.path.expanduser("~/isaac/go2_eval/course.mp4"))
cli_args.add_rsl_rl_args(ap)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = not args.no_video
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from isaaclab.terrains import SubTerrainBaseCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401

LEN, WID = 52.0, 6.0
START_X = 5.0
SAND, GRASS, STONE, DIRT, SLOPE = (np.array(c) for c in ([0.55, 0.50, 0.40], [0.30, 0.42, 0.20], [0.50, 0.48, 0.44], [0.36, 0.25, 0.14], [0.42, 0.46, 0.36]))
SECTIONS = []  # (name, x0, x1) for the report
FACE_COLORS = []


def box(x0, x1, z0, z1, color, meshes):
    m = trimesh.creation.box(extents=[x1 - x0, WID, z1 - z0])
    m.apply_translation([(x0 + x1) / 2, WID / 2, (z0 + z1) / 2])
    meshes.append(m)
    FACE_COLORS.append(np.tile(color, (len(m.faces), 1)))


def course(difficulty, cfg):
    rng = np.random.default_rng(3)
    meshes = []
    FACE_COLORS.clear()
    SECTIONS.clear()
    box(0, LEN, -1.0, 0.0, SAND, meshes)  # ground slab
    x = 6.0
    # rough ground: random bumps on a 0.1 m grid, 0-5 cm
    SECTIONS.append(("rough ground", x, x + 8))
    nx, ny = int(8 / 0.1), int(WID / 0.1)
    h = rng.integers(0, 6, size=(nx, ny)) * 0.01
    for i in range(nx):
        for j in range(ny):
            if h[i, j] > 0:
                m = trimesh.creation.box(extents=[0.1, 0.1, h[i, j]])
                m.apply_translation([x + i * 0.1 + 0.05, j * 0.1 + 0.05, h[i, j] / 2])
                meshes.append(m)
                FACE_COLORS.append(np.tile(GRASS, (len(m.faces), 1)))
    x += 10
    # stairs up (4 x 0.10 m), platform, stairs down
    SECTIONS.append(("stairs up and down", x, x + 9.2))
    for k in range(4):
        box(x + k * 0.4, x + (k + 1) * 0.4, 0, 0.10 * (k + 1), STONE, meshes)
    box(x + 1.6, x + 3.6, 0, 0.40, STONE, meshes)
    for k in range(4):
        box(x + 3.6 + k * 0.4, x + 3.6 + (k + 1) * 0.4, 0, 0.40 - 0.10 * (k + 1) + 0.0001, STONE, meshes) if k < 3 else None
    x += 6
    # uneven blocks: 0.3 m cells, 2-9 cm
    SECTIONS.append(("uneven blocks", x, x + 7))
    nx, ny = int(7 / 0.3), int(WID / 0.3)
    hb = rng.uniform(0.02, 0.09, size=(nx, ny))
    for i in range(nx):
        for j in range(ny):
            m = trimesh.creation.box(extents=[0.3, 0.3, hb[i, j]])
            m.apply_translation([x + i * 0.3 + 0.15, j * 0.3 + 0.15, hb[i, j] / 2])
            meshes.append(m)
            FACE_COLORS.append(np.tile(DIRT, (len(m.faces), 1)))
    x += 9
    # slope up 12 deg then down
    SECTIONS.append(("slope up and down", x, x + 8))
    top = 4.0 * math.tan(math.radians(12))
    for (xa, xb, za, zb) in ((x, x + 4, 0.0, top), (x + 4, x + 8, top, 0.0)):
        v = np.array([[xa, 0, 0], [xb, 0, 0], [xb, WID, 0], [xa, WID, 0], [xa, 0, za], [xb, 0, zb], [xb, WID, zb], [xa, WID, za]], float)
        f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        m = trimesh.Trimesh(v, f, process=False)
        meshes.append(m)
        FACE_COLORS.append(np.tile(SLOPE, (len(m.faces), 1)))
    return meshes, np.array([START_X, WID / 2, 0.0])


@configclass
class CourseCfg(SubTerrainBaseCfg):
    function = course
    size = (LEN, WID)


cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, use_fabric=True)
tg = cfg.scene.terrain.terrain_generator
tg.sub_terrains = {"course": CourseCfg(proportion=1.0)}
tg.size, tg.border_width, tg.num_rows, tg.num_cols, tg.curriculum, tg.use_cache = (LEN, WID), 0.0, 1, 1, True, False
cfg.scene.terrain.max_init_terrain_level = 0
cfg.scene.terrain.visual_material = None
cfg.curriculum.terrain_levels = None
cfg.observations.policy.enable_corruption = False
cfg.episode_length_s = args.seconds + 10
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.viewer.resolution = (1280, 720)
c = cfg.commands.base_velocity
c.debug_vis, c.heading_command, c.rel_standing_envs, c.resampling_time_range = False, False, 0.0, (1e6, 1e6)

env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode=None if args.no_video else "rgb_array"), clip_actions=cli_args.parse_rsl_rl_cfg(args.task, args).clip_actions)
agent = cli_args.parse_rsl_rl_cfg(args.task, args)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(retrieve_file_path(args.checkpoint))
policy = runner.get_inference_policy(device=env.unwrapped.device)
u = env.unwrapped
dt, robot = u.step_dt, u.scene["robot"]
org = u.scene.env_origins[:, :2].clone()
cmd = u.command_manager.get_term("base_velocity").vel_command_b

if not args.no_video:
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    for m in [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "/World/ground" in str(p.GetPath())]:
        one = np.concatenate(FACE_COLORS)
        nf = len(UsdGeom.Mesh(m).GetFaceVertexCountsAttr().Get())
        rem = nf - len(one)
        print(f"terrain mesh {nf} faces, colours {len(one)} (+{rem})", flush=True)
        if rem < 0 or rem > 16:
            continue
        cols = np.concatenate([one, np.tile(one[:1], (rem, 1))])
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(cols.astype(np.float32)))
        mat = UsdShade.Material.Define(stage, "/World/Looks/CourseColour")
        sh = UsdShade.Shader.Define(stage, "/World/Looks/CourseColour/Surface"); sh.CreateIdAttr("UsdPreviewSurface")
        rd = UsdShade.Shader.Define(stage, "/World/Looks/CourseColour/Colour"); rd.CreateIdAttr("UsdPrimvarReader_float3")
        rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(m).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    ffm = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "50", "-i", "-",
                            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
else:
    ffm = None

end_x = LEN - 4.0 - START_X
obs, _ = env.get_observations()
cam, fell, t_end = None, False, None
log = []
for step in range(int(args.seconds / dt)):
    pos = (robot.data.root_pos_w[0, :2] - org[0])
    q = robot.data.root_quat_w[0]
    yaw = torch.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    arrived = float(pos[0]) >= end_x
    err = torch.atan2(torch.sin(-yaw - 1.0 * (pos[1] - 0.0)), torch.cos(-yaw - 1.0 * (pos[1] - 0.0)))  # hold heading +x, pull back to the lane centre
    cmd[:, 0] = 0.0 if arrived else args.vx
    cmd[:, 1] = 0.0
    cmd[:, 2] = 0.0 if arrived else float(torch.clamp(1.5 * err, -0.6, 0.6))
    log.append((step * dt, float(pos[0]), float(pos[1])))
    if step % 100 == 0:
        print(f"t={step * dt:5.1f} s x={float(pos[0]):5.1f} y={float(pos[1]):5.2f} z={float(robot.data.root_pos_w[0, 2]):.2f}", flush=True)
    if ffm is not None:
        p0 = robot.data.root_pos_w[0].cpu().numpy()
        cam = p0 if cam is None else cam + (1 - math.exp(-dt / 0.7)) * (p0 - cam)
        u.sim.set_camera_view(eye=cam + np.array([-1.0, -3.2, 1.3]), target=cam + np.array([0.8, 0, 0.1]))
    with torch.inference_mode():
        obs, _, dones, ex = env.step(policy(obs))
    if ffm is not None:
        fr = u.render()
        if fr is not None and fr.shape[:2] == (720, 1280):
            ffm.stdin.write(np.ascontiguousarray(fr[..., :3]).tobytes())
    if bool(dones[0]) and not bool(ex["time_outs"][0]):
        fell = True
        print(f"FELL at {step * dt:.1f} s, x={float(pos[0]):.2f}", flush=True)
        break
    if arrived and t_end is None:
        t_end = step * dt
    if t_end is not None and step * dt > t_end + 2.0:
        break
if ffm is not None:
    ffm.stdin.close(); ffm.wait()
print("sections", [(n, round(a - START_X, 1), round(b - START_X, 1)) for n, a, b in SECTIONS], flush=True)
print(f"RESULT {'FELL' if fell else ('finished course' if arrived else 'STALLED')} in {step * dt:.1f} s, reached x={log[-1][1]:.1f} m of {end_x:.1f}", flush=True)
env.close(); app.close()
