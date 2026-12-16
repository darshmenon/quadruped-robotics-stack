# Isaac Lab Go2 terrain checks

Run with the Isaac Lab Python (Isaac Sim 4.5, Isaac Lab 0.36), headless. The checkpoint is the pretrained
`training/pretrained/go2_locomotion/rough_model_7850.pt` (from Go2_Isaac_ros2), not one of ours.

```bash
python training/isaac/go2_terrain_eval.py --checkpoint rough_model_7850.pt --vx 0.5 --headless
python training/isaac/go2_rocks_world.py  --checkpoint rough_model_7850.pt --headless            # 8 robots, 119 m route
python training/isaac/go2_uneven_course.py --checkpoint rough_model_7850.pt --headless --out course.mp4  # 43 m course, one robot, filmed
python training/isaac/go2_rocks_world.py  --checkpoint rough_model_7850.pt --headless --num_envs 1 --video_length 3500 --max_seconds 72
```

Results (2026-12-16): 240 robots on Isaac's six rough sub-terrains at five difficulty levels, forward command 0.5 m/s:
240/240 survive; at 1.2 m/s with 0.8 rad/s turn 238/240 (both falls on the hardest stairs). On the rosnav `rough_terrain`
world (heightmap, 45 rocks, 25 trees; `training/terrain/rosnav/`) 8/8 robots finish a 119 m waypoint route steered from
the true pose, 244-265 s each, no obstacle avoidance. Frames are streamed to ffmpeg because the stock video wrapper keeps
them all in memory and runs out after about a minute at 720p.

The uneven course (`go2_uneven_course.py`) is a single lane built in the script: 8 m of random 0-5 cm bumps, four 10 cm steps up and down, 7 m of 2-9 cm blocks, a 12 degree slope up and down. One run finished in 95 s without a fall.
