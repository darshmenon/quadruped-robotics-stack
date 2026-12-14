Go2-W (Go2 with wheel feet) in MuJoCo, from loco_manipulation_gym/resources/robots/go2w (legged-robots-manipulation).
Meshes converted dae to stl; floating base, floor and actuators added by build_go2w_sim.py (leg position kp 60, wheel velocity kv 3).
`python3 drive_go2w.py 1.0 -1.8 8 out.gif` stands in the pose thigh 1.0, calf -1.8 and drives wheels at 8 rad/s after 1 s (about 1.1 m in 1.5 s, upright).
Open-loop only: no balance or steering controller, no RL yet. B2W + Z1 arm model not yet given physics.

Model files (`meshes/`, `b2w_z1/`, `go2w_sim.xml`) are not committed: their source, `legged-robots-manipulation`, has no licence file. Regenerate them with `urdf_to_mjcf_meshes.py`, `fix_inertia.py` and `build_wheeled.py` from that repo's `loco_manipulation_gym/resources/robots/{go2w,b2w_z1}`.

Goal driving (`go2w_goal_env.py`, `train_go2w_goal.py`, `run_tag.sh`): action is (forward, turn) with the turn scaled to 0.35 because hard spins tip the body. A scripted controller reaches 20 of 20 goals. PPO run b (250k steps) reached 8 of 30 and run c (1.5M steps) 1 of 30 with the step and action penalties: the policy collapsed to near-zero actions. Run d (600k steps) with those penalties removed, a speed-toward-goal reward, action smoothing 0.5 and ent_coef 0.01 reached 29 of 30 goals (within 0.25 m, seeds 1000 to 1029) with 1 fall; the same recipe with training seed 4 (run e) reached 25 of 30 with 4 falls. Flat floor, legs fixed, no pushes.

Colours: the source URDF has every mesh pure white, which renders blown-out. `colorize_go2w.py go2w_sim.xml` recolours it (light body, dark grey legs, black wheels; my choice, not from the vendor). All README clips (goal driving, open-loop Go2-W and B2W + Z1) are rendered with it; it also recolours `b2w_z1/b2w_z1_sim.xml`.
