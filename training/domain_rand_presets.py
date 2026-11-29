"""Named domain-randomisation presets for the Go2 MuJoCo env, as the GO2_* environment variables it reads.

Pure standard library. The env reads these variables when go2_mujoco_env is imported, so set them first:

    eval "$(python3 training/domain_rand_presets.py harsh)"      # shell: prints export lines
    from domain_rand_presets import apply; apply("mild")          # python, before importing the env

No preset is applied unless asked for, so the env's own defaults are unchanged. `apply` never overwrites a variable
that is already set unless force=True. Values are simulation settings, not measurements of a real robot.
Ranges are "lo,hi" strings, as the env expects. `default` is the empty preset.
"""
import os
import sys

PRESETS = {
    "default": {},
    # everything off: no gain/gyro/latency randomisation, unit friction and mass scale, no pushes
    "none": {"GO2_RAND_GAINS": "0", "GO2_RAND_GYRO": "0", "GO2_RAND_LAT": "0",
             "GO2_FRIC_RANGE": "1.0,1.0", "GO2_MASS_RANGE": "1.0,1.0", "GO2_PUSH_VEL": "0"},
    "mild": {"GO2_RAND_GAINS": "1", "GO2_KP_MAX": "3.0", "GO2_RAND_GYRO": "1", "GO2_GYRO_MAX": "1.5",
             "GO2_RAND_LAT": "1", "GO2_LAT_MAX": "1", "GO2_FRIC_RANGE": "0.8,1.2", "GO2_MASS_RANGE": "0.9,1.1",
             "GO2_PUSH_VEL": "0.3", "GO2_PUSH_INTERVAL": "3.0"},
    # the settings the wide-command walker was trained and stressed with (gains up to Gazebo's, gyro 2.5x, 2 steps latency)
    "harsh": {"GO2_RAND_GAINS": "1", "GO2_KP_MAX": "15.0", "GO2_RAND_GYRO": "1", "GO2_GYRO_MAX": "2.5",
              "GO2_RAND_LAT": "1", "GO2_LAT_MAX": "2", "GO2_FRIC_RANGE": "0.5,1.5", "GO2_MASS_RANGE": "0.7,1.3",
              "GO2_PUSH_VEL": "0.6", "GO2_PUSH_INTERVAL": "2.0"},
}


def env_for(name):
    """Copy of the variables a preset sets."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return dict(PRESETS[name])


def apply(name, environ=None, force=False):
    """Set the preset's variables in `environ` (default os.environ); keeps already-set ones unless force. Returns what was set."""
    environ = os.environ if environ is None else environ
    changed = {k: v for k, v in env_for(name).items() if force or k not in environ}
    environ.update(changed)
    return changed


def shell_exports(name):
    return "\n".join(f"export {k}={v}" for k, v in env_for(name).items())


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PRESETS:
        sys.exit(f"usage: domain_rand_presets.py {{{'|'.join(PRESETS)}}}")
    print(shell_exports(sys.argv[1]))
