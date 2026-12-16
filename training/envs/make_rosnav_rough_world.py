#!/usr/bin/env python3
"""Build the Go2 version of rosnav's rough_terrain world (heightmap + rocks + trees).

Source: training/terrain/rosnav/ (copied from the rosnav repo, commit 126e245). The physics, plugins and world name
come from go2_gz_world_outdoor.sdf so the Go2 launch files treat it like the other worlds.

    python3 training/envs/make_rosnav_rough_world.py
"""
import re
from pathlib import Path

ENVS = Path(__file__).resolve().parent
SRC = ENVS.parent / "terrain" / "rosnav" / "rough_terrain.world"
OUT = ENVS / "go2_gz_world_rough_rocks.sdf"


def main():
    head = (ENVS / "go2_gz_world_outdoor.sdf").read_text()
    head = head[:head.index("<light ")]
    src = SRC.read_text()
    body = src[src.index('<include><uri>model://rough_terrain'):src.rindex("</world>")]
    body = re.sub(r'\s*<model name="world_monitor_cam">.*?</model>', "", body, flags=re.S)
    cam = re.search(r'\s*<model name="showcase_cam">.*?</model>', (ENVS / "go2_gz_world_open.sdf").read_text(), re.S)
    light = ('<light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>\n'
             '      <diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular>'
             '<direction>-0.5 0.1 -0.9</direction></light>\n\n    ')
    OUT.write_text(head + light + body.rstrip() + cam.group(0) + "\n  </world>\n</sdf>\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
