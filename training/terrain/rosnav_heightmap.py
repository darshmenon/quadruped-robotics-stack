"""Ground height and slope of the rosnav rough_terrain heightmap, to report where a walk ends in a fall."""
import math
from pathlib import Path

import numpy as np
from PIL import Image

PNG = Path(__file__).resolve().parent / "rosnav/models/rough_terrain/materials/textures/height.png"
SIZE, RELIEF = 100.0, 3.0  # from models/rough_terrain/model.sdf

_h = None


def height(x, y):
    """Terrain z at world (x, y). Image row 0 is at +y, as Gazebo draws it."""
    global _h
    if _h is None:
        a = np.array(Image.open(PNG), dtype=float)
        _h = a / a.max() * RELIEF
    n = _h.shape[0] - 1
    c = min(max((x / SIZE + 0.5) * n, 0.0), n - 1e-6)
    r = min(max((0.5 - y / SIZE) * n, 0.0), n - 1e-6)
    i, j = int(r), int(c)
    fr, fc = r - i, c - j
    return float(_h[i, j] * (1 - fr) * (1 - fc) + _h[i, j + 1] * (1 - fr) * fc
                 + _h[i + 1, j] * fr * (1 - fc) + _h[i + 1, j + 1] * fr * fc)


def slope_deg(x, y, d=0.4):
    """Steepest slope over a body-sized patch."""
    gx = (height(x + d / 2, y) - height(x - d / 2, y)) / d
    gy = (height(x, y + d / 2) - height(x, y - d / 2)) / d
    return math.degrees(math.atan(math.hypot(gx, gy)))
