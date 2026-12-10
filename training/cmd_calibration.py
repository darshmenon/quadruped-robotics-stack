"""Rescale a forward speed command so a walker's real speed matches what was asked.

The table is a speed sweep CSV from eval_checkpoints.py (columns cmd, wz, vx). To get speed v, the walker is given the
command that measured v in that sweep, by linear interpolation. Outside the measured speeds the command is held at the
largest one swept, so nothing is extrapolated. Zero and negative commands pass through unchanged.
"""
import csv

import numpy as np


def load_table(path):
    """(achieved speeds, commands) from the straight-line rows of a sweep CSV, starting at (0, 0)."""
    with open(path, newline="") as f:
        pts = sorted((float(r["cmd"]), float(r["vx"])) for r in csv.DictReader(f) if float(r.get("wz") or 0.0) == 0.0)
    if not pts:
        raise ValueError(f"{path}: no straight-line rows")
    cmds = np.array([0.0] + [c for c, _ in pts])
    achieved = np.array([0.0] + [v for _, v in pts])
    if np.any(np.diff(achieved) <= 0):
        raise ValueError(f"{path}: speed does not rise with the command, so the table cannot be inverted")
    return achieved, cmds


def calibrated(vx, table):
    if vx <= 0.0:
        return float(vx)
    achieved, cmds = table
    return float(np.interp(vx, achieved, cmds))
