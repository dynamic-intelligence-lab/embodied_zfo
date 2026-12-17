"""
Shared look for the env videos (animate_env.py, animate_ppo.py): palette, time-trace axes, trail
segments, and the figures/ directory every visual check writes to.
"""

from pathlib import Path

import numpy as np

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"   # repo-root figures/, wherever run from

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
AGENT = "#2a78d6"
FOOD = "#1baf7a"
TURN = "#eb6834"
EAT_MARK = "#008300"
# categorical colors for comparing runs, assigned in this fixed order (blue, orange, aqua, yellow)
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def style_trace(ax, duration):
    """
    Time-trace axes (0 to duration s): surface background, light horizontal grid, muted ticks and spines.
    """
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, duration)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)


def trail_segments(points, period=None):
    """
    Line segments (a LineCollection's segments) joining consecutive points of a trajectory ((N, 2) array).
    With period = (width, height) (a torus arena), segments that jump more than half the period in x or y
    cross an edge and are left out, so a wrap does not draw a line across the arena.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return []
    segments = np.stack([points[:-1], points[1:]], axis=1)
    if period is not None:
        jumps = np.abs(np.diff(points, axis=0))
        segments = segments[np.all(jumps < np.asarray(period, dtype=float) / 2, axis=1)]
    return segments


def periodic_offsets(arena):
    """
    Shifts at which to draw copies of the agent so it shows on both sides of an edge: the box and its 8
    periodic neighbours for a torus arena (clip the copies to arena.outline()), just (0, 0) otherwise.
    """
    if arena.period is None:
        return np.zeros((1, 2))
    w, h = arena.size
    return np.array([(i * w, j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float)
