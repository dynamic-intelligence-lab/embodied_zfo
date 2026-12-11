"""
Release trajectories in the food-free arena (training/homing.py's setup): one row per setting, one panel per
seed, one trajectory from each of a few starts outside the wedge, so the paths can be compared by eye.
Run with: python viz/plot_homing_tracks.py --names RUN ... [--labels LABEL ...] --out OUT [--glucose G]
[--duration S] (saves figures/homing_tracks_OUT.png)

Starts (TRACK_START_ANGLES): radius TRACK_START_RADIUS, at angles about the arena center placed in mirror
pairs about the wedge's bisector (45 deg), each facing radially outward (toward the nearest wall), so no
start faces the wedge more than its mirror does. One release per start and seed, actions sampled as in
training (each run's own action seed, training.homing.load_release). Circles: starts; crosses: where a
release starved (if it did).
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

from training.homing import RELEASE_DURATION, load_release, run_releases
from viz.style import FIGURES_DIR, GRID, RUN_COLORS, SURFACE, TEXT, TEXT_MUTED

TRACK_START_RADIUS = 30.0                          # from the arena center (radius 50)
TRACK_START_ANGLES = (135.0, 195.0, 255.0, 315.0)  # deg; 45 +- 90 (adjacent quadrants) and 45 +- 150 (far side)
TRACK_GLUCOSE = 40.0


def track_starts(center, radius=TRACK_START_RADIUS, angles=TRACK_START_ANGLES):
    """Start positions (n, 2) at radius and angles (deg) about center, and headings (n,) facing radially outward."""
    angles = np.radians(angles)
    return np.asarray(center) + radius * np.column_stack([np.cos(angles), np.sin(angles)]), angles


def plot_tracks(groups, glucose=TRACK_GLUCOSE, duration=RELEASE_DURATION):
    """
    Figure: one row per {label: [run names]} entry, one panel per run (seed), with one trajectory per start
    (colored by start, in RUN_COLORS order).
    """
    n_cols = max(len(names) for names in groups.values())
    fig, axes = plt.subplots(len(groups), n_cols, squeeze=False, figsize=(2.9 * n_cols, 3.1 * len(groups) + 0.6))
    for row, (label, names) in enumerate(groups.items()):
        for col, name in enumerate(names):
            release = load_release(name)
            center, radius = release["center"], release["radius"]
            wedge = release["env_kwargs"]["food_wedge"]
            positions, headings = track_starts(center)
            track = run_releases(release["model"], release["env_kwargs"], positions, headings, glucose, duration,
                                 release["seed"])
            ax = axes[row, col]
            ax.add_patch(Circle(center, radius, facecolor=SURFACE, edgecolor=TEXT_MUTED, linewidth=1.0, zorder=0))
            ax.add_patch(Wedge(center, radius, math.degrees(wedge[0]), math.degrees(wedge[1]), facecolor=GRID,
                               edgecolor="none", zorder=0))
            for path, color in zip(track, RUN_COLORS):
                ax.plot(*path.T, color=color, linewidth=1.1, alpha=0.9, zorder=2)
                ax.scatter(*path[0], s=36, color=color, edgecolors=SURFACE, linewidths=1.0, zorder=3)
                alive = ~np.isnan(path[:, 0])
                if not alive.all():                                     # starved: mark where
                    ax.scatter(*path[alive][-1], marker="x", s=36, color=TEXT, linewidths=1.4, zorder=4)
            ax.set_xlim(center[0] - radius - 2, center[0] + radius + 2)
            ax.set_ylim(center[1] - radius - 2, center[1] + radius + 2)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"seed {col}", fontsize=8, color=TEXT_MUTED)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, color=TEXT)
        for ax in axes[row, len(names):]:
            ax.axis("off")
    handles = [Line2D([], [], color=color, marker="o", markersize=5, label=f"start at {angle:g}°")
               for angle, color in zip(TRACK_START_ANGLES, RUN_COLORS)]
    handles.append(Line2D([], [], marker="x", linestyle="none", color=TEXT, label="starved"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(handles), frameon=False,
               fontsize=8)
    fig.suptitle(f"Releases with no food (shaded: food wedge), start glucose {glucose:g}, {duration:g} s, "
                 f"sampled actions; starts face the nearest wall")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories (trained with a food_wedge)")
    parser.add_argument("--labels", nargs="+", help="row labels, one per name (default: the names); repeated labels share a row")
    parser.add_argument("--out", required=True, help="figures/homing_tracks_OUT.png")
    parser.add_argument("--glucose", type=float, default=TRACK_GLUCOSE, help="start glucose")
    parser.add_argument("--duration", type=float, default=RELEASE_DURATION, help="s per release")
    args = parser.parse_args()
    labels = [label.replace("\\n", "\n") for label in (args.labels or args.names)]
    if len(labels) != len(args.names):
        parser.error("--labels needs one label per --names entry")
    groups = {}
    for name, label in zip(args.names, labels):
        groups.setdefault(label, []).append(name)
    fig = plot_tracks(groups, args.glucose, args.duration)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = FIGURES_DIR / f"homing_tracks_{args.out}.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")
