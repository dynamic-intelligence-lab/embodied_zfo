"""
Release (homing) test figures, from runs/NAME/homing.npz (training/homing.py).
Run with: python viz/plot_homing.py --names RUN ... [--labels LABEL ...] --out OUT
(saves figures/homing_OUT.png and figures/homing_OUT_map.png)

Runs given the same label are seeds of one setting; the seed is the unit of analysis.
homing_OUT.png: one row per start glucose, one panel per measure (training/homing.py's true_vs_phantom):
reach (fraction of releases from outside the wedge that enter the target sector), latency to enter it (s,
censored at the release duration), early approach speed toward its centroid (units/s) and, from starts inside
a sector, time to leave it (s). Each setting has two columns, true wedge and phantoms (the wedge's rotated
copies at the same position relative to the start); thin lines join a seed's two values (open markers), the
black markers are the mean ± SE across seeds. With no place cue the two columns agree up to noise.
homing_OUT_map.png: one panel per setting and glucose: each start position colored by the fraction of
releases from it that reach the wedge, with an arrow for the mean displacement over the first EARLY_WINDOW s
(over headings, repeats and seeds); the wedge shaded.
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

from training.homing import EARLY_WINDOW, homing_metrics, load_homing, true_vs_phantom
from viz.compare_eval import mean_se
from viz.style import FIGURES_DIR, GRID, RUN_COLORS, SURFACE, TEXT, TEXT_MUTED

# (true_vs_phantom key, y label)
MEASURES = [("reach", "fraction reaching the target sector"),
            ("latency", "time to enter it (s)"),
            ("approach", f"approach speed, first {EARLY_WINDOW:g} s (units/s)"),
            ("exit", "time to leave the start sector (s)")]


def load_groups(names, labels):
    """{label: [(releases, settings) of each seed]} in order of first appearance (training.homing.load_homing)."""
    groups = {}
    for name, label in zip(names, labels):
        groups.setdefault(label, []).append(load_homing(name))
    return groups


def seed_summaries(runs, glucose):
    """true_vs_phantom of each seed in runs at one start glucose: a list of {measure: (true, phantom)}."""
    summaries = []
    for releases, settings in runs:
        metrics = homing_metrics(releases[glucose]["track"], settings["dt"], np.array(settings["center"]),
                                 settings["radius"], tuple(settings["food_wedge"]))
        summaries.append(true_vs_phantom(metrics, settings["duration"]))
    return summaries


def style_axes(ax):
    """Surface background, light horizontal grid, muted ticks and spines."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)


def plot_summary(groups):
    """Figure: rows = start glucose, panels = MEASURES, two columns (wedge, phantoms) per setting."""
    first_settings = next(iter(groups.values()))[0][1]
    glucose_levels = first_settings["glucose"]
    fig, axes = plt.subplots(len(glucose_levels), len(MEASURES), squeeze=False,
                             figsize=(3.4 * len(MEASURES), 3.6 * len(glucose_levels)))
    for row, glucose in enumerate(glucose_levels):
        for (label, runs), color, offset in zip(groups.items(), RUN_COLORS, range(0, 3 * len(groups), 3)):
            summaries = seed_summaries(runs, glucose)
            for ax, (key, _) in zip(axes[row], MEASURES):
                values = np.array([s[key] for s in summaries])          # (seeds, 2): true, phantom
                x = offset + np.array([0.0, 1.0])
                for pair in values:                                     # each seed: true -> phantom
                    ax.plot(x, pair, color=color, alpha=0.45, linewidth=1.0, zorder=2)
                    ax.scatter(x, pair, s=22, facecolors=SURFACE, edgecolors=color, linewidths=1.2, zorder=3)
                for column in range(2):
                    mean, se = mean_se(values[:, column])
                    ax.errorbar(x[column] + 0.22, mean, yerr=se, fmt="o", color=TEXT, markersize=5, capsize=3,
                                zorder=4)
        for ax, (key, ylabel) in zip(axes[row], MEASURES):
            style_axes(ax)
            ax.set_xticks([offset + c for offset in range(0, 3 * len(groups), 3) for c in (0, 1)])
            ax.set_xticklabels(["wedge", "phantom"] * len(groups), fontsize=8)
            for offset, label in zip(range(0, 3 * len(groups), 3), groups):
                ax.text(offset + 0.5, -0.16, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=8, color=TEXT)
            ax.set_xlim(-0.5, 3 * len(groups) - 1.3)
            ax.set_ylabel(ylabel, fontsize=8)
            if key == "reach":
                ax.set_ylim(0, 1.02)
            if key == "approach":
                ax.axhline(0, color=TEXT_MUTED, linewidth=0.8, zorder=1)
        axes[row, 0].annotate(f"start glucose {glucose:g}", xy=(0, 1.08), xycoords="axes fraction", fontsize=10,
                              color=TEXT, fontweight="bold")
    n_seeds = sorted({len(runs) for runs in groups.values()})
    handles = [Line2D([], [], marker="o", color=RUN_COLORS[0], markerfacecolor=SURFACE, label="one seed (wedge, phantom)"),
               Line2D([], [], marker="o", linestyle="none", color=TEXT, label="mean ± SE across seeds")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Release test, no food: true wedge vs phantom sectors ({first_settings['actions']} actions, "
                 f"{first_settings['duration']:g} s, n = {'/'.join(map(str, n_seeds))} seeds)")
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=3.0)
    return fig


def plot_map(groups):
    """Figure: per setting and glucose, start positions colored by P(reach wedge), arrows = mean early displacement."""
    first_settings = next(iter(groups.values()))[0][1]
    glucose_levels = first_settings["glucose"]
    center, radius = np.array(first_settings["center"]), first_settings["radius"]
    wedge = first_settings["food_wedge"]
    fig, axes = plt.subplots(len(glucose_levels), len(groups), squeeze=False,
                             figsize=(4.2 * len(groups) + 1.0, 4.2 * len(glucose_levels)))
    for row, glucose in enumerate(glucose_levels):
        for col, (label, runs) in enumerate(groups.items()):
            ax = axes[row, col]
            starts, reach, shift = [], [], []
            for releases, settings in runs:
                track = releases[glucose]["track"]
                metrics = homing_metrics(track, settings["dt"], center, radius, tuple(settings["food_wedge"]))
                early = min(round(EARLY_WINDOW / settings["dt"]), track.shape[1] - 1)
                starts.append(track[:, 0])
                reach.append(~np.isnan(metrics["entry"][:, 0]))
                shift.append(np.nan_to_num(track[:, early] - track[:, 0]))
            starts, reach, shift = np.concatenate(starts), np.concatenate(reach), np.concatenate(shift)
            points, which = np.unique(np.round(starts, 6), axis=0, return_inverse=True)
            which = which.ravel()
            p_reach = np.bincount(which, reach) / np.bincount(which)
            mean_shift = np.column_stack([np.bincount(which, shift[:, d]) for d in (0, 1)]) / np.bincount(which)[:, None]
            ax.add_patch(Circle(center, radius, facecolor=SURFACE, edgecolor=TEXT_MUTED, linewidth=1.0, zorder=0))
            ax.add_patch(Wedge(center, radius, math.degrees(wedge[0]), math.degrees(wedge[1]), facecolor=GRID,
                               edgecolor="none", zorder=0))
            dots = ax.scatter(*points.T, c=p_reach, cmap="Blues", vmin=0, vmax=1, s=60, edgecolors=TEXT_MUTED,
                              linewidths=0.6, zorder=2)
            ax.quiver(*points.T, *mean_shift.T, angles="xy", scale_units="xy", scale=1, color=TEXT, width=0.006,
                      zorder=3)
            ax.set_xlim(center[0] - radius - 2, center[0] + radius + 2)
            ax.set_ylim(center[1] - radius - 2, center[1] + radius + 2)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{label}, start glucose {glucose:g}", fontsize=9, color=TEXT)
    fig.colorbar(dots, ax=axes, shrink=0.6, label="fraction of releases reaching the wedge")
    fig.suptitle(f"Start positions (shaded: wedge); arrows: mean displacement over the first {EARLY_WINDOW:g} s")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories with homing.npz")
    parser.add_argument("--labels", nargs="+", help="setting labels, one per name (default: the names); repeated labels pool seeds")
    parser.add_argument("--out", required=True, help="figures/homing_OUT.png and homing_OUT_map.png")
    args = parser.parse_args()
    labels = [label.replace("\\n", "\n") for label in (args.labels or args.names)]
    if len(labels) != len(args.names):
        parser.error("--labels needs one label per --names entry")
    groups = load_groups(args.names, labels)
    if len(groups) > len(RUN_COLORS):
        parser.error(f"at most {len(RUN_COLORS)} settings")
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for suffix, fig in (("", plot_summary(groups)), ("_map", plot_map(groups))):
        path = FIGURES_DIR / f"homing_{args.out}{suffix}.png"
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
