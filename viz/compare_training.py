"""
Learning curves of several training runs on shared axes (runs/NAME/train_episodes.npz each), e.g. the
observation-flag ablation.
Run with: python viz/compare_training.py --names RUN ... [--labels LABEL ...] [--zoom N] [--out NAME]
(saves figures/compare_OUT.png and figures/compare_OUT_eat.png)

compare_OUT.png: survival time, fraction of episodes starved, pellets eaten, time in glucose range (s;
glucose target error before 2026-11-12; runs saved before in_range_time existed are skipped in that panel),
and time in the food wedge (s) when any run has a food wedge (in_wedge_time; runs without one are skipped).
One row for the whole run; --zoom N adds a second row with the first N env steps and the rollout boundaries
(one PPO update each), to count how many updates a run needed (default 0: no zoomed row; 100,000 before
2026-11-12).
compare_OUT_eat.png (named compare_OUT_homeostasis.png before 2026-11-05, when it also held the target
error): EAT attempt rate, strike rate and strike miss fraction (strikes: presses with the cooldown passed, counted as if each restarted the cooldown; see
training/metrics.py), whole run only. Runs trained before the strike metrics existed lack those panels'
data and are skipped there. (EAT efficiency is left out: on training episodes, sampled EAT flickers into
short bouts, so it is noise-dominated; see docs/PORTING_NOTES.md.)
Episodes are grouped by rollout as in viz/plot_training.py; the per-episode dots are left out so the
runs stay readable.
Runs given the same label are seeds of one setting (as in viz/compare_eval.py), and the seed is the unit:
each seed's per-rollout mean, then line = mean of those across seeds, band = ±1 standard error across
seeds, at the rollouts where every seed ended an episode (seeds must share the rollout size). A setting
with a single run keeps the band = ±1 standard error over that rollout's episodes. At most 4 settings
per figure, any number of seeds each.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from training.config import load_run_config
from viz.plot_training import (STEPS_PER_ROLLOUT, draw_rollout_summary, load_train_episodes, rollout_index,
                               rollout_summary)
from viz.style import FIGURES_DIR, RUN_COLORS, TEXT_MUTED

# (episode_metrics key, y label, y scale)
OUTCOME_METRICS = [("time", "survival time (s)", "linear"),
                   ("starved", "fraction of episodes starved", "linear"),
                   ("total_eaten", "pellets eaten", "linear"),
                   ("in_range_time", "time in glucose range (s)", "linear")]
WEDGE_METRIC = ("in_wedge_time", "time in food wedge (s)", "linear")   # added when a run has a food wedge
EAT_METRICS = [("eat_attempt_rate", "EAT attempt rate (fraction of time held)", "linear"),
               ("eat_strike_rate", "strikes per s alive", "linear"),
               ("eat_strike_miss", "fraction of strikes that miss", "linear")]


def set_y_scale(ax, yscale):
    """
    Set ax's y scale; on a log scale, label ticks as plain numbers (6, 10, 40) instead of 6x10^0, 4x10^1.
    """
    ax.set_yscale(yscale)
    if yscale == "log":
        plain = FuncFormatter(lambda value, _: f"{value:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)


def seed_rollout_summary(seeds, key, steps_per_rollout=STEPS_PER_ROLLOUT):
    """
    Per-rollout summary (rollouts, center, low, high), as viz.plot_training.rollout_summary, of the
    seeds of one setting (a list of train episodes). One seed: its rollout_summary (band = ±1 standard
    error over episodes). Several: each seed's per-rollout mean, then center = mean across seeds and
    band = ±1 standard error across seeds (ddof=1, as viz/compare_eval.py), at the rollouts every seed has.
    """
    summaries = [rollout_summary(rollout_index(episodes["timestep"], steps_per_rollout), episodes[key])
                 for episodes in seeds]
    if len(seeds) == 1:
        return summaries[0]
    shared = summaries[0][0]
    for rollouts, *_ in summaries[1:]:
        shared = np.intersect1d(shared, rollouts)
    means = np.stack([center[np.isin(rollouts, shared)] for rollouts, center, _, _ in summaries])
    center = means.mean(axis=0)
    standard_error = means.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    return shared, center, center - standard_error, center + standard_error


def plot_comparison(runs, metrics, zoom=None, ppo=None):
    """
    Figure comparing runs = {label: [train episodes (load_train_episodes), one per seed]}, one column per
    metrics entry: one row for the whole run, plus (zoom = env steps) one for the first zoom steps with
    the rollout boundaries. Colors follow RUN_COLORS in order. ppo = {label: PPOConfig} sets each
    setting's rollout size (default: 8 envs x 1024 steps, as before configs).
    """
    rollout_steps = {label: STEPS_PER_ROLLOUT if ppo is None else ppo[label].n_envs * ppo[label].n_steps
                     for label in runs}
    n_envs = sorted({8} if ppo is None else {config.n_envs for config in ppo.values()})
    if len(runs) > len(RUN_COLORS):
        raise ValueError(f"at most {len(RUN_COLORS)} runs per figure, got {len(runs)}")
    rows = [None] if zoom is None else [None, zoom]
    fig, axes = plt.subplots(len(rows), len(metrics), figsize=(5 * len(metrics), 3.75 * len(rows)),
                             squeeze=False)
    for row, xmax in enumerate(rows):
        for col, (key, ylabel, yscale) in enumerate(metrics):
            for color, (label, seeds) in zip(RUN_COLORS, runs.items()):
                if any(key not in episodes for episodes in seeds):   # run saved before this metric existed
                    continue
                n = f" (n = {len(seeds)} seeds)" if len(seeds) > 1 else ""
                summary = seed_rollout_summary(seeds, key, rollout_steps[label])
                draw_rollout_summary(axes[row, col], summary, ylabel, rollout_steps[label], xmax=xmax,
                                     color=color, label=label + n)
            set_y_scale(axes[row, col], yscale)
    axes[0, 0].legend(frameon=False, fontsize=9)
    if zoom is not None:
        sizes = " / ".join(f"{steps:,}" for steps in sorted(set(rollout_steps.values())))
        axes[1, 0].set_title(f"first {zoom:,} steps; vertical lines = rollout boundaries "
                             f"({sizes} steps each)", fontsize=9, loc="left", color=TEXT_MUTED)
    envs = " / ".join(str(n) for n in n_envs)
    pooled = any(len(seeds) > 1 for seeds in runs.values())
    band = ("band = ±1 SE across seeds of per-seed rollout means (single runs: over episodes)" if pooled
            else "band = ±1 standard error")
    fig.suptitle(f"{envs} envs per run; line = mean per rollout, {band}")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories to compare")
    parser.add_argument("--labels", nargs="+",
                        help="legend labels, one per name (default: the names); repeated labels pool seeds")
    parser.add_argument("--zoom", type=int, default=0,
                        help="env steps shown in an extra zoomed row (default 0: no zoomed row)")
    parser.add_argument("--out", default="runs", help="figure names: figures/compare_OUT*.png")
    args = parser.parse_args()
    labels = args.labels or args.names
    if len(labels) != len(args.names):
        parser.error("--labels needs one label per --names entry")

    runs, ppo = {}, {}
    for label, name in zip(labels, args.names):
        runs.setdefault(label, []).append(load_train_episodes(name))
        config = load_run_config(name).ppo
        if label in ppo and ppo[label].n_envs * ppo[label].n_steps != config.n_envs * config.n_steps:
            parser.error(f"runs labeled {label!r} have different rollout sizes")
        ppo.setdefault(label, config)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    has_wedge = any(WEDGE_METRIC[0] in episodes for seeds in runs.values() for episodes in seeds)
    outcome = OUTCOME_METRICS + [WEDGE_METRIC] * has_wedge
    for suffix, fig in [("", plot_comparison(runs, outcome, args.zoom or None, ppo)),
                        ("_eat", plot_comparison(runs, EAT_METRICS, ppo=ppo))]:
        path = FIGURES_DIR / f"compare_{args.out}{suffix}.png"
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
