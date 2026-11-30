"""
Learning curves of several training runs on shared axes (runs/NAME/train_episodes.npz each), e.g. the
observation-flag ablation.
Run with: python viz/compare_training.py --names RUN ... [--labels LABEL ...] [--zoom N] [--out NAME]
(saves figures/compare_OUT.png and figures/compare_OUT_eat.png)

compare_OUT.png: survival time, fraction of episodes starved, pellets eaten, time in glucose range (s;
glucose target error before 2026-11-12; runs saved before in_range_time existed are skipped in that panel).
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
"""

import argparse
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from training.config import load_run_config
from viz.plot_training import STEPS_PER_ROLLOUT, load_train_episodes, plot_learning_curve
from viz.style import FIGURES_DIR, RUN_COLORS, TEXT_MUTED

# (episode_metrics key, y label, y scale)
OUTCOME_METRICS = [("time", "survival time (s)", "linear"),
                   ("starved", "fraction of episodes starved", "linear"),
                   ("total_eaten", "pellets eaten", "linear"),
                   ("in_range_time", "time in glucose range (s)", "linear")]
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


def plot_comparison(runs, metrics, zoom=None, ppo=None):
    """
    Figure comparing runs = {label: train episodes (load_train_episodes)}, one column per metrics entry:
    one row for the whole run, plus (zoom = env steps) one for the first zoom steps with the rollout
    boundaries. Colors follow RUN_COLORS in order. ppo = {label: PPOConfig} sets each run's rollout size
    (default: 8 envs x 1024 steps, as before configs).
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
            for color, (label, episodes) in zip(RUN_COLORS, runs.items()):
                if key not in episodes:   # run saved before this metric existed
                    continue
                plot_learning_curve(axes[row, col], episodes, key, ylabel, rollout_steps[label], xmax=xmax,
                                    color=color, label=label, dots=False)
            set_y_scale(axes[row, col], yscale)
    axes[0, 0].legend(frameon=False, fontsize=9)
    if zoom is not None:
        sizes = " / ".join(f"{steps:,}" for steps in sorted(set(rollout_steps.values())))
        axes[1, 0].set_title(f"first {zoom:,} steps; vertical lines = rollout boundaries "
                             f"({sizes} steps each)", fontsize=9, loc="left", color=TEXT_MUTED)
    envs = " / ".join(str(n) for n in n_envs)
    fig.suptitle(f"{envs} envs per run; line = mean per rollout, band = ±1 standard error")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories to compare")
    parser.add_argument("--labels", nargs="+", help="legend labels, one per name (default: the names)")
    parser.add_argument("--zoom", type=int, default=0,
                        help="env steps shown in an extra zoomed row (default 0: no zoomed row)")
    parser.add_argument("--out", default="runs", help="figure names: figures/compare_OUT*.png")
    args = parser.parse_args()
    labels = args.labels or args.names
    if len(labels) != len(args.names):
        parser.error("--labels needs one label per --names entry")

    runs = {label: load_train_episodes(name) for label, name in zip(labels, args.names)}
    ppo = {label: load_run_config(name).ppo for label, name in zip(labels, args.names)}
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for suffix, fig in [("", plot_comparison(runs, OUTCOME_METRICS, args.zoom or None, ppo)),
                        ("_eat", plot_comparison(runs, EAT_METRICS, ppo=ppo))]:
        path = FIGURES_DIR / f"compare_{args.out}{suffix}.png"
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
