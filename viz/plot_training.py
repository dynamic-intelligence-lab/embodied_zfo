"""
Learning curves from a training run's per-episode metrics (runs/NAME/train_episodes.npz, written by
training/train_ppo.py's HomeostasisCallback).
Run with: python viz/plot_training.py [--name NAME]  (saves figures/training_NAME.png)
One row over the whole run, laid out like viz/compare_training.py (before 2026-11-10 it had a second row
zoomed on the first 100k steps; compare_training.py --names NAME keeps that zoom).

The x-axis is training experience: total env steps over all parallel envs when an episode ended. With
n_envs envs the episodes do not form one sequence, but every rollout (n_steps per env) is collected with
one fixed policy, so episodes ending in the same rollout are samples of the same policy version and are
grouped by rollout. An episode (episode_duration / dt steps) can span a policy update, so the curve is
blurred over about one update.
Columns: survival time, fraction starved, pellets eaten, and, for runs that saved it (trained since
2026-11-10), the time (s) each episode spent inside the glucose range (in_range_time).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from training.config import PPOConfig, load_run_config
from training.train_ppo import RUNS_DIR
from viz.style import AGENT, FIGURES_DIR, GRID, SURFACE, TEXT_MUTED

# env steps per PPO update, over all envs, of runs saved before config.yaml (8 envs x 1024 steps)
STEPS_PER_ROLLOUT = PPOConfig().n_envs * PPOConfig().n_steps


def load_train_episodes(name):
    """
    {metric: array (n_episodes,)} for every training episode of runs/NAME, including "timestep" (total
    env steps when it ended) and "env" (which parallel env played it).
    """
    with np.load(os.path.join(RUNS_DIR, name, "train_episodes.npz")) as data:
        return {key: data[key] for key in data.files}


def rollout_index(timestep, steps_per_rollout=STEPS_PER_ROLLOUT):
    """
    Which rollout (policy version) each episode ended in. timestep counts the step that ended the episode,
    so rollout k covers timesteps k * steps_per_rollout + 1 ... (k + 1) * steps_per_rollout.
    """
    return (np.asarray(timestep) - 1) // steps_per_rollout


def rollout_summary(rollout, values):
    """
    One summary point per rollout that ended at least one episode: (rollouts (n,), center (n,),
    low (n,), high (n,)), where center is the line drawn and low..high the shaded band.
    nan values (undefined ratios, e.g. eat_efficiency without EAT presses) are skipped, as in
    training.metrics.summarize; a rollout with no defined value gets no point.
    """
    rollouts, center, low, high = [], [], [], []
    defined = ~np.isnan(values)
    for k in np.unique(rollout[defined]):
        mask = (rollout == k) & defined
        rollouts.append(k)
        center.append(np.mean(values[mask]))
        standard_error = np.std(values[mask]) / np.sqrt(np.sum(mask)) # ddof=0
        low.append(np.mean(values[mask]) - standard_error)
        high.append(np.mean(values[mask]) + standard_error)
    return np.asarray(rollouts), np.asarray(center), np.asarray(low), np.asarray(high)


def plot_learning_curve(ax, episodes, key, ylabel, steps_per_rollout=STEPS_PER_ROLLOUT, xmax=None,
                        color=AGENT, label=None, dots=True):
    """
    One metric over training: each episode as a faint dot at the timestep it ended, and its per-rollout
    summary (rollout_summary) as a line with a band, one marker per rollout, placed at the end of each
    rollout. With xmax, zooms to the first xmax env steps and draws the rollout boundaries.
    color / label / dots=False let several runs share one axes (viz/compare_training.py).
    """
    timestep, values = episodes["timestep"], episodes[key]
    summary = rollout_summary(rollout_index(timestep, steps_per_rollout), values)
    if dots:
        ax.scatter(timestep, values, s=6 if xmax else 4, color=TEXT_MUTED, alpha=0.4 if xmax else 0.25,
                   linewidths=0)
    draw_rollout_summary(ax, summary, ylabel, steps_per_rollout, xmax, color, label)


def draw_rollout_summary(ax, summary, ylabel, steps_per_rollout=STEPS_PER_ROLLOUT, xmax=None, color=AGENT,
                         label=None):
    """
    Draw a per-rollout summary (rollouts, center, low, high), as from rollout_summary, as a line with a
    band, one marker per rollout, placed at the end of each rollout. With xmax, zooms to the first xmax
    env steps and draws the rollout boundaries. Shared by plot_learning_curve and the seed-pooled curves
    of viz/compare_training.py.
    """
    rollouts, center, low, high = summary
    x = (rollouts + 1) * steps_per_rollout   # end of the rollout: the experience the policy had
    if xmax is not None:
        ax.set_xlim(0, xmax)
        for boundary in np.arange(steps_per_rollout, xmax, steps_per_rollout):   # one policy update each
            ax.axvline(boundary, color=GRID, linewidth=0.8, zorder=0)
    ax.fill_between(x, low, high, color=color, alpha=0.2, linewidth=0)
    ax.plot(x, center, color=color, linewidth=1.5, marker="o", markersize=4 if xmax else 2, label=label)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y" if xmax else "both", color=GRID, linewidth=0.8)   # zoomed: verticals are rollouts
    ax.set_xlabel("env steps (all envs)")
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ppo")
    args = parser.parse_args()

    episodes = load_train_episodes(args.name)
    panels = [("time", "survival time (s)"), ("starved", "fraction of episodes starved"),
              ("total_eaten", "pellets eaten")]
    if "in_range_time" in episodes:         # older runs did not save it
        panels.append(("in_range_time", "time in glucose range (s)"))
    if "in_wedge_time" in episodes:         # food-wedge runs only
        panels.append(("in_wedge_time", "time in food wedge (s)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.75))
    ppo = load_run_config(args.name).ppo   # rollout size: n_envs * n_steps
    for ax, (key, ylabel) in zip(axes, panels):
        plot_learning_curve(ax, episodes, key, ylabel, ppo.n_envs * ppo.n_steps)
    fig.suptitle(f"run {args.name}: {len(episodes['time'])} training episodes, {ppo.n_envs} envs; "
                 f"line = mean per rollout, band = ±1 standard error")
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = FIGURES_DIR / f"training_{args.name}.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")
