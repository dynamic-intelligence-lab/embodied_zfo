"""
Video of a trained PPO agent (runs/NAME/model.zip) in one evaluation episode: the agent in the arena
(left), its glucose trace (right, top; the target line, or for range-reward runs the shaded homeostatic
range) and its EAT command (right, bottom: the policy's mean eat_cmd at
each step against the shaded EAT region above EAT_THRESHOLD, with, for --sampled, a right axis giving the
probability that the sampled command holds EAT; move and turn commands are in the status text under the arena).
What the agent actually did at each step is in the arena: the mouth cone and the status text.
Run with: python viz/animate_ppo.py [--name ppo] [--seed 10000] [--sampled] [--tag TAG --set env.KEY=VALUE ...]
(saves figures/ppo_NAME_seedSEED.mp4; _sampled is added with --sampled, _starved if the agent starves)
--tag / --set replay the agent on changed env settings, as training/evaluate_run.py evaluates them (e.g. a
wedge-trained agent on uniform food); the video is then ppo_NAME_TAG_seedSEED.mp4 and the title names the tag.

The episode is the same one training.metrics.evaluate runs for that seed (make_ppo_env, deterministic
actions), and its episode_metrics are printed. --sampled draws actions from the policy's Gaussian instead,
as in training (sampler seeded with the episode seed, so the video is reproducible); use it when the mean
action misrepresents the policy (e.g. a press-cost run without can_eat, whose mean action holds EAT forever). The policy only sees the observation; env state is
read for drawing only. The mouth cone is drawn darker while EAT is held and flashes on a successful eat.
A faint disc around the agent shows its sensing range (only for runs with a range shorter than the arena).
In a torus arena the agent (disc, cone, body) is drawn at its periodic copies too, so it shows on both sides of an edge.
Notebooks use load_model, make_animation and save_animation directly (notebooks/ppo_analysis.ipynb).
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Wedge
from stable_baselines3 import PPO

from zfo.env import EAT_THRESHOLD

from training.metrics import EVAL_SEED, episode_metrics
from training.probe import eat_probability, policy_gaussian
from training.evaluate_run import eval_env_kwargs
from training.train_ppo import RUNS_DIR, load_env_kwargs, make_ppo_env
from viz.style import (AGENT, EAT_MARK, FIGURES_DIR, FOOD, SURFACE, TEXT, TEXT_MUTED, TURN, style_trace,
                       periodic_offsets, trail_segments)

FPS = 30              # 3x real time at dt = 0.1
TRAIL = 50            # past steps shown behind the agent
CONE_ALPHA = {"idle": 0.12, "held": 0.35, "eaten": 0.8}
P_HELD_TICKS = [0.1, 0.25, 0.5, 0.75, 0.9]   # right-axis ticks of the EAT panel in sampled replays (eat std
                                             # ~0.35 puts the panel's 0-1 command range at P ~ 0.07-0.93)


def add_eat_probability_axis(ax, std_eat):
    """
    Right-hand axis on the eat_cmd panel ax giving P(EAT held) for each mean eat_cmd: the chance that a
    command sampled from N(mean, std_eat) exceeds EAT_THRESHOLD (training.probe.eat_probability). Exact
    because SB3's std does not depend on the state, so the mean alone sets the probability. The inverse is
    interpolated on a grid (no scipy). Returns the secondary axis.
    """
    grid = np.linspace(-1.0, 2.0, 3001)                 # eat_cmd values, wider than the panel
    p_grid = eat_probability(grid, std_eat)             # increasing in eat_cmd
    to_p = lambda cmd: np.interp(cmd, grid, p_grid)
    to_cmd = lambda p: np.interp(p, p_grid, grid)
    right = ax.secondary_yaxis("right", functions=(to_p, to_cmd))
    right.set_yticks(P_HELD_TICKS)
    right.tick_params(labelsize=8, colors=TEXT_MUTED)
    right.set_ylabel("P(EAT held)", fontsize=9, color=TEXT_MUTED)
    return right


def draw_glucose_reference(ax, env, duration):
    """
    What the reward aims for, on the glucose panel ax: the homeostatic range shaded for range-reward runs
    (env.reward_mode == "range"), otherwise a dashed line at the target. Labeled at the right edge (duration).
    """
    if env.reward_mode == "range":
        low, high = env.glucose_range
        ax.axhspan(low, high, color=AGENT, alpha=0.1, linewidth=0)
        ax.text(duration, (low + high) / 2, " range", va="center", fontsize=8, color=TEXT_MUTED)
    else:
        ax.axhline(env.glucose_target, color=TEXT_MUTED, linestyle="--", linewidth=1)
        ax.text(duration, env.glucose_target, " target", va="center", fontsize=8, color=TEXT_MUTED)


def simulate(model, seed, env_kwargs=None, sampled=False):
    """
    One episode of the policy on make_ppo_env(**env_kwargs), reset with seed: mean actions, or actions
    sampled from the policy's Gaussian if sampled (sampler seeded with seed).
    Returns the unwrapped env, per-step frames for drawing, and the step infos (for episode_metrics).
    Each frame after the first keeps "obs", the observation its action was chosen from.
    """
    env = make_ppo_env(**(env_kwargs or {}))
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    if sampled:
        model.set_random_seed(seed)
    frames = [{"t": 0.0, "position": base.position.copy(), "heading": base.heading, "glucose": base.glucose,
               "food": base.arena.food_positions.copy(), "action": np.zeros(3), "eat_held": False,
               "eaten": False}]
    infos, done = [], False
    while not done:
        action, _ = model.predict(obs, deterministic=not sampled)
        chosen_from = obs
        obs, _, terminated, truncated, info = env.step(action)
        infos.append(info)
        frames.append({"obs": chosen_from, "t": info["time"], "position": base.position.copy(), "heading": base.heading,
                       "glucose": info["glucose"], "food": base.arena.food_positions.copy(),
                       "action": info["action"], "eat_held": info["eat_attempted"],
                       "eaten": info["n_eaten"] > 0})
        done = terminated or truncated
    return base, frames, infos


def _agent_artists(ax, env):
    """
    One copy of the agent's artists on the arena axis, clipped to the walls (a torus: its box):
    (sensing disc, mouth cone, body, heading line). The sensing disc (pellets outside it give a zero
    observation) is drawn only when the range is shorter than the arena's largest distance (the default
    sees everything).
    """
    sensing = Circle((0, 0), env.sensing_range, facecolor=AGENT, edgecolor=AGENT, alpha=0.07, linewidth=1,
                     zorder=1, visible=env.sensing_range < env.arena.max_distance)
    cone = Wedge((0, 0), env.eat_radius, 0, 0, facecolor=AGENT, edgecolor=AGENT, zorder=3)
    body = Circle((0, 0), env.body_radius, color=AGENT, zorder=4)
    for patch in (sensing, cone, body):
        ax.add_patch(patch)
    (heading_line,) = ax.plot([], [], color=TEXT, linewidth=1.5, zorder=5)
    clip = env.arena.outline(transform=ax.transData)
    for artist in (sensing, cone, body, heading_line):
        artist.set_clip_path(clip)
    return sensing, cone, body, heading_line


def load_model(name):
    """
    The trained PPO model saved in runs/NAME/model.zip.
    """
    return PPO.load(os.path.join(RUNS_DIR, name, "model"), device="cpu")


def make_animation(model, name, seed, sampled=False, env_kwargs=None, tag=None):
    """
    The figure and FuncAnimation of one evaluation episode (seed) of model, with mean or sampled actions,
    labeled with the run name, and the episode's episode_metrics. Nothing is saved; see save_animation.
    env_kwargs: the env to replay in (default: the run's own); tag names it in the title.
    """
    env_kwargs = load_env_kwargs(name) if env_kwargs is None else env_kwargs
    env, frames, infos = simulate(model, seed, env_kwargs, sampled)
    metrics = episode_metrics(infos, env.dt, env.glucose_target, env.max_steps * env.dt, env.eat_cooldown,
                              env.glucose_range)
    duration = env.max_steps * env.dt

    times = np.array([f["t"] for f in frames])
    glucose = np.array([f["glucose"] for f in frames])
    # the policy's mean eat_cmd for each step's observation (one batch; draws no random numbers), clipped to
    # the command range for display; frame 0 has no action
    mean_actions, action_std = policy_gaussian(model, env, np.array([f["obs"] for f in frames[1:]]))
    eat_mean = np.concatenate([[np.nan], np.clip(mean_actions[:, 2], 0.0, 1.0)])
    eaten = np.array([f["eaten"] for f in frames])

    fig = plt.figure(figsize=(13, 6.2), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[2, 1],
                            left=0.03, right=0.94, top=0.86, bottom=0.12, wspace=0.12, hspace=0.45)

    # --- arena ---
    ax_arena = fig.add_subplot(grid[:, 0])
    ax_arena.set_facecolor(SURFACE)
    env.arena.reset()                                # walls only; food drawn per frame
    env.arena.draw(ax_arena, edgecolor=TEXT_MUTED)
    ax_arena.set_xticks([])
    ax_arena.set_yticks([])
    for spine in ax_arena.spines.values():
        spine.set_visible(False)
    food = ax_arena.scatter([], [], s=30, color=FOOD, edgecolor="none", zorder=2)
    trail = LineCollection([], linewidths=1.5, color=AGENT, alpha=0.35)
    ax_arena.add_collection(trail)
    # agent artists, one set per periodic copy (a torus; otherwise one), each clipped to the walls / edges
    shifts = periodic_offsets(env.arena)
    agent_copies = [_agent_artists(ax_arena, env) for _ in shifts]
    status = ax_arena.text(0.0, -0.02, "", transform=ax_arena.transAxes, va="top", fontsize=9,
                           color=TEXT_MUTED, family="monospace")

    # --- glucose trace ---
    ax_g = fig.add_subplot(grid[0, 1])
    style_trace(ax_g, duration)
    ax_g.set_ylim(0, env.glucose_max)
    draw_glucose_reference(ax_g, env, duration)
    ax_g.axhline(env.starvation_threshold, color=TURN, linestyle=":", linewidth=1)
    ax_g.text(duration, env.starvation_threshold, " starve", va="center", fontsize=8, color=TEXT_MUTED)
    ax_g.set_ylabel("glucose", fontsize=9, color=TEXT_MUTED)
    (glucose_line,) = ax_g.plot([], [], color=AGENT, linewidth=2)
    eat_marks = ax_g.scatter([], [], s=40, marker="^", color=EAT_MARK, edgecolor=SURFACE, linewidth=1,
                             zorder=4, label="successful EAT")
    ax_g.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT_MUTED)
    cursor_g = ax_g.axvline(0, color=TEXT_MUTED, linewidth=0.8)

    # --- EAT trace: the policy's mean eat_cmd over the shaded EAT region (eat_cmd > EAT_THRESHOLD); with
    # sampled actions, a right axis converts it to P(EAT held) (move and turn are in the status text) ---
    ax_c = fig.add_subplot(grid[1, 1], sharex=ax_g)
    style_trace(ax_c, duration)
    ax_c.set_ylim(-0.05, 1.05)
    ax_c.set_yticks([0, EAT_THRESHOLD, 1])
    ax_c.axhspan(EAT_THRESHOLD, 1.05, color=EAT_MARK, alpha=0.08, linewidth=0)
    ax_c.axhline(EAT_THRESHOLD, color=TEXT_MUTED, linestyle="--", linewidth=0.8)
    ax_c.set_xlabel("time (s)", fontsize=9, color=TEXT_MUTED)
    ax_c.set_ylabel("mean eat_cmd", fontsize=9, color=TEXT_MUTED)
    (eat_line,) = ax_c.plot([], [], color=EAT_MARK, linewidth=1.5)
    if sampled:     # with mean actions every step is held or not, so there is no probability to show
        add_eat_probability_axis(ax_c, action_std[2])
    cursor_c = ax_c.axvline(0, color=TEXT_MUTED, linewidth=0.8)

    fig.suptitle(f"PPO agent '{name}'{f' on {tag} env' if tag else ''} ({'sampled' if sampled else 'mean'} actions), "
                 f"evaluation episode seed {seed} (start glucose {glucose[0]:.0f}): "
                 f"target error {metrics['glucose_target_error']:.1f}, {metrics['total_eaten']:.0f} eaten, "
                 f"EAT held {100 * metrics['eat_attempt_rate']:.0f}% of the time",
                 fontsize=11, color=TEXT, x=0.03, ha="left")

    def update(i):
        frame = frames[i]
        x, y = frame["position"]
        heading_deg = math.degrees(frame["heading"])
        half_mouth = math.degrees(env.mouth_angle) / 2

        food.set_offsets(frame["food"] if len(frame["food"]) else np.zeros((0, 2)))
        points = np.array([f["position"] for f in frames[max(0, i - TRAIL):i + 1]])
        trail.set_segments(trail_segments(points, env.arena.period))
        direction = np.array([math.cos(frame["heading"]), math.sin(frame["heading"])])
        cone_alpha = CONE_ALPHA["eaten" if frame["eaten"] else "held" if frame["eat_held"] else "idle"]
        for (sensing, cone, body, heading_line), shift in zip(agent_copies, shifts):
            cx, cy = x + shift[0], y + shift[1]
            cone.set_center((cx, cy))
            cone.set_theta1(heading_deg - half_mouth)
            cone.set_theta2(heading_deg + half_mouth)
            cone.set_alpha(cone_alpha)
            body.center = (cx, cy)
            sensing.center = (cx, cy)
            tip = np.array([cx, cy]) + 2.5 * env.body_radius * direction
            heading_line.set_data([cx, tip[0]], [cy, tip[1]])
        move_cmd, turn_cmd, _ = frame["action"]
        status.set_text(f"t={frame['t']:5.1f}s  glucose={frame['glucose']:5.1f}  food left={len(frame['food'])}\n"
                        f"move={move_cmd:4.2f}  turn={turn_cmd:+5.2f}  eat={'held' if frame['eat_held'] else '-   '}")

        glucose_line.set_data(times[:i + 1], glucose[:i + 1])
        shown = eaten[:i + 1]
        eat_marks.set_offsets(np.column_stack([times[:i + 1][shown], glucose[:i + 1][shown]]) if shown.any()
                              else np.zeros((0, 2)))
        eat_line.set_data(times[1:i + 1], eat_mean[1:i + 1])
        cursor_g.set_xdata([frame["t"], frame["t"]])
        cursor_c.set_xdata([frame["t"], frame["t"]])
        return (food, trail, status, glucose_line, eat_marks, eat_line, cursor_g, cursor_c,
                *[artist for copy in agent_copies for artist in copy])

    anim = FuncAnimation(fig, update, frames=len(frames), blit=True)
    return fig, anim, metrics


def save_animation(anim, name, seed, sampled=False, starved=False, tag=None):
    """
    Saves anim as figures/ppo_NAME[_TAG]_seedSEED[_sampled][_starved].mp4 and returns the path: _TAG for a
    replay on changed env settings, _sampled if actions were sampled, _starved if the episode ended in
    starvation (pass metrics["starved"] from make_animation).
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    suffix = ("_sampled" if sampled else "") + ("_starved" if starved else "")
    out = os.path.join(FIGURES_DIR, f"ppo_{name}{f'_{tag}' if tag else ''}_seed{seed}{suffix}.mp4")
    anim.save(out, writer=FFMpegWriter(fps=FPS), dpi=110, savefig_kwargs={"facecolor": SURFACE})
    return out


def main(name, seed, sampled=False, tag=None, overrides=()):
    env_kwargs = eval_env_kwargs(name, overrides) if overrides else None
    _, anim, metrics = make_animation(load_model(name), name, seed, sampled, env_kwargs, tag)
    out = save_animation(anim, name, seed, sampled, starved=bool(metrics["starved"]), tag=tag)
    print(f"saved {out}")
    print("  " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ppo")
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--sampled", action="store_true", help="sample actions instead of the mean action")
    parser.add_argument("--tag", help="name of the changed env (needed with --set): video ppo_NAME_TAG_seedSEED.mp4")
    parser.add_argument("--set", nargs="+", default=[], metavar="env.KEY=VALUE", dest="overrides",
                        help="replay on changed env settings, as training/evaluate_run.py")
    args = parser.parse_args()
    if bool(args.tag) != bool(args.overrides):
        parser.error("--tag and --set go together")
    main(args.name, args.seed, args.sampled, args.tag, args.overrides)
