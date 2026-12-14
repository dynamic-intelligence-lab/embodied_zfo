"""
Video check of the torus arena: a sensor-driven scripted agent swimming in a torus.
Run with: python viz/animate_torus.py [--sensing-range R]  (saves figures/torus_demo.mp4, or
figures/torus_demo_senseR.mp4 for a range other than the default 10)

The policy sees only the observation (the nearest pellet within sensing_range): it steers to that pellet
and EATs, and with nothing sensed it cruises in a gentle arc. The agent leaves through an edge and comes
back at the opposite one, and it senses and chases pellets across the edges (the sensing disc, body and
the line to the target pellet are drawn at every periodic copy, clipped to the box, so they show on both
sides of an edge).
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Wedge

from viz.style import AGENT, FIGURES_DIR, FOOD, SURFACE, TEXT, TEXT_MUTED, trail_segments
from zfo.env import ZebrafishEnv
from zfo.movement import displacement

ENV_KWARGS = dict(arena_shape="torus", arena_size=(60.0, 60.0), n_food=10, sensing_range=10.0, eat_radius=3.0,
                  food_min_distance=5.0, food_regrowth_interval=3.0, episode_duration=60.0, glucose_start=40.0,
                  observe_can_eat=False, observe_in_reach=False, observe_wall=False)
START = {"position": (50.0, 22.0), "heading": math.radians(20)}   # near the right edge, heading out of it
SEED = 4
FPS = 30              # 3x real time at dt = 0.1
TRAIL = 80


def sensor_policy(obs):
    """
    Steer to the nearest sensed pellet (obs = [glucose, proximity, cos, sin]) and always EAT; with nothing
    sensed (a zero row), cruise in a gentle left arc. Pivot in place when a close pellet is outside the
    mouth cone, so the agent does not orbit it.
    """
    proximity, cos_b, sin_b = obs[1:4]
    if proximity == 0.0:
        return [1.0, 0.15, 1.0]
    bearing = math.atan2(sin_b, cos_b)
    turn_cmd = float(np.clip(bearing / (math.pi / 2), -1.0, 1.0))
    move_cmd = 0.0 if proximity > 0.6 and abs(bearing) > math.pi / 4 else 1.0 - abs(turn_cmd)
    return [move_cmd, turn_cmd, 1.0]


def simulate(sensing_range=ENV_KWARGS["sensing_range"]):
    """One episode in the torus; frames of pose, food, the vector to the target pellet, and counters."""
    env = ZebrafishEnv(**{**ENV_KWARGS, "sensing_range": sensing_range})
    obs, _ = env.reset(seed=SEED, options=START)
    frames, wraps = [], 0
    done = False
    while True:
        food = env.arena.food_positions.copy()
        sensed = None                        # the vector to the pellet the agent is steering to
        if obs[1] > 0 and len(food):
            offsets = displacement(env.position, food, env.arena.period)
            sensed = offsets[np.argmin(np.linalg.norm(offsets, axis=1))]
        frames.append({"t": env.step_count * env.dt, "position": env.position.copy(), "heading": env.heading,
                       "glucose": env.glucose, "food": food, "sensed": sensed, "eaten": env.total_eaten,
                       "wraps": wraps})
        if done:
            return env, frames
        before = env.position.copy()
        obs, _, terminated, truncated, info = env.step(sensor_policy(obs))
        wraps += int(np.any(np.abs(info["position"] - before) > np.asarray(env.arena.size) / 2))
        done = terminated or truncated


def periodic_offsets(env):
    """Shifts at which to draw copies of the agent: the box itself and its 8 periodic neighbours."""
    w, h = env.arena.size
    return np.array([(i * w, j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)])


def main(sensing_range=ENV_KWARGS["sensing_range"]):
    env, frames = simulate(sensing_range)
    fig, ax = plt.subplots(figsize=(6.2, 6.8), facecolor=SURFACE,
                           gridspec_kw=dict(left=0.04, right=0.96, top=0.88, bottom=0.1))
    ax.set_facecolor(SURFACE)
    env.arena.reset()                                # edges only; food drawn per frame
    env.arena.draw(ax, edgecolor=TEXT_MUTED)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(f"Torus arena: edges wrap to the opposite side\nsensing range {env.sensing_range:g} (shaded); "
                 "dotted line = pellet it steers to", fontsize=10, color=TEXT, x=0.04, ha="left")

    clip = env.arena.outline(transform=ax.transData)
    food = ax.scatter([], [], s=30, color=FOOD, edgecolor="none", zorder=2)
    trail = LineCollection([], linewidths=1.5, color=AGENT, alpha=0.35)
    ax.add_collection(trail)
    copies = []
    for _ in periodic_offsets(env):                  # one set of agent artists per periodic copy
        copy = {"sensing": Circle((0, 0), env.sensing_range, facecolor=AGENT, edgecolor=AGENT, alpha=0.07,
                                  linewidth=1, zorder=1),
                "cone": Wedge((0, 0), env.eat_radius, 0, 0, facecolor=AGENT, edgecolor=AGENT, alpha=0.25, zorder=3),
                "body": Circle((0, 0), env.body_radius, color=AGENT, zorder=4)}
        for patch in copy.values():
            ax.add_patch(patch)
        (copy["heading"],) = ax.plot([], [], color=TEXT, linewidth=1.5, zorder=5)
        (copy["target"],) = ax.plot([], [], color=FOOD, linewidth=1.2, linestyle=":", zorder=3)
        for artist in copy.values():
            artist.set_clip_path(clip)
        copies.append(copy)
    status = ax.text(0.0, -0.02, "", transform=ax.transAxes, va="top", fontsize=9, color=TEXT_MUTED,
                     family="monospace")
    half_mouth = math.degrees(env.mouth_angle) / 2

    def update(i):
        frame = frames[i]
        heading_deg = math.degrees(frame["heading"])
        direction = np.array([math.cos(frame["heading"]), math.sin(frame["heading"])])
        food.set_offsets(frame["food"] if len(frame["food"]) else np.zeros((0, 2)))
        points = np.array([f["position"] for f in frames[max(0, i - TRAIL):i + 1]])
        trail.set_segments(trail_segments(points, env.arena.period))
        for copy, shift in zip(copies, periodic_offsets(env)):
            x, y = frame["position"] + shift
            copy["sensing"].center = (x, y)
            copy["cone"].set_center((x, y))
            copy["cone"].set_theta1(heading_deg - half_mouth)
            copy["cone"].set_theta2(heading_deg + half_mouth)
            copy["body"].center = (x, y)
            tip = np.array([x, y]) + 2.5 * env.body_radius * direction
            copy["heading"].set_data([x, tip[0]], [y, tip[1]])
            if frame["sensed"] is None:
                copy["target"].set_data([], [])
            else:
                end = np.array([x, y]) + frame["sensed"]
                copy["target"].set_data([x, end[0]], [y, end[1]])
        status.set_text(f"t={frame['t']:4.1f}s  eaten={frame['eaten']:2d}  glucose={frame['glucose']:5.1f}  "
                        f"wrapped {frame['wraps']:2d}x")
        return [food, trail, status] + [a for c in copies for a in c.values()]

    anim = FuncAnimation(fig, update, frames=len(frames), blit=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    suffix = "" if sensing_range == ENV_KWARGS["sensing_range"] else f"_sense{sensing_range:g}"
    out = os.path.join(FIGURES_DIR, f"torus_demo{suffix}.mp4")
    anim.save(out, writer=FFMpegWriter(fps=FPS), dpi=110, savefig_kwargs={"facecolor": SURFACE})
    last = frames[-1]
    print(f"saved {out}: {last['eaten']} eaten, {last['wraps']} wraps, final glucose {last['glucose']:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensing-range", type=float, default=ENV_KWARGS["sensing_range"])
    main(parser.parse_args().sensing_range)
