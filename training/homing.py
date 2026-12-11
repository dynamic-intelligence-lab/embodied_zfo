"""
Homing (release) test: does a trained agent head for the food wedge when no food is in view, or does it
only stay there once it arrives? Occupancy cannot tell the two apart.
Run with: python training/homing.py --names RUN ... [--glucose G ...] [--duration S] [--repeats R]
(writes runs/RUN/homing.npz and homing.yaml; plot with viz/plot_homing.py)

Setup: the run's own env (observation unchanged) with no food at all (n_food 0, both regrowth clocks
off), so the food sensor reads "nothing sensed" throughout, the input the agent sees whenever no pellet is
within sensing range. The agent is released from a fixed set of starts (RELEASE_RADII x RELEASE_ANGLES x
RELEASE_HEADINGS, each REPEATS times, at each glucose level) and acts with actions sampled from its
Gaussian, as in training, for duration seconds or until it starves.

Phantom control: the start set is symmetric under rotation by the wedge's width (a quadrant: 90 deg), so the
arena splits into sectors, the wedge (sector 0) and its rotated copies (phantoms 1..K-1, counterclockwise).
An agent without a place cue behaves the same in every sector (the arena and its inputs are rotation-
symmetric), so whatever it does toward the wedge (e.g. reaching it by following the wall) it does as much
toward a phantom at the same position relative to its start. Homing = doing it more toward the true wedge.
Measures, true wedge vs phantoms, from starts outside the wedge (homing_metrics):
 - reach: fraction of releases that enter the target sector within the duration
 - latency: time to enter it (s), censored at the duration (never reached, or starved, counts as duration)
 - approach: mean speed toward the target sector's centroid over the first EARLY_WINDOW s (units/s)
and from starts inside a sector (staying):
 - exit: time to first leave the start sector (s), censored at the duration; true = starts in the wedge.
"""

import argparse
import math
import os

import numpy as np
import yaml
from stable_baselines3 import PPO

from training.config import load_run_config
from training.train_ppo import RUNS_DIR, load_env_kwargs, make_ppo_env
from zfo.movement import circle_geometry

RELEASE_RADII = (15.0, 30.0, 45.0)   # start distances from the arena center (radius 50)
RELEASE_ANGLES = 16                  # start angles about the center, (k + 0.5) * 2 pi / 16: 4 per quadrant, none on a border
RELEASE_HEADINGS = 8                 # start headings, evenly spaced from 0
RELEASE_GLUCOSE = (40.0, 70.0)       # start glucose levels: at the bottom of the range, and sated (no food: starved by ~35 s from 40)
RELEASE_DURATION = 30.0              # s per release; without food the agents swim ~7 units/s and starve in ~30-45 s
RELEASE_REPEATS = 4                  # releases per start (different action draws)
EARLY_WINDOW = 3.0                   # s; the approach measure uses the displacement over this window
RELEASE_SEED = 20000                 # action draws: RELEASE_SEED + 1000 * the run's training seed + the glucose level's index,
                                     # so seeds of one config do not share action noise; differs from training and evaluation seeds

# env settings that remove all food; the wedge geometry is kept aside for the analysis
NO_FOOD = {"n_food": 0, "food_regrowth_interval": None, "food_wedge": None, "wedge_regrowth_interval": None}


def release_starts(center, radii=RELEASE_RADII, n_angles=RELEASE_ANGLES, n_headings=RELEASE_HEADINGS):
    """
    Every combination of start radius, angle about center ((k + 0.5) * 2 pi / n_angles) and heading
    (k * 2 pi / n_headings, wrapped to [-pi, pi]): positions (n, 2) and headings (n,).
    """
    radius, angle, heading = np.meshgrid(np.asarray(radii, dtype=float),
                                         (np.arange(n_angles) + 0.5) * 2 * np.pi / n_angles,
                                         np.arange(n_headings) * 2 * np.pi / n_headings, indexing="ij")
    radius, angle, heading = radius.ravel(), angle.ravel(), heading.ravel()
    positions = np.asarray(center, dtype=float) + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    return positions, np.angle(np.exp(1j * heading))


def n_sectors(wedge):
    """Number of copies of wedge = (start, end) that tile the circle; raises ValueError if they do not."""
    count = 2 * np.pi / (wedge[1] - wedge[0])
    if not math.isclose(count, round(count), abs_tol=1e-6):
        raise ValueError(f"the wedge's copies must tile the circle, got width {wedge[1] - wedge[0]} rad")
    return round(count)


def sector_index(points, center, wedge):
    """
    Which copy of wedge each point lies in: 0 = the wedge, k = the wedge rotated by k widths
    counterclockwise. points (..., 2); nan points (after starvation) give -1. Returns an int array (...).
    """
    offset = np.asarray(points, dtype=float) - center
    missing = np.isnan(offset[..., 0])
    width = wedge[1] - wedge[0]
    angle = np.mod(np.arctan2(offset[..., 1], offset[..., 0]) - wedge[0], 2 * np.pi)
    index = np.floor(np.where(missing, 0.0, angle) / width).astype(int) % n_sectors(wedge)
    return np.where(missing, -1, index)


def sector_centroids(center, radius, wedge):
    """(K, 2) centroids of the wedge and its rotated copies (sector of radius radius about center)."""
    half = (wedge[1] - wedge[0]) / 2
    mid = wedge[0] + half + 2 * half * np.arange(n_sectors(wedge))
    distance = 2 * radius * math.sin(half) / (3 * half)       # centroid of a circular sector
    return np.asarray(center, dtype=float) + distance * np.column_stack([np.cos(mid), np.sin(mid)])


def run_releases(model, env_kwargs, positions, headings, glucose, duration=RELEASE_DURATION, seed=RELEASE_SEED,
                 deterministic=False):
    """
    Release one copy of the food-free env per start (positions (n, 2), headings (n,), all at glucose) and
    step them together for duration s with the model's actions (one batched call per step; sampled unless
    deterministic). Returns the positions (n, steps + 1, 2), nan after starvation (row 0 = the start).
    """
    envs = [make_ppo_env(**{**env_kwargs, **NO_FOOD, "episode_duration": duration}) for _ in positions]
    obs = np.array([env.reset(seed=seed + i, options={"position": p, "heading": h, "glucose": glucose})[0]
                    for i, (env, p, h) in enumerate(zip(envs, positions, headings))])
    model.set_random_seed(seed)
    steps = envs[0].unwrapped.max_steps
    track = np.full((len(envs), steps + 1, 2), np.nan)
    track[:, 0] = positions
    alive = np.ones(len(envs), dtype=bool)
    for t in range(1, steps + 1):
        actions = model.predict(obs, deterministic=deterministic)[0]
        for i in np.flatnonzero(alive):
            obs[i], _, terminated, _, info = envs[i].step(actions[i])
            track[i, t] = info["position"]
            alive[i] = not terminated               # starved: stays nan from here on
    return track


def homing_metrics(track, dt, center, radius, wedge, early_window=EARLY_WINDOW):
    """
    Per-release measures of one run's releases (track from run_releases), true wedge vs phantoms.
    Returns a dict of arrays:
     - "start_sector" (n,), "starved" (n,) 0/1
     - "entry" (n, K): time (s) of first entry into each sector (nan: never), 0 for the start sector
     - "exit" (n,): time (s) of first leaving the start sector (nan: never)
     - "approach" (n, K): displacement over the first early_window s toward each sector's centroid, per s
       (direction from the start; nan for the start sector)
    """
    sectors = sector_index(track, center, wedge)                       # (n, steps + 1)
    k = n_sectors(wedge)
    start = sectors[:, 0]
    entry = np.full((len(track), k), np.nan)
    for s in range(k):
        inside = sectors == s
        entry[:, s] = np.where(inside.any(axis=1), inside.argmax(axis=1) * dt, np.nan)
    left = (sectors != start[:, None]) & (sectors >= 0)
    exit_time = np.where(left.any(axis=1), left.argmax(axis=1) * dt, np.nan)

    early = round(early_window / dt)
    end = track[:, min(early, track.shape[1] - 1)]
    end = np.where(np.isnan(end), track[:, 0], end)                   # starved within the window: no displacement
    goal = sector_centroids(center, radius, wedge)[None] - track[:, 0][:, None]   # (n, K, 2)
    goal /= np.linalg.norm(goal, axis=2, keepdims=True)
    approach = np.einsum("nkd,nd->nk", goal, end - track[:, 0]) / early_window
    approach[np.arange(len(track)), start] = np.nan
    return {"start_sector": start, "starved": np.isnan(track[:, -1, 0]).astype(float),
            "entry": entry, "exit": exit_time, "approach": approach}


def true_vs_phantom(metrics, duration):
    """
    One run's summary at one glucose level: {measure: (true, phantom)} for "reach", "latency", "approach"
    (targets = every other sector of a release that starts outside the wedge; true = the wedge, phantom = the
    others; the start set's symmetry weights every relative position equally) and "exit" (from starts
    in the wedge vs in a phantom). Latency and exit are censored at duration.
    """
    start = metrics["start_sector"]
    k = metrics["entry"].shape[1]
    outside = start != 0
    target = np.arange(k)[None, :] != start[:, None]                   # (n, K): the other sectors
    true_mask = target & outside[:, None] & (np.arange(k)[None, :] == 0)
    phantom_mask = target & outside[:, None] & (np.arange(k)[None, :] != 0)
    entry = metrics["entry"]
    latency = np.where(np.isnan(entry), duration, entry)
    exit_time = np.where(np.isnan(metrics["exit"]), duration, metrics["exit"])
    pair = lambda values: (float(np.mean(values[true_mask])), float(np.mean(values[phantom_mask])))
    return {"reach": pair((~np.isnan(entry)).astype(float)),
            "latency": pair(latency),
            "approach": pair(metrics["approach"]),
            "exit": (float(np.mean(exit_time[start == 0])), float(np.mean(exit_time[start != 0])))}


def load_homing(name):
    """runs/NAME/homing.npz as {glucose: {"track": (n, steps + 1, 2), "headings": (n,)}} plus its settings dict."""
    run_dir = os.path.join(RUNS_DIR, name)
    data = np.load(os.path.join(run_dir, "homing.npz"))
    with open(os.path.join(run_dir, "homing.yaml")) as file:
        settings = yaml.safe_load(file)
    releases = {g: {"track": data[f"g{g:g}/track"].astype(float), "headings": data[f"g{g:g}/headings"]}
                for g in settings["glucose"]}
    return releases, settings


def load_release(name):
    """
    runs/NAME's model and env kwargs for releases, with the arena's center, radius and dt, and the run's
    action seed (RELEASE_SEED + 1000 * its training seed). Raises ValueError if the run has no food_wedge or
    the food-free env's observation does not match the model.
    """
    env_kwargs = load_env_kwargs(name)
    if env_kwargs.get("food_wedge") is None:
        raise ValueError(f"{name}: the release test needs a run trained with a food_wedge")
    model = PPO.load(os.path.join(RUNS_DIR, name, "model"), device="cpu")
    probe_env = make_ppo_env(**{**env_kwargs, **NO_FOOD})
    if probe_env.observation_space.shape != model.observation_space.shape:
        raise ValueError(f"{name}: the release env's observation does not match the model")
    center, radius = circle_geometry(probe_env.unwrapped.arena.size)
    return {"model": model, "env_kwargs": env_kwargs, "center": center, "radius": radius,
            "dt": probe_env.unwrapped.dt, "seed": RELEASE_SEED + 1000 * load_run_config(name).run.seed}


def release_run(name, glucose_levels=RELEASE_GLUCOSE, duration=RELEASE_DURATION, repeats=RELEASE_REPEATS,
                deterministic=False):
    """
    Release runs/NAME's model at every start and glucose level and save runs/NAME/homing.npz (tracks as
    float32, "g{glucose}/track" and "g{glucose}/headings") and homing.yaml (settings and the wedge geometry;
    "seed" is the action seed of the first glucose level, the others follow it).
    Returns the settings dict.
    """
    release = load_release(name)
    model, env_kwargs, center, radius, seed = (release[k] for k in ("model", "env_kwargs", "center", "radius", "seed"))
    positions, headings = release_starts(center)
    positions, headings = np.tile(positions, (repeats, 1)), np.tile(headings, repeats)
    arrays = {}
    for index, glucose in enumerate(glucose_levels):
        track = run_releases(model, env_kwargs, positions, headings, glucose, duration, seed + index, deterministic)
        arrays[f"g{glucose:g}/track"] = track.astype(np.float32)
        arrays[f"g{glucose:g}/headings"] = headings
    settings = {"actions": "deterministic" if deterministic else "sampled", "glucose": [float(g) for g in glucose_levels],
                "duration": float(duration), "repeats": int(repeats), "dt": float(release["dt"]),
                "center": [float(c) for c in center], "radius": float(radius),
                "food_wedge": [float(a) for a in env_kwargs["food_wedge"]], "radii": list(RELEASE_RADII),
                "n_angles": RELEASE_ANGLES, "n_headings": RELEASE_HEADINGS, "seed": seed}
    run_dir = os.path.join(RUNS_DIR, name)
    np.savez_compressed(os.path.join(run_dir, "homing.npz"), **arrays)
    with open(os.path.join(run_dir, "homing.yaml"), "w") as file:
        yaml.safe_dump(settings, file, sort_keys=False)
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Release test: homing to the food wedge with no food in view.")
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories (trained with a food_wedge)")
    parser.add_argument("--glucose", nargs="+", type=float, default=list(RELEASE_GLUCOSE), help="start glucose levels")
    parser.add_argument("--duration", type=float, default=RELEASE_DURATION, help="s per release")
    parser.add_argument("--repeats", type=int, default=RELEASE_REPEATS, help="releases per start")
    parser.add_argument("--deterministic", action="store_true", help="mean actions instead of sampled")
    args = parser.parse_args()
    for name in args.names:
        settings = release_run(name, args.glucose, args.duration, args.repeats, args.deterministic)
        releases, _ = load_homing(name)
        print(f"\n{name}: saved {os.path.join(RUNS_DIR, name, 'homing.npz')}")
        for glucose, release in releases.items():
            metrics = homing_metrics(release["track"], settings["dt"], np.array(settings["center"]),
                                     settings["radius"], tuple(settings["food_wedge"]))
            summary = true_vs_phantom(metrics, settings["duration"])
            print(f"  glucose {glucose:g}: starved {metrics['starved'].mean():.2f}  "
                  + "  ".join(f"{key} {t:.2f}/{p:.2f}" for key, (t, p) in summary.items()) + "  (true/phantom)")
