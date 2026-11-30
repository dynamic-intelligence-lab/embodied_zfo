"""
Train a PPO actor-critic (Stable-Baselines3) to keep glucose near the target, then compare it with a
random policy (a lower bound) on the same evaluation episodes (training/metrics.py). Trained agents are
compared with each other across runs (eval.npz, viz/compare_training.py).
Run with: python training/train_ppo.py [--config CONFIG] [--name NAME] [--seed S] [--set SECTION.KEY=VALUE ...]
(writes runs/NAME/: model, config.yaml, progress.csv, train_episodes.npz, eval.npz)

Every setting lives in a YAML config (training/config.py): configs/default.yaml holds the defaults, key by
key with comments, and an experiment file in configs/ lists only what it changes. Its three sections are
env (ZebrafishEnv kwargs, passed straight through), ppo (SB3 hyperparameters and MLP sizes) and run
(timesteps, seed).
--config CONFIG: a file path, or a name in configs/ (".yaml" optional); default configs/default.yaml.
--name NAME: run directory (default: the config's name, plus _seedS when the seed is not 0).
--seed S: shortcut for --set run.seed=S, to train seeds of one config.
--set SECTION.KEY=VALUE ...: one-off overrides, values parsed as YAML, e.g.
  --set env.sensing_range=15 ppo.net_arch=[256,256] run.timesteps=1.5e6
The resolved config is saved to runs/NAME/config.yaml, so a run replays the same however the defaults
change. Runs from before 2026-11-30 have env_kwargs.json instead (load_env_kwargs reads either);
ZebrafishEnv's own defaults are unchanged (all flags observed, no cost), so runs saved with
env_kwargs.json = {} still replay as trained.

Choices (see docs/PORTING_NOTES.md):
 - gamma from a horizon in seconds, exp(-dt / horizon), so the planning horizon does not change with dt
 - glucose_start sampled at every reset, so the agent also experiences being sated
 - actions rescaled to [-1, 1] (RescaleAction): PPO's Gaussian starts at mean 0, std 1, which maps to
   the middle of each command's range instead of half the samples clipping at move_cmd = 0
 - no VecNormalize: observations are already in [-1, 1] and the reward is scaled in the env
"""

import argparse
import functools
import os
from pathlib import Path

import numpy as np
from gymnasium.wrappers import RescaleAction
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from training.config import (DEFAULT_CONFIG, REPO_ROOT, RUNS_DIR, load_config, load_run_config,
                             resolve_config_path, save_config)
from training.metrics import (episode_metrics, evaluate, ppo_policy, print_comparison, stack_episodes,
                              summarize)
from zfo.env import ZebrafishEnv
from zfo.metabolism import GLUCOSE_RANGE
from zfo.policies import random_policy

# fallbacks for env kwargs a run's config does not set (runs saved before these were recorded);
# the current defaults are in configs/default.yaml
DT = 0.1                          # s per step
GLUCOSE_START = (20.0, 80.0)      # range for the starting glucose
SEED = 0                          # random baseline's seed


def make_env(seed=None, **env_kwargs):
    """
    The env in physical action units, as the random baseline uses it.
    env_kwargs (e.g. observe_in_reach=False, a config's env section) are passed on to ZebrafishEnv;
    dt defaults to DT and glucose_start to GLUCOSE_START (runs saved before they were recorded).
    """
    env_kwargs = {"dt": DT, "glucose_start": GLUCOSE_START, **env_kwargs}
    return ZebrafishEnv(seed=seed, **env_kwargs)


def make_ppo_env(seed=None, **env_kwargs):
    """
    The env as PPO sees it, in training and evaluation alike: actions in [-1, 1], mapped by
    RescaleAction to the physical ranges. The only place that translation is defined.
    """
    return RescaleAction(make_env(seed, **env_kwargs), min_action=-1.0, max_action=1.0)


def load_env_kwargs(name):
    """
    The env kwargs runs/NAME was trained with (its config.yaml env section, or env_kwargs.json for runs
    saved before configs; {} for runs older than both, which used the defaults). Pass them to
    make_ppo_env so the observation layout matches the model.
    """
    return load_run_config(name).env


class HomeostasisCallback(BaseCallback):
    """
    Logs the summarized episode_metrics of the training episodes that ended in each rollout, under
    "homeostasis/" in SB3's logger (printed and written to progress.csv).
    Also keeps every training episode, one row each: "timestep" (total env steps, over all envs,
    when it ended), "env" (which parallel env played it) and its episode_metrics. Saved to
    save_path (.npz, {key: array (n_episodes,)}) after every rollout, so a crashed run keeps them.
    """

    # stores the physical parameters of the env that episode_metrics needs, and where to save episodes
    def __init__(self, dt, glucose_target, episode_duration, eat_cooldown, save_path, glucose_range=GLUCOSE_RANGE):
        super().__init__()
        self.dt = dt
        self.glucose_target = glucose_target
        self.glucose_range = glucose_range
        self.episode_duration = episode_duration
        self.eat_cooldown = eat_cooldown
        self.save_path = save_path

    def _on_training_start(self):
        self.traces = [[] for _ in range(self.training_env.num_envs)]   # infos so far, per env
        self.finished = []                                              # metrics of episodes ended this rollout
        self.episodes = [] # every ended episode, labelled. this is for storing raw episode metrics across every episode

    def _on_step(self): # runs after each vectorized step, i.e. after each step in each env
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self.traces[i].append(info) # stores info for each env i
            if done:    # the VecEnv has already reset this env, but info is still the final step's. VecEnv automatically resets env after episode finish
                metrics = episode_metrics(self.traces[i], self.dt, self.glucose_target,
                                          self.episode_duration, self.eat_cooldown, self.glucose_range)
                self.finished.append(metrics)
                # num_timesteps already counts this step (SB3 adds n_envs before calling the callback)
                self.episodes.append({"timestep": self.num_timesteps, "env": i, **metrics})
                self.traces[i] = [] # after logging the finished episode in self.finished, we wipe clean for the next env
        return True

    # runs after each rollout (n_steps per env): logs the summary of the episodes finished in that
    # rollout, and re-saves every episode so far
    def _on_rollout_end(self):
        if not self.finished:   # no episode ended in this rollout: nothing to log
            return
        for key, value in summarize(stack_episodes(self.finished)).items():
            self.logger.record(f"homeostasis/{key}", value)
        self.finished = []
        np.savez(self.save_path, **stack_episodes(self.episodes))


def default_run_name(config_path, seed):
    """runs/ directory name when --name is not given: the config's file name, plus _seedS for seeds other than 0."""
    stem = Path(config_path).stem
    return stem if seed == 0 else f"{stem}_seed{seed}"


if __name__ == "__main__":

    # Reads command line options
    parser = argparse.ArgumentParser(description="Train PPO on ZebrafishEnv from a YAML config (configs/).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="config file, or its name in configs/ (default: configs/default.yaml)")
    parser.add_argument("--name", help="run directory runs/NAME (default: the config's name, + _seedS if seed != 0)")
    parser.add_argument("--seed", type=int, help="training seed; shortcut for --set run.seed=S")
    parser.add_argument("--set", nargs="+", default=[], metavar="SECTION.KEY=VALUE", dest="overrides",
                        help="override config values, parsed as YAML, e.g. env.sensing_range=15 ppo.net_arch=[256,256]")
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    overrides = args.overrides + ([f"run.seed={args.seed}"] if args.seed is not None else [])
    config = load_config(config_path, overrides)
    name = args.name or default_run_name(config_path, config.run.seed)
    run_dir = os.path.join(RUNS_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    shown_path = config_path.relative_to(REPO_ROOT) if config_path.is_relative_to(REPO_ROOT) else config_path
    command = f"--config {shown_path}" + (f" --set {' '.join(overrides)}" if overrides else "")
    save_config(config, os.path.join(run_dir, "config.yaml"), header=f"train_ppo.py {command}")
    print(f"run {name}: config saved to {os.path.join(run_dir, 'config.yaml')}")

    env_fn = functools.partial(make_env, **config.env)
    ppo_env_fn = functools.partial(make_ppo_env, **config.env)
    probe = env_fn()
    # creates n_envs copies of the env, each with a different seed
    vec_env = make_vec_env(ppo_env_fn, n_envs=config.ppo.n_envs, seed=config.run.seed)
    # small MLPs: CPU is as fast as MPS for PPO
    model = PPO("MlpPolicy", vec_env, seed=config.run.seed, device="cpu", verbose=0,
                **config.ppo.sb3_kwargs(probe.dt))
    model.set_logger(configure(run_dir, ["stdout", "csv"]))
    # callback: runs at every env step and collects step info
    # keeps the metrics of every episode (saved to train_episodes.npz each rollout)
    # at the end of each rollout it logs the summarized episode_metrics of the episodes that finished
    callback = HomeostasisCallback(probe.dt, probe.glucose_target, probe.max_steps * probe.dt,
                                   probe.eat_cooldown, os.path.join(run_dir, "train_episodes.npz"),
                                   probe.glucose_range)
    model.learn(config.run.timesteps, callback=callback) # does the whole training loop, until run.timesteps env steps have been collected
    model.save(os.path.join(run_dir, "model"))

    evals = {
        "random": evaluate(random_policy(SEED), env_fn),
        "ppo": evaluate(ppo_policy(model), ppo_env_fn),
    }
    # per-episode metrics, keys "policy/metric": load with np.load(runs/NAME/eval.npz)
    np.savez(os.path.join(run_dir, "eval.npz"),
             **{f"{name}/{key}": values for name, per_episode in evals.items()
                for key, values in per_episode.items()})
    print_comparison({name: summarize(per_episode) for name, per_episode in evals.items()})
