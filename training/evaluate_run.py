"""
Re-evaluate trained runs on changed env settings (e.g. a wedge-trained agent on uniform food), on the same
seeded evaluation episodes as training/train_ppo.py's eval.npz (training.metrics.evaluate).
Run with: python training/evaluate_run.py --names RUN ... --tag TAG [--set env.KEY=VALUE ...] [--sampled]
For each run, saves runs/RUN/eval_TAG.npz (same layout as eval.npz: "policy/metric", policies "random"
and "ppo") and runs/RUN/eval_TAG.yaml (the env kwargs used and the overrides). Read them with
viz/compare_eval.py --names RUN:TAG.

The env is the run's own (config.yaml) with the --set overrides applied, so only env settings can change,
and the observation layout must stay the one the model was trained on (checked). PPO uses the mean action,
as in eval.npz, or with --sampled actions drawn from its Gaussian as in training (draws seeded with SEED, so
the evaluation is reproducible); eval_TAG.yaml records which ("actions"). --sampled with no --set
re-evaluates on the run's own env settings.
"""

import argparse
import functools
import os

import yaml
from stable_baselines3 import PPO

from training.config import apply_overrides, check_env_kwargs
from training.metrics import evaluate, ppo_policy, print_comparison, save_evals, summarize
from training.train_ppo import RUNS_DIR, SEED, load_env_kwargs, make_env, make_ppo_env
from zfo.policies import random_policy


def eval_env_kwargs(name, overrides):
    """runs/NAME's env kwargs with "env.KEY=VALUE" overrides applied (other sections are refused)."""
    if any(not override.strip().startswith("env.") for override in overrides):
        raise ValueError(f"only env settings can change at evaluation, got {overrides}")
    env_kwargs = apply_overrides({"env": load_env_kwargs(name)}, overrides)["env"]
    check_env_kwargs(env_kwargs)
    return env_kwargs


def evaluate_run(name, env_kwargs, deterministic=True):
    """
    {"random": per-episode metrics, "ppo": per-episode metrics} of runs/NAME's model on env_kwargs, on the
    standard evaluation episodes, with mean (deterministic) or sampled PPO actions. Raises ValueError if the
    observation no longer matches the model's.
    """
    model = PPO.load(os.path.join(RUNS_DIR, name, "model"), device="cpu")
    ppo_env_fn = functools.partial(make_ppo_env, **env_kwargs)
    if ppo_env_fn().observation_space.shape != model.observation_space.shape:
        raise ValueError(f"{name}: these env settings change the observation the model was trained on")
    model.set_random_seed(SEED)     # seeds the action draws when sampled (no effect on the mean action)
    return {"random": evaluate(random_policy(SEED), functools.partial(make_env, **env_kwargs)),
            "ppo": evaluate(ppo_policy(model, deterministic), ppo_env_fn)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-evaluate trained runs on changed env settings.")
    parser.add_argument("--names", nargs="+", required=True, help="runs/NAME directories")
    parser.add_argument("--tag", required=True, help="results go to runs/NAME/eval_TAG.npz")
    parser.add_argument("--set", nargs="+", default=[], metavar="env.KEY=VALUE", dest="overrides",
                        help="env settings to change, parsed as YAML, e.g. env.food_regrowth_interval=20")
    parser.add_argument("--sampled", action="store_true",
                        help="PPO actions drawn from its Gaussian (as in training) instead of the mean")
    args = parser.parse_args()
    for name in args.names:
        env_kwargs = eval_env_kwargs(name, args.overrides)
        evals = evaluate_run(name, env_kwargs, deterministic=not args.sampled)
        run_dir = os.path.join(RUNS_DIR, name)
        save_evals(os.path.join(run_dir, f"eval_{args.tag}.npz"), evals)
        with open(os.path.join(run_dir, f"eval_{args.tag}.yaml"), "w") as file:
            yaml.safe_dump({"actions": "sampled" if args.sampled else "deterministic",
                            "overrides": args.overrides, "env": env_kwargs}, file, sort_keys=False)
        print(f"\n{name}: saved {os.path.join(run_dir, f'eval_{args.tag}.npz')}")
        print_comparison({policy: summarize(per_episode) for policy, per_episode in evals.items()})
