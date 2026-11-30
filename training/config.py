"""
Training-run configuration: YAML files in configs/ read into a TrainConfig with three sections.
 - env: keyword arguments of ZebrafishEnv, passed straight through (checked against its signature, so a
   misspelled key fails instead of being ignored). dt goes here too.
 - ppo: PPOConfig (SB3 PPO hyperparameters, gamma from a horizon in seconds, actor and critic MLP sizes).
 - run: RunConfig (env steps to train, seed).

Every config is layered on configs/default.yaml (the current defaults, documented key by key there), so an
experiment file lists only what it changes. A top-level `base: OTHER.yaml` layers it on another config
instead (itself layered on default.yaml), for a family of runs that share settings. Each layer overrides
the one below key by key within a section; lists (net_arch, glucose_start) are replaced whole. Command-line
overrides ("ppo.net_arch=[256, 256]") are applied last (apply_overrides).

train_ppo.py saves the resolved config as runs/NAME/config.yaml; load_run_config reads it back. Runs saved
before config.yaml existed (2026-11-30) have env_kwargs.json (or nothing) and were trained with PPOConfig's
and RunConfig's defaults below. Those defaults therefore stay at their pre-config values: change
configs/default.yaml, not them.
"""

import dataclasses
import inspect
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from zfo.env import ZebrafishEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG = CONFIGS_DIR / "default.yaml"
RUNS_DIR = REPO_ROOT / "runs"     # repo-root runs/, wherever this is run from
SECTIONS = ("env", "ppo", "run")


@dataclass
class PPOConfig:
    """
    SB3 PPO settings of a run. The defaults are what runs saved before config.yaml used (keep them);
    current defaults live in configs/default.yaml.
    """
    horizon: float = 30.0          # s; discounting time constant, gamma = exp(-dt / horizon)
    n_envs: int = 8                # parallel copies of the env
    n_steps: int = 1024            # steps per env per rollout (n_envs * n_steps per PPO update)
    batch_size: int = 256          # minibatch size
    n_epochs: int = 10             # passes over each rollout
    learning_rate: float = 3e-4
    gae_lambda: float = 0.95       # advantage horizon (close to 1 = long)
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: list = field(default_factory=lambda: [64, 64])   # hidden-layer widths of the actor MLP
    critic_net_arch: list | None = None                       # the critic's (None: same as the actor's)

    def gamma(self, dt):
        """The discount factor per step of dt seconds: the planning horizon is in seconds, not steps."""
        return math.exp(-dt / self.horizon)

    def policy_kwargs(self):
        """MlpPolicy kwargs: separate actor and critic MLPs (no shared layers) of the configured widths."""
        critic = self.net_arch if self.critic_net_arch is None else self.critic_net_arch
        return {"net_arch": {"pi": list(self.net_arch), "vf": list(critic)}}

    def sb3_kwargs(self, dt):
        """Keyword arguments for stable_baselines3.PPO (all but the policy, env and seed)."""
        return {"n_steps": self.n_steps, "batch_size": self.batch_size, "n_epochs": self.n_epochs,
                "learning_rate": self.learning_rate, "gamma": self.gamma(dt), "gae_lambda": self.gae_lambda,
                "clip_range": self.clip_range, "ent_coef": self.ent_coef, "vf_coef": self.vf_coef,
                "max_grad_norm": self.max_grad_norm, "policy_kwargs": self.policy_kwargs()}


@dataclass
class RunConfig:
    """Length and seed of a training run."""
    timesteps: int = 1_000_000     # env steps over all envs (~28 simulated hours at dt = 0.1)
    seed: int = 0                  # training envs and network weights; evaluation seeds are fixed


@dataclass
class TrainConfig:
    """A training run's full configuration: ZebrafishEnv kwargs, PPO settings, run settings."""
    env: dict = field(default_factory=dict)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self):
        """Plain {section: {key: value}}, as saved to config.yaml."""
        return {"env": dict(self.env), "ppo": dataclasses.asdict(self.ppo), "run": dataclasses.asdict(self.run)}


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 1e6 and 3e-4 as floats (plain YAML 1.1 needs a dot: 1.0e+6)."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                              re.compile(r"^[-+]?[0-9][0-9_]*(\.[0-9_]*)?[eE][-+]?[0-9]+$"),
                              list("-+0123456789"))


def parse_yaml(text):
    """A YAML string as Python values, with exponent floats (1e6) read as numbers."""
    return yaml.load(text, Loader=_Loader)


def resolve_config_path(path):
    """
    The config file meant by path: as given (relative to the working directory), or inside configs/,
    with or without ".yaml" (so `--config sense15` finds configs/sense15.yaml from any directory).
    """
    path = Path(path)
    for candidate in (path, CONFIGS_DIR / path, CONFIGS_DIR / f"{path}.yaml"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"no config file {path} (looked in the working directory and {CONFIGS_DIR})")


def merge(base, override):
    """base with override's keys replacing its own, recursively for nested dicts; inputs are not modified."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_config_layers(path):
    """
    The raw {section: {key: value}} of a config file with its layers below it merged in: its `base`
    file if it names one (relative to the file, or in configs/), otherwise configs/default.yaml.
    """
    path = resolve_config_path(path)
    data = parse_yaml(path.read_text()) or {}
    base = data.pop("base", None)
    if base is not None:
        relative = path.parent / base
        parent = read_config_layers(relative if relative.is_file() else base)
    elif path != DEFAULT_CONFIG.resolve():
        parent = read_config_layers(DEFAULT_CONFIG)
    else:
        parent = {}
    return merge(parent, data)


def apply_overrides(data, overrides):
    """
    data with "section.key=value" overrides applied in order; values are parsed as YAML, so numbers,
    null, true/false and lists ("ppo.net_arch=[256, 256]") work.
    """
    for override in overrides:
        dotted, sep, value = override.partition("=")
        if not sep or "." not in dotted:
            raise ValueError(f"override must look like section.key=value, got {override!r}")
        nested = parse_yaml(value)
        for key in reversed(dotted.strip().split(".")):
            nested = {key: nested}
        data = merge(data, nested)
    return data


def check_env_kwargs(env_kwargs):
    """Raises ValueError if a key is not a ZebrafishEnv argument (seed is set per env by training)."""
    allowed = set(inspect.signature(ZebrafishEnv.__init__).parameters) - {"self", "seed"}
    unknown = sorted(set(env_kwargs) - allowed)
    if unknown:
        hint = " (the training seed is run.seed)" if "seed" in unknown else ""
        raise ValueError(f"unknown env keys {unknown}{hint}; ZebrafishEnv takes {sorted(allowed)}")


def build_section(cls, values, section):
    """
    A cls (PPOConfig, RunConfig) from a dict, rejecting unknown keys and turning whole floats into int
    for int fields (so run.timesteps can be written 1.5e6).
    """
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise ValueError(f"unknown {section} keys {unknown}; expected some of {sorted(names)}")
    values = dict(values)
    for name, value in values.items():
        if names[name].type is int and isinstance(value, float) and value.is_integer():
            values[name] = int(value)
    return cls(**values)


def config_from_dict(data):
    """A TrainConfig from raw {section: {key: value}}; unknown sections or keys raise ValueError."""
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise ValueError(f"unknown config sections {unknown}; expected some of {list(SECTIONS)}")
    env = dict(data.get("env") or {})
    check_env_kwargs(env)
    return TrainConfig(env=env, ppo=build_section(PPOConfig, data.get("ppo") or {}, "ppo"),
                       run=build_section(RunConfig, data.get("run") or {}, "run"))


def load_config(path=DEFAULT_CONFIG, overrides=()):
    """The TrainConfig of a config file (layered on its base / default.yaml), with overrides applied last."""
    return config_from_dict(apply_overrides(read_config_layers(path), overrides))


def save_config(config, path, header=""):
    """Writes config (TrainConfig) as YAML, with header as leading comment lines (e.g. where it came from)."""
    comments = "".join(f"# {line}\n" for line in header.splitlines())
    Path(path).write_text(comments + yaml.safe_dump(config.to_dict(), sort_keys=False))


def load_run_config(name, runs_dir=RUNS_DIR):
    """
    The TrainConfig runs/NAME was trained with (config.yaml). For runs saved before it existed: env from
    env_kwargs.json ({} if that is missing too, i.e. ZebrafishEnv's defaults), PPOConfig and RunConfig
    defaults (their seed and length were not recorded).
    """
    run_dir = Path(runs_dir) / name
    if (run_dir / "config.yaml").is_file():
        return config_from_dict(parse_yaml((run_dir / "config.yaml").read_text()))
    env = {}
    if (run_dir / "env_kwargs.json").is_file():
        env = json.loads((run_dir / "env_kwargs.json").read_text())
    return TrainConfig(env=env)
