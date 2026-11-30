"""
Tests for training/config.py (YAML training configs). Run with: pytest tests/test_config.py
"""

import dataclasses
import json
import math

import pytest
from stable_baselines3 import PPO

from training.config import (CONFIGS_DIR, DEFAULT_CONFIG, PPOConfig, RunConfig, apply_overrides, config_from_dict, load_config,
                             load_run_config, merge, parse_yaml, save_config)
from training.train_ppo import make_ppo_env


def write(path, text):
    """Writes text to path and returns path."""
    path.write_text(text)
    return path


def test_default_config_lists_every_ppo_and_run_setting():
    # configs/default.yaml states every PPO and run setting, so editing it is the one place to change them
    raw = parse_yaml(DEFAULT_CONFIG.read_text())
    assert set(raw["ppo"]) == {f.name for f in dataclasses.fields(PPOConfig)}
    assert set(raw["run"]) == {f.name for f in dataclasses.fields(RunConfig)}


def test_pre_config_defaults_are_frozen():
    # runs saved before configs (2026-11-30) are rebuilt from these: 64x64 MLPs, 8 x 1024 steps per update
    ppo = PPOConfig()
    assert ppo.policy_kwargs() == {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}   # SB3's default
    assert (ppo.n_envs, ppo.n_steps, ppo.batch_size, ppo.horizon) == (8, 1024, 256, 30.0)
    assert ppo.gamma(0.1) == pytest.approx(math.exp(-0.1 / 30.0))


def test_experiment_is_layered_on_default(tmp_path):
    path = write(tmp_path / "exp.yaml", "env:\n  sensing_range: 15\nppo:\n  net_arch: [256, 256, 256]\n")
    config, default = load_config(path), load_config()
    assert config.env == {**default.env, "sensing_range": 15}
    assert config.ppo.net_arch == [256, 256, 256] and config.ppo.n_steps == default.ppo.n_steps
    assert config.run == default.run


def test_base_chains_configs(tmp_path):
    write(tmp_path / "family.yaml", "env:\n  reward_mode: range\n  sensing_range: 15\n")
    path = write(tmp_path / "member.yaml", "base: family.yaml\nenv:\n  sensing_range: 40\n")
    config = load_config(path)
    assert config.env["reward_mode"] == "range" and config.env["sensing_range"] == 40
    assert config.env["episode_duration"] == load_config().env["episode_duration"]   # from default.yaml


def test_overrides_are_parsed_as_yaml():
    config = load_config(overrides=["ppo.net_arch=[128, 128]", "run.timesteps=1.5e6", "env.sensing_range=null",
                                    "ppo.learning_rate=1e-4", "env.observe_wall=true"])
    assert config.ppo.net_arch == [128, 128]
    assert config.run.timesteps == 1_500_000 and isinstance(config.run.timesteps, int)
    assert config.env["sensing_range"] is None and config.env["observe_wall"] is True
    assert config.ppo.learning_rate == 1e-4
    with pytest.raises(ValueError):
        apply_overrides({}, ["timesteps=5"])        # no section


def test_exponent_floats_and_merge():
    assert parse_yaml("a: 3e-4\nb: 1_000_000\nc: 2") == {"a": 3e-4, "b": 1_000_000, "c": 2}
    base = {"env": {"a": 1, "b": [1, 2]}}
    assert merge(base, {"env": {"b": [3]}}) == {"env": {"a": 1, "b": [3]}}   # lists replaced whole
    assert base == {"env": {"a": 1, "b": [1, 2]}}                            # inputs unchanged


@pytest.mark.parametrize("data", [{"env": {"sensing_rang": 15}},          # typo in an env key
                                  {"env": {"seed": 3}},                    # seed belongs in run
                                  {"ppo": {"netarch": [64]}},
                                  {"run": {"steps": 10}},
                                  {"training": {}}])                       # unknown section
def test_unknown_keys_fail(data):
    with pytest.raises(ValueError):
        config_from_dict(data)


def test_critic_net_arch_and_built_policy():
    ppo = PPOConfig(net_arch=[128], critic_net_arch=[32, 32])
    assert ppo.policy_kwargs() == {"net_arch": {"pi": [128], "vf": [32, 32]}}
    policy = PPO("MlpPolicy", make_ppo_env(), policy_kwargs=ppo.policy_kwargs(), device="cpu").policy
    widths = lambda net: [layer.out_features for layer in net if hasattr(layer, "out_features")]
    assert widths(policy.mlp_extractor.policy_net) == [128]
    assert widths(policy.mlp_extractor.value_net) == [32, 32]


def test_saved_run_config_round_trips(tmp_path):
    config = load_config(overrides=["env.sensing_range=15", "ppo.net_arch=[256, 256]", "run.seed=4"])
    (tmp_path / "run").mkdir()
    save_config(config, tmp_path / "run" / "config.yaml", header="train_ppo.py --seed 4")
    assert (tmp_path / "run" / "config.yaml").read_text().startswith("# train_ppo.py --seed 4\n")
    assert load_run_config("run", runs_dir=tmp_path) == config


def test_runs_before_configs_load_with_old_defaults(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "env_kwargs.json").write_text(json.dumps({"observe_can_eat": False}))
    (tmp_path / "oldest").mkdir()
    old, oldest = load_run_config("old", runs_dir=tmp_path), load_run_config("oldest", runs_dir=tmp_path)
    assert old.env == {"observe_can_eat": False} and oldest.env == {}
    assert old.ppo == PPOConfig() and old.ppo.n_envs * old.ppo.n_steps == 8192


@pytest.mark.parametrize("path", sorted(CONFIGS_DIR.glob("*.yaml")), ids=lambda path: path.name)
def test_every_config_in_configs_loads_and_builds_its_env(path):
    config = load_config(path)
    make_ppo_env(**config.env)
