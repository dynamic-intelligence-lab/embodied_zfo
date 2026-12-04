"""
Sanity checks for training/train_ppo.py. Run with: pytest test_train_ppo.py
"""

import numpy as np
from stable_baselines3.common.env_util import make_vec_env

from training.config import load_config
from training.train_ppo import default_run_name, load_env_kwargs, make_ppo_env
from zfo.metabolism import drive_reward


def test_ppo_reward_is_scaled_drive_reward():
    # the reward PPO receives, through RescaleAction, Monitor and the vec env, is the env's
    # drive_reward / reward_scale, unchanged by any wrapper
    vec_env = make_vec_env(make_ppo_env, n_envs=2, seed=0)
    vec_env.reset()
    rng = np.random.default_rng(0)
    target, n, m, scale = (vec_env.get_attr(name)[0]
                           for name in ["glucose_target", "drive_n", "drive_m", "reward_scale"])
    for _ in range(200):
        glucose_before = np.array(vec_env.get_attr("glucose"))
        actions = rng.uniform(-1.0, 1.0, size=(2, 3))
        _, rewards, _, infos = vec_env.step(actions)
        glucose_after = np.array([info["glucose"] for info in infos])
        expected = drive_reward(glucose_before, glucose_after, target, n, m) / scale
        assert np.allclose(rewards, expected)


def test_default_config_builds_the_env_it_describes():
    env_kwargs = load_config().env
    env = make_ppo_env(**env_kwargs)
    flags = [env_kwargs.get(key, default) for key, default in
             [("observe_can_eat", True), ("observe_wall", False), ("observe_in_reach", True)]]
    # glucose, the observed flags, then proximity, cos, sin (+ in_reach) of the nearest pellet
    assert env.observation_space.shape == (1 + flags[0] + flags[1] + 3 + flags[2],)
    assert env.unwrapped.max_steps == round(env_kwargs["episode_duration"] / env_kwargs["dt"])
    assert env.unwrapped.arena.shape == env_kwargs.get("arena_shape", "rectangle")


def test_config_env_settings_reach_the_env():
    env = make_ppo_env(**load_config(overrides=["env.sensing_range=25", "env.intake_amount=5",
                                                "env.reward_mode=range", "env.glucose_range=[45, 55]",
                                                "env.starvation_penalty=20"]).env).unwrapped
    assert env.sensing_range == 25 and env.intake_amount == 5
    assert env.reward_mode == "range" and tuple(env.glucose_range) == (45, 55) and env.starvation_penalty == 20


def test_old_runs_replay_without_new_env_kwargs():
    # runs saved before glucose_start / observe_wall / dt were recorded get the values they trained with
    env = make_ppo_env(observe_can_eat=False, observe_in_reach=False).unwrapped
    assert tuple(env.glucose_start) == (20.0, 80.0) and not env.observe_wall and env.dt == 0.1
    wall = make_ppo_env(**load_config(overrides=["env.observe_wall=true"]).env)
    assert wall.unwrapped.observe_wall and wall.observation_space.shape == (5,)   # glucose, hit_wall, food


def test_load_env_kwargs_of_missing_run_is_default():
    assert load_env_kwargs("__no_such_run__") == {}


def test_default_run_name():
    assert default_run_name("configs/sense15.yaml", 0) == "sense15"
    assert default_run_name("configs/sense15.yaml", 3) == "sense15_seed3"


def test_evaluate_run_changes_only_env_settings(monkeypatch):
    import pytest
    import training.evaluate_run as evaluate_run
    monkeypatch.setattr(evaluate_run, "load_env_kwargs", lambda name: {"n_food": 15, "sensing_range": 15.0})
    env_kwargs = evaluate_run.eval_env_kwargs("any", ["env.food_regrowth_interval=20", "env.n_food=5"])
    assert env_kwargs == {"n_food": 5, "sensing_range": 15.0, "food_regrowth_interval": 20}
    with pytest.raises(ValueError):
        evaluate_run.eval_env_kwargs("any", ["ppo.n_epochs=3"])        # not an env setting
    with pytest.raises(ValueError):
        evaluate_run.eval_env_kwargs("any", ["env.not_an_arg=1"])      # not a ZebrafishEnv argument


def test_tagged_evals_load_like_eval_npz(tmp_path, monkeypatch):
    import viz.compare_eval as compare_eval
    from training.metrics import save_evals
    (tmp_path / "run").mkdir()
    evals = {"ppo": {"time": np.array([1.0, 2.0])}, "random": {"time": np.array([3.0, 4.0])}}
    save_evals(tmp_path / "run" / "eval.npz", evals)
    save_evals(tmp_path / "run" / "eval_uniform.npz", {"ppo": {"time": np.array([5.0])}, "random": {"time": np.array([6.0])}})
    monkeypatch.setattr(compare_eval, "RUNS_DIR", str(tmp_path))
    assert compare_eval.load_eval("run")["random"]["time"].tolist() == [3.0, 4.0]
    assert compare_eval.load_eval("run:uniform")["ppo"]["time"].tolist() == [5.0]
