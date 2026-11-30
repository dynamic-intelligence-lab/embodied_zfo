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


def test_default_config_hides_flags_with_attempt_cost():
    env_kwargs = load_config().env
    assert env_kwargs == {"dt": 0.1, "episode_duration": 300.0, "glucose_start": [20.0, 80.0],
                          "intake_amount": 10.0, "food_regrowth_interval": 10.0, "food_per_regrowth": 1,
                          "sensing_range": None, "observe_can_eat": False, "observe_in_reach": False,
                          "observe_wall": False, "eat_attempt_resets_cooldown": True,
                          "eat_press_resets_cooldown": False, "reward_mode": "drive",
                          "glucose_range": [40.0, 60.0], "starvation_penalty": 100.0}
    env = make_ppo_env(**env_kwargs)
    assert env.observation_space.shape == (4,)      # glucose, proximity, cos, sin
    assert env.unwrapped.max_steps == round(300.0 / env.unwrapped.dt)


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
