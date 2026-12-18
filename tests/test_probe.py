"""
Sanity checks for training/probe.py. Run with: pytest test_probe.py
"""

import math

import numpy as np
from stable_baselines3 import PPO

from training.probe import eat_probability, policy_gaussian, probe_observations
from training.train_ppo import make_ppo_env


def test_probe_observation_matches_env():
    # agent facing +x with one pellet 10 units ahead and 45 degrees to the left
    env = make_ppo_env()
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([50.0, 50.0]), 0.0
    base.arena.food_positions = 50.0 + 10.0 * np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)]])
    expected = base._get_obs()
    probe = probe_observations(env, base.glucose, can_eat=float(base.can_eat()),
                               proximity=1 - 10.0 / base.sensing_range, bearing=math.pi / 4, in_reach=0.0)
    assert probe.shape == (1, 6)
    assert np.allclose(probe[0], expected, atol=1e-6)


def test_probe_drops_hidden_flags():
    # same pellet as above, with both flags left out of the observation
    env = make_ppo_env(observe_can_eat=False, observe_in_reach=False)
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([50.0, 50.0]), 0.0
    base.arena.food_positions = 50.0 + 10.0 * np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)]])
    probe = probe_observations(env, base.glucose, proximity=1 - 10.0 / base.sensing_range, bearing=math.pi / 4)
    assert probe.shape == (1, 4)
    assert np.allclose(probe[0], base._get_obs(), atol=1e-6)


def test_probe_includes_wall_flag():
    # pellet as above, all flags observed plus the wall flag; agent pushed into the right wall
    env = make_ppo_env(observe_wall=True)
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([100.0 - base.body_radius - 0.5, 50.0]), 0.0
    base.arena.food_positions = np.empty((0, 2))
    base.step([1.0, 0.0, 0.0])
    base.position = np.array([50.0, 50.0])                 # move it away; hit_wall stays from the step
    base.arena.food_positions = 50.0 + 10.0 * np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)]])
    probe = probe_observations(env, base.glucose, can_eat=float(base.can_eat()), hit_wall=1.0,
                               proximity=1 - 10.0 / base.sensing_range, bearing=math.pi / 4)
    assert probe.shape == (1, 7)
    assert np.allclose(probe[0], base._get_obs(), atol=1e-6)


def test_probe_includes_position():
    # pellet 10 away at 45 deg, agent off-center; columns [glucose, can_eat, x, y, food...]
    env = make_ppo_env(observe_position=True)
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([30.0, 70.0]), 0.0
    base.arena.food_positions = base.position + 10.0 * np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)]])
    probe = probe_observations(env, base.glucose, can_eat=float(base.can_eat()), x=-0.4, y=0.4,
                               proximity=1 - 10.0 / base.sensing_range, bearing=math.pi / 4)
    assert probe.shape == (1, 8)
    assert np.allclose(probe[0], base._get_obs(), atol=1e-6)


def test_probe_includes_heading():
    # as test_probe_includes_position, agent facing 120 deg; the pellet's bearing is relative to that
    env = make_ppo_env(observe_position=True, observe_heading=True)
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([30.0, 70.0]), math.radians(120)
    angle = base.heading + math.pi / 4
    base.arena.food_positions = base.position + 10.0 * np.array([[math.cos(angle), math.sin(angle)]])
    probe = probe_observations(env, base.glucose, can_eat=float(base.can_eat()), x=-0.4, y=0.4,
                               heading=math.radians(120), proximity=1 - 10.0 / base.sensing_range,
                               bearing=math.pi / 4)
    assert probe.shape == (1, 10)
    assert np.allclose(probe[0], base._get_obs(), atol=1e-6)


def test_probe_drops_glucose_when_hidden():
    # the torus sense10 layout without glucose: [proximity, cos, sin]; the glucose argument is ignored
    env = make_ppo_env(observe_glucose=False, observe_can_eat=False, observe_in_reach=False)
    env.reset(seed=0)
    base = env.unwrapped
    base.position, base.heading = np.array([50.0, 50.0]), 0.0
    base.arena.food_positions = 50.0 + 10.0 * np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)]])
    probe = probe_observations(env, glucose=[10.0, 90.0], proximity=1 - 10.0 / base.sensing_range,
                               bearing=math.pi / 4)
    assert probe.shape == (2, 3)
    assert np.allclose(probe, base._get_obs(), atol=1e-6)


def test_probe_observations_broadcast_a_sweep():
    env = make_ppo_env()
    obs = probe_observations(env, np.linspace(0, 100, 7), proximity=0.5)
    assert obs.shape == (7, 6) and np.allclose(obs[:, 2], 0.5)


def test_policy_mean_is_the_deterministic_action():
    # an untrained model: clip(mean) mapped to physical units is what predict + RescaleAction apply
    env = make_ppo_env()
    model = PPO("MlpPolicy", env, seed=0, device="cpu")
    obs = probe_observations(env, np.linspace(10, 90, 5), proximity=0.6, bearing=0.3)
    mean, std = policy_gaussian(model, env, obs)
    low, high = env.unwrapped.action_space.low, env.unwrapped.action_space.high
    applied = np.array([env.action(model.predict(o, deterministic=True)[0]) for o in obs])
    assert np.allclose(np.clip(mean, low, high), applied, atol=1e-5)
    assert np.allclose(std, (high - low) / 2)          # log_std starts at 0: std 1 in [-1, 1] units


def test_eat_probability():
    assert math.isclose(eat_probability(0.5, 0.2), 0.5)
    assert eat_probability(0.9, 0.1) > 0.99 and eat_probability(0.1, 0.1) < 0.01
