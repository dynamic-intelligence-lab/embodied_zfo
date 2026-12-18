"""
Sanity checks for env.py. Run with: pytest test_env.py
"""

import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from zfo.env import ZebrafishEnv

IDLE = [0.0, 0.0, 0.0]
EAT = [0.0, 0.0, 1.0]


def env_with_pellet_ahead(**kwargs):
    """
    Agent at the arena center facing +x, one pellet 1 unit straight ahead, no other food.
    """
    env = ZebrafishEnv(seed=0, **kwargs)
    env.reset(seed=0)
    env.position = np.array([50.0, 50.0])
    env.heading = 0.0
    env.arena.food_positions = np.array([[51.0, 50.0]])
    return env


def test_passes_gymnasium_checker():
    for kwargs in [{}, {"obs_mode": "internal"}, {"n_nearest": 3}, {"sensing_range": 20.0},
                   {"observe_can_eat": False, "observe_in_reach": False, "n_nearest": 2},
                   {"observe_wall": True}, {"observe_wall": True, "obs_mode": "internal"},
                   {"observe_position": True}, {"observe_position": True, "arena_shape": "circle"},
                   {"observe_position": True, "observe_heading": True}, {"observe_heading": True},
                   {"observe_glucose": False}, {"observe_glucose": False, "arena_shape": "torus"},
                   {"observe_glucose": False, "obs_mode": "internal"}]:
        check_env(ZebrafishEnv(**kwargs), skip_render_check=True)


def test_observation_layout():
    env = env_with_pellet_ahead()
    obs = env._get_obs()
    assert obs.shape == (6,) and env.observation_space.contains(obs)
    glucose, can_eat, proximity, cos_b, sin_b, in_reach = obs
    assert math.isclose(glucose, env.glucose_target / env.glucose_max)
    assert can_eat == 1.0 and in_reach == 1.0
    assert math.isclose(proximity, 1 - 1 / math.hypot(100.0, 100.0), rel_tol=1e-6)
    assert math.isclose(cos_b, 1.0) and abs(sin_b) < 1e-6


def test_observation_after_eating_last_pellet_senses_nothing():
    env = env_with_pellet_ahead()
    obs = env.step(EAT)[0]
    assert obs[1] == 0.0                   # cooling down
    assert not obs[2:].any()               # no food left -> nothing detected


def test_hidden_flags_are_dropped_from_observation():
    full = env_with_pellet_ahead()._get_obs()   # [glucose, can_eat, proximity, cos, sin, in_reach]
    for kwargs, kept in [({"observe_can_eat": False}, [0, 2, 3, 4, 5]),
                         ({"observe_in_reach": False}, [0, 1, 2, 3, 4]),
                         ({"observe_can_eat": False, "observe_in_reach": False}, [0, 2, 3, 4])]:
        env = env_with_pellet_ahead(**kwargs)
        obs = env._get_obs()
        assert env.observation_space.contains(obs)
        assert np.array_equal(obs, full[kept])


def test_wall_flag_follows_the_last_move():
    # agent 0.5 from the right wall facing it; its column follows glucose and can_eat
    env = env_with_pellet_ahead(observe_wall=True)
    obs = env._get_obs()
    assert obs.shape == (7,) and obs[2] == 0.0
    assert np.array_equal(np.delete(obs, 2), env_with_pellet_ahead()._get_obs())
    env.arena.food_positions = np.empty((0, 2))
    env.position = np.array([100.0 - env.body_radius - 0.5, 50.0])
    obs, _, _, _, info = env.step([1.0, 0.0, 0.0])         # swims into the wall
    assert info["hit_wall"] and obs[2] == 1.0 and env.observation_space.contains(obs)
    assert env.step(IDLE)[0][2] == 0.0                      # still at the wall, but not pushing
    env.step([1.0, 0.0, 0.0])
    assert env.reset(seed=0)[0][2] == 0.0                   # cleared on reset


def test_wall_flag_is_off_by_default():
    env = ZebrafishEnv()
    env.reset(seed=0)
    env.position, env.heading = np.array([100.0 - env.body_radius - 0.5, 50.0]), 0.0
    obs, _, _, _, info = env.step([1.0, 0.0, 0.0])
    assert info["hit_wall"] and obs.shape == (6,)


def test_position_input_is_scaled_about_the_center_and_follows_the_agent():
    # columns [glucose, can_eat, hit_wall, x, y, food...]; the rest of the observation is unchanged
    env = env_with_pellet_ahead(observe_wall=True, observe_position=True)
    obs = env._get_obs()
    assert obs.shape == (9,) and env.observation_space.contains(obs)
    assert np.allclose(obs[3:5], 0.0)                       # at the center
    assert np.array_equal(np.delete(obs, [3, 4]), env_with_pellet_ahead(observe_wall=True)._get_obs())
    env.arena.food_positions = np.empty((0, 2))
    env.position = np.array([75.0, 10.0])
    assert np.allclose(env._get_obs()[3:5], [0.5, -0.8])
    obs = env.step([1.0, 0.0, 0.0])[0]                       # 1 unit in +x over dt = 0.1
    assert np.allclose(obs[3:5], [0.52, -0.8])
    assert not ZebrafishEnv().observe_position              # off by default


def test_position_input_stays_in_the_unit_disc_in_the_circle_arena():
    env = ZebrafishEnv(arena_shape="circle", observe_can_eat=False, observe_position=True, seed=0)
    env.reset(seed=1)
    for _ in range(600):                                     # swims to the wall and slides along it
        obs, _, terminated, truncated, info = env.step([1.0, 0.3, 0.0])
        assert np.allclose(obs[1:3], (info["position"] - 50.0) / 50.0, atol=1e-6)
        assert np.linalg.norm(obs[1:3]) <= 1.0
        if terminated or truncated:
            break


def test_heading_input_is_the_world_frame_heading_after_position():
    # columns [glucose, can_eat, x, y, cos, sin, food...]; turning changes it, the food columns are unchanged
    env = env_with_pellet_ahead(observe_position=True, observe_heading=True)
    obs = env._get_obs()
    assert obs.shape == (10,) and env.observation_space.contains(obs)
    assert np.allclose(obs[4:6], [1.0, 0.0])                # facing +x
    assert np.array_equal(np.delete(obs, [4, 5]), env_with_pellet_ahead(observe_position=True)._get_obs())
    env.arena.food_positions = np.empty((0, 2))
    env.heading = 3 * math.pi / 4
    assert np.allclose(env._get_obs()[4:6], [-math.sqrt(0.5), math.sqrt(0.5)])
    obs = env.step([0.0, -1.0, 0.0])[0]                      # turns right by pi * dt
    assert np.allclose(obs[4:6], [math.cos(0.65 * math.pi), math.sin(0.65 * math.pi)], atol=1e-6)
    assert not ZebrafishEnv().observe_heading               # off by default


def test_hidden_glucose_is_dropped_and_nothing_else_changes():
    env = env_with_pellet_ahead(observe_glucose=False)
    obs = env._get_obs()
    assert obs.shape == (5,) and env.observation_space.contains(obs)
    assert np.array_equal(obs, env_with_pellet_ahead()._get_obs()[1:])
    env.glucose = 5.0                                       # glucose no longer reaches the observation
    assert np.array_equal(env._get_obs(), obs)
    assert ZebrafishEnv().observe_glucose                   # observed by default
    with pytest.raises(ValueError):                         # internal mode with nothing internal: empty
        ZebrafishEnv(obs_mode="internal", observe_glucose=False, observe_can_eat=False)


def test_hidden_in_reach_is_dropped_for_every_sensed_pellet():
    env = ZebrafishEnv(n_nearest=3, observe_in_reach=False)
    assert env.reset(seed=0)[0].shape == (2 + 3 * 3,)


def test_internal_obs_mode_is_blind():
    env = ZebrafishEnv(obs_mode="internal")
    assert env.reset(seed=0)[0].shape == (2,)


def test_reset_is_reproducible():
    a, b = ZebrafishEnv(), ZebrafishEnv()
    a.reset(seed=3)
    b.reset(seed=3)
    assert np.array_equal(a.position, b.position) and a.heading == b.heading
    assert np.array_equal(a.arena.food_positions, b.arena.food_positions)


def test_reset_state():
    env = ZebrafishEnv()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["glucose"] == env.glucose_target and info["food_left"] == 20 and info["total_eaten"] == 0
    assert env.can_eat()


def test_idle_step_decays_glucose_and_is_penalized_at_target():
    env = ZebrafishEnv()
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(IDLE)
    assert info["glucose"] < env.glucose_target
    assert reward < 0                      # drifted away from the target
    assert not terminated and not truncated


def test_actions_are_clipped():
    env = ZebrafishEnv()
    env.reset(seed=0)
    start = env.position.copy()
    env.step([5.0, 0.0, 0.0])              # move_cmd clipped to 1
    assert math.isclose(np.linalg.norm(env.position - start), env.max_speed * env.dt)


def test_info_reports_applied_action():
    env = ZebrafishEnv()
    env.reset(seed=0)
    info = env.step([5.0, -0.3, 0.7])[4]
    assert np.allclose(info["action"], [1.0, -0.3, 0.7])   # move_cmd clipped to 1


def test_eat_with_pellet_in_mouth():
    env = env_with_pellet_ahead()
    _, reward, _, _, info = env.step(EAT)
    assert info["n_eaten"] == 1 and info["total_eaten"] == 1 and info["food_left"] == 0
    assert info["glucose"] > env.glucose_target
    assert not env.can_eat()


def test_info_reports_eat_conditions_before_eating():
    env = env_with_pellet_ahead()
    env.arena.food_positions = np.array([[51.0, 50.0], [51.5, 50.0]])
    info = env.step(EAT)[4]
    assert info["eat_ready"] and info["food_in_reach"] and info["n_eaten"] == 1
    info = env.step(EAT)[4]                # second pellet still in reach, but cooling down
    assert not info["eat_ready"] and info["food_in_reach"] and info["n_eaten"] == 0


def test_failed_eat_keeps_cooldown_by_default():
    env = env_with_pellet_ahead()
    env.heading = math.pi                  # pellet behind: the press fails
    env.step(EAT)
    assert env.can_eat()


def test_failed_eat_restarts_cooldown_when_enabled():
    env = env_with_pellet_ahead(eat_attempt_resets_cooldown=True)
    env.heading = math.pi                  # pellet behind: the press fails
    env.step(EAT)
    assert not env.can_eat()
    env.heading, env.position = 0.0, np.array([50.0, 50.0])   # pellet back in the mouth
    info = env.step(EAT)[4]
    assert not info["eat_ready"] and info["n_eaten"] == 0     # still cooling down from the failed press


def test_held_eat_strikes_once_per_cooldown_when_enabled():
    # presses during the cooldown cost nothing: holding EAT with no food in reach restarts the
    # cooldown once per eat_cooldown, so the ready flag comes back every eat_cooldown / dt steps
    env = env_with_pellet_ahead(eat_attempt_resets_cooldown=True)
    env.arena.food_positions = np.zeros((0, 2))
    ready = [env.step([0.0, 0.0, 1.0])[4]["eat_ready"] for _ in range(20)]
    period = round(env.eat_cooldown / env.dt)
    assert ready == [i % period == 0 for i in range(20)]


def test_press_during_cooldown_restarts_it_when_enabled():
    env = env_with_pellet_ahead(eat_press_resets_cooldown=True)
    env.heading = math.pi                  # pellet behind: the first press fails and restarts the cooldown
    env.step(EAT)
    env.step(IDLE)                         # 0.2 s since the failed press
    env.step(EAT)                          # pressed during the cooldown: restarts it
    for _ in range(round(env.eat_cooldown / env.dt) - 2):
        env.step(IDLE)
    assert not env.can_eat()               # 0.6 s since the first press, but only 0.4 s since the second
    env.step(IDLE)
    assert env.can_eat()


def test_held_eat_strikes_only_once_when_presses_restart_cooldown():
    env = env_with_pellet_ahead(eat_press_resets_cooldown=True)
    env.arena.food_positions = np.zeros((0, 2))
    ready = [env.step(EAT)[4]["eat_ready"] for _ in range(20)]
    assert ready == [True] + [False] * 19


def test_tap_after_release_eats_when_presses_restart_cooldown():
    env = env_with_pellet_ahead(eat_press_resets_cooldown=True)
    env.heading = math.pi                  # held EAT with the pellet behind
    for _ in range(5):
        env.step(EAT)
    env.heading = 0.0
    for _ in range(round(env.eat_cooldown / env.dt)):
        env.step(IDLE)                     # release for one cooldown
    env.position = np.array([50.0, 50.0])
    assert env.step(EAT)[4]["n_eaten"] == 1


def test_eaten_food_regrows_at_the_next_interval():
    env = env_with_pellet_ahead(food_regrowth_interval=10.0, max_food=1)
    infos = [env.step(EAT)[4]]             # eats the only pellet at t = 0
    infos += [env.step(IDLE)[4] for _ in range(149)]
    grown_at = [info["time"] for info in infos if info["n_grown"]]
    assert infos[0]["n_eaten"] == 1
    assert np.allclose(grown_at, [10.0])   # the 10 s tick refills it; by 15 s the arena is full again
    assert env.arena.num_food == 1


def test_no_regrowth_by_default():
    env = env_with_pellet_ahead()
    env.step(EAT)
    assert all(env.step(IDLE)[4]["n_grown"] == 0 for _ in range(50))
    assert env.arena.num_food == 0


def test_info_food_in_reach_follows_mouth_cone():
    env = env_with_pellet_ahead()
    env.heading = math.pi                  # pellet now behind
    info = env.step(IDLE)[4]
    assert info["eat_ready"] and not info["food_in_reach"]


def test_eat_cmd_below_threshold_does_not_eat():
    env = env_with_pellet_ahead()
    _, _, _, _, info = env.step([0.0, 0.0, 0.4])
    assert info["n_eaten"] == 0 and info["food_left"] == 1


def test_pellet_behind_cannot_be_eaten():
    env = env_with_pellet_ahead()
    env.heading = math.pi                  # now facing away from the pellet
    _, _, _, _, info = env.step(EAT)
    assert info["n_eaten"] == 0 and info["food_left"] == 1


def test_cooldown_blocks_then_allows_eating():
    env = env_with_pellet_ahead(eat_cooldown=0.5)
    env.arena.food_positions = np.array([[51.0, 50.0], [51.5, 50.0]])
    assert env.step(EAT)[4]["n_eaten"] == 1
    for _ in range(4):                     # 0.4 s later: still cooling down
        assert env.step(EAT)[4]["n_eaten"] == 0
    assert env.step(EAT)[4]["n_eaten"] == 1  # 0.5 s after the first eat


def test_cooldown_is_in_seconds_not_steps():
    # the same 0.5 s cooldown takes twice as many steps at half the dt
    for dt, steps_blocked in [(0.1, 4), (0.05, 9)]:
        env = env_with_pellet_ahead(dt=dt, eat_cooldown=0.5)
        env.arena.food_positions = np.array([[51.0, 50.0], [51.5, 50.0]])
        env.step(EAT)
        blocked = 0
        while env.step(EAT)[4]["n_eaten"] == 0:
            blocked += 1
        assert blocked == steps_blocked


def test_glucose_start_range_is_sampled_and_reproducible():
    env = ZebrafishEnv(glucose_start=(20.0, 80.0))
    starts = [env.reset(seed=i)[1]["glucose"] for i in range(20)]
    assert all(20.0 <= g <= 80.0 for g in starts) and len(set(starts)) == 20
    assert env.reset(seed=3)[1]["glucose"] == starts[3]


def test_glucose_start_range_does_not_change_positions():
    fixed, ranged = ZebrafishEnv(), ZebrafishEnv(glucose_start=(20.0, 80.0))
    fixed.reset(seed=5)
    ranged.reset(seed=5)
    assert np.array_equal(fixed.position, ranged.position)
    assert np.array_equal(fixed.arena.food_positions, ranged.arena.food_positions)


def test_reward_scale_divides_reward():
    rewards = []
    for scale in (1.0, 10.0):
        env = env_with_pellet_ahead(reward_scale=scale)
        env.glucose = 30.0
        rewards.append(env.step(EAT)[1])
    assert math.isclose(rewards[1], rewards[0] / 10.0)


def test_default_reward_scale_is_positive():
    scale = ZebrafishEnv().reward_scale
    assert np.isfinite(scale) and scale > 0


def test_range_reward_inside_and_outside_the_range():
    env = ZebrafishEnv(reward_mode="range", glucose_range=(40.0, 60.0), dt=0.1)
    env.reset(seed=0)                      # starts at the target, inside the range
    assert env.reward_scale == 1.0
    assert math.isclose(env.step(IDLE)[1], 0.1)    # 1 per second inside the range
    env.glucose = 30.0
    assert env.step(IDLE)[1] == 0.0                 # below the range


def test_range_reward_penalizes_starvation():
    env = ZebrafishEnv(reward_mode="range", starvation_penalty=50.0)
    env.reset(seed=0)
    env.glucose = 1.0
    _, reward, terminated, _, _ = env.step(IDLE)
    assert terminated and reward == -50.0


def test_invalid_reward_settings_raise():
    for kwargs in [{"reward_mode": "points"}, {"reward_mode": "range", "glucose_range": (60.0, 40.0)}]:
        try:
            ZebrafishEnv(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"no error for {kwargs}")


def test_starvation_terminates():
    env = ZebrafishEnv()
    env.reset(seed=0)
    env.glucose = 1.0                      # just above the threshold; one idle step pushes it below
    _, _, terminated, truncated, info = env.step(IDLE)
    assert terminated and not truncated and info["end_reason"] == "starved"


def test_time_limit_truncates():
    env = ZebrafishEnv(episode_duration=1.0, dt=0.1)
    env.reset(seed=0)
    for _ in range(9):
        assert not env.step(IDLE)[3]
    _, _, terminated, truncated, info = env.step(IDLE)
    assert truncated and not terminated and info["end_reason"] == "time limit"


def test_circle_arena_keeps_the_agent_inside_and_flags_the_wall():
    env = ZebrafishEnv(arena_shape="circle", observe_can_eat=False, observe_wall=True, seed=0)
    check_env(env, skip_render_check=True)
    env.reset(seed=1)
    assert env.sensing_range == 100.0                          # default: the diameter
    center, hits = np.array([50.0, 50.0]), []
    for _ in range(600):                                       # swim straight: it reaches the wall and slides
        obs, _, terminated, truncated, info = env.step([1.0, 0.0, 0.0])
        assert np.linalg.norm(info["position"] - center) <= 50.0 - env.body_radius + 1e-9
        hits.append(info["hit_wall"])
        assert obs[1] == float(info["hit_wall"])               # [glucose, hit_wall, food...]
        if terminated or truncated:
            break
    assert any(hits)


def test_food_wedge_grows_pellets_in_the_wedge_without_a_cap():
    from zfo.arena import in_wedge
    env = ZebrafishEnv(arena_shape="circle", n_food=0, food_wedge=(0.0, math.pi / 2), wedge_regrowth_interval=1.0,
                       max_food=math.inf, glucose_start=100.0, seed=0)
    env.reset(seed=0)
    for _ in range(round(30.0 / env.dt)):
        env.step(np.zeros(3))              # idle: 30 s, nothing eaten
    assert env.arena.num_food == 30
    assert in_wedge(env.arena.food_positions, np.array([50.0, 50.0]), (0.0, math.pi / 2)).all()


def test_reset_options_set_the_start():
    env = ZebrafishEnv(glucose_start=(20.0, 80.0))
    _, info = env.reset(seed=4, options={"position": (30.0, 40.0), "heading": 3 * math.pi, "glucose": 33.0})
    assert np.array_equal(info["position"], [30.0, 40.0]) and info["glucose"] == 33.0
    assert math.isclose(abs(info["heading"]), math.pi)              # wrapped
    assert np.linalg.norm(env.arena.food_positions - [30.0, 40.0], axis=1).min() >= env.arena.food_min_distance


def test_reset_heading_and_glucose_options_do_not_change_the_arena():
    plain, placed = ZebrafishEnv(glucose_start=(20.0, 80.0)), ZebrafishEnv(glucose_start=(20.0, 80.0))
    plain.reset(seed=4)
    placed.reset(seed=4, options={"heading": 1.0, "glucose": 33.0})
    assert np.array_equal(plain.position, placed.position)
    assert np.array_equal(plain.arena.food_positions, placed.arena.food_positions)


def test_torus_arena_wraps_the_agent_and_eats_across_the_edge():
    env = ZebrafishEnv(arena_shape="torus", observe_wall=True, observe_can_eat=False, seed=0)
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    assert np.isclose(env.sensing_range, np.hypot(50.0, 50.0))  # default: half the diagonal, sees everything
    env.position, env.heading = np.array([99.5, 50.0]), 0.0
    env.arena.food_positions = np.array([[0.5, 50.0]])         # 1 unit ahead across the right edge
    obs, *_ = env.step(EAT)
    assert env.total_eaten == 1
    # swimming straight never touches a wall: it comes out at the opposite edge
    env.arena.food_positions = np.zeros((0, 2))
    xs = []
    for _ in range(150):                                       # 150 units at full speed: crosses the box
        obs, _, terminated, truncated, info = env.step([1.0, 0.0, 0.0])
        assert not info["hit_wall"] and obs[1] == 0.0          # [glucose, hit_wall, food...]
        assert 0.0 <= info["position"][0] <= 100.0 and np.isclose(info["position"][1], 50.0)
        xs.append(info["position"][0])
        if terminated or truncated:
            break
    assert np.any(np.diff(xs) < -50.0)                         # wrapped at least once
