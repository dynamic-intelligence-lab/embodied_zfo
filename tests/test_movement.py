"""
Sanity checks for movement.py. Run with: pytest test_movement.py
Helpful beyond the visualizations to make sure math is working out appropriately
"""

import math

import numpy as np
import pytest

from zfo.movement import check_arena_shape, displacement, enforce_bounds, propose_pose, step_pose, wrap_angle

ARENA = (100.0, 100.0)
CENTER = np.array([50.0, 50.0])
MAX_SPEED = 10.0     # units/s
MAX_TURN = math.pi   # rad/s
DT = 0.1             # s


def test_wrap_angle():
    assert math.isclose(wrap_angle(3 * math.pi / 2), -math.pi / 2)
    assert math.isclose(wrap_angle(-3 * math.pi / 2), math.pi / 2)
    assert math.isclose(wrap_angle(0.5), 0.5)


def test_idle_does_not_move():
    pos, heading = propose_pose(CENTER, 0.3, 0.0, 0.0, MAX_SPEED, MAX_TURN, DT)
    assert np.allclose(pos, CENTER)
    assert math.isclose(heading, 0.3)


def test_straight_line_along_heading():
    # full forward along +y for one step covers max_speed * dt
    pos, heading = propose_pose(CENTER, math.pi / 2, 1.0, 0.0, MAX_SPEED, MAX_TURN, DT)
    assert np.allclose(pos, CENTER + [0.0, MAX_SPEED * DT])
    assert math.isclose(heading, math.pi / 2)


def test_turn_in_place():
    pos, heading = propose_pose(CENTER, 0.0, 0.0, 1.0, MAX_SPEED, MAX_TURN, DT)
    assert np.allclose(pos, CENTER)
    assert math.isclose(heading, MAX_TURN * DT)


def test_full_circle_returns_near_start():
    # constant move + turn traces a closed polygon approximating a circle
    n_steps = round(2 * math.pi / (MAX_TURN * DT))
    pos, heading = CENTER.copy(), 0.0
    for _ in range(n_steps):
        pos, heading, hit_wall = step_pose(pos, heading, 1.0, 1.0, MAX_SPEED, MAX_TURN, DT, ARENA)
        assert not hit_wall
    assert np.allclose(pos, CENTER, atol=1e-9)


def test_does_not_mutate_input():
    start = CENTER.copy()
    propose_pose(start, 0.0, 1.0, 0.0, MAX_SPEED, MAX_TURN, DT)
    assert np.array_equal(start, CENTER)


def test_wall_clips_and_reports_hit():
    near_wall = np.array([99.5, 50.0])
    pos, heading, hit_wall = step_pose(near_wall, 0.0, 1.0, 0.0, MAX_SPEED, MAX_TURN, DT,
                                       ARENA, body_radius=1.0)
    assert hit_wall
    assert np.allclose(pos, [99.0, 50.0])


def test_enforce_bounds_inside_is_unchanged():
    pos, hit_wall = enforce_bounds(CENTER, ARENA, body_radius=1.0)
    assert not hit_wall
    assert np.allclose(pos, CENTER)


def test_circle_wall_pulls_back_radially_and_reports_hit():
    # circle inscribed in ARENA: center (50, 50), radius 50; a body of radius 1 stays within 49
    outside = np.array([50.0 + 60.0 / math.sqrt(2), 50.0 + 60.0 / math.sqrt(2)])
    pos, hit_wall = enforce_bounds(outside, ARENA, body_radius=1.0, shape="circle")
    assert hit_wall and np.linalg.norm(pos - CENTER) == pytest.approx(49.0)
    assert np.allclose((pos - CENTER) / 49.0, [1 / math.sqrt(2), 1 / math.sqrt(2)])   # same direction
    # a corner of the box is inside the rectangle but outside the circle
    corner = np.array([5.0, 5.0])
    assert not enforce_bounds(corner, ARENA, 1.0)[1] and enforce_bounds(corner, ARENA, 1.0, "circle")[1]
    pos, hit_wall = enforce_bounds(CENTER + [10.0, -20.0], ARENA, 1.0, shape="circle")
    assert not hit_wall and np.allclose(pos, CENTER + [10.0, -20.0])


def test_circle_wall_lets_the_agent_slide_around_it():
    # swimming straight into the wall at an angle: the agent stays on the wall and moves along it
    pos, heading = np.array([50.0, 50.0 + 49.0]), math.radians(30)   # at the top of the wall
    for _ in range(20):
        pos, heading, hit_wall = step_pose(pos, heading, 1.0, 0.0, MAX_SPEED, MAX_TURN, DT, ARENA, 1.0, "circle")
        assert hit_wall and np.linalg.norm(pos - CENTER) == pytest.approx(49.0)
    assert pos[0] > 50.0 + 5.0      # slid clockwise (toward +x) along the wall


def test_check_arena_shape():
    check_arena_shape((100.0, 100.0), "circle")
    with pytest.raises(ValueError):
        check_arena_shape((100.0, 60.0), "circle")     # a circle needs a square box
    with pytest.raises(ValueError):
        check_arena_shape((100.0, 100.0), "hexagon")


def test_torus_wraps_to_the_opposite_edge_without_a_wall_hit():
    pos, hit_wall = enforce_bounds(np.array([101.5, -0.5]), ARENA, body_radius=1.0, shape="torus")
    assert np.allclose(pos, [1.5, 99.5])
    assert not hit_wall
    # swimming +x from just inside the right edge comes out at the left edge
    pos, heading, hit_wall = step_pose(np.array([99.5, 50.0]), 0.0, 1.0, 0.0, MAX_SPEED, MAX_TURN, DT,
                                       ARENA, shape="torus")
    assert np.allclose(pos, [0.5, 50.0])
    assert not hit_wall
    check_arena_shape((100.0, 60.0), "torus")           # any box


def test_displacement_takes_the_short_way_round_a_torus():
    origin = np.array([99.0, 1.0])
    points = np.array([[1.0, 99.0], [50.0, 1.0], [60.0, 1.0]])
    assert np.allclose(displacement(origin, points), points - origin)           # walls: plain differences
    assert np.allclose(displacement(origin, points, ARENA), [[2.0, -2.0], [-49.0, 0.0], [-39.0, 0.0]])
