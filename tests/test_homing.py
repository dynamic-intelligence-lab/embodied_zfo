"""
Checks for training/homing.py (release test). Run with: pytest tests/test_homing.py
"""

import math

import numpy as np

from training.homing import (homing_metrics, release_starts, run_releases, sector_centroids, sector_index,
                             true_vs_phantom)

CENTER = np.array([50.0, 50.0])
QUADRANT = (0.0, math.pi / 2)
ENV = {"arena_shape": "circle", "observe_can_eat": False, "observe_in_reach": False, "observe_wall": True,
       "sensing_range": 15.0, "glucose_start": 50.0}


class ConstantModel:
    """Stand-in for a PPO model that ignores its input: the same action (in [-1, 1]) at every step."""

    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)

    def predict(self, obs, deterministic=True):
        return np.tile(self.action, (len(obs), 1)), None

    def set_random_seed(self, seed):
        pass


def test_release_starts_are_symmetric_under_a_quarter_turn():
    positions, headings = release_starts(CENTER)
    assert len(positions) == 3 * 16 * 8
    rotated = CENTER + (positions - CENTER) @ np.array([[0.0, 1.0], [-1.0, 0.0]])   # +90 deg
    turned = np.angle(np.exp(1j * (headings + math.pi / 2)))
    starts = {(round(x, 6), round(y, 6), round(h, 6) % round(2 * math.pi, 6)) for (x, y), h in zip(positions, headings)}
    assert {(round(x, 6), round(y, 6), round(h, 6) % round(2 * math.pi, 6))
            for (x, y), h in zip(rotated, turned)} == starts
    assert np.bincount(sector_index(positions, CENTER, QUADRANT)).tolist() == [96] * 4


def test_sector_index_and_centroids():
    points = CENTER + np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [np.nan, np.nan]])
    assert sector_index(points, CENTER, QUADRANT).tolist() == [0, 1, 2, 3, -1]
    centroids = sector_centroids(CENTER, 50.0, QUADRANT)
    assert np.allclose(np.linalg.norm(centroids - CENTER, axis=1), 4 * 50.0 / (3 * math.pi) * math.sqrt(2))
    assert sector_index(centroids, CENTER, QUADRANT).tolist() == [0, 1, 2, 3]


def test_a_policy_blind_to_position_treats_the_wedge_like_its_phantoms():
    positions, headings = release_starts(CENTER, radii=(30.0,), n_headings=4)
    track = run_releases(ConstantModel([1.0, 0.2, -1.0]), ENV, positions, headings, glucose=80.0, duration=10.0)
    assert not np.isnan(track).any()
    summary = true_vs_phantom(homing_metrics(track, 0.1, CENTER, 50.0, QUADRANT), duration=10.0)
    for true, phantom in summary.values():
        assert math.isclose(true, phantom, rel_tol=1e-6, abs_tol=1e-6)


def test_metrics_of_a_hand_built_track():
    # start in sector 2, enter sector 1 at 0.2 s and the wedge (sector 0) at 0.3 s, then starve
    track = np.array([[[40.0, 40.0], [40.0, 60.0], [45.0, 60.0], [60.0, 60.0], [np.nan, np.nan]]])
    metrics = homing_metrics(track, 0.1, CENTER, 50.0, QUADRANT, early_window=0.2)
    assert metrics["start_sector"].tolist() == [2] and metrics["starved"].tolist() == [1.0]
    assert np.allclose(metrics["entry"], [[0.3, 0.1, 0.0, np.nan]], equal_nan=True)
    assert np.isclose(metrics["exit"][0], 0.1)
    goal = sector_centroids(CENTER, 50.0, QUADRANT)[0] - [40.0, 40.0]
    assert np.isclose(metrics["approach"][0, 0], goal @ [5.0, 20.0] / np.linalg.norm(goal) / 0.2)
    summary = true_vs_phantom(metrics, duration=0.4)
    assert summary["reach"] == (1.0, 0.5) and np.allclose(summary["latency"], (0.3, 0.25))
