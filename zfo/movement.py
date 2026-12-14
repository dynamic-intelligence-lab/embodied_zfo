"""
Agent kinematics in a continuous 2D arena.

Ported from wef's movement.py (first-order dynamics only), with the multi-agent
collision check, size/curriculum multipliers and eating freeze removed.

These are pure functions, like metabolism.py: they take the pose as arguments and
return a new pose instead of mutating an agent object.

Conventions:
 - position is an np.array([x, y]) in arena units (e.g. cm); the arena spans
   [0, width] x [0, height] ; says where the agent is in the arena. A "circle" arena is the disc
   inscribed in that box (center (width / 2, height / 2), diameter width; needs width == height).
   A "torus" arena is the box with periodic edges and no walls: leaving through one edge enters
   through the opposite one, and distances are measured the short way round (displacement)
 - heading is in radians, 0 points along +x, positive turns counterclockwise,
   always wrapped to [-pi, pi] ; says which way the agent is facing
   -- wrapping to [-pi, pi] ensures a consistent representation of the same heading
 - commands are dimensionless: move_cmd in [0, 1] (forward only), turn_cmd in [-1, 1]
 - max_speed and max_turn_rate are physical rates (units/s, rad/s); dt (s) is kept
   explicit rather than pre-multiplied into the rates as wef's cfg.py does
"""

import numpy as np

ARENA_SHAPES = ("rectangle", "circle", "torus")


def wrap_angle(theta):
    """
    Wrap an angle to [-pi, pi] (stable for any input, unlike modulo arithmetic).
    """
    return np.arctan2(np.sin(theta), np.cos(theta))


def propose_pose(position, heading, move_cmd, turn_cmd, max_speed, max_turn_rate, dt):
    """
    First-order dynamics: commands act directly as velocities for one step of length dt.
    Returns (proposed_position, proposed_heading). Walls are not checked here.
    """
    speed = move_cmd * max_speed # forward speed (units/s) ; move_cmd in [0, 1]
    turn_rate = turn_cmd * max_turn_rate # angular speed (rad/s) ; turn_cmd in [-1, 1]
    delta_heading = turn_rate * dt # move that rate per time step
    new_heading = wrap_angle(heading + delta_heading)
    # speed * dt is magnitude of forward movement ; cos + sin relate that to the heading
    proposed_position = position + np.array([np.cos(new_heading), np.sin(new_heading)]) * speed * dt

    return proposed_position, new_heading


def check_arena_shape(arena_size, shape):
    """
    Raises ValueError unless shape is one of ARENA_SHAPES and, for a circle, the arena box is square
    (the circle is inscribed in it, so its diameter is the box's width).
    """
    if shape not in ARENA_SHAPES:
        raise ValueError(f"arena shape must be one of {ARENA_SHAPES}, got {shape!r}")
    if shape == "circle" and arena_size[0] != arena_size[1]:
        raise ValueError(f"a circle arena needs a square size (diameter, diameter), got {tuple(arena_size)}")


def circle_geometry(arena_size):
    """(center, radius) of the circle arena inscribed in the box [0, width] x [0, height]."""
    width, height = arena_size
    return np.array([width / 2.0, height / 2.0]), min(width, height) / 2.0


def displacement(origin, points, period=None):
    """
    Vectors from origin (an (x, y)) to points (an (x, y) or (N, 2) array): points - origin, or, with
    period = (width, height) (a torus arena), the shortest such vector across the periodic edges (each
    component wrapped to [-period / 2, period / 2)). Returns an array of points' shape.
    """
    delta = np.asarray(points, dtype=float) - np.asarray(origin, dtype=float)
    if period is None:
        return delta
    period = np.asarray(period, dtype=float)
    return np.mod(delta + period / 2, period) - period / 2


def enforce_bounds(position, arena_size, body_radius=0.0, shape="rectangle"):
    """
    Clip position so the agent's body stays inside the arena.
    Replaces GridWorld.in_bounds: instead of rejecting the move, the agent slides along the wall.
     - "rectangle": each axis is clipped separately
     - "circle": a position past the wall is pulled radially back onto it (center distance
       radius - body_radius), which keeps the motion along the wall, so the agent slides around it
     - "torus": no walls; a position past an edge is wrapped into the box (x mod width, y mod height),
       so the agent comes out at the opposite edge; body_radius is not used and hit_wall is always False
    Returns (clipped_position, hit_wall).
    """
    if shape == "torus":
        return np.mod(np.asarray(position, dtype=float), np.asarray(arena_size, dtype=float)), False
    if shape == "circle":
        center, radius = circle_geometry(arena_size)
        offset = np.asarray(position, dtype=float) - center
        distance, limit = np.linalg.norm(offset), radius - body_radius
        if distance <= limit:
            return np.array(position, dtype=float), False
        return center + offset * (limit / distance), True
    width, height = arena_size
    clipped = np.array([
        np.clip(position[0], body_radius, width - body_radius),
        np.clip(position[1], body_radius, height - body_radius),
    ], dtype=float)
    hit_wall = not np.array_equal(clipped, position)
    return clipped, hit_wall


def step_pose(position, heading, move_cmd, turn_cmd, max_speed, max_turn_rate, dt,
              arena_size, body_radius=0.0, shape="rectangle"):
    """
    Advance the pose by one step: propose a move from the commands, then enforce walls (arena shape:
    "rectangle", "circle" or "torus" (wraps instead), see enforce_bounds).
    Heading is always updated, even when the wall blocks the position (agent can turn in place).
    Returns (new_position, new_heading, hit_wall).
    """
    proposed_position, new_heading = propose_pose(
        position, heading, move_cmd, turn_cmd, max_speed, max_turn_rate, dt)
    new_position, hit_wall = enforce_bounds(proposed_position, arena_size, body_radius, shape)
    return new_position, new_heading, hit_wall
