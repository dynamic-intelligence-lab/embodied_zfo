"""
Continuous 2D arena: the space the agent moves in, and the food in it.

Simplified port of wef's Arena (arena.py): a fixed-size rectangle (default) or circle with walls, or a
torus (the rectangle with periodic edges instead of walls), and uniformly placed food pellets, with optional regrowth (food_per_regrowth pellets, default 1, every
food_regrowth_interval seconds, placed uniformly, up to max_food), without wef's food patches, drift,
decay or randomized size.
Food-rich wedge (circle only, off by default): food_wedge = (start, end) angles (rad, from the arena
center, counterclockwise from +x) marks a sector that gets its own, faster regrowth clock (one pellet every
wedge_regrowth_interval s, placed uniformly in the wedge); the ordinary regrowth then places its pellets
uniformly in the rest of the arena. max_food = math.inf removes the cap.
Food replaces GridWorld's grid of Cell values: instead of marking cells as FOOD, the arena
keeps an (N, 2) array of pellet positions.

The arena owns what is in the world (geometry, food, drawing). What the agent does to it
(moving, eating) stays in pure functions elsewhere, e.g. movement.py, which takes arena.size and arena.shape.

Intended use at the start of an episode (mirrors GridWorld.reset: agent first, then food):
    arena.reset(seed)
    agent_position = arena.random_position(margin=...)
    arena.spawn_food(avoid=agent_position)
and at every step: arena.regrow_food(dt, avoid=agent_position).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

from zfo.movement import check_arena_shape, circle_geometry, displacement, enforce_bounds


def in_wedge(points, center, wedge):
    """
    Whether each point (an (x, y) or an (N, 2) array) lies in the sector of angles wedge = (start, end)
    (rad, counterclockwise from +x, end > start) seen from center; the radius is not checked. The center
    itself counts as inside. Returns a bool, or an (N,) bool array.
    """
    offset = np.asarray(points, dtype=float) - center
    angle = np.arctan2(offset[..., 1], offset[..., 0])
    start, end = wedge
    return np.mod(angle - start, 2 * np.pi) <= end - start


def check_wedge(wedge, shape):
    """Raise ValueError unless wedge is None or (start, end) with 0 < end - start < 2 pi in a circle arena."""
    if wedge is None:
        return
    if shape != "circle":
        raise ValueError(f"food_wedge needs a circle arena, got shape {shape!r}")
    start, end = wedge
    if not 0 < end - start < 2 * np.pi:
        raise ValueError(f"food_wedge must be (start, end) with 0 < end - start < 2 pi, got {wedge!r}")


class Arena:
    """
    Arena in the box [0, width] x [0, height] (arena units, e.g. cm), holding food pellets.
    shape "rectangle" (default): the whole box; "circle": the disc inscribed in it (square size,
    diameter = width), centered at (width / 2, height / 2); "torus": the whole box with periodic edges
    and no walls (food_wall_margin and random_position's margin are not used, and distances to the
    avoided point are taken the short way across the edges).
    """

    def __init__(self, size=(100.0, 100.0), n_food=20, food_wall_margin=2.0,
                 food_min_distance=10.0, food_regrowth_interval=None, food_per_regrowth=1, max_food=None,
                 shape="rectangle", food_wedge=None, wedge_regrowth_interval=None, seed=None):
        self.size = (float(size[0]), float(size[1]))
        check_arena_shape(self.size, shape)
        check_wedge(food_wedge, shape)
        if (food_wedge is None) != (wedge_regrowth_interval is None):
            raise ValueError("food_wedge and wedge_regrowth_interval must be given together")
        self.shape = shape
        self.n_food = n_food                        # pellets placed by spawn_food (GridWorld's n_food)
        self.food_wall_margin = food_wall_margin    # keep pellets at least this far from every wall
        self.food_min_distance = food_min_distance  # keep pellets at least this far from the avoided point (agent)
        self.food_regrowth_interval = food_regrowth_interval   # s between regrowth ticks (None: no regrowth)
        self.food_per_regrowth = food_per_regrowth  # pellets grown at each tick (a batch)
        self.max_food = n_food if max_food is None else max_food   # no pellet grows while the arena holds this many
        self.time_since_regrowth = 0.0              # s since the last regrowth tick (restarts at reset)
        self.food_wedge = None if food_wedge is None else tuple(float(a) for a in food_wedge)   # (start, end) rad
        self.wedge_regrowth_interval = wedge_regrowth_interval   # s between pellets grown in the wedge
        self.time_since_wedge_regrowth = 0.0        # the wedge's own clock
        self.np_random = np.random.default_rng(seed)
        self.food_positions = np.zeros((0, 2))

    @property
    def width(self):
        return self.size[0]

    @property
    def height(self):
        return self.size[1]

    @property
    def period(self):
        """(width, height) for a torus (the period of its edges), None for an arena with walls."""
        return self.size if self.shape == "torus" else None

    @property
    def max_distance(self):
        """
        The largest distance between two points of the arena: the diagonal, a circle's diameter, or for
        a torus half the diagonal (no point is farther than that the short way round).
        """
        if self.shape == "torus":
            return float(np.hypot(*self.size)) / 2
        return float(np.hypot(*self.size)) if self.shape == "rectangle" else self.width

    @property
    def num_food(self):
        return len(self.food_positions)

    def reset(self, seed=None):
        """
        Reset to an empty arena. Only re-seeds the RNG if a seed is explicitly provided,
        matching GridWorld.reset. Call spawn_food afterwards to place pellets.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.food_positions = np.zeros((0, 2))
        self.time_since_regrowth = 0.0
        self.time_since_wedge_regrowth = 0.0

    def spawn_food(self, avoid=None):
        """
        Place self.n_food pellets uniformly at random, replacing any existing food.
        Every pellet is at least food_wall_margin from each wall and, if avoid (an (x, y) point,
        usually the agent's start) is given, at least food_min_distance from it.
        Sets self.food_positions to an (n_food, 2) array; draws only from self.np_random.
        """
        self.food_positions = self.sample_food_positions(self.n_food, avoid)

    def sample_food_positions(self, n, avoid=None, region=None):
        """
        n pellet positions, uniform over the arena minus food_wall_margin at each wall and, if avoid is
        given, minus a disc of radius food_min_distance around it (rejection sampling). region "wedge" /
        "outside" restricts them to food_wedge / the rest of the arena (None: anywhere). Returns an
        (n, 2) array; draws only from self.np_random, one candidate (x, y) at a time.
        """
        n = int(n)
        positions = np.zeros((0, 2))
        for _ in range(1000 * max(n, 1)):
            if len(positions) >= n:
                return positions
            candidate = self.random_position(margin=self.food_wall_margin, in_wedge=region == "wedge")
            if region == "outside" and in_wedge(candidate, circle_geometry(self.size)[0], self.food_wedge):
                continue
            if avoid is not None and np.linalg.norm(displacement(avoid, candidate, self.period)) < self.food_min_distance:
                continue
            positions = np.vstack([positions, candidate])
        if len(positions) >= n:
            return positions
        raise ValueError(f"could not place {n} pellets: food_min_distance={self.food_min_distance} "
                        f"leaves too little room in arena {self.size} with margin {self.food_wall_margin}")

    def regrow_food(self, dt, avoid=None):
        """
        Advance the regrowth clock by dt seconds: food_per_regrowth pellets grow at every
        food_regrowth_interval since the episode began (t = interval, 2 * interval, ...), placed like
        spawn_food's (uniform, away from the walls and from avoid, usually the agent). Never grows past
        max_food: a batch that does not fit grows only what fits, and the rest is not saved for later.
        With a food_wedge, these pellets go to the rest of the arena, and the wedge's clock then grows one
        pellet in the wedge every wedge_regrowth_interval (after them, under the same cap).
        Returns the number of pellets added. The clock subtracts the interval rather than restarting at 0,
        so ticks fall at the same times for any dt (a step longer than the interval can hold several). With food_regrowth_interval None it does nothing and draws nothing from
        self.np_random, so episodes without regrowth replay exactly as before it existed.
        """
        n_grown = 0
        if self.food_regrowth_interval is not None:
            self.time_since_regrowth, ticks = self._tick(self.time_since_regrowth, dt, self.food_regrowth_interval)
            n_grown += self._grow(ticks * self.food_per_regrowth, avoid,
                                  region=None if self.food_wedge is None else "outside")
        if self.food_wedge is not None:
            self.time_since_wedge_regrowth, ticks = self._tick(self.time_since_wedge_regrowth, dt,
                                                               self.wedge_regrowth_interval)
            n_grown += self._grow(ticks, avoid, region="wedge")
        return n_grown

    @staticmethod
    def _tick(clock, dt, interval):
        """
        Advance a regrowth clock (s since its last tick) by dt: returns (new clock, ticks that fell in dt).
        The clock subtracts the interval rather than restarting at 0, so ticks fall at the same times for any dt.
        """
        clock += dt
        ticks = 0
        while clock >= interval - 1e-9:   # has at least one interval passed? take it off the clock, count a tick
            clock -= interval
            ticks += 1
        return clock, ticks

    def _grow(self, n, avoid, region):
        """
        Add up to n pellets in region (see sample_food_positions), only as many as fit under max_food
        (the rest is not saved for later). Returns the number added; draws nothing when none fit.
        """
        n_new = int(min(n, max(self.max_food - self.num_food, 0)))
        if n_new > 0:
            self.food_positions = np.vstack([self.food_positions, self.sample_food_positions(n_new, avoid, region)])
        return n_new

    def remove_food(self, indices):
        """
        Remove the pellets at the given indices into food_positions (e.g. the ones just eaten).
        Indices refer to the array before removal; duplicates and an empty list are fine.
        """
        self.food_positions = np.delete(self.food_positions, np.asarray(indices, dtype=int), axis=0)

    def clip(self, position, body_radius=0.0):
        """
        Keep a body of radius body_radius inside the walls. Returns (clipped_position, hit_wall).
        """
        return enforce_bounds(position, self.size, body_radius, self.shape)

    def random_position(self, margin=0.0, in_wedge=False):
        """
        Uniformly sample a position at least margin away from every wall (e.g. an agent's start).
        Rectangle: x, then y, uniform. Torus: the same over the whole box (no walls, margin not used). Circle: uniform over the disc of radius radius - margin
        (radius sqrt(u), so the density is uniform in area), angle then radius; with in_wedge, uniform
        over the part of that disc inside food_wedge (angle drawn within it).
        """
        if self.shape == "circle":
            center, radius = circle_geometry(self.size)
            angle = self.np_random.uniform(*(self.food_wedge if in_wedge else (-np.pi, np.pi)))
            distance = (radius - margin) * np.sqrt(self.np_random.uniform())
            return center + distance * np.array([np.cos(angle), np.sin(angle)])
        if self.shape == "torus":
            margin = 0.0
        return np.array([
            self.np_random.uniform(margin, self.width - margin),
            self.np_random.uniform(margin, self.height - margin),
        ])

    def outline(self, **patch_kwargs):
        """
        The wall as a matplotlib patch (Rectangle or Circle; a torus's box), e.g. to draw it or to clip
        artists to it.
        """
        if self.shape == "circle":
            center, radius = circle_geometry(self.size)
            return plt.Circle(center, radius, **patch_kwargs)
        return plt.Rectangle((0, 0), self.width, self.height, **patch_kwargs)

    def draw(self, ax, edgecolor="#52514e", food_color="#1baf7a"):
        """
        Draw the arena walls (a torus's periodic edges dashed) and the current food on a matplotlib axis,
        and fit the view to them.
        Returns the food artist; to animate eating, call food_artist.set_offsets(arena.food_positions)
        each frame.
        """
        ax.add_patch(self.outline(fill=False, edgecolor=edgecolor, linewidth=1.5,
                                  linestyle="--" if self.shape == "torus" else "-"))
        if self.food_wedge is not None:   # the food-rich sector, shaded under everything else
            center, radius = circle_geometry(self.size)
            ax.add_patch(Wedge(center, radius, *np.degrees(self.food_wedge), facecolor=food_color, alpha=0.08,
                               edgecolor="none", zorder=0))
        food_artist = ax.scatter(self.food_positions[:, 0], self.food_positions[:, 1], s=20,
                                 color=food_color, edgecolor="none", zorder=2)
        pad = 0.03 * max(self.size)
        ax.set_xlim(-pad, self.width + pad)
        ax.set_ylim(-pad, self.height + pad)
        ax.set_aspect("equal")
        return food_artist
