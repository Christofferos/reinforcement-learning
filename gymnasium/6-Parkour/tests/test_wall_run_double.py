"""The double wall run (2026-11-29, the user): its module (``terrain.parkour.mod_wall_run_double``), a
separate module from the single wall run, which stays as it was; its two walls' waypoint rules
(``TerrainSpec.waypoint_wall_face``, ``waypoint_wall_drop``), its stage sets
(``climb_starts.WALL_RUN_DOUBLE_A``, ``WALL_RUN_DOUBLE_B``) and the WallRunDouble task."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import STAGE_SETS, WALL_RUN, WALL_RUN_DOUBLE_A, WALL_RUN_DOUBLE_B  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain import parkour  # noqa: E402
from g1_parkour.terrain.parkour import (DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, WALL_RUN_HEIGHT, Cursor,  # noqa: E402
                                        mod_wall_run, mod_wall_run_double)


@pytest.fixture
def wall_side(monkeypatch):
    """Pins the first wall's side (``parkour.WALL_RUN_SIDE``) for one test: 1 left, -1 right."""
    def pin(side: int) -> int:
        monkeypatch.setattr(parkour, "WALL_RUN_SIDE", side)
        return side
    return pin


def _parts(out) -> tuple:
    """The run-up, the landing, wall A and wall B of a double wall run's output."""
    boxes = {box.name: box for box in out.boxes}
    return (next(b for n, b in boxes.items() if n.startswith("wall_run_double_run_")),
            next(b for n, b in boxes.items() if n.startswith("wall_run_double_land_")),
            next(b for n, b in boxes.items() if n.startswith("wall_run_wall_") and n.endswith("a")),
            next(b for n, b in boxes.items() if n.startswith("wall_run_wall_") and n.endswith("b")))


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("d, pit, overlap, b_drop", [(0.0, 2.4, 1.5, 0.3), (1.0, 3.4, 1.0, 0.2)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_staggered_walls_face_each_other_across_a_pit_down_to_a_lower_landing(d, pit, overlap, b_drop, seed,
                                                                                  side, wall_side):
    """A 2.4 m pit at d = 0, 3.4 m at d = 1, a corridor 1.2 m wide give or take 0.1 m at both (the
    user, 2026-11-29); the walls staggered, overlapping 1.5 m and 1.0 m along the run; the landing
    0.2 m lower."""
    wall_side(side)
    out = mod_wall_run_double(np.random.default_rng(seed), d, Cursor())
    corridor = abs(out.wall_rules[1][0] - out.wall_rules[2][0])
    assert 1.1 <= corridor <= 1.3
    run, land, wall_a, wall_b = _parts(out)
    edge, far = run.pos[0] + run.size[0], land.pos[0] - land.size[0]
    assert far - edge == pytest.approx(pit)
    assert land.pos[2] + land.size[2] == pytest.approx(run.pos[2] + run.size[2] - 0.2)  # descending, slightly
    face_a = wall_a.pos[1] - side * wall_a.size[1]
    face_b = wall_b.pos[1] + side * wall_b.size[1]
    assert face_a == pytest.approx(side * corridor / 2.0) and face_b == pytest.approx(-side * corridor / 2.0)
    a0, a1 = wall_a.pos[0] - wall_a.size[0], wall_a.pos[0] + wall_a.size[0]
    b0, b1 = wall_b.pos[0] - wall_b.size[0], wall_b.pos[0] + wall_b.size[0]
    assert a0 == pytest.approx(edge - 1.5) and b1 == pytest.approx(far + 1.0)  # as the single wall's ends
    assert edge < b0 < a1 < far and a1 - b0 == pytest.approx(overlap)  # staggered, overlapping
    assert wall_a.pos[2] + wall_a.size[2] == pytest.approx(WALL_RUN_HEIGHT)
    assert wall_b.pos[2] + wall_b.size[2] == pytest.approx(WALL_RUN_HEIGHT - 0.2)  # its landing's level
    near, on_a, on_b, landing, end = out.waypoints
    assert near[0] < edge < on_a[0] < on_b[0] < far < landing[0] < end[0]
    assert side * on_a[1] > 0.0 > side * on_b[1]  # each by its own wall
    assert out.on_wall == (1, 2)
    assert out.wall_rules == {1: (pytest.approx(face_a), 0.0, pytest.approx(far)),
                              2: (pytest.approx(face_b), pytest.approx(b_drop), pytest.approx(far))}  # over the pit only
    actor_a, actor_b = out.actors
    assert actor_a.mirror == (side < 0) and actor_b.mirror == (side > 0)  # B's poses on the other side
    assert actor_a.y == pytest.approx(face_a) and actor_b.y == pytest.approx(face_b)
    assert actor_b.top_z == pytest.approx(land.pos[2] + land.size[2]) and actor_b.pit == pytest.approx(far - actor_b.riser_x)
    assert actor_a.waypoint_xs == (near[0], on_a[0]) and actor_b.waypoint_xs == (on_b[0], landing[0], end[0])
    assert on_b[0] == pytest.approx((actor_b.riser_x + far) / 2.0)  # over the middle of B's pit, ahead of its plant


def test_the_corridor_is_1_2_metres_give_or_take_a_tenth_at_every_level():
    """Drawn per module, the same spread at every level: the policy reads the walls, not one width."""
    for d in (0.0, 1.0):
        widths = [abs(np.subtract(*(rule[0] for rule in mod_wall_run_double(np.random.default_rng(seed), d, Cursor())
                                    .wall_rules.values()))) for seed in range(200)]
        assert 1.1 <= min(widths) < 1.12 and 1.28 < max(widths) <= 1.3 and np.mean(widths) == pytest.approx(1.2, abs=0.01)


def test_the_single_wall_run_is_left_as_it_was():
    """The double wall run is a module of its own (the user, 2026-11-29): the single wall run keeps its
    one wall, any face counting from the take-off platform, and both stay out of Procedural's mix."""
    out = mod_wall_run(np.random.default_rng(0), 0.5, Cursor())
    assert out.on_wall == (1,) and out.wall_rules == {}  # no face, drop or end: as before
    assert sum(box.name.startswith("wall_run_wall_") for box in out.boxes) == 1
    assert {"wall_run", "wall_run_double"} <= set(EXPERIMENTAL_SKILLS)
    assert not {"wall_run", "wall_run_double"} & set(DEFAULT_SKILLS)
    assert STAGE_SETS["wall_run"] is WALL_RUN
    env = ParkourEnv(tasks.TASKS["WallRun"]())
    try:
        env.reset(seed=0)
        assert np.all(np.isnan(env.terrain.waypoint_wall_face)) and not np.any(env.terrain.waypoint_wall_drop)
        assert np.all(np.isinf(env.terrain.waypoint_wall_end))
        assert env.cfg.events.stage_sets == ("wall_run",)
    finally:
        env.close()


def test_its_stages_are_the_single_wall_runs_split_at_the_plant():
    """Wall A runs the single wall run's run-up to its plant, as made; wall B its plant to the landing
    under names of its own, so each wall's plants are kept and logged apart."""
    assert WALL_RUN_DOUBLE_A.order == ("wall_last_stride", "wall_takeoff", "wall_plant")
    assert set(WALL_RUN_DOUBLE_A.stages) == {"wall_run_up", "wall_last_stride", "wall_takeoff", "wall_plant"}
    assert WALL_RUN_DOUBLE_A.arrivals == WALL_RUN.arrivals and WALL_RUN_DOUBLE_A.focus == WALL_RUN.focus
    assert WALL_RUN_DOUBLE_B.order == ("wall_b_plant", "wall_b_stride", "wall_b_cross", "wall_b_push", "wall_b_land")
    assert WALL_RUN_DOUBLE_B.stages["wall_b_plant"] is WALL_RUN.stages["wall_plant"]
    assert WALL_RUN_DOUBLE_B.run_in == "wall_b_plant" and WALL_RUN_DOUBLE_B.arrivals == {"wall_b_plant": "plant"}
    assert WALL_RUN_DOUBLE_A.skill == WALL_RUN_DOUBLE_B.skill == "wall_run_double"


def _double_env(d: float) -> ParkourEnv:
    cfg = tasks.TASKS["WallRunDouble"]()
    cfg.terrain.curriculum = False
    cfg.terrain.skill_difficulty = {"wall_run_double": d}
    cfg.events = type(cfg.events)(**{**cfg.events.__dict__, "reset_noise_scale": 0.0})
    return ParkourEnv(cfg)


def test_the_task_draws_the_double_wall_run_at_4_to_6_metres_a_second():
    """From wall_run_double_0.0.2 (the user, 2026-12-14): one speed per module from 4-6 m/s, each
    waypoint within 10% of it, no speed levels; Procedural keeps its 4.5-5 m/s level."""
    cfg = tasks.wall_run_double_cfg()
    assert cfg.course_speed_range == tasks.WALL_RUN_DOUBLE_SPEED_RANGE == (4.0, 6.0)
    assert not cfg.skill_speed_curriculum and cfg.course_speed_jitter == 0.1
    assert tasks.TASKS["Procedural"]().skill_speed_floors["wall_run_double"] == 4.5
    env = _double_env(0.0)
    try:
        for seed in range(10):
            env.reset(seed=seed)
            assert env.terrain.modules[1] == "wall_run_double" and len(env.terrain.modules) == 2
            assert env.cfg.events.stage_sets == ("wall_run_double_a", "wall_run_double_b")
            assert 4.0 <= env._module_speed("wall_run_double") == env._course_speeds[1] <= 6.0
            speeds = env._waypoint_speeds
            assert np.all((speeds >= 4.0) & (speeds <= 6.0)), speeds
            assert speeds.max() / speeds.min() <= 1.1 / 0.9 + 1e-9, speeds
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_each_wall_waypoint_counts_a_foot_on_its_own_wall_alone(side, wall_side):
    """Wall B's waypoint counts a foot on B (its plant pose, the root 1.27 m over the run-up: under
    the 1.35 a plant on A needs, over B's lowered rule), never one on A, by its face alone too."""
    wall_side(side)
    env = _double_env(0.5)
    try:
        env.reset(seed=1)
        a, b = (int(i) for i in np.flatnonzero(env.terrain.waypoint_on_wall))
        env.reset(seed=1, options={"climb_stage": "wall_b_plant"})
        assert env._target_index == b and env._foot_on_wall()
        assert env.root_pos[2] - env._waypoints[a - 1][2] < env.WALL_ROOT_OVER  # under A's rule
        env.terrain.waypoint_wall_drop[b] = 0.0
        assert not env._foot_on_wall()  # B's rule lowered, not A's
        env.reset(seed=2, options={"climb_stage": "wall_plant"})
        assert env._target_index == a and env._foot_on_wall()  # a foot on A counts A
        env._target_index = b
        assert not env._foot_on_wall()  # but not B
        # By B's face alone, as in Procedural, whose courses stage no wall (no riser to be past):
        env._staged_for = lambda index: None
        assert not env._foot_on_wall()
        env.terrain.waypoint_wall_face[b] = np.nan  # any face, as the single wall run's
        assert env._foot_on_wall()
    finally:
        env.close()


def test_a_foot_on_wall_b_counts_only_over_the_pit(wall_side):
    """Wall B runs on over the landing; a kick at it from there, past the pit's end, does not count
    (the user, 2026-11-29). Its plant pose's foot, over the pit, does."""
    wall_side(1)
    env = _double_env(0.0)
    try:
        env.reset(seed=1, options={"climb_stage": "wall_b_plant"})
        b = int(np.flatnonzero(env.terrain.waypoint_on_wall)[1])
        land = next(box for box in env.terrain.boxes if box.name.startswith("wall_run_double_land"))
        assert env.terrain.waypoint_wall_end[b] == pytest.approx(land.pos[0] - land.size[0])
        assert env._target_index == b and env._foot_on_wall()
        feet = [env.data.contact[i].pos[0] for i in range(env.data.ncon)]
        env.terrain.waypoint_wall_end[b] = min(feet) - 0.01  # as if every contact were past the pit
        assert not env._foot_on_wall()
    finally:
        env.close()


def test_each_walls_plant_is_kept_as_its_own_arrival(wall_side):
    """A plant on A keeps the robot's state as a ``wall_plant`` arrival (A's stage set), the plant on B
    in the same episode as a ``wall_b_plant`` one (B's), each once."""
    wall_side(1)
    env = _double_env(0.5)
    try:
        env.cfg.terrain.curriculum = True
        env._motion_states = lambda *args: []
        env.reset(seed=1, options={"climb_stage": "wall_run_up"})
        a, b = (int(i) for i in np.flatnonzero(env.terrain.waypoint_on_wall))
        env._target_index = a
        env._save_arrival("plant")
        env._save_arrival("plant")  # once an episode
        env._target_index = b
        env._save_arrival("plant")
        assert len(env._arrivals("wall_plant").states) == 1 and len(env._arrivals("wall_b_plant").states) == 1
        assert env._arrivals("wall_b_plant").states[0].pit == pytest.approx(env._staged_for(b).pit)
    finally:
        env.close()


def test_training_resets_draw_starts_from_both_walls_curricula():
    """Training resets (the curriculum on, half from a stage) draw every stage either wall's curriculum
    holds, wall A's focus covering all its stages (wall_run_double_0.0.1's workers crashed on that,
    drawing from an empty rest, 2026-11-29)."""
    env = _double_env(0.0)
    try:
        env.cfg.terrain.curriculum = True
        drawn = set()
        for seed in range(300):
            env.reset(seed=seed)
            drawn.add(env._start_stage)
        assert set(WALL_RUN_DOUBLE_A.stages) | set(WALL_RUN_DOUBLE_B.stages) <= drawn
        assert None in drawn  # course starts too
    finally:
        env.close()
