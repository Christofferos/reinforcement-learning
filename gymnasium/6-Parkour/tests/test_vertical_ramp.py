"""The vertical ramp (a warped wall, 2026-11-30, the user): its module (``terrain.parkour.
mod_vertical_ramp``), a run-up into a curve from flat to vertical, a straight face to the lip and a
top, the lip caught as a cat leap's (``LedgeActor`` with ``edge_catch``)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import mdp, tasks  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import LedgeActor  # noqa: E402
from g1_parkour.terrain.parkour import (DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, LEDGE_TOP_WAYPOINT, Cursor,  # noqa: E402
                                        mod_cat_leap, mod_vertical_ramp)


@pytest.mark.parametrize("d, lip, radius", [(0.0, 2.2, 1.6), (0.5, 2.7, 1.8), (1.0, 3.2, 2.0)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_lip_and_the_curve_grow_with_the_level(d, lip, radius, seed):
    """The lip 2.2 m over the run-up at d = 0, 3.2 m at d = 1; the curve's radius 1.6 m to 2.0 m,
    so the straight face over it grows 0.6 m to 1.2 m; its foot is the radius before the face."""
    c = Cursor(x=1.0, y=0.3, z=0.5)
    out = mod_vertical_ramp(np.random.default_rng(seed), d, c)
    (ledge,) = out.actors
    assert ledge.rise == pytest.approx(lip) and ledge.top_z == pytest.approx(0.5 + lip)
    assert ledge.riser_x - ledge.takeoff_x == pytest.approx(radius)
    run = next(b for b in out.boxes if b.name.startswith("vertical_ramp_run_"))
    wall = next(b for b in out.boxes if b.name.startswith("vertical_ramp_wall_"))
    assert run.pos[0] + run.size[0] == pytest.approx(ledge.takeoff_x)  # the run-up ends at the curve's foot
    assert 4.0 <= ledge.takeoff_x - 1.0 <= 5.0
    assert wall.pos[0] - wall.size[0] == pytest.approx(ledge.riser_x)
    assert wall.pos[2] + wall.size[2] == pytest.approx(ledge.top_z)
    assert wall.pos[2] - wall.size[2] < 0.5  # the face reaches down to the run-up
    assert c.z == pytest.approx(0.5 + lip) and c.x == pytest.approx(wall.pos[0] + wall.size[0])


def test_its_lip_is_caught_as_a_cat_leaps():
    """The same latch as the cat leap's: a ``LedgeActor`` with the edge catch, a top waypoint past
    the face reached only standing on it, the curve's foot as its take-off, and its own stage set."""
    out = mod_vertical_ramp(np.random.default_rng(0), 0.5, Cursor())
    (ledge,) = out.actors
    (cat,) = mod_cat_leap(np.random.default_rng(0), 0.5, Cursor()).actors
    assert isinstance(ledge, LedgeActor) and ledge.edge_catch and cat.edge_catch
    assert ledge.stage_set == "vertical_ramp" and ledge.takeoff_x < ledge.riser_x
    assert ledge.x_range[1] - ledge.riser_x == pytest.approx(cat.x_range[1] - cat.riser_x)
    assert out.on_top == (1,) and out.waypoints[1][0] == pytest.approx(ledge.riser_x + LEDGE_TOP_WAYPOINT)
    assert out.waypoints[1][2] == pytest.approx(ledge.top_z) and ledge.waypoint_x == pytest.approx(out.waypoints[1][0])
    assert out.waypoints[0][0] < ledge.takeoff_x  # the run-up's waypoint, before the curve


def test_it_is_experimental():
    """Only in courses that ask for it by name, like the wall runs, until its task is trained."""
    assert "vertical_ramp" in EXPERIMENTAL_SKILLS and "vertical_ramp" not in DEFAULT_SKILLS


@pytest.fixture(scope="module")
def ramp_env():
    cfg = tasks.TASKS["CatLeap"]()
    cfg.terrain.curriculum = False
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("vertical_ramp",), "skill_weights": {"vertical_ramp": 1.0}}
    cfg.events.climb_stage_share = 0.0
    return ParkourEnv(cfg)


@pytest.mark.parametrize("d", [0.0, 1.0])
def test_the_curve_is_a_smooth_quarter_circle(ramp_env, d):
    """Rays from the curve's centre meet its surface within half a centimetre of the radius at every
    angle (the chords' sag), never further out (no seam opens between its slabs), and rays from
    above meet it on the arc, flat at its foot and vertical at the face."""
    env = ramp_env
    env.set_difficulty({"vertical_ramp": d})
    env.reset(seed=1)
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    radius, floor = ledge.riser_x - ledge.takeoff_x, ledge.top_z - ledge.rise
    centre, geom = np.array([ledge.takeoff_x, 0.0, floor + radius]), np.array([-1], dtype=np.int32)
    for angle in np.radians(np.linspace(0.5, 89.5, 90)):
        ray = np.array([np.sin(angle), 0.0, -np.cos(angle)])
        distance = mujoco.mj_ray(env.model, env.data, centre, ray, None, 1, -1, geom)
        assert radius - 0.005 <= distance <= radius + 0.001
    for x in np.linspace(ledge.takeoff_x - 0.5, ledge.riser_x - 0.05, 30):
        z = ledge.top_z + 1.0 - mdp.ground_ray(env.model, env.data, (x, 0.0, ledge.top_z + 1.0), env._ceiling_geom_ids)
        u = max(0.0, (x - ledge.takeoff_x) / radius)
        assert z == pytest.approx(floor + radius * (1.0 - np.sqrt(1.0 - u * u)), abs=0.05)


# --- Its stage poses, task and plant reward (2026-11-30) ---------------------------------------

from dataclasses import replace  # noqa: E402

from g1_parkour.climb_motions import CLIMB_MOTIONS  # noqa: E402
from g1_parkour.climb_starts import CAT_LEAP, STAGE_SETS, VERTICAL_RAMP, ClimbStages  # noqa: E402
from g1_parkour.vertical_ramp_poses import VERTICAL_RAMP_POSES  # noqa: E402

RAMP_STAGES = ("ramp_entry", "ramp_step", "ramp_top_step")
"""Its poses up the curve started from; the launch after them is a pose to reach only (2026-12-01:
0% as a start in every run, too slow up)."""


def test_its_poses_run_up_the_curve_into_the_cat_leaps_catch_and_climbs_out():
    """Its four poses up the curve (the launch reached, never started), then the cat leap's from the
    reach (the same poses, not copies) to the press-out, then Climb's to the squat; every one up the
    curve made for each 0.05 of level."""
    assert STAGE_SETS["vertical_ramp"] is VERTICAL_RAMP
    assert VERTICAL_RAMP.order == (*RAMP_STAGES, "ramp_launch", "cat_reach", "cat_hang", "cat_pull", "cat_transition",
                                   "cat_press", "jump", "leg_up", "push_up", "kneel", "squat")
    for stage in ("cat_reach", "cat_hang", "push_up", "squat"):
        assert VERTICAL_RAMP.stages[stage] is CAT_LEAP.stages[stage]
    assert set(VERTICAL_RAMP.start_stages({})) == set(VERTICAL_RAMP.order) - {"ramp_launch", "jump", "leg_up"}
    lips = [round(2.2 + 0.05 * i, 2) for i in range(21)]
    assert "ramp_launch" in VERTICAL_RAMP.never_started and "ramp_launch" not in VERTICAL_RAMP.focus
    for stage in (*RAMP_STAGES, "ramp_launch"):
        assert [round(state[0], 2) for state in VERTICAL_RAMP_POSES[stage]] == lips
        assert VERTICAL_RAMP.pose(stage, 2.73).rise == pytest.approx(2.7)  # the highest lip no higher


@pytest.fixture(scope="module")
def ramp_task_env():
    cfg = tasks.TASKS["VerticalRamp"]()
    cfg.terrain.curriculum = False
    cfg.events = replace(cfg.events, stage_velocity_noise=0.0, reset_noise_scale=0.0, push_robot=False,
                         stage_yaw_range=0.0, stage_lateral_range=0.0)
    return ParkourEnv(cfg)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("stage", RAMP_STAGES)
def test_a_start_up_the_curve_stands_on_it_moving_up_it(ramp_task_env, stage, d):
    """Started on the ramp as training starts it: a foot on the curve (its sphere within 2 cm of
    it), moving forward and up, the next waypoint the top."""
    env = ramp_task_env
    env.set_difficulty({"vertical_ramp": d, "speed:vertical_ramp": 4.5})
    env.reset(seed=1, options={"climb_stage": stage})
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    radius, floor = ledge.riser_x - ledge.takeoff_x, ledge.top_z - ledge.rise
    gaps = []
    for side in ("left_foot", "right_foot"):
        x, _, z = env.data.geom_xpos[env.model.geom(side).id]
        if ledge.takeoff_x < x < ledge.riser_x and z < floor + radius:
            gaps.append(radius - np.hypot(x - ledge.takeoff_x, z - floor - radius) - 0.075)
    assert gaps and min(gaps) < 0.02
    assert env.data.qvel[0] > 0.0 and env.data.qvel[2] > 0.5
    assert env._on_top_target()


def test_the_task_runs_at_3_to_5_5_m_s_and_pays_a_fast_plant():
    """3.0 m/s at its start and floor (4.5 until 2026-12-01), up to 5.5 (the user, 2026-11-30); the
    plant on the curve pays up to 40 at 4.5 m/s, nothing at 3.5; the cat leap's leap-only arm and
    leg draws off."""
    cfg = tasks.TASKS["VerticalRamp"]()
    env = ParkourEnv(cfg)
    assert env._speed_floor("vertical_ramp") == pytest.approx(3.0)
    assert env._starting_speed("vertical_ramp") == pytest.approx(3.0)
    assert env._speed_ceiling("vertical_ramp") == pytest.approx(5.5)
    assert cfg.events.stage_sets == ("vertical_ramp",) and cfg.terrain.params["skills"] == ("vertical_ramp",)
    assert cfg.reward.wall_plant_speed == 40.0 and cfg.reward.wall_plant_speed_range == (3.5, 4.5)
    assert cfg.reward.ledge_arms == 0.0 and cfg.reward.ledge_legs == 0.0


def test_the_first_foot_on_the_curve_pays_once_on_a_run_from_the_course(ramp_task_env):
    """A run from the course pays its first touch of the curve by its forward speed, once; a start
    on the curve (a stage) never does."""
    env = ramp_task_env
    env.set_difficulty({"vertical_ramp": 0.5, "speed:vertical_ramp": 4.5})
    env.reset(seed=1, options={"climb_stage": "ramp_entry"})
    assert not env._curve_plant_open  # a stage start has planted
    env._curve_plant_open = True  # as a run from the course arriving in this pose
    env.data.qvel[0] = 4.0
    mujoco.mj_forward(env.model, env.data)
    env._curve_plant()
    assert env._plant_speed == pytest.approx(0.5) and not env._curve_plant_open
    env._plant_speed = 0.0
    env._curve_plant()
    assert env._plant_speed == 0.0
    env.reset(seed=1)
    assert env._curve_plant_open  # from the pad


# --- Its own arrivals (2026-11-30, the user) -------------------------------------------------


def _placed(env, state, ledge):
    """The robot put in ``state`` (relative to ``ledge``), as a stage start places it."""
    env.data.qpos[0:3] = state.offset + (ledge.riser_x, ledge.y, ledge.top_z)
    env.data.qpos[3:7] = state.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = state.qpos[4:]
    mujoco.mj_forward(env.model, env.data)


@pytest.fixture
def training_env():
    """VerticalRamp at d = 0.5 exactly (the curriculum off for its resets; tests turn it on, as
    training, where arrivals are kept, after them)."""
    cfg = tasks.TASKS["VerticalRamp"]()
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    env.set_difficulty({"vertical_ramp": 0.5, "speed:vertical_ramp": 4.5})
    return env


@pytest.fixture
def speed_level_env():
    """``training_env`` with the run-up's speed level, as VerticalRamp trained until vertical_ramp_0.0.7
    and Procedural still runs the ramp (``vertical_ramp_rules``); from 0.0.8 the specialist draws
    4-7 m/s per module instead (``course_speed_range``)."""
    cfg = tasks.TASKS["VerticalRamp"]()
    assert cfg.course_speed_range == tasks.VERTICAL_RAMP_SPEED_RANGE and not cfg.skill_speed_curriculum
    cfg.course_speed_range, cfg.skill_speed_curriculum = None, True
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    env.set_difficulty({"vertical_ramp": 0.5, "speed:vertical_ramp": 4.5})
    return env


def test_its_poses_name_the_foot_on_the_curve():
    """Up the curve the swing foot hangs lower than the one standing on it, so each pose names its
    planted foot (``StageSet.stance``) for its touchdowns; the entry's, step's and top step's
    starts also come from the policy's own arrivals."""
    env = ParkourEnv(tasks.TASKS["VerticalRamp"]())
    for stage, foot in (("ramp_entry", 0), ("ramp_step", 1), ("ramp_top_step", 0), ("ramp_launch", 0)):
        for lip in (2.2, 2.7, 3.2):
            assert env._planted_foot(VERTICAL_RAMP, stage, lip)[0] == foot
    assert VERTICAL_RAMP.arrivals == {"ramp_entry": "plant", "ramp_step": "touchdown", "ramp_top_step": "touchdown"}


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_touchdown_where_a_pose_plants_is_kept_as_its_start(training_env, mirrored):
    """From an earlier stage, the planted foot landing where the step's pose has it (alone on the
    ground) is kept as a step start; the other foot's touchdown there too, kept mirrored (the ramp
    is started either way round); the swing foot's, elsewhere, not; once an episode; never from a
    start at that stage itself."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "ramp_step"})
    ledge = env._staged_for(env._start_target_index)
    pose = VERTICAL_RAMP.pose("ramp_step", ledge.rise)
    live = env._mirror_pose(pose) if mirrored else pose
    _placed(env, live, ledge)
    planted, swing = (0, 1) if mirrored else (1, 0)
    contacts = np.zeros(2, dtype=bool)
    contacts[planted] = True
    env._feet_in_contact, env._touchdowns = contacts, np.array([planted])
    env.cfg.terrain.curriculum = True
    env._save_arrival("touchdown")  # started at the step itself
    assert not env._arrivals("ramp_step").states
    env._start_stage = "ramp_entry"
    env._touchdowns = np.array([swing])
    env._save_arrival("touchdown")
    assert not env._arrivals("ramp_step").states
    env._touchdowns = np.array([planted])
    env._save_arrival("touchdown")
    env._save_arrival("touchdown")  # once an episode
    (kept,) = env._arrivals("ramp_step").states
    assert kept.event == "touchdown" and kept.rise == pytest.approx(ledge.rise)
    assert np.allclose(kept.offset, pose.offset, atol=1e-6) and np.allclose(kept.qpos, pose.qpos, atol=1e-6)
    assert not env._arrivals("ramp_top_step").states  # its foot is elsewhere


def _landed(env, stage, ledge):
    """The robot in ``stage``'s pose (unmirrored), its planted foot just landed alone, moving at
    the pose's own speed."""
    pose = VERTICAL_RAMP.pose(stage, ledge.rise)
    _placed(env, pose, ledge)
    env.data.qvel[0:3] = pose.qvel[0:3]
    planted = env._planted_foot(VERTICAL_RAMP, stage, ledge.rise)[0]
    env._feet_in_contact = np.arange(2) == planted
    env._touchdowns = np.array([planted])
    return pose


def test_a_touchdown_sliding_back_down_is_not_an_arrival(training_env):
    """A foot landing where the step's pose plants it counts only moving on up the curve, at half
    the pose's forward speed or more: vertical_ramp_0.0.2 kept its slides back down from the face,
    at 0 m/s, as ~40% of its top step's arrivals."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "ramp_step"})
    ledge = env._staged_for(env._start_target_index)
    env._start_stage = "ramp_entry"
    env.cfg.terrain.curriculum = True
    pose = _landed(env, "ramp_step", ledge)
    for share in (-0.1, 0.0, 0.45):
        env.data.qvel[0] = share * pose.qvel[0]
        env._save_arrival("touchdown")
    assert not env._arrivals("ramp_step").states
    env.data.qvel[0] = 0.55 * pose.qvel[0]
    env._save_arrival("touchdown")
    assert len(env._arrivals("ramp_step").states) == 1


def test_touchdown_reach_pays_the_foot_landing_ahead_of_the_hips(training_env):
    """The top step's own touchdown, on a run started below it, pays by how far ahead of the root
    the foot lands: in full at the pose's own reach (0.3-0.4 m), nothing at ``touchdown_reach_low``
    (0.1 m, a sprint step's), half halfway; once an episode; nothing moving back down, and nothing
    for the stage the run started at."""
    env = training_env
    low = env.cfg.reward.touchdown_reach_low
    assert env.cfg.reward.touchdown_reach == 40.0
    env.reset(seed=1, options={"climb_stage": "ramp_step"})
    ledge = env._staged_for(env._start_target_index)
    pose = _landed(env, "ramp_top_step", ledge)
    made = env._planted_foot(VERTICAL_RAMP, "ramp_top_step", ledge.rise)[1] - pose.offset[0]
    assert 0.3 <= made <= 0.4
    assert env._touchdown_reach() == pytest.approx(1.0)
    assert env._touchdown_reach() == 0.0  # once an episode
    for shift, score in ((made - low, 0.0), ((made - low) / 2, 0.5), (made, 0.0)):
        env.reset(seed=1, options={"climb_stage": "ramp_step"})
        _landed(env, "ramp_top_step", ledge)
        env.data.qpos[0] += shift  # the hips that far further on over the same landed foot (xpos kept)
        assert env._touchdown_reach() == pytest.approx(score, abs=1e-6)
    env.reset(seed=1, options={"climb_stage": "ramp_step"})
    _landed(env, "ramp_top_step", ledge)
    env.data.qvel[0] = 0.0
    assert env._touchdown_reach() == 0.0  # sliding back down
    env.reset(seed=1, options={"climb_stage": "ramp_top_step"})
    _landed(env, "ramp_top_step", ledge)
    assert env._touchdown_reach() == 0.0  # started there


def test_a_runs_first_foot_on_the_curve_is_kept_as_an_entry_start(training_env):
    """A run from the course: its first foot on the curve, paid by its speed, is kept as an entry
    start too, once; from then every entry start is one of those (``arrival_only``, 2026-12-02)."""
    env = training_env
    env.reset(seed=1)
    assert env._start_stage is None and env._curve_plant_open
    env.cfg.terrain.curriculum = True
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    pose = VERTICAL_RAMP.pose("ramp_entry", ledge.rise)
    _placed(env, pose, ledge)
    env.data.qvel[0] = env._module_speed("vertical_ramp")  # this course's drawn speed (4-7 m/s)
    env._curve_plant()
    env._curve_plant()
    (kept,) = env._arrivals("ramp_entry").states
    assert kept.event == "plant"
    assert VERTICAL_RAMP.arrival_only == ("ramp_entry",) and VERTICAL_RAMP.arrival_share < 1.0
    env.cfg.terrain.curriculum = False  # the same lip again
    for seed in range(2, 6):
        env.reset(seed=seed, options={"climb_stage": "ramp_entry"})
        assert env._start_arrival == "ramp_entry"


def test_a_slow_runs_plant_is_not_kept_as_an_entry_start(training_env):
    """From 2026-12-01 a plant arrives at the entry only at 0.8 of the speed the run is asked
    (``StageSet.arrival_speed``; of the pose's own until 2026-12-02, made for 4.5-5.5 m/s): the
    run-up's level starts at 3.0 m/s, from which vertical_ramp_0.0.3 stalled low on the curve.
    From vertical_ramp_0.0.8 the speed asked is the module's drawn 4-7 m/s."""
    env = training_env
    ledge = None
    for share, kept in ((0.7, 0), (0.85, 1)):
        env.reset(seed=1)
        asked = env._module_speed("vertical_ramp")
        assert 4.0 <= asked <= 7.0 and asked == env._course_speeds[1]
        env.cfg.terrain.curriculum = True
        ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
        pose = VERTICAL_RAMP.pose("ramp_entry", ledge.rise)
        _placed(env, pose, ledge)
        env.data.qvel[0] = share * asked
        env._curve_plant()
        env.cfg.terrain.curriculum = False
        assert len(env._arrivals("ramp_entry").states) == kept
    assert VERTICAL_RAMP.arrival_speed == {"ramp_entry": 0.8}


def test_its_speed_level_is_judged_at_the_curve_plant(speed_level_env):
    """From 2026-12-01 (``skill_speed_at_plant``): a run from the pad counts at speed when its first
    foot on the curve lands at 0.8 of the module's target speed or faster (0.9 in 0.0.4), passed or not; slower, or
    never on the curve, it does not; a slow module, or one whose command never reached the level,
    counts neither way."""
    env = speed_level_env
    assert env.cfg.skill_speed_at_plant == {"vertical_ramp": 0.8}
    env.reset(seed=1)
    assert env._start_stage is None
    module = 1
    owners = env.terrain.waypoint_modules
    target = max(float(env._waypoint_speeds[i]) for i, owner in enumerate(owners) if owner == module)
    env._slow_modules = set()
    env._module_covered = {module: [target, target, 1, target]}  # the run-up was asked its level
    assert env._at_speed(module, False) is False  # never on the curve
    env._curve_plant_speeds[module] = 0.75 * target
    assert env._at_speed(module, True) is False
    env._curve_plant_speeds[module] = 0.85 * target
    assert env._at_speed(module, False) is True  # fell after, still at speed
    env._module_covered = {module: [target, target, 1, 0.5 * target]}
    assert env._at_speed(module, False) is None  # never asked its level
    env._module_covered = {module: [target, target, 1, target]}
    env._slow_modules = {module}
    assert env._at_speed(module, False) is None


def test_a_curve_plant_notes_its_modules_speed(training_env):
    """The first foot on the curve notes the forward speed it lands at against the ramp's module,
    the target by then (the run-up passes the pad's waypoint 3 m on)."""
    env = training_env
    env.reset(seed=1)
    assert env._curve_plant_speeds == {}
    env._target_index = list(env.terrain.waypoint_modules).index(1)
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    _placed(env, VERTICAL_RAMP.pose("ramp_entry", ledge.rise), ledge)
    env.data.qvel[0] = 3.3
    env._curve_plant()
    assert env._curve_plant_speeds == {1: pytest.approx(3.3)}


def test_a_speed_level_alone_is_set_as_a_resume_sets_it(speed_level_env):
    """``train.py --speed-level vertical_ramp=3.0`` sets the level a checkpoint restored (0.0.3's
    4.5), leaving the difficulty level; within the floor."""
    env = speed_level_env
    env.set_difficulty({"vertical_ramp": 0.5, "speed:vertical_ramp": 4.5})
    env.set_difficulty({"speed:vertical_ramp": 3.0})
    assert env.curriculum_state()["speed:vertical_ramp"] == pytest.approx(3.0)
    assert env.curriculum_state()["vertical_ramp"] == pytest.approx(0.5)
    env.set_difficulty({"speed:vertical_ramp": 2.0})
    assert env.curriculum_state()["speed:vertical_ramp"] == pytest.approx(3.0)


def test_climbing_with_the_legs_is_paid_on_the_ramp_alone():
    """2026-12-02 (the user): the foot ratchet, the pose score's skip and the arms' effort cost while
    gripping are the vertical ramp's; every other task keeps its rewards."""
    ramp = tasks.TASKS["VerticalRamp"]().reward
    assert ramp.ledge_foot and ramp.stage_pose_skip == 4.0 and ramp.grip_arm_effort == -2.0
    for name in ("Procedural", "Climb", "CatLeap"):
        other = tasks.TASKS[name]().reward
        assert not other.ledge_foot and other.stage_pose_skip == 0.0 and other.grip_arm_effort == 0.0


def test_the_arms_effort_costs_only_while_a_hand_grips(training_env):
    """``grip_arm_effort``: while a hand grips, the arm motors' mean squared share of their torque
    limit, charged while mantling too (``MANTLE_TERMS``); nothing without a grip, for the legs, or
    with the cost off."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "cat_hang"})
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    arms, limit = env._arm_actuators, env._ctrl_range[:, 1]
    names = {env.model.actuator(i).name for i in arms}
    assert names and all("shoulder" in n or "elbow" in n for n in names)
    env.data.ctrl[:] = limit  # every motor at its limit
    env.data.ctrl[arms[::2]] = 0.5 * limit[arms[::2]]  # half the arm motors at half of it
    share = np.ones(len(arms))
    share[::2] = 0.5
    ledge.gripping[:] = [False, False]
    assert env._grip_arm_use() == 0.0
    ledge.gripping[:] = [True, False]
    assert env._grip_arm_use() == pytest.approx(np.mean(share ** 2))
    assert "grip_arm_effort" in mdp.rewards.MANTLE_TERMS
    env.cfg.reward = replace(env.cfg.reward, grip_arm_effort=0.0)
    assert env._grip_arm_use() == 0.0


def test_the_climb_out_is_the_ramp_curriculum_frontier_while_it_fails():
    """2026-12-02 (the user): the transition and the pull are focus stages, the transition first on
    the line, so it is the frontier until it passes; then the pull."""
    draws = ClimbStages(VERTICAL_RAMP.start_stages(CLIMB_MOTIONS), focus=VERTICAL_RAMP.focus, window=4)
    assert draws.frontier == "cat_transition"
    for _ in range(4):
        draws.record("cat_transition", True)
    assert draws.frontier == "cat_pull"


def test_the_foot_ratchet_pays_a_foot_brought_up_the_face_while_gripping(training_env, monkeypatch):
    """``ledge_foot``: while both hands grip, each new best height of the higher foot pays its
    metres up to the top, from where the grip began; sinking and climbing back pay nothing, nor a
    rise with a hand off. A new best keeps the climb going (the height stall's clock restarts)."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "cat_hang"})
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    ledge.gripping[:] = [True, True]  # as the catch latches on the first step
    assert env._on_top_target()
    feet = iter([-1.0, -0.6, -0.8, -0.6, 0.3, 0.5, 0.6])
    monkeypatch.setattr(env, "_foot_up", lambda ledge: next(feet))
    env._foot_best = None
    assert env._foot_ratchet(ledge) == (0.0, False)  # the grip's first step sets the best
    gain, footed = env._foot_ratchet(ledge)
    assert footed and gain == pytest.approx(0.4)
    assert env._foot_ratchet(ledge) == (0.0, False)  # sinking pays nothing
    assert env._foot_ratchet(ledge) == (0.0, False)  # nor climbing back to the best
    gain, footed = env._foot_ratchet(ledge)
    assert footed and gain == pytest.approx(0.6)  # only up to the top
    ledge.gripping[1] = False
    assert env._foot_ratchet(ledge) == (0.0, False)  # a hand off
    ledge.gripping[1] = True
    env.cfg.reward = replace(env.cfg.reward, ledge_foot=False)
    assert env._foot_ratchet(ledge) == (0.0, False)  # off


def test_a_foot_rise_while_hanging_pays_ledge_best_and_restarts_the_height_clock(training_env, monkeypatch):
    """Through the ratchets: the body still, the foot's new best is the step's whole gain, counts as
    progress and restarts the height stall's clock at the wall; its episode best is logged."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "cat_hang"})
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    ledge.gripping[:] = [True, True]
    feet = iter([-1.0, -1.0, -0.7])
    monkeypatch.setattr(env, "_foot_up", lambda ledge: next(feet))
    env._ratchet_best = env._foot_best = None
    env._ratchet_step()  # sets the body's bests
    env._ratchet_step()  # the foot's (the clock starts)
    env._ratchet_step()  # nothing moved
    assert ledge.at_wall(env) and env._height_stall == 1
    _, gain, progressed = env._ratchet_step()
    assert progressed and gain == pytest.approx(0.3) and env._height_stall == 0
    assert env._foot_up_best == pytest.approx(-0.7)


def test_the_pose_score_goes_on_from_a_nearer_pose_further_on(training_env, monkeypatch):
    """``stage_pose_skip``: with the score on the launch and the robot nearer the transition than
    the reach (the next), within 4 of the transition's reaches, the score goes on from the pull
    before it, paying the poses skipped; further off, or with the skip off, it stays."""
    env = training_env
    env.reset(seed=1, options={"climb_stage": "cat_hang"})
    ledge = next(a for a in env.terrain.actors if isinstance(a, LedgeActor))
    order = env._pose_order
    _, reach = env._pose_reach(ledge)
    launch, transition = order.index("ramp_launch"), order.index("cat_transition")

    def distances(ratio):  # every pose far, the transition ``ratio`` of its reaches off
        d = np.full(len(order), 10.0 * reach.max())
        d[transition] = ratio * reach[transition]
        return d

    for skip, ratio, stage in ((0.0, 3.0, launch), (4.0, 5.0, launch), (4.0, 3.0, transition - 1)):
        env.cfg.reward = replace(env.cfg.reward, stage_pose_skip=skip)
        env._reset_pose_score(launch)
        monkeypatch.setattr(env, "_pose_distances", lambda ledge, d=distances(ratio): d)
        env._pose_step()
        assert env._pose_stage == stage
    env._reset_pose_score(launch)
    monkeypatch.setattr(env, "_pose_distances", lambda ledge: distances(10.0))
    env._pose_step()  # sets the score on the launch
    monkeypatch.setattr(env, "_pose_distances", lambda ledge: distances(3.0))
    assert env._pose_step() > transition - 1 - launch - 1e-6  # the poses skipped, once
