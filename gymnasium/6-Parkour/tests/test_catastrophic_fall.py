"""The catastrophic-fall specialist (2026-12-02, the user): its fall pad (``terrain.parkour.
mod_fall_pad``), the get-up there (``GetUpActor``, ``climb_starts.GET_UP``) and its task
(``tasks.catastrophic_fall_cfg``)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import GET_UP, CourseFall, fall_starts  # noqa: E402
from g1_parkour.env import ParkourEnv, _rms_any_heading  # noqa: E402
from g1_parkour.mdp import rewards  # noqa: E402
from g1_parkour.terrain.actors import GetUpActor  # noqa: E402
from g1_parkour.terrain.parkour import DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, MODULES, Cursor, mod_fall_pad  # noqa: E402


@pytest.fixture(scope="module")
def env():
    """The specialist's pad episodes alone (its course falls: ``course_fall_env``)."""
    from dataclasses import replace

    cfg = tasks.catastrophic_fall_cfg()
    cfg.events = replace(cfg.events, course_fall_share=0.0)
    return ParkourEnv(cfg)


def actor(env) -> GetUpActor:
    return next(a for a in env._actors if isinstance(a, GetUpActor))


def stand(env) -> None:
    """The robot standing on the fall pad's spot, at rest, as its init pose stands."""
    pose = GET_UP.pose("getup_stand", 0.0)
    spot = actor(env)
    env.data.qpos[0:3] = pose.offset + (spot.riser_x, spot.y, spot.top_z)
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_the_pad_is_one_waypoint_past_its_spot():
    """A flat pad 6 m wide, a ``GetUpActor`` with the get-up's poses on the spot the robot lies on,
    its one waypoint the pad's end, 1.5 m on; experimental, in no course that does not ask for it."""
    c = Cursor(x=3.0, y=0.2, z=0.1)
    out = mod_fall_pad(np.random.default_rng(0), 0.5, c)
    (spot,) = out.actors
    (box,) = out.boxes
    assert isinstance(spot, GetUpActor) and spot.stage_set == "get_up"
    assert out.waypoints == [(c.x, 0.2, 0.1)] and spot.waypoint_xs == (c.x,)
    assert c.x - spot.riser_x == pytest.approx(1.5) == out.exit_flat
    assert box.size[1] * 2 == pytest.approx(6.0) and box.pos[2] + box.size[2] == pytest.approx(0.1)
    assert c.x == pytest.approx(box.pos[0] + box.size[0])
    assert "fall_pad" in EXPERIMENTAL_SKILLS and "fall_pad" not in DEFAULT_SKILLS


def test_every_episode_starts_fallen_and_no_fall_ends_one(env):
    """Every start is a get-up stage on the pad (the squat, the curriculum's first frontier, most);
    the height and tilt rules are off, so lying there runs on."""
    stages = set()
    for seed in range(40):
        env.reset(seed=seed)
        assert env._start_stage in GET_UP.stages and env._start_stage != "getup_stand"
        assert env._get_up_for(env._target_index) is actor(env)
        stages.add(env._start_stage)
    assert len(stages) >= 6
    env.reset(seed=0, options={"climb_stage": "getup_prone"})
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated, info["termination"]


def test_playback_and_evaluation_start_fallen_too():
    """With the curriculum off (play.py, training's evaluation) every episode still starts fallen:
    from the course's start the task is a walk to the finish. A course fall starts down too."""
    cfg = tasks.catastrophic_fall_cfg()
    cfg.terrain.curriculum = False
    playback = ParkourEnv(cfg)
    for seed in range(5):
        playback.reset(seed=seed)
        assert playback._start_stage in GET_UP.stages or (playback._course_fall is not None and playback._fallen)


def test_the_waypoint_counts_only_after_a_second_standing(env):
    """Standing on the spot (no part but the feet down, upright, at height) counts after 1 s in a
    row, not before, 1.5 m from the waypoint, and records the stage passed; lying never does."""
    env.reset(seed=0, options={"climb_stage": "getup_prone"})
    assert not actor(env).standing(env) and not env._advance_waypoint()
    env.reset(seed=0, options={"climb_stage": "getup_squat"})
    spot = actor(env)
    stand(env)
    hold = int(round(GetUpActor.STAND_HOLD / env.dt))
    reached = [env._advance_waypoint() for _ in range(hold)]
    assert reached[-1] and not any(reached[:-1]) and spot.up and not spot.down(env)
    assert env._module_results == [("fall_pad", True, "stage_getup_squat", None)]


def test_the_assist_lifts_while_down_and_fades_toward_standing(env):
    """Half the robot's weight up on the torso while down and low, none at standing height or once
    stood; added to ``xfrc_applied`` and taken back, not overwriting other forces."""
    env.reset(seed=0, options={"climb_stage": "getup_prone"})
    spot = actor(env)
    weight = env._robot_weight()
    assert spot.assist(env) == pytest.approx(0.5 * weight)
    env.data.xfrc_applied[env._root_body_id, 2] = 7.0
    spot.before_step(env)
    assert env.data.xfrc_applied[env._root_body_id, 2] == pytest.approx(7.0 + 0.5 * weight)
    stand(env)
    env.data.qpos[2] = spot.top_z + env.cfg.nominal_base_height
    mujoco.mj_forward(env.model, env.data)
    assert spot.assist(env) == pytest.approx(0.0)
    spot.before_step(env)
    assert env.data.xfrc_applied[env._root_body_id, 2] == pytest.approx(7.0)
    env.data.qpos[2] -= 0.5 * (1.0 - GetUpActor.STAND_HEIGHT) * env.cfg.nominal_base_height  # half way into the fade
    mujoco.mj_forward(env.model, env.data)
    assert spot.assist(env) == pytest.approx(0.25 * weight)
    spot.up = True
    assert spot.assist(env) == 0.0


def test_the_assist_anneals_with_the_get_ups_and_is_saved(env):
    """A worker's window of get-ups at 75% takes 0.1 of the weight off the assist, under 50% puts it
    back, never above its start or below none; the checkpoint's curriculum state keeps it."""
    env._assist, env._assist_results = 0.5, type(env._assist_results)(maxlen=env.cfg.terrain.skill_window)
    window = env.cfg.terrain.skill_window
    for passed in [True] * window:
        env._module_results = [("fall_pad", passed, "stage_getup_prone", None)]
        env._update_assist()
    assert env._assist == pytest.approx(0.4) and not env._assist_results
    for _ in range(window):
        env._module_results = [("fall_pad", False, "stage_getup_prone", None)]
        env._update_assist()
    assert env._assist == pytest.approx(0.5)
    for _ in range(window):
        env._module_results = [("fall_pad", False, "stage_getup_prone", None)]
        env._update_assist()
    assert env._assist == pytest.approx(0.5)
    env._assist = 0.2
    assert env.curriculum_state()["assist"] == pytest.approx(0.2)
    env.set_difficulty({"assist": 0.3})
    assert env._assist == pytest.approx(0.3)
    env.set_difficulty({"assist": 0.9})
    assert env._assist == pytest.approx(0.5)


def test_poses_are_scored_in_any_heading():
    """A pose's points turned about the vertical are as near as unturned; a different pose is not."""
    rng = np.random.default_rng(0)
    pose = rng.normal(size=(8, 3))
    other = rng.normal(size=(8, 3))
    angle = 1.1
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    distances = _rms_any_heading(np.stack([pose, other]), pose @ turn.T)
    assert distances[0] == pytest.approx(0.0, abs=1e-9) and distances[1] > 0.5


def test_every_start_joins_the_face_down_line_and_its_poses_reach_a_quarter_metre(env):
    """The robot's own route from every start (catastrophic_fall_0.0.1, 2026-12-02): sitting lies
    back, the back rolls to the side, the side face down, all onto the face-down line; and each
    pose counts reached within 0.25 m (``StageSet.reach_floor``), the robot's own poses' distance
    from the hand-made ones, while lying face up stays further than that from face down."""
    assert GET_UP.path("getup_sit")[:4] == ("getup_sit", "getup_supine", "getup_side", "getup_prone")
    for stage in GET_UP.stages:
        if stage != "getup_stand":
            assert GET_UP.path(stage)[-3:] == ("getup_half_kneel", "getup_squat", "getup_stand"), stage
    env.reset(seed=0, options={"climb_stage": "getup_sit"})
    _, reach = env._pose_reach(actor(env))
    assert GET_UP.reach_floor == 0.25 and np.all(reach >= GET_UP.reach_floor)
    poses = env._pose_targets(actor(env))
    order = env._pose_order
    face_up = poses[order.index("getup_supine")]
    for face_down in ("getup_prone", "getup_push_up"):
        assert _rms_any_heading(poses[[order.index(face_down)]], face_up)[0] > GET_UP.reach_floor


def test_a_start_is_nearest_its_own_pose_whatever_its_heading(env):
    """At a hand-made start, turned any way, the score finds it nearer its own pose than the next,
    and within twice its reach: face down to pushed up is only 0.17 m, and a jittered start lifted
    clear of the floor can sit just past it."""
    for stage in ("getup_prone", "getup_side", "getup_supine", "getup_hands_knees", "getup_squat"):
        for seed in range(6):
            env.reset(seed=seed, options={"climb_stage": stage})
            if np.any(env.data.qvel[0:3]):
                continue  # a recorded fall or drop, not the pose
            spot = actor(env)
            distances = env._pose_distances(spot)
            _, reach = env._pose_reach(spot)
            i = env._pose_order.index(stage)
            assert distances[i] < min(distances[i + 1], 2.0 * reach[i]), (stage, seed)


def test_recorded_falls_and_drops_start_on_the_floor(env):
    """Each recorded start rests its lowest part just over the pad's floor (``make_fall_starts.
    FLOOR_CLEARANCE``), filed under a start stage of the get-up's, most of the falls face down."""
    from make_fall_starts import FLOOR_CLEARANCE, lowest_point

    starts = fall_starts()
    if not starts:
        pytest.skip("no recorded starts made (scripts/make_fall_starts.py)")
    assert set(starts) <= set(GET_UP.stages) - set(GET_UP.never_started)
    assert len(starts["getup_prone"]) == max(len(states) for states in starts.values())
    spot = actor(env)
    for state in starts["getup_side"][:5]:
        env.data.qpos[0:3] = state.offset + (spot.riser_x, spot.y, spot.top_z)
        env.data.qpos[3:7] = state.qpos[:4]
        env.data.qpos[env._robot_qpos_adr] = state.qpos[4:]
        mujoco.mj_forward(env.model, env.data)
        assert lowest_point(env) - spot.top_z == pytest.approx(FLOOR_CLEARANCE, abs=1e-6)


@pytest.mark.parametrize("forward, up, stage", [
    ((0, 0, -1), (1, 0, 0), "getup_prone"), ((0, 0, 1), (1, 0, 0), "getup_supine"),
    ((1, 0, 0), (0, 0, -1), "getup_prone"), ((0, 1, 0), (1, 0, 0), "getup_side"), ((1, 0, 0), (0, 0, 1), "getup_sit")])
def test_a_fall_is_filed_by_its_torso(forward, up, stage):
    """Face down (or head down) is prone, chest up supine, a side up side, upright sitting."""
    from make_climb_keyframes import body_quat
    from make_fall_starts import posture

    xmat = np.zeros(9)
    mujoco.mju_quat2Mat(xmat, np.array(body_quat(forward, up)))
    assert posture(xmat.reshape(3, 3), knees_below_pelvis=False) == stage


def test_only_getting_up_pays_while_down(env):
    """While down only ``MANTLE_TERMS`` count, and lying costs ``get_up_time`` each step; standing
    on, it costs nothing."""
    env.reset(seed=0, options={"climb_stage": "getup_prone"})
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    terms = {k[len("reward/"):] for k, v in info.items() if k.startswith("reward/") and v}
    assert "get_up_time" in terms and terms <= rewards.MANTLE_TERMS
    assert info["reward/get_up_time"] == pytest.approx(env.cfg.reward.get_up_time)
    cfg = env.cfg.reward
    out = rewards.terms(cfg, dt=env.dt, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0,
                        lateral_speed=0.0, ang_vel=np.zeros(3), action=np.zeros(3), prev_action=np.zeros(3),
                        torque_power=0.0, joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False,
                        fell=False, down=False)
    assert "get_up_time" not in out


# Getting up on a course (TerminationCfg.get_up, 2026-12-03, the user): Procedural gets up from a fall
# where none is meant, taught by the CatastrophicFall teacher, instead of ending the episode.

def procedural(skill: str) -> ParkourEnv:
    """Procedural on a one-module course of ``skill``, from its start (no module or pose starts)."""
    from dataclasses import replace

    cfg = tasks.procedural_cfg()
    cfg.terrain.params = {"num_modules": 1, "skills": (skill,)}
    cfg.terrain.curriculum = False
    cfg.terrain.difficulty = 0.5
    cfg.events = replace(cfg.events, module_start_share=0.0, start_pose_share=0.0, push_robot=False)
    return ParkourEnv(cfg)


def lie(env, stage: str = "getup_prone", x: float | None = None) -> None:
    """The robot lying in ``stage``'s pose on the floor at ``x`` (by default where it is), at rest."""
    pose = GET_UP.pose(stage, 0.0)
    x = float(env.data.qpos[0]) if x is None else x
    floor = env._terrain_height_below(np.array([x, float(env.data.qpos[1])]), 5.0)
    env.data.qpos[0:3] = pose.offset + (x, float(env.data.qpos[1]), floor)
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_only_procedural_gets_up_and_not_under_roofs_on_climbs_or_over_pits():
    """Procedural's falls get up; the specialists built on ``parkour_cfg`` keep ending at one. The
    modules where lying low is the move, or a fall leaves no floor to stand on, keep ending too."""
    cfg = tasks.procedural_cfg()
    assert cfg.termination.get_up and cfg.reward.get_up_time == pytest.approx(-0.2)
    assert {"tunnel", "air_vent", "beam", "stepping_stones"} <= set(cfg.termination.get_up_exempt_skills)
    assert "climb" not in cfg.termination.get_up_exempt_skills  # a step up onto a block (the user, 2026-12-03)
    # Nor the climbs' and wall runs' modules (the user, 2026-12-14): the climb itself and their pits
    # still end a fall by their own rules.
    assert not {"ledge", "cat_leap", "vertical_ramp", "wall_run", "wall_run_double"} & set(cfg.termination.get_up_exempt_skills)
    assert tasks.TASKS["Procedural"]().termination.get_up
    for name in ("Climb", "CatLeap", "StepUp", "WallRun", "Run", "CatastrophicFall", "CrouchStart"):
        assert not tasks.TASKS[name]().termination.get_up, name
    assert not set(cfg.termination.get_up_exempt_skills) - set(MODULES)


def test_a_fall_on_a_run_is_got_up_from_with_the_teacher_and_only_getting_up_pays():
    """Lying on a run's floor ends nothing past the grace: the first step past it is charged the fall
    penalty once, the fall pad's teacher labels every step down (its noise scale too), and only
    ``MANTLE_TERMS`` count, lying costing ``get_up_time``."""
    env = procedural("run")
    env.reset(seed=0)
    env.data.qpos[0] += 2.0
    lie(env)
    zero = np.zeros(env.action_space.shape)
    penalties = []
    for _ in range(env.cfg.termination.recovery_grace_steps + 40):
        _, _, terminated, _, info = env.step(zero)
        assert not terminated, info["termination"]
        penalties.append(info.get("reward/fall_penalty", 0.0))
    assert env._fallen and env._get_up_falls == 1
    assert penalties.count(env.cfg.reward.fall_penalty) == 1 and sum(penalties) == pytest.approx(env.cfg.reward.fall_penalty)
    assert info["teacher_skill"] == GetUpActor.SKILL == "fall_pad"
    env.cfg.terrain.skill_action_noise = {**env.cfg.terrain.skill_action_noise, "fall_pad": 0.5}
    assert env._action_noise_scale() == pytest.approx(0.5)
    terms = {k[len("reward/"):] for k, v in info.items() if k.startswith("reward/") and v}
    assert "get_up_time" in terms and terms <= rewards.MANTLE_TERMS


def test_standing_hands_back_to_the_course_and_the_module_counts_failed():
    """Stood ``get_up_hold`` s on the floor, the robot is up: the course's rules again (a fall would
    end it again only if not got up from), the get-up's time noted for the log, and the module it fell
    on counts failed when passed, as the fall that ended it did before."""
    env = procedural("run")
    env.reset(seed=0)
    env._target_index = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == "run")
    module = env._waypoint_module(env._target_index)
    env._fall_down()
    assert env._fallen and env._teacher_skill() == "fall_pad"
    floor = float(env._waypoints[env._target_index][2])
    stand_pose = GET_UP.pose("getup_stand", 0.0)
    env.data.qpos[0:3] = stand_pose.offset + (float(env.data.qpos[0]), float(env.data.qpos[1]), floor)
    env.data.qpos[3:7] = stand_pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = stand_pose.qpos[4:]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    assert GetUpActor.standing_on(env, floor)
    hold = int(np.ceil(env.cfg.termination.get_up_hold / env.dt - 1e-9))
    for step in range(hold):
        env._get_up_step(floor)
        assert env._fallen == (step < hold - 1)
    assert len(env._get_up_times) == 1 and env._teacher_skill() != "fall_pad"
    env._record_module(module, True)
    assert env._module_results[-1][:2] == ("run", False)


def test_stall_still_ends_a_fall_not_got_up_from():
    """Down, the stall clock runs from the fall: lying there ``get_up_stall_steps`` (4 s, the run's
    3.75) ends the episode as a stall."""
    env = procedural("run")
    env.reset(seed=0)
    env.data.qpos[0] += 2.0
    lie(env, "getup_supine")
    zero = np.zeros(env.action_space.shape)
    reasons = []
    term = env.cfg.termination
    assert term.get_up_stall_steps == tasks.GET_UP_STALL_STEPS > term.stall_steps
    for _ in range(term.recovery_grace_steps + term.get_up_stall_steps + 5):
        _, _, terminated, truncated, info = env.step(zero)
        if terminated or truncated:
            reasons.append(info["termination"])
            break
    assert reasons == ["stall"] and env._get_up_falls == 1
    assert env._step_count > term.recovery_grace_steps + term.stall_steps
    assert info["get_up_falls"] == 1.0 and info["get_up_share"] == 0.0


@pytest.mark.parametrize("skill", ["tunnel", "beam"])
def test_a_fall_on_an_exempt_module_still_ends_the_episode(skill):
    """On the modules ``get_up_exempt_skills`` names a fall ends the episode as before."""
    env = procedural(skill)
    env.reset(seed=0)
    env._target_index = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == skill)
    assert not env._may_get_up(float(env._waypoints[env._target_index][2]))


def test_a_tilt_in_the_tunnel_is_got_up_from_but_a_low_crouch_still_ends():
    """The tunnel (``get_up_tilt_only_skills``; the user, 2026-12-16): a torso tipped over is a fall to
    get up from, even under the roof; too low (a height ending) still ends the episode, as a healthy
    pass crouches that low. The beam, not named, ends both."""
    assert tasks.procedural_cfg().termination.get_up_tilt_only_skills == tasks.GET_UP_TILT_ONLY_SKILLS == ("tunnel",)
    env = procedural("tunnel")
    env.reset(seed=0)
    env._target_index = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == "tunnel")
    floor = float(env._waypoints[env._target_index][2])
    assert env._may_get_up(floor, "bad_orientation")
    assert not env._may_get_up(floor, "bad_height") and not env._may_get_up(floor)
    env._steps_since_ceiling = 0  # under the roof
    assert env._may_get_up(floor, "bad_orientation") and not env._may_get_up(floor, "bad_height")
    assert not env._may_get_up(floor - env.cfg.termination.get_up_pit_depth - 0.05, "bad_orientation")  # a pit still ends it
    beam = procedural("beam")
    beam.reset(seed=0)
    beam._target_index = next(i for i in range(len(beam._waypoints)) if beam.terrain.modules[beam._waypoint_module(i)] == "beam")
    assert not beam._may_get_up(float(beam._waypoints[beam._target_index][2]), "bad_orientation")


@pytest.mark.parametrize("stage, handed_over", [("getup_hands_knees", True), ("getup_prone", False)])
def test_a_tilt_in_the_tunnel_hands_over_to_the_get_up_after_the_grace(stage, handed_over):
    """Down in the tunnel past ``recovery_grace_steps``, low as well: the torso level on hands and knees
    (0.01 up) is tipped past the tilt limit, a fall to get up from; lying on the front the pelvis
    reads ~0.5 up, inside the limit, so only the height rule fires and the episode ends, as a crouch
    that low would."""
    env = procedural("tunnel")
    env.reset(seed=0)
    env._target_index = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == "tunnel")
    lie(env, stage, x=float(env._waypoints[env._target_index][0]) - 3.0)
    zero = np.zeros(env.action_space.shape)
    ended = None
    for _ in range(env.cfg.termination.recovery_grace_steps + 10):
        _, _, terminated, _, info = env.step(zero)
        if terminated:
            ended = info["termination"]
            break
    if handed_over:
        assert ended is None and env._fallen and env._get_up_falls == 1
    else:
        assert ended == "bad_height" and not env._fallen


def test_a_fall_on_the_climb_module_is_got_up_from():
    """The climb module, a block stepped up onto, gets up from a fall at its foot and on its top."""
    env = procedural("climb")
    env.reset(seed=0)
    first = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == "climb")
    for index in (first, first + 1):
        env._target_index = index
        assert env._module_skill() == "climb"
        assert env._may_get_up(float(env._waypoints[max(index - 1, 0)][2]))  # at its foot
        assert env._may_get_up(float(env._waypoints[index][2]))  # on its top
    env._target_index = first
    env._activate_stage_set(first)  # as reaching the waypoint before it does
    lie(env, x=float(env._waypoints[first][0]) - 1.0)
    zero = np.zeros(env.action_space.shape)
    for _ in range(env.cfg.termination.recovery_grace_steps + 10):
        down = env._fallen
        _, _, terminated, _, info = env.step(zero)
        assert not terminated, info["termination"]
        if down:  # the step-up's poses do not pay a get-up beside its block
            assert info.get("reward/stage_pose", 0.0) == 0.0
    assert env._fallen and env._get_up_falls == 1


def test_a_fall_into_a_pit_still_ends_the_episode():
    """Deeper than ``get_up_pit_depth`` below the waypoints' floors is a pit: no get-up there."""
    env = procedural("run")
    env.reset(seed=0)
    floor = min(float(env._waypoints[max(env._target_index - 1, 0)][2]), float(env._waypoints[env._target_index][2]))
    assert env._may_get_up(floor)
    assert not env._may_get_up(floor - env.cfg.termination.get_up_pit_depth - 0.05)


def test_while_down_the_observation_shows_the_pads_waypoints(env):
    """Down on a course, the waypoints observed are the pad's (``GetUpActor.SEEN_WAYPOINTS`` ahead of
    where it fell, toward the active waypoint): the teacher lay still with a course's 5-10 m on. Up
    again, the course's own."""
    env.reset(seed=0)
    spot = actor(env)
    assert np.allclose(env._waypoints[env._target_index:, 0] - spot.riser_x, GetUpActor.SEEN_WAYPOINTS)
    course = procedural("run")
    course.reset(seed=0)
    course.data.qpos[0] += 2.0
    lie(course)
    target = course._target().copy()
    course._fall_down()
    obs = course._compute_observation()
    seen = obs[course._observation_slices["waypoint_command"]].reshape(-1, 3)
    from g1_parkour import mdp
    world = (mdp.quat_to_mat(course.root_quat) @ seen.T).T + course.root_pos
    toward = (target[:2] - course.root_pos[:2]) / np.linalg.norm(target[:2] - course.root_pos[:2])
    assert np.allclose(world[:, :2], course.root_pos[:2] + np.outer(GetUpActor.SEEN_WAYPOINTS, toward), atol=0.01)
    course._fallen = False
    obs = course._compute_observation()
    seen = obs[course._observation_slices["waypoint_command"]].reshape(-1, 3)
    assert np.allclose((mdp.quat_to_mat(course.root_quat) @ seen[0]) + course.root_pos, target, atol=0.01)


def course_fall_env(skill: str = "run", level: float = 0.5, sink: float = 0.05) -> ParkourEnv:
    """CatastrophicFall with every episode at one course fall: lying face down 1 m before the first
    waypoint of a ``skill`` module at ``level``, ``sink`` m lower than at rest (into the floor)."""
    from dataclasses import replace

    cfg = tasks.catastrophic_fall_cfg()
    cfg.events = replace(cfg.events, course_fall_share=1.0)
    env = ParkourEnv(cfg)
    pose = GET_UP.pose("getup_prone", 0.0)
    env._course_falls = (CourseFall(skill, level, 0, pose.offset + (-1.0, 0.0, -sink), pose.qpos, pose.qvel, "test"),)
    return env


def test_course_falls_are_drawn_by_their_modules_recent_failures():
    """``course_fall_by_failure`` (CatastrophicFall's, the user, 2026-12-16): a module's weight is
    ``REVIEW_FLOOR`` plus the failure rate of its last course falls, one of its falls drawn at random;
    none tried counts as half failed, so new modules come as often as each other. Procedural has none."""
    from collections import deque

    assert tasks.catastrophic_fall_cfg().events.course_fall_by_failure
    assert not tasks.procedural_cfg().events.course_fall_by_failure
    env = course_fall_env("run")
    pose = GET_UP.pose("getup_prone", 0.0)
    falls = {skill: CourseFall(skill, 0.5, 0, pose.offset + (-1.0, 0.0, 0.0), pose.qpos, pose.qvel, "test")
             for skill in ("run", "hurdle")}
    env._course_falls = tuple(falls.values())
    env._course_fall_results = {skill: deque(maxlen=20) for skill in falls}
    assert env._course_fall_weights() == pytest.approx({"run": 0.6, "hurdle": 0.6})
    env._course_fall_results["run"].extend([True] * 20)  # gets up from every run fall
    env._course_fall_results["hurdle"].extend([False] * 20)  # from no hurdle fall
    weights = env._course_fall_weights()
    assert weights["run"] == pytest.approx(env.REVIEW_FLOOR + 1 / 22) and weights["hurdle"] == pytest.approx(env.REVIEW_FLOOR + 21 / 22)
    rng = np.random.default_rng(0)
    drawn = [env._draw_course_fall(rng, None).skill for _ in range(1000)]
    assert 0.8 < drawn.count("hurdle") / len(drawn) < 0.95  # 1.05 / 1.145 = 0.92
    env.close()


def test_a_course_falls_ending_is_counted_for_its_module():
    """Lying still to the stall: one failed course fall on its module's record."""
    from collections import deque

    env = course_fall_env("run", sink=0.0)
    env._course_fall_results = {"run": deque(maxlen=20)}
    env.reset(seed=0)
    zero = np.zeros(env.action_space.shape)
    for _ in range(env.cfg.termination.get_up_stall_steps + 50):
        _, _, terminated, truncated, info = env.step(zero)
        if terminated or truncated:
            break
    assert info["termination"] == "stall" and list(env._course_fall_results["run"]) == [False]
    env.close()


def test_the_specialist_trains_on_procedurals_own_falls_eight_in_ten_at_1_8_to_6_5_metres_a_second():
    """0.6 of its episodes on course falls until 2026-12-15, 0.8 since (the user), and courses at
    1.8-6.5 m/s (2-6.5 until the ledge's 1.8, 2026-12-17), the speed command Procedural shows while down."""
    cfg = tasks.catastrophic_fall_cfg()
    assert cfg.events.course_fall_share == tasks.FALL_COURSE_SHARE == pytest.approx(0.8)
    assert cfg.course_speed_range == tasks.FALL_SPEED_RANGE == (1.8, 6.5) and not cfg.skill_speed_curriculum
    low, high = tasks.FALL_SPEED_RANGE
    procedural = tasks.procedural_cfg()
    for speeds in (procedural.course_speed_range, *procedural.course_skill_speed_ranges.values()):
        assert low <= speeds[0] and speeds[1] <= high  # every speed Procedural can show while down
    # 3 s down on the specialist's own falls (catastrophic_fall_0.0.5, the user), Procedural's 6 s
    assert cfg.termination.get_up_stall_steps == tasks.FALL_STALL_STEPS == 200
    assert tasks.GET_UP_STALL_STEPS == 267  # Procedural's 4 s (the user, 2026-12-15)
    assert tasks.procedural_cfg().termination.get_up_stall_steps == tasks.GET_UP_STALL_STEPS


def test_a_fall_on_the_start_pad_lies_on_the_pad_with_a_run_after_it():
    """procedural_0.0.35 fell 130 of 793 times on the start pad, in its sprint start (2026-12-15): no
    module to build like it, so the pad and a plain run (``COURSE_FALL_PAD_MODULE``), the robot at
    its offset from the pad's own waypoint, down."""
    from g1_parkour.terrain.parkour import START_PAD

    env = course_fall_env(START_PAD, level=0.3)
    try:
        env.reset(seed=0)
        assert env.terrain.modules == [START_PAD, ParkourEnv.COURSE_FALL_PAD_MODULE] == ["start_pad", "run"]
        pad = np.flatnonzero(env.terrain.waypoint_modules == 0)
        assert len(pad) and env._target_index == int(pad[0])
        assert np.allclose(env.data.qpos[0:2], env._waypoints[pad[0]][:2] + env._course_falls[0].offset[:2])
        assert env._fallen and env._teacher_skill() == "fall_pad"
    finally:
        env.close()


@pytest.mark.parametrize("skill", ["run", "stairs_up"])
def test_a_course_fall_starts_down_on_a_module_like_its_own(skill):
    """A course fall builds a course of its module at its level, lies at its offset from the same
    waypoint, lifted out of the surface, down as Procedural's get-up is (the fall pad's teacher and
    waypoints); the next pad episode builds the pad again."""
    from dataclasses import replace

    env = course_fall_env(skill, level=0.4)
    env.reset(seed=0)
    fall = env._course_falls[0]
    assert env.terrain.modules == ["start_pad", skill] and env.terrain.module_levels[1] == pytest.approx(0.4)
    first = int(np.flatnonzero(env.terrain.waypoint_modules == 1)[0])
    assert env._target_index == first
    assert np.allclose(env.data.qpos[0:2], env._waypoints[first][:2] + fall.offset[:2])
    depths = [c.dist for c in env.data.contact[:env.data.ncon]
              if (c.geom1 in env._robot_geom_ids) != (c.geom2 in env._robot_geom_ids)]
    assert not depths or min(depths) >= -1e-4
    if skill == "run":  # flat: lifted out of the floor it was sunk into
        assert env.data.qpos[2] > env._waypoints[first][2] + fall.offset[2]
    assert env._fallen and env._get_up_falls == 1 and env._teacher_skill() == "fall_pad"
    assert env._get_up_waypoints is not None
    env.cfg.events = replace(env.cfg.events, course_fall_share=0.0)
    env.reset(seed=1)
    assert env.terrain.modules == ["start_pad", "fall_pad"] and not env._fallen and env._course_fall is None


def test_standing_up_is_a_course_falls_goal():
    """Stood ``get_up_hold`` s, a course fall ends at its goal, paid its bonus, counted got up."""
    env = course_fall_env()
    env.reset(seed=0)
    floor = float(env._waypoints[env._target_index][2])
    pose = GET_UP.pose("getup_stand", 0.0)
    env.data.qpos[0:3] = pose.offset + (float(env.data.qpos[0]), float(env.data.qpos[1]), floor)
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    zero = np.zeros(env.action_space.shape)
    for _ in range(int(np.ceil(env.cfg.termination.get_up_hold / env.dt)) + 5):
        _, _, terminated, truncated, info = env.step(zero)
        if terminated or truncated:
            break
    assert info["termination"] == "goal" and info["reward/goal_bonus"] == env.cfg.reward.goal_bonus
    assert info["get_up_share"] == 1.0


def test_a_course_fall_not_got_up_from_stalls_and_moves_no_level():
    """Lying there, a course fall stalls at ``get_up_stall_steps``; its module is practice
    (``course_fall``): no level, not even one for a skill the specialist never trains."""
    env = course_fall_env()
    env.reset(seed=0)
    levels = dict(env._skill_difficulty)
    zero = np.zeros(env.action_space.shape)
    for _ in range(env.cfg.termination.get_up_stall_steps + 5):
        _, _, terminated, truncated, info = env.step(zero)
        if terminated or truncated:
            break
    assert info["termination"] == "stall" and env._step_count == env.cfg.termination.get_up_stall_steps
    assert info["module_results"] == [] and info["module_practice_results"] == [("run", False, "course_fall")]
    assert env._skill_difficulty == levels and "run" not in env._skill_difficulty



def test_a_course_fall_far_into_its_surface_builds_the_module_again():
    """A fall that would need over ``COURSE_FALL_MAX_LIFT`` of lift gets another build of its module,
    ``COURSE_FALL_TRIES`` in all (a flat run's every build lifts the same, so the last is kept)."""
    env = course_fall_env(sink=0.5)
    env.reset(seed=0)
    resets = env._reset_count
    env.reset(seed=1)
    assert env._reset_count - resets == ParkourEnv.COURSE_FALL_TRIES
    assert env._fallen and env._course_fall is not None
    shallow = course_fall_env(sink=0.05)
    shallow.reset(seed=0)
    resets = shallow._reset_count
    shallow.reset(seed=1)
    assert shallow._reset_count - resets == 1


def test_a_fall_on_a_ledges_run_up_is_got_up_from_but_not_on_the_climb():
    """The ledge left the exempt modules (the user, 2026-12-14): a fall on its run-up, before the
    wall, gets up; one on the climb itself (its ``LedgeActor`` relaxing the posture) still ends."""
    env = procedural("ledge")
    env.reset(seed=0)
    env._target_index = next(i for i in range(len(env._waypoints)) if env.terrain.modules[env._waypoint_module(i)] == "ledge")
    floor = float(env._waypoints[max(env._target_index - 1, 0)][2])
    assert env._module_skill() == "ledge" and env._may_get_up(floor)
    env._climbing = True
    assert not env._may_get_up(floor)
