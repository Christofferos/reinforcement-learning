"""The recovery-roll specialist (2026-12-04, the user): its drop (``terrain.parkour.
mod_recovery_roll``), the roll on its landing (``RollActor``, ``climb_starts.RECOVERY_ROLL``) and its
task (``tasks.recovery_roll_cfg``)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import (  # noqa: E402
    CAT_LEAP_TAKEOFF, RECOVERY_ROLL, RECOVERY_ROLL_POSES, ROLL_DROP_RANGE, ROLL_DROPS, ROLL_GAP_RANGE, ROLL_RUN_SPEED,
    ROLL_GAP_DROPS, ROLL_TAKEOFF_UP, roll_drop_at, roll_drop_draw, roll_gap, roll_landing_x,
)
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import RollActor  # noqa: E402
from g1_parkour.terrain.parkour import (  # noqa: E402
    DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, MODULES, ROLL_LANDING, ROLL_RUN, ROLL_STOOD_LEAD, ROLL_TOWER_STEP, PLATFORM_THICKNESS, Cursor,
    mod_recovery_roll,
)


@pytest.fixture(scope="module")
def env():
    """Started from the hand-set poses only (no reference clip, ``StageSet.clip``): the roll's rules
    are checked on them."""
    env = ParkourEnv(tasks.recovery_roll_cfg())
    env._clip = lambda stage, made: None
    return env


@pytest.fixture(scope="module")
def clip_env():
    """The task as trained: stage starts along the roll's reference clip, tracked to its end."""
    return ParkourEnv(tasks.recovery_roll_cfg())


def actor(env) -> RollActor:
    return next(a for a in env._actors if isinstance(a, RollActor))


def place(env, stage: str, qvel: bool = False) -> None:
    """The robot in ``stage``'s pose on the course's drop, still (or at the pose's own speed)."""
    edge = actor(env)
    pose = RECOVERY_ROLL.pose(stage, edge.rise)
    env.data.qpos[0:3] = pose.offset + (edge.riser_x, edge.y, edge.top_z)
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    env.data.qvel[:] = 0.0
    if qvel:
        env.data.qvel[0:6] = pose.qvel[:6]
    mujoco.mj_forward(env.model, env.data)


def before_edge(env) -> None:
    """The robot still in the take-off pose 1 m before the edge, up on the tower: running up."""
    edge = actor(env)
    place(env, "roll_takeoff")
    env.data.qpos[0] = edge.riser_x - 1.0
    mujoco.mj_forward(env.model, env.data)


def turn_face_down(env) -> None:
    """The robot where it is, turned face down about the course's axis (chest toward the floor)."""
    quat, turn = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([1.0, 0.0, 0.0]), np.pi)
    mujoco.mju_mulQuat(quat, turn, env.data.qpos[3:7].copy())
    env.data.qpos[3:7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def arrive_on_back(env) -> RollActor:
    """The robot a few steps into the back pose's motion, as a roll arrives there (placed still, the
    high-hipped pose rests on its thighs with no trunk geom down), ``rolled`` cleared first."""
    env.reset(seed=0, options={"climb_stage": "roll_back"})
    edge = actor(env)
    edge.rolled = False
    for _ in range(8):
        env.step(np.zeros(env.action_space.shape))
    return edge


@pytest.mark.parametrize("d, top", [(0.0, ROLL_DROP_RANGE[0]), (0.5, np.mean(ROLL_DROP_RANGE)), (1.0, ROLL_DROP_RANGE[1])])
def test_the_drop_is_a_tower_over_a_pit_and_a_landing_with_a_held_waypoint_2_m_short_of_its_end(d, top):
    """A tower top ``ROLL_RUN`` long, waypoints along it, ending at an edge, a pit ``roll_gap`` long (3-5 m), then a
    landing ``drop`` lower (drawn up to the level's, 3-11 m) ending ``ROLL_LANDING`` past the edge, wide; a
    ``RollActor`` at the edge with the roll's poses, its held waypoint ``ROLL_STOOD_LEAD`` short of the
    landing's end and the end the next, where the course goes on; experimental, in no course that does not ask (2026-12-10, the user)."""
    c = Cursor(x=3.0, y=0.2, z=0.1)
    out = mod_recovery_roll(np.random.default_rng(0), d, c)
    (edge,) = out.actors
    drop = edge.rise
    assert drop in ROLL_DROPS and drop <= top and roll_drop_at(d) == pytest.approx(top)
    top, landing = out.boxes
    assert isinstance(edge, RollActor) and edge.stage_set == "recovery_roll"
    assert edge.riser_x == pytest.approx(3.0 + ROLL_RUN) and edge.top_z == pytest.approx(0.1 - drop)
    assert top.pos[0] + top.size[0] == pytest.approx(edge.riser_x) and top.pos[2] + top.size[2] == pytest.approx(0.1)
    assert landing.pos[0] - landing.size[0] == pytest.approx(edge.riser_x + roll_gap(drop))
    assert landing.size[2] * 2 == pytest.approx(PLATFORM_THICKNESS) == top.size[2] * 2  # slabs, as the start pad
    assert roll_gap(drop) == pytest.approx(np.interp(drop, ROLL_GAP_DROPS, ROLL_GAP_RANGE))
    assert roll_landing_x(drop) > roll_gap(drop) + 1.0  # the take-off's flight carries well over the pit
    assert landing.pos[2] + landing.size[2] == pytest.approx(0.1 - drop) and landing.size[1] * 2 >= 4.0
    stood_x = c.x - ROLL_STOOD_LEAD
    # Along the tower's top every ROLL_TOWER_STEP m to its edge, at its height (2026-12-16), then the landing's two.
    tower = [(pytest.approx(3.0 + x), 0.2, pytest.approx(0.1)) for x in (3.0, 6.0, 9.0)]
    assert ROLL_TOWER_STEP == 3.0 and tower[-1][0] == edge.riser_x
    assert out.waypoints == [*tower, (pytest.approx(stood_x), 0.2, pytest.approx(0.1 - drop)), (c.x, 0.2, pytest.approx(0.1 - drop))]
    assert edge.waypoint_xs == (pytest.approx(stood_x), c.x) and edge.waypoint_x == pytest.approx(stood_x)
    assert ROLL_STOOD_LEAD == 2.0
    assert c.x == pytest.approx(edge.riser_x + ROLL_LANDING) and c.z == pytest.approx(0.1 - drop)
    assert edge.at_wall is not None and edge.x_range == pytest.approx((edge.riser_x - 1.5, c.x))
    assert MODULES["recovery_roll"] is mod_recovery_roll
    assert "recovery_roll" in EXPERIMENTAL_SKILLS and "recovery_roll" not in DEFAULT_SKILLS


def test_each_course_draws_its_drop_up_to_its_level():
    """Any of the 3-11 m drops, each as likely, up to the level's highest (the user, 2026-12-12: way
    more varied; the level alone set it until then, 7 m at level 0 to 11 m at level 1); the pit 3 m
    up to 7 m drops, growing to 5 m at 11 m, and every jump clears it by a metre or more."""
    assert ROLL_DROPS == tuple(np.arange(3.0, 11.01, 0.5))
    rng = np.random.default_rng(0)
    assert {roll_drop_draw(rng, 0.0) for _ in range(50)} == {3.0}
    assert {roll_drop_draw(rng, 0.5) for _ in range(400)} == {r for r in ROLL_DROPS if r <= 7.0}
    draws = [roll_drop_draw(rng, 1.0) for _ in range(3400)]
    assert set(draws) == set(ROLL_DROPS) and max(np.unique(draws, return_counts=True)[1]) < 260  # ~200 each
    assert [roll_gap(r) for r in (3.0, 7.0, 9.0, 11.0)] == pytest.approx([3.0, 3.0, 4.0, 5.0])
    assert all(roll_landing_x(r) > roll_gap(r) + 1.0 for r in ROLL_DROPS)


def test_the_poses_are_laid_out_past_the_edge_for_each_drop():
    """The take-off is the cat leap's, its drive foot just before the edge up on the tower, launching
    at the run's speed and a long jump's spring; the drop pose hangs over the landing where the feet
    are about to land, on the flight's arc (its time down from the take-off, falling and moving on as
    the arc has it then); the floor poses follow in order from where the feet land, further out the
    higher the drop. The drop, the shoulder, the over, the back and the sit are targets only, all
    started in motion; standing never. The crouch at the edge is gone (2026-12-10), the exit over the
    far hip too, for the push off both hands and the squat (2026-12-11)."""
    assert RECOVERY_ROLL.order == ("roll_takeoff", "roll_drop", "roll_land", "roll_reach", "roll_shoulder",
                                   "roll_back", "roll_sit", "roll_push", "roll_squat", "roll_stand")
    assert RECOVERY_ROLL.path("roll_over") == ("roll_over", "roll_back", "roll_sit", "roll_push", "roll_squat", "roll_stand")
    assert RECOVERY_ROLL.start_stages({}) == ("roll_squat", "roll_push", "roll_sit", "roll_back", "roll_over", "roll_shoulder", "roll_reach",
                                              "roll_land", "roll_drop", "roll_takeoff")
    assert RECOVERY_ROLL.run_in == "roll_takeoff" and RECOVERY_ROLL.planted == ("roll_takeoff",)
    assert set(RECOVERY_ROLL.target_only) == {"roll_drop", "roll_shoulder", "roll_over", "roll_back", "roll_sit"}
    for drop in (ROLL_DROPS[0], 9.0, ROLL_DROPS[-1]):
        poses = {stage: RECOVERY_ROLL.pose(stage, drop) for stage in (*RECOVERY_ROLL.order, "roll_over")}
        assert all(pose.rise == pytest.approx(drop) for pose in poses.values())
        takeoff, drop_pose = poses["roll_takeoff"], poses["roll_drop"]
        assert np.allclose(takeoff.qpos, CAT_LEAP_TAKEOFF.qpos) and 0.0 < takeoff.offset[0] < 0.2
        assert takeoff.offset[2] == pytest.approx(drop + CAT_LEAP_TAKEOFF.offset[2])
        assert takeoff.qvel[0] == pytest.approx(ROLL_RUN_SPEED) and takeoff.qvel[2] == pytest.approx(ROLL_TAKEOFF_UP)
        # On the arc: the mean velocity carries the root from the take-off to the drop pose in the
        # flight's time (gravity's constant pull), and the drop pose is falling and moving on.
        assert drop_pose.qvel[0] == pytest.approx(ROLL_RUN_SPEED) and drop_pose.qvel[2] < -7.5  # -8 m/s from 3 m
        t = (ROLL_TAKEOFF_UP - drop_pose.qvel[2]) / 9.81
        carried = t * (takeoff.qvel[:3] + drop_pose.qvel[:3]) / 2  # along and down (the poses' y differ by 2 mm)
        assert np.allclose((drop_pose.offset - takeoff.offset)[[0, 2]], carried[[0, 2]], atol=1e-6)
        assert roll_gap(drop) < drop_pose.offset[0] < roll_landing_x(drop)
        # Each floor pose laid out further on than the last (its root where it was made about that spot).
        along = [poses[stage].offset[0] - RECOVERY_ROLL_POSES[stage][0][0] for stage in RECOVERY_ROLL.order[2:]]
        assert along == sorted(along) and along[0] == pytest.approx(roll_landing_x(drop))
        for stage, rate in (("roll_shoulder", 3.0), ("roll_over", 4.0), ("roll_back", 4.0), ("roll_sit", 2.5)):
            assert np.linalg.norm(poses[stage].qvel[3:6]) == pytest.approx(rate) and poses[stage].qvel[0] > 0
        for stage, speed in (("roll_land", 3.0), ("roll_reach", 2.5), ("roll_push", 1.0), ("roll_squat", 0.8)):  # the jump's momentum kept (2026-12-10)
            assert poses[stage].qvel[0] == pytest.approx(speed) and not np.any(poses[stage].qvel[1:])
    assert RECOVERY_ROLL.pose("roll_land", ROLL_DROPS[-1]).offset[0] > RECOVERY_ROLL.pose("roll_land", ROLL_DROPS[0]).offset[0]
    # Between the layouts, the lower one's.
    assert RECOVERY_ROLL.pose("roll_land", 7.2).offset[0] == pytest.approx(RECOVERY_ROLL.pose("roll_land", 7.0).offset[0])


def test_most_episodes_start_from_a_stage_and_no_fall_ends_one(env):
    """Three in four starts are a stage on the drop, the squat (the curriculum's first frontier)
    most; the height and tilt rules are off, so a start lying on the landing runs on."""
    stages = []
    for seed in range(40):
        env.reset(seed=seed)
        # A stage start's target is the stood waypoint; else the start pad's first, then the tower's (ROLL_TOWER_STEP).
        index = env._target_index if env._start_stage else env._target_index + 1 + round(ROLL_RUN / ROLL_TOWER_STEP)
        assert env._stood_for(index) is actor(env)
        stages.append(env._start_stage)
    assert stages.count(None) < 20 and "roll_stand" not in stages
    assert max(set(stages) - {None}, key=stages.count) == "roll_squat"
    env.reset(seed=0, options={"climb_stage": "roll_back"})
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated, info["termination"]
    env.reset(seed=0, options={"climb_stage": "roll_shoulder"})  # started moving (0.0.5)
    assert env.data.qvel[0] > 0.5


def test_the_waypoint_counts_only_after_a_roll_and_half_a_second_standing(env):
    """Standing on the landing without having rolled never counts (a stiff landing); after the
    trunk has been down over on the landing it counts 0.5 s of standing later, not before."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    hold = int(np.ceil(RollActor.STAND_HOLD / env.dt - 1e-9))  # 34 steps of 0.015 s: 33 are 0.495 s
    place(env, "roll_stand")
    assert edge.standing(env) and not edge.rolling_now(env)
    assert not any(env._advance_waypoint() for _ in range(2 * hold)) and not edge.rolled
    edge = arrive_on_back(env)
    assert edge.rolled and not edge.up
    place(env, "roll_stand")
    reached = [env._advance_waypoint() for _ in range(hold)]
    assert reached[-1] and not any(reached[:-1]) and edge.up
    assert env._module_results == []  # the landing's end, its second waypoint, is still ahead (ROLL_STOOD_LEAD)
    assert env._advance_waypoint()  # stood already: the end counts too
    assert env._module_results == [("recovery_roll", True, "stage_roll_back", None)]
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    assert not actor(env).rolled and not actor(env).up


def test_the_pose_score_climbs_the_roll_in_order(env):
    """``stage_pose`` scores the poses along the line from the one started at: each pose placed on
    the drop reads as reached (its own distance 0), one stage at a time, the score ending at the
    last stage (30 a stage at the task's weight), and the shoulder pose, a target only, counts on
    the way like the rest."""
    env.reset(seed=0, options={"climb_stage": "roll_takeoff"})
    order = RECOVERY_ROLL.order
    assert env._pose_order == order and env._pose_stage == 0
    gains = []
    for stage in order[1:]:
        place(env, stage)
        gains.append(env._pose_step())
        assert env._pose_stage >= order.index(stage)  # the reach and the shoulder, 0.18 m apart, may count together
    assert gains[0] == 0.0 and all(gain >= -0.05 for gain in gains[1:])  # the first step only sets the score
    assert sum(1 for gain in gains[1:] if gain > 0) >= len(gains) - 2  # the reach and the shoulder may count together
    assert env._pose_best == pytest.approx(len(order) - 1)
    assert env.cfg.reward.stage_pose == 30.0 and env.cfg.reward.head_contact == -3.0 and not env.cfg.reward.stage_pose_skip
    assert env.cfg.reward.stage_pose_max_leap == 1
    assert env.cfg.termination.bad_height is False and env.cfg.termination.bad_orientation is False


def test_the_back_and_the_sit_continue_the_shoulder_roll(env):
    """The over and the back (the user, 2026-12-04) are the shoulder entry rolled on, the hips over
    the top and then the back down straight along the course: the same side down (the right upper arm lower than the left in both), the trunk
    turned from forward-down to back along the course within ~20 deg of its line, the hips up over
    the shoulders; then the sit comes down onto the seat with the trunk tucked forward and curling
    up and both hands pushing into the floor behind the hips, before the exit."""
    env.reset(seed=0, options={"climb_stage": "roll_takeoff"})
    m, d = env.model, env.data
    heights = {}
    for stage in ("roll_shoulder", "roll_over", "roll_back"):
        place(env, stage)
        right, left = (d.xpos[m.body(f"{side}_upper_arm").id][2] for side in ("right", "left"))
        assert stage == "roll_over" or right < left, stage  # pitched 35 deg over, the over's shoulders are about level
        heights[stage] = (float(d.xpos[m.body("pelvis").id][0]), float(d.xpos[m.body("pelvis").id][2]) - actor(env).top_z)
    # The over (the user, 2026-12-04/05): the hips between the entry's and the back's along the course,
    # and over the top; the back's hips stay high too from 2026-12-08 (a transit, not a stop).
    assert heights["roll_shoulder"][0] < heights["roll_over"][0] < heights["roll_back"][0]
    assert heights["roll_over"][1] > heights["roll_shoulder"][1] - 0.05 and heights["roll_back"][1] > 0.4
    up = d.xmat[env._root_body_id].reshape(3, 3)[:, 2].copy()  # the back's trunk axis toward the head
    assert up[0] < -0.6 and abs(up[1]) < 0.35 * abs(up[0])
    pelvis, torso = (float(d.xpos[m.body(name).id][2]) for name in ("pelvis", "torso"))
    assert pelvis > torso  # the hips still over the shoulders after the 15 deg tilt forward
    # The seat as the policy sits (2026-12-12, the user): the butt down, the trunk upright, the hands
    # on the floor behind the hips and the legs out, the feet ~0.6 m ahead of the hips.
    place(env, "roll_sit")
    pelvis = d.xpos[m.body("pelvis").id].copy()
    assert pelvis[2] - actor(env).top_z < 0.25 and float(d.xmat[env._root_body_id, 8]) > 0.95
    for side in ("right", "left"):
        hand = d.geom_xpos[m.geom(f"{side}_hand").id]
        assert hand[2] - actor(env).top_z < 0.08 and hand[0] < pelvis[0]  # on the floor, behind the hips
        assert 0.5 < d.xpos[m.body(f"{side}_foot").id][0] - pelvis[0] < 0.7
    gaps, reach = env._pose_reach(actor(env))
    assert reach.min() >= 0.2


def test_running_past_the_landing_without_a_roll_ends_the_episode(env):
    """A stiff landing run on past the landing's end ends the episode (``no_roll``); the same
    place reached after a roll does not."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    place(env, "roll_stand")
    env.data.qpos[0] = edge.x_range[1] + 0.2
    mujoco.mj_forward(env.model, env.data)
    assert edge.terminates(env) == "no_roll"
    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
    assert terminated and info["termination"] == "no_roll"
    assert info["reward/fall_penalty"] == pytest.approx(-40.0)  # charged as a fall (2026-12-05)
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    edge.rolled = True
    place(env, "roll_stand")
    env.data.qpos[0] = edge.x_range[1] + 0.2
    mujoco.mj_forward(env.model, env.data)
    assert edge.terminates(env) == ""


def test_starts_past_the_roll_count_as_rolled_and_hold_the_stall(env):
    """A start from the over, the back, the sit, the push or the squat has rolled already (recovery_roll_0.0.1's
    exit starts could never pass); one from the reach or before has not. While down after the roll
    the stall clock holds, as on the get-up's pad."""
    for stage, rolled in (("roll_squat", True), ("roll_push", True), ("roll_sit", True), ("roll_over", True), ("roll_reach", False), ("roll_takeoff", False)):
        env.reset(seed=0, options={"climb_stage": stage})
        assert actor(env).rolled is rolled, stage
        assert actor(env).holds_stall(env) is rolled, stage
    env.reset(seed=0, options={"climb_stage": "roll_squat"})
    place(env, "roll_stand")
    hold = int(np.ceil(RollActor.STAND_HOLD / env.dt - 1e-9))
    reached = [env._advance_waypoint() for _ in range(hold)]
    assert reached[-1] and not actor(env).holds_stall(env)


def test_a_stiff_run_earns_neither_the_line_nor_speed(env):
    """Standing upright at the landing's end, where the last pose stands, scores at most two poses
    on from the landing (``stage_pose_max_leap`` 1; recovery_roll_0.0.2's sprint collected all 300
    there), and the speed command is 0 from the edge until the robot is up again (``holds_speed``),
    not before the edge."""
    env.reset(seed=0, options={"climb_stage": "roll_takeoff"})
    edge = actor(env)
    before_edge(env)
    assert not edge.holds_speed(env) and env.command_speed > 0  # on the tower, running up
    place(env, "roll_land")
    env._pose_step()
    place(env, "roll_stand")
    env._pose_step()
    assert env._pose_stage <= RECOVERY_ROLL.order.index("roll_land") + 2  # not jumped to standing
    assert edge.holds_speed(env) and env.command_speed == 0.0
    edge.up = True
    assert not edge.holds_speed(env)


def test_a_chest_down_dive_is_no_roll(env):
    """Face down on the landing, low and tilted, does not count as rolled (recovery_roll_0.0.3's
    knee-slide onto the chest); the back pose, on its shoulder with the chest up, does."""
    edge = arrive_on_back(env)
    assert edge.rolling_now(env) or edge.rolled
    place(env, "roll_back")
    env.data.qpos[2] -= 0.1  # the high-hipped pose set down onto its back
    mujoco.mj_forward(env.model, env.data)
    env.data.qpos[2] -= min(0.0, min([c.dist for c in env.data.contact[:env.data.ncon]] or [0.0]))
    mujoco.mj_forward(env.model, env.data)
    assert edge.rolling_now(env)
    # The same place, turned face down about the course's axis (chest toward the floor).
    quat = np.zeros(4); turn = np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([1.0, 0.0, 0.0]), np.pi)
    mujoco.mju_mulQuat(quat, turn, env.data.qpos[3:7].copy())
    env.data.qpos[3:7] = quat
    mujoco.mj_forward(env.model, env.data)
    env.data.qpos[2] -= min(0.0, min([c.dist for c in env.data.contact[:env.data.ncon]] or [0.0]))
    mujoco.mj_forward(env.model, env.data)
    assert float(env.data.xmat[env._root_body_id, 6]) < 0 and not edge.rolling_now(env)


def test_a_stall_on_the_landing_before_the_roll_is_charged_as_a_fall(env):
    """Standing still on the landing without having rolled is a stall charged like no_roll
    (``RollActor.stall_is_fall``); on the platform before the edge, or after the roll, it is not."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    assert edge.stall_is_fall(env)
    edge.rolled = True
    assert not edge.stall_is_fall(env)
    env.reset(seed=0, options={"climb_stage": "roll_takeoff"})
    before_edge(env)
    assert not actor(env).stall_is_fall(env)


def test_the_roll_pays_only_its_own_terms_from_the_edge_until_up(env):
    """From the edge until up again the roll counts as mantling (``RollActor.mantling``, 2026-12-07):
    under ``mantle_climb_only`` the standing terms (upright, heading, base height, angular velocity,
    alive) pay nothing there, the move's own still do; before the edge and once up, all of them."""
    env.reset(seed=0, options={"climb_stage": "roll_takeoff"})
    edge = actor(env)
    before_edge(env)
    assert env.cfg.reward.mantle_climb_only and not edge.mantling(env)  # on the tower
    place(env, "roll_back")
    assert edge.mantling(env)
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    for term in ("upright", "heading", "base_height_low", "angular_velocity", "alive"):
        assert info.get(f"reward/{term}", 0.0) == 0.0
    edge.up = True
    assert not edge.mantling(env)


def test_the_roll_itself_pays_once_when_the_back_first_takes_the_floor(env):
    """The step ``rolled`` first turns true pays ``ledge_milestone`` (50 here) once; a start already
    past the roll pays nothing; the over pose, a side entry, is started but off the course's line."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    assert not actor(env).milestone(env)
    env.reset(seed=0, options={"climb_stage": "roll_back"})  # the back pose in motion, as a roll arrives there
    actor(env).rolled = False  # as if arrived rolling from the reach, not started past the roll
    paid = []
    for _ in range(8):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        paid.append(info.get("reward/ledge_milestone", 0.0))
    assert actor(env).rolled and paid.count(50.0) == 1 and sum(paid) == pytest.approx(50.0)
    env.reset(seed=0, options={"climb_stage": "roll_squat"})
    assert actor(env).rolled and not actor(env).milestone(env)
    env.reset(seed=0, options={"climb_stage": "roll_over"})
    assert env._pose_order[0] == "roll_over" and "roll_over" not in RECOVERY_ROLL.order


def test_a_shoulder_touched_down_while_still_inverted_is_no_roll(env):
    """recovery_roll_0.0.7's trick from the shoulder and reach starts: one upper arm and a foot on
    the floor, the trunk head-down and the chest barely past vertical. Not rolled (``CHEST_UP`` 0.5);
    the same contact with the chest plainly up (the back pose on its shoulder) is."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    place(env, "roll_shoulder")  # head-down on the shoulder, chest sideways
    rot = env.data.xmat[env._root_body_id]
    assert rot[8] < 0 and abs(rot[6]) < 0.5 and not edge.rolling_now(env)
    edge = arrive_on_back(env)
    assert edge.rolled and float(env.data.xmat[env._root_body_id, 6]) >= RollActor.CHEST_UP


def test_turning_on_forward_after_the_roll_pays_and_turning_back_does_not(env):
    """``roll_turn``: down after the roll, the trunk's forward turn about the course's lateral axis
    pays per rad/s up to the cap (the back start's own 4 rad/s, decaying); a backward turn, or any
    turn before the roll, pays nothing."""
    env.reset(seed=0, options={"climb_stage": "roll_back"})
    edge = actor(env)
    edge.rolled = False
    paid = []
    for _ in range(6):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        paid.append(info.get("reward/roll_turn", 0.0))
    assert edge.rolled and max(paid) > 1.0 and all(0.0 <= p <= 0.5 * env.cfg.reward.roll_turn_cap + 1e-6 for p in paid)
    # Turned back the way it came: nothing.
    rot = env.data.xmat[env._root_body_id].reshape(3, 3)
    env.data.qvel[3:6] = rot.T @ np.array([0.0, -8.0, 0.0])
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert info.get("reward/roll_turn", 0.0) == 0.0
    # Turned on past the seat (PAID_TURN): nothing (2026-12-10).
    edge.turn = RollActor.PAID_TURN + 0.1
    env.data.qvel[3:6] = rot.T @ np.array([0.0, 8.0, 0.0])
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert edge.down(env) and info.get("reward/roll_turn", 0.0) == 0.0
    # Before the roll (the reach start, turning forward hard): nothing.
    env.reset(seed=0, options={"climb_stage": "roll_reach"})
    rot = env.data.xmat[env._root_body_id].reshape(3, 3)
    env.data.qvel[3:6] = rot.T @ np.array([0.0, 8.0, 0.0])
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert info.get("reward/roll_turn", 0.0) == 0.0


def test_the_feet_coming_in_to_the_tuck_after_the_roll_pays_once_per_metre(env):
    """``roll_tuck`` (``RollActor.tuck_gain``, the user 2026-12-12): down after the roll with a foot on
    the floor, each new closest the feet come in toward the hips pays per metre, counted from
    ``TUCK_FROM`` in to ``TUCK_AHEAD``: the seat to the tuck pays ~0.46 m; drawing them out again and
    back in, or further in than the tuck, nothing; before the roll, or with no foot down, nothing."""
    env.reset(seed=0, options={"climb_stage": "roll_sit"})
    edge = actor(env)
    assert edge.rolled and edge.down(env)
    place(env, "roll_sit")
    assert env._foot_contacts().any()
    assert edge.tuck_gain(env) == 0.0  # the first step sets the closest
    place(env, "roll_push")
    assert env._foot_contacts().any()
    assert edge.tuck_gain(env) == pytest.approx(RollActor.TUCK_FROM - RollActor.TUCK_AHEAD, abs=0.03)
    place(env, "roll_sit")
    assert edge.tuck_gain(env) == 0.0  # out again
    place(env, "roll_push")
    assert edge.tuck_gain(env) == 0.0  # and in again: no new closest
    place(env, "roll_squat")  # the feet under the hips: past the tuck, nothing more
    assert edge.tuck_gain(env) == 0.0
    # Paid through the reward at its weight, while rolling (MANTLE_TERMS).
    env.reset(seed=0, options={"climb_stage": "roll_sit"})
    edge = actor(env)
    edge.tuck_best = RollActor.TUCK_FROM
    place(env, "roll_push")
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert info["reward/roll_tuck"] > 0.25 * env.cfg.reward.roll_tuck
    # Before the roll: nothing.
    env.reset(seed=0, options={"climb_stage": "roll_reach"})
    edge = actor(env)
    assert not edge.rolled
    place(env, "roll_push")
    assert edge.tuck_gain(env) == 0.0 and edge.tuck_best is None
    # No foot on the floor (the legs over the head on the back): nothing.
    env.reset(seed=0, options={"climb_stage": "roll_back"})
    edge = actor(env)
    place(env, "roll_back")
    assert edge.rolled and not env._foot_contacts().any()
    assert edge.tuck_gain(env) == 0.0 and edge.tuck_best is None


def test_the_poses_turn_the_head_forward_over_in_order(env):
    """Unwrapped along the line, the head angle (``RollActor.head_angle``) rises from the edge
    through head-down to a full turn standing: the roll ``OVER_TURN`` asks for."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    angles = []
    for stage in ("roll_takeoff", "roll_drop", "roll_land", "roll_reach", "roll_shoulder", "roll_back", "roll_sit", "roll_stand"):
        place(env, stage)
        angle = RollActor.head_angle(env)
        if angles:  # nearest turn on from the last
            angle += 2 * np.pi * np.round((angles[-1] - angle) / (2 * np.pi))
        angles.append(angle)
    assert angles[4] < RollActor.OVER_TURN < angles[5]  # over between the shoulder and the back
    assert angles[-1] == pytest.approx(2 * np.pi, abs=0.1)


def test_the_forward_turn_counts_the_head_going_over_not_a_twist(env):
    """``forward_turn_rate``: a pitch forward is the lateral rate; a twist about the trunk's own
    length, a log roll lying across the course and a cartwheel turn the head over nothing."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    place(env, "roll_stand")

    def rate(world_omega, quat=None):
        if quat is not None:
            env.data.qpos[3:7] = quat
            mujoco.mj_forward(env.model, env.data)
        r = env.data.xmat[env._root_body_id].reshape(3, 3)
        env.data.qvel[3:6] = r.T @ np.asarray(world_omega, float)
        return RollActor.forward_turn_rate(env)

    assert rate([0.0, 3.0, 0.0]) == pytest.approx(3.0)
    assert rate([0.0, 0.0, 3.0]) == pytest.approx(0.0)  # upright, a yaw (its own length)
    assert rate([3.0, 0.0, 0.0]) == pytest.approx(0.0)  # upright, a cartwheel's start
    lying_across = np.zeros(4)
    mujoco.mju_axisAngle2Quat(lying_across, np.array([1.0, 0.0, 0.0]), np.pi / 2)  # head along y
    assert rate([0.0, 3.0, 0.0], lying_across) == 0.0  # log roll across the course
    head_first = np.zeros(4)
    mujoco.mju_axisAngle2Quat(head_first, np.array([0.0, 1.0, 0.0]), np.pi / 2)  # face down, head forward
    assert rate([3.0, 0.0, 0.0], head_first) == pytest.approx(0.0)  # twist onto the back


def test_a_back_reached_without_the_head_going_over_is_no_roll(env):
    """recovery_roll_0.0.8 (2026-12-09): fell forward, twisted onto its back, turned onto its
    stomach and pushed up. On the back with the head not turned over (``over``) is not rolled, pays
    no milestone, and standing up again after it ends the episode ``no_roll``, charged as a fall."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    hold = int(np.ceil(RollActor.STAND_HOLD / env.dt - 1e-9))
    env._advance_waypoint()  # the turn starts here: the land pose, ~0.9 rad
    place(env, "roll_back")  # set down there, no forward turn between
    env.data.qpos[2] -= 0.1
    mujoco.mj_forward(env.model, env.data)
    env.data.qpos[2] -= min(0.0, min([c.dist for c in env.data.contact[:env.data.ncon]] or [0.0]))
    mujoco.mj_forward(env.model, env.data)
    assert edge.rolling_now(env) and not edge.over
    env._advance_waypoint()
    assert not edge.rolled and edge.went_down and not edge.milestone(env)
    place(env, "roll_stand")
    assert not any(env._advance_waypoint() for _ in range(hold)) and not edge.up
    assert edge.terminates(env) == "no_roll"
    env.data.qvel[:] = 0.0
    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
    assert terminated and info["termination"] == "no_roll"
    assert info["reward/fall_penalty"] == pytest.approx(-40.0)


def test_lying_on_the_stomach_ends_the_episode_after_the_roll_or_before_it(env):
    """recovery_roll_0.0.8 from the over, back and sit starts (2026-12-09): the head over, it turned
    onto its stomach and stood facing back up the course; recovery_roll_0.0.10 landed on its hands
    and chest and lay there ~0.8 s before it rolled (2026-12-10). Lying on the front (``on_front``)
    ``PRONE_HOLD`` s in a row, after the roll or before it, ends the episode ``no_roll``, charged as
    a fall; less does not. After the roll face down ends it sooner, ``turned_over`` at once (its own
    test), so the hold is checked before the roll."""
    hold = int(np.ceil(RollActor.PRONE_HOLD / env.dt - 1e-9))
    for rolled in (False,):
        edge = arrive_on_back(env)
        edge.rolled = rolled
        assert edge.over and not edge.prone
        turn_face_down(env)
        assert edge.on_front(env) and not edge.rolling_now(env)
        for _ in range(hold - 1):
            env._advance_waypoint()
        assert not edge.prone and edge.terminates(env) == ""
        env._advance_waypoint()
        assert edge.prone and edge.terminates(env) == "no_roll"
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert terminated and info["termination"] == "no_roll" and info["reward/fall_penalty"] == pytest.approx(-40.0)


def pitch_face_down(env) -> None:
    """The robot where it is, its trunk level and face down, head first down the course."""
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 1.0, 0.0]), np.pi / 2)
    env.data.qpos[3:7] = quat
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_turning_over_onto_the_chest_after_the_roll_ends_the_episode_whatever_touches(env):
    """recovery_roll_0.0.11 (2026-12-10): from the seat it turned face down, propped on its hands with
    no trunk geom down, spun round and pushed up. After the roll the trunk face down (``face_down``),
    lying or propped, ends the episode ``turned_over`` at once, charged as a fall; before the roll
    (the dive onto the hands) it does not."""
    for rolled in (True, False):
        edge = arrive_on_back(env)
        edge.rolled = rolled
        pitch_face_down(env)
        env.data.qpos[2] += 0.5  # propped up, off the floor: no trunk geom touching
        mujoco.mj_forward(env.model, env.data)
        assert edge.face_down(env) and not env._touching_terrain(edge._trunk_geoms)
        env._advance_waypoint()
        assert edge.turned_over == rolled
        assert (edge.terminates(env) == "turned_over") == rolled
    edge = arrive_on_back(env)
    edge.rolled = True
    pitch_face_down(env)
    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
    assert terminated and info["termination"] == "turned_over" and info["reward/fall_penalty"] == pytest.approx(-40.0)


def test_the_clip_never_turns_face_down_after_the_roll_and_roll_turn_stops_past_its_squat(clip_env):
    """The reference clip from the back to standing never counts face down (``FACE_DOWN_UPRIGHT``;
    it leans furthest at the squat, up 0.71), and ``PAID_TURN`` lies just past the furthest it leans
    from the seat on, one turn on: from there getting up turns the head back, never on."""
    from g1_parkour.keyframe_clip import head_angle

    clip_env.reset(seed=0, options={"climb_stage": "roll_land"})
    for drop in (ROLL_DROPS[0], ROLL_DROPS[-1]):
        clip = clip_env._clip("roll_sit", drop)
        start = next(i for i, (name, _) in enumerate(clip) if name == "roll_back")
        for _, state in clip[start:]:
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, state.qpos[:4])
            assert not (rot[6] <= -RollActor.CHEST_UP and rot[8] <= RollActor.FACE_DOWN_UPRIGHT)
        seat = next(i for i, (name, _) in enumerate(clip) if name == "roll_sit")
        leans = []
        for _, state in clip[seat:]:
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, state.qpos[:4])
            leans.append(2 * np.pi + float(head_angle(rot)))
        assert max(leans) < RollActor.PAID_TURN < max(leans) + 0.2


def test_the_touchdown_must_be_on_the_feet(env):
    """The first terrain contact low over the landing (``LANDING_ZONE``) must be on the feet
    (2026-12-10, the user: land on the feet, then roll), the shins folding down with them at most:
    the drop pose set down on its soles is a touchdown, and the roll's clock starts; set down on its
    hands and knees (the reach), the episode ends ``bad_landing``, charged as a fall. Contact on the
    tower's top before the edge is none."""
    env.reset(seed=0, options={"climb_stage": "roll_drop"})
    edge = actor(env)
    assert edge.touchdown_steps is None
    before_edge(env)
    env._advance_waypoint()
    assert edge.touchdown_steps is None  # the tower's top: 7 m or more over the landing
    place(env, "roll_drop")
    env.data.qpos[2] -= 0.27  # the soles (0.25 m up) 2 cm into the landing
    mujoco.mj_forward(env.model, env.data)
    env._advance_waypoint()
    assert edge.touchdown_steps == 0 and not edge.bad_landing and edge.terminates(env) == ""
    env._advance_waypoint()
    assert edge.touchdown_steps == 1
    env.reset(seed=0, options={"climb_stage": "roll_drop"})
    edge = actor(env)
    place(env, "roll_reach")
    env._advance_waypoint()
    assert edge.bad_landing and edge.terminates(env) == "bad_landing"
    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
    assert terminated and info["termination"] == "bad_landing" and info["reward/fall_penalty"] == pytest.approx(-40.0)
    env.reset(seed=0, options={"climb_stage": "roll_reach"})  # a start on the landing has touched down
    assert actor(env).touchdown_steps == 0 and not actor(env).bad_landing


def test_the_roll_must_follow_the_touchdown_and_the_get_up_the_roll(env):
    """Not rolled ``ROLL_WINDOW`` s after the touchdown ends ``no_roll`` (straight into the roll);
    rolled but not up ``UP_WINDOW`` s later ends ``slow_get_up`` (recovery_roll_0.0.10 lay on its side
    and crawled up); both charged as falls (2026-12-10, the user)."""
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    edge = actor(env)
    window = int(RollActor.ROLL_WINDOW / env.dt + 1e-9)
    edge.touchdown_steps = window
    assert edge.terminates(env) == ""
    edge.touchdown_steps = window + 1
    assert edge.terminates(env) == "no_roll"
    env.reset(seed=0, options={"climb_stage": "roll_sit"})
    edge = actor(env)
    window = int(RollActor.UP_WINDOW / env.dt + 1e-9)
    edge.rolled_steps = window
    assert edge.rolled and edge.terminates(env) == ""
    edge.rolled_steps = window + 1
    assert edge.terminates(env) == "slow_get_up"
    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
    assert terminated and info["termination"] == "slow_get_up" and info["reward/fall_penalty"] == pytest.approx(-40.0)


def test_standing_up_turned_around_after_the_roll_ends_the_episode(env):
    """Up from the seat facing on down the course counts (``facing``, within 45 deg); stood up
    facing back up it ends ``turned_around`` (2026-12-10, the user: no turning around)."""
    hold = int(np.ceil(RollActor.STAND_HOLD / env.dt - 1e-9))
    for yaw, ending in ((30.0, ""), (150.0, "turned_around")):
        env.reset(seed=0, options={"climb_stage": "roll_squat"})
        edge = actor(env)
        place(env, "roll_stand")
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), np.radians(yaw))
        env.data.qpos[3:7] = quat
        mujoco.mj_forward(env.model, env.data)
        assert bool(edge.facing(env)) is (not ending)
        reached = [env._advance_waypoint() for _ in range(hold)]
        assert bool(reached[-1]) is (not ending) and bool(edge.up) is (not ending)
        assert edge.terminates(env) == ending


def test_the_reference_clip_runs_through_the_poses_with_the_head_going_over():
    """``keyframe_clip`` through the roll's line from the take-off to standing (``RECOVERY_ROLL.clip``):
    each stage's stretch starts on its own pose, the flight follows its arc (gravity's pull, in its
    own time: ``_carried``), the head turns forward over (past pi, to the squat's lean ~2pi + 0.8) and
    back up to standing at 2pi, and its velocities are its own differences."""
    from g1_parkour.keyframe_clip import head_angle, keyframe_clip

    dt = 0.015
    for drop in (ROLL_DROPS[0], ROLL_DROPS[-1]):
        keys = [(stage, RECOVERY_ROLL.pose(stage, drop)) for stage in RECOVERY_ROLL.clip]
        clip = keyframe_clip(keys, dt)
        assert 3.5 < len(clip) * dt < 6.0  # ~3.9 s from 3 m, 5.4 s from 11 m, through the push and the squat
        for stage, pose in keys:
            first = next(state for name, state in clip if name == stage)
            assert np.allclose(first.offset, pose.offset) and np.allclose(first.qpos[4:], pose.qpos[4:])
            unit = pose.qpos[:4] / np.linalg.norm(pose.qpos[:4])  # the poses' are stored to 4 places
            assert abs(float(np.dot(first.qpos[:4], unit))) == pytest.approx(1.0, abs=1e-6)
        mats = []
        for _, state in clip:
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, state.qpos[:4])
            mats.append(mat)
        angles = np.unwrap([head_angle(mat) for mat in mats])
        assert angles.max() > 2 * np.pi + 0.7 and angles[-1] == pytest.approx(2 * np.pi, abs=0.1)
        over = int(np.argmax(angles > np.pi))
        assert np.all(np.diff(angles[:over + 20]) > 0)  # forward all the way over the top
        a, b = clip[50][1], clip[51][1]
        assert np.allclose(a.qvel[:3], (b.offset - a.offset) / dt)
        flight = [state for name, state in clip if name == "roll_takeoff"]
        assert len(flight) * dt == pytest.approx((ROLL_TAKEOFF_UP - keys[1][1].qvel[2]) / 9.81, abs=dt)
        accelerations = np.diff([state.qvel[2] for state in flight[:-1]]) / dt
        assert np.allclose(accelerations, -9.81, atol=0.05)
        # Within the rounding of the flight's time to whole control steps (under dt / 2 of ~1.3 s).
        assert np.allclose([state.qvel[0] for state in flight], ROLL_RUN_SPEED, atol=0.03)
        assert [state.step for _, state in clip] == list(range(len(clip)))


def test_a_start_along_the_clip_tracks_it_to_the_end(clip_env):
    """A target-only stage (the back) starts along its stretch of the clip, lifted clear of the
    floor, and both tracking terms pay from the start, while rolling (mantling), until the clip's
    last state, the trunk's orientation mirrored with a mirrored start. A start off the clip (the
    over, a side entry) tracks nothing."""
    env = clip_env
    seen_mirrored = set()
    for seed in range(6):
        env.reset(seed=seed, options={"climb_stage": "roll_back"})
        assert env._start_clip and env._motion_reference is not None
        edge = actor(env)
        clip = env._clip("roll_back", edge.rise)
        steps, joints, quats = env._motion_reference
        start = len(clip) - len(steps)  # the reference runs on to the clip's last state, every step
        assert np.allclose(steps, np.arange(len(steps))) and 0 < start < len(clip) - 1
        assert np.allclose(np.abs(quats[-1]), np.abs(clip[-1][1].qpos[:4]))
        depths = [c.dist for c in env.data.contact[:env.data.ncon]
                  if (c.geom1 in env._robot_geom_ids) != (c.geom2 in env._robot_geom_ids)]
        assert not depths or min(depths) >= -1e-3
        mirrored = bool(np.sign(quats[0][1]) != np.sign(clip[start][1].qpos[1]))  # x flips (_mirror_pose)
        seen_mirrored.add(mirrored)
        assert env._motion_root_tracking() > 0.8 and env._motion_tracking() > 0.5
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        assert edge.mantling(env)
        assert info.get("reward/motion_tracking_root", 0.0) > 0.0 and info.get("reward/motion_tracking", 0.0) > 0.0
    assert seen_mirrored == {False, True}
    env.reset(seed=0, options={"climb_stage": "roll_over"})
    assert not env._start_clip and env._motion_root_tracking() == 0.0


def test_a_start_along_the_clip_has_turned_as_far_as_the_clip_has(clip_env):
    """``RollActor.turn`` after a clip start is the clip's own head angle so far (``ClimbState.turn``):
    the shoulder's stretch, past head-down, is not wrapped back below 0 (2026-12-09: -0.25 where
    the clip had turned ~3.5-4.3)."""
    env = clip_env
    for seed in range(6):
        env.reset(seed=seed, options={"climb_stage": "roll_shoulder"})
        env._advance_waypoint()
        assert env._start_turn is not None
        assert actor(env).turn == pytest.approx(env._start_turn, abs=0.3)
        assert 2.5 < actor(env).turn < 4.5


def test_the_clip_from_the_seat_draws_the_feet_in_to_the_tuck_and_stands(clip_env):
    """From the seat the roll's clip is kinematic through the tuck and the squat to standing
    (2026-12-12, the user): no recorded get-up spliced in (``clip_recorded_at``), the feet coming in
    from the seat's ~0.64 m ahead of the hips to the tuck's ``TUCK_AHEAD``, and the clip ending
    standing facing on down the course."""
    env = clip_env
    assert RECOVERY_ROLL.clip_recorded_at is None
    env.reset(seed=0, options={"climb_stage": "roll_land"})
    clip = env._clip("roll_sit", actor(env).rise)
    assert [state.step for _, state in clip] == list(range(len(clip)))
    m, d = env.model, env.data
    feet = [m.body(name).id for name in ("right_foot", "left_foot")]

    def ahead(state) -> float:
        d.qpos[0:3] = state.offset + (actor(env).riser_x, actor(env).y, actor(env).top_z)
        d.qpos[3:7] = state.qpos[:4]
        d.qpos[env._robot_qpos_adr] = state.qpos[4:]
        mujoco.mj_forward(m, d)
        return float(d.xpos[feet][:, 0].mean() - d.xpos[env._lower_body_id][0])

    sit = next(state for name, state in clip if name == "roll_sit")
    push = next(state for name, state in clip if name == "roll_push")
    assert ahead(sit) == pytest.approx(0.64, abs=0.03) and ahead(sit) <= RollActor.TUCK_FROM
    assert ahead(push) == pytest.approx(RollActor.TUCK_AHEAD, abs=0.02)
    ahead(clip[-1][1])
    assert actor(env).standing(env) and actor(env).facing(env)


def test_the_one_body_can_command_the_tuck():
    """The deepest knee, hip and waist targets reach the tuck's (roll_push) angles: RecoveryRoll's
    own scales from 2026-12-12, the one full-range body's for every task from 2026-12-14 (the old
    parkour_cfg's stopped at 110, 93 and 57 deg)."""
    joints = np.asarray(RECOVERY_ROLL_POSES["roll_push"][1][4:])
    for make in (tasks.recovery_roll_cfg, tasks.parkour_cfg):
        env = ParkourEnv(make())
        try:
            env.reset(seed=0)
            for i in range(env.model.nu):
                name = env.model.actuator(i).name
                if not name.endswith(("knee", "hip_y", "abdomen_y")):
                    continue
                deepest = env._default_act_pos[i] - env._action_scale[i]
                assert deepest <= joints[env._act_qpos_adr[i] - 7], (make.__name__, name)
        finally:
            env.close()


def test_the_roll_starts_fast_from_its_first_waypoint():
    """RecoveryRoll's first waypoint (the start pad's, WP 1) asks the sprint's 5 m/s, within 10%, from the
    spawn on (ParkourEnvCfg.start_speed, the user 2026-12-12); Procedural's start pad keeps its own."""
    cfg = tasks.recovery_roll_cfg()
    cfg.events = replace(cfg.events, climb_stage_share=0.0)  # a whole run, from the start
    env = ParkourEnv(cfg)
    try:
        for seed in range(3):
            env.reset(seed=seed)
            assert env.terrain.waypoint_modules[0] == 0 and env._target_index == 0
            first = env._waypoint_speeds[0]
            assert 0.9 * tasks.SPRINT_SPEED <= first <= 1.1 * tasks.SPRINT_SPEED  # sprint_jitter 0.1
            # asked at once, easing only towards the roll's own run-up speed (ROLL_RUN_SPEED) by WP 1
            assert min(first, env._waypoint_speeds[1]) < env._course_speed() <= first + 1e-9
    finally:
        env.close()
    assert tasks.procedural_cfg().start_speed is None
