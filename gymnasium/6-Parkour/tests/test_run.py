"""The Run specialist (2026-12-02): the stride's poses (``climb_starts.STRIDE_POSES``), in-stride
starts, the gait-phase pose scores (``run_arm_pose``, ``run_leg_pose``) and the step reward paid by
the time a step took (``feet_step_ahead_period``)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import START_POSES, STRIDE_ORDER, STRIDE_POSES  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = tasks.run_cfg()
    cfg.terrain.curriculum = False
    return ParkourEnv(cfg)


def test_run_courses_are_runs_with_stride_starts_only():
    cfg = tasks.run_cfg()
    assert cfg.terrain.params["skills"] == ("run",)
    assert set(cfg.events.start_poses) == set(STRIDE_POSES) and not set(cfg.events.start_poses) & set(START_POSES)
    assert cfg.reward.run_arm_pose > cfg.reward.run_leg_pose > 0.0
    assert cfg.reward.feet_step_ahead_period == cfg.reward.feet_step_ahead_margin_time > 0.0
    assert tasks.parkour_cfg().reward.run_arm_pose == 0.0 and tasks.parkour_cfg().reward.feet_step_ahead_period == 0.0


def test_stride_poses_stand_on_one_foot_or_float(env):
    env.reset(seed=0)
    for name in STRIDE_ORDER:
        env.reset(seed=0, options={"start_pose": name})
        feet = env.data.geom_xpos[[g for geoms in env._foot_geom_ids for g in geoms], 2]
        lowest = env._lowest_sole(env.data)
        assert -0.02 < lowest < (0.12 if name == "run_flight" else 0.03), name
        assert len(feet) == 2


@pytest.mark.parametrize("name", STRIDE_ORDER)
def test_an_in_stride_start_runs_at_the_runs_speed(env, name):
    env.reset(seed=3, options={"start_pose": name})
    first = next(i for i, owner in enumerate(env.terrain.waypoint_modules) if owner > 0)
    speed = env._waypoint_speeds[first]
    assert np.linalg.norm(env.data.qvel[0:2]) == pytest.approx(speed, rel=1e-6)
    assert env._waypoint_speeds[0] >= speed  # the pad asks as much: no "slow down" at the start
    assert env._start_pose not in START_POSES  # no crouch's grace, rise or teacher hand-off


def test_the_reference_follows_the_feet_through_a_stride(env):
    env.reset(seed=0)
    cycle, right, left = env._stride_cycle, env._right_foot, 1 - env._right_foot
    env._stance_time, env._flight_time = 0.1, 0.1
    env._step_count = 100
    now = 100 * env.dt
    contact = np.zeros(2, dtype=bool)
    contact[right] = True
    env._feet_in_contact = contact
    env._touchdown_time[right] = now  # just landed: the right foot's contact pose
    np.testing.assert_allclose(env._stride_reference(), cycle[0])
    env._touchdown_time[right] = now - 0.05  # half the stance: mid stance
    np.testing.assert_allclose(env._stride_reference(), cycle[1])
    env._touchdown_time[right] = now - 1.0  # a long stance holds the toe-off
    np.testing.assert_allclose(env._stride_reference(), cycle[2])
    env._feet_in_contact = np.zeros(2, dtype=bool)
    env._liftoff_time[:] = -np.inf
    env._liftoff_time[right] = now - 0.05  # half the float after the right foot's toe-off
    np.testing.assert_allclose(env._stride_reference(), cycle[3])
    env._liftoff_time[right] = now - 0.075  # three quarters: halfway to the left foot's contact
    np.testing.assert_allclose(env._stride_reference(), 0.5 * (cycle[3] + cycle[4]))
    contact = np.zeros(2, dtype=bool)
    contact[left] = True
    env._feet_in_contact = contact
    env._touchdown_time[left] = now  # the left foot's contact: the right's, mirrored
    np.testing.assert_allclose(env._stride_reference(), cycle[4])
    env._feet_in_contact = np.ones(2, dtype=bool)  # both down: no stride
    assert env._stride_reference() is None


def test_matching_the_stride_scores_one_and_the_stand_scores_little(env):
    env.reset(seed=0)
    pose = STRIDE_POSES["run_contact"]
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    contact = np.zeros(2, dtype=bool)
    contact[env._right_foot] = True
    env._feet_in_contact = contact
    env._step_count = 50
    env._touchdown_time[env._right_foot] = 50 * env.dt
    arms, legs = env._stride_step(4.0, supported=True)
    assert arms == pytest.approx(1.0) and legs == pytest.approx(1.0)
    assert env._stride_step(1.0, supported=True) == (0.0, 0.0)  # under a run's speed
    assert env._stride_step(4.0, supported=False) == (0.0, 0.0)  # falling
    share = env.cfg.reward.run_pose_min_speed_share
    assert share > 0.0
    slow = env._stride_step(4.0, supported=True, speed_toward=0.9 * share * 4.0)  # posing slowly
    assert slow[0] == 0.0 and slow[1] == pytest.approx(env._drive_lean_score(4.0, 0.9 * share * 4.0))  # the drive's lean, not the stride's
    assert env._stride_step(4.0, supported=True, speed_toward=share * 4.0) == pytest.approx((1.0, 1.0))
    env.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    env.data.qpos[env._robot_qpos_adr] = env._init_qpos[env._robot_qpos_adr]
    env._touchdown_time[env._right_foot] = 50 * env.dt - 1.0  # a long stance: the toe-off's pose
    arms, legs = env._stride_step(4.0, supported=True)
    assert arms < 0.3 and legs < 0.45


def test_the_lean_weighs_in_the_legs_score(env):
    """run_pose_lean_weight: the torso leaning back costs the legs' score as much as that many joints."""
    env.reset(seed=0)
    pose = STRIDE_POSES["run_contact"]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    contact = np.zeros(2, dtype=bool)
    contact[env._right_foot] = True
    env._feet_in_contact = contact
    env._step_count = 50
    env._touchdown_time[env._right_foot] = 50 * env.dt
    env.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)  # upright: short of the stride's lean by all of it
    lean = env._stride_cycle[0, -1]
    assert np.radians(5.0) < lean < np.radians(10.0)  # sprinters' top-speed lean
    sigma, weight = env.cfg.reward.run_pose_sigma, env.cfg.reward.run_pose_lean_weight
    legs = len(env._joint_groups["stride"])
    _, score = env._stride_step(4.0, supported=True)
    assert weight > 1.0
    assert score == pytest.approx(np.exp(-(weight * lean**2 / (legs + weight)) / sigma**2), rel=0.02)


def _steps_paid(env, period: float, step_time: float, step: float, speed: float = 4.0,
                command: float | None = None) -> float:
    """feet_step_ahead's pay a second for alternating steps ``step`` m long every ``step_time`` s,
    running ``speed`` m/s at a ``command`` (``speed`` if None)."""
    env.cfg.reward = replace(env.cfg.reward, feet_step_ahead_period=period)
    env.reset(seed=0)
    total, steps = 0.0, 0
    foot_x = np.zeros(2)
    every = max(1, int(round(step_time / env.dt)))
    lands = 0
    for k in range(400):
        landing = k % every == 0
        foot = lands % 2 if landing else None
        if landing:
            foot_x[foot] = foot_x[1 - foot] + step
            lands += 1
        contact = np.zeros(2, dtype=bool)
        if foot is not None:
            contact[foot] = True
        env._foot_contacts = lambda c=contact: c
        env.data.xpos[env._foot_body_ids, 0] = foot_x
        env._step_count = k + 1
        _, ahead, _, _ = env._update_gait_state(np.array([1.0, 0.0]), command_speed=speed if command is None else command,
                                                own_speed=speed)
        total += ahead
        steps += 1
    del env._foot_contacts
    return total / (steps * env.dt)


def test_paid_by_time_a_shuffle_earns_less_than_a_stride(env):
    margin = 0.25 * 4.0  # the Run task's 0.25 s of a 4 m/s command
    shuffle = dict(step_time=0.12, step=0.48)  # 8 Hz, 0.48 m: 4 m/s
    stride = dict(step_time=0.24, step=0.96)  # 4 Hz, 0.96 m: 4 m/s
    env.cfg.reward = replace(env.cfg.reward, feet_step_ahead_margin_time=0.25)
    per_step = {kind: _steps_paid(env, 0.0, **gait) for kind, gait in (("shuffle", shuffle), ("stride", stride))}
    per_time = {kind: _steps_paid(env, 0.25, **gait) for kind, gait in (("shuffle", shuffle), ("stride", stride))}
    assert per_step["shuffle"] == pytest.approx(per_step["stride"], rel=0.1)  # per step: no difference
    assert per_time["stride"] > 1.8 * per_time["shuffle"]  # by time: the stride, ~(0.96 / margin) / (0.48 / margin)
    assert per_time["stride"] == pytest.approx(0.96 / margin * 0.24 / 0.25 / 0.24, rel=0.15)


def test_the_swing_knee_folds_within_the_knees_reach(env):
    """The stride's deepest swing fold (135 deg) is a target the knee's action can reach (parkour_cfg's
    knee scale: 145 deg from the 30 deg default), and every pose's knees are inside it."""
    knees = [env.model.actuator(f"{side}_knee").id for side in ("left", "right")]
    reach = env._default_act_pos[knees] - env._action_scale[knees]
    assert np.all(np.degrees(reach) < -140.0)
    names = [env.model.joint(j).name for j in env._robot_joint_ids]
    folds = [STRIDE_POSES[name].qpos[4:][names.index(f"{side}_knee")] for name in STRIDE_ORDER for side in ("left", "right")]
    assert np.degrees(min(folds)) == pytest.approx(-135.0, abs=1.0)
    assert min(folds) > reach.max()


def test_the_gait_pays_by_the_metre_not_the_second():
    """gait_per_metre_cap: a run of D metres earns the same pose and stride pay at any speed up to
    the command, so running slower no longer buys more of it (run_0.0.3, 2026-12-03)."""
    from g1_parkour.mdp.rewards import terms

    cfg = tasks.run_cfg().reward
    assert cfg.gait_per_metre_cap > 1.0
    common = dict(dt=0.015, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0, lateral_speed=0.0,
                  ang_vel=np.zeros(3), action=np.zeros(2), prev_action=np.zeros(2), torque_power=0.0,
                  joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False,
                  target_speed=5.0, stride_arms=0.5, stride_legs=0.5, feet_step_ahead=0.5)
    gait = ("run_arm_pose", "run_leg_pose", "feet_step_ahead")
    distance = 30.0
    totals = {}
    for speed in (4.0, 5.0):
        step = terms(cfg, speed_toward=speed, **common)
        steps = distance / speed / 0.015
        totals[speed] = steps * sum(step[name] for name in gait)
    assert totals[4.0] == pytest.approx(totals[5.0])  # the same for the run, whatever the speed
    fast = terms(cfg, speed_toward=9.0, **common)
    assert fast["run_arm_pose"] == pytest.approx(cfg.run_arm_pose * 0.5 * cfg.gait_per_metre_cap)  # capped
    per_second = replace(cfg, gait_per_metre_cap=0.0)
    assert terms(per_second, speed_toward=4.0, **common)["run_arm_pose"] == pytest.approx(cfg.run_arm_pose * 0.5)


def test_steps_judged_by_the_robots_own_speed_pay_a_step_rate(env):
    """feet_step_ahead_own_speed (run_0.0.5, 2026-12-03): the margin is 0.18 s of the robot's own speed,
    so at any speed a 0.18 s step is paid in full and slower or quicker ones less, whatever the
    command: an accelerating robot's quick, short steps are not paid as a stride's that falls short."""
    run = tasks.run_cfg().reward
    assert run.feet_step_ahead_own_speed and run.feet_step_ahead_period == run.feet_step_ahead_margin_time == 0.18
    env.cfg.reward = replace(env.cfg.reward, feet_step_ahead_margin_time=0.18, feet_step_ahead_own_speed=True)
    paid = {step_time: _steps_paid(env, 0.18, step_time, 3.0 * step_time, speed=3.0, command=5.0)
            for step_time in (0.09, 0.18, 0.27)}
    assert paid[0.18] == pytest.approx(1.0 / 0.18, rel=0.1)  # every step in full at 3 m/s of a 5 m/s command
    assert paid[0.18] > 1.4 * paid[0.27] and paid[0.18] > 1.8 * paid[0.09]  # the step rate's peak
    at_eight = _steps_paid(env, 0.18, 0.18, 0.54, speed=3.0, command=8.0)
    assert at_eight == pytest.approx(paid[0.18])  # the command does not move it
    env.cfg.reward = replace(env.cfg.reward, feet_step_ahead_own_speed=False)
    assert _steps_paid(env, 0.18, 0.18, 0.54, speed=3.0, command=5.0) < 0.7 * paid[0.18]  # against the command
    env.cfg.reward = replace(env.cfg.reward, feet_step_ahead_own_speed=True)


def _lean_to(env, degrees: float) -> None:
    half = np.radians(degrees) / 2.0
    env.data.qpos[3:7] = (np.cos(half), 0.0, np.sin(half), 0.0)  # pitched nose down about y


def test_the_drive_pays_a_forward_lean_easing_to_the_strides(env):
    """run_drive_lean (run_0.0.5, 2026-12-03): slower than 75% of the command the legs' pose pays a
    20 deg forward lean from a standstill, easing to the stride's own lean at 75%; the arms nothing;
    with both feet down too (a stride's reference or not). From 75% the stride's poses pay as before."""
    reward = tasks.run_cfg().reward
    env.cfg.reward = replace(env.cfg.reward, run_drive_lean=reward.run_drive_lean,
                             run_pose_min_speed_share=reward.run_pose_min_speed_share)
    assert reward.run_drive_lean == 20.0
    env.reset(seed=0)
    env.data.qpos[env._robot_qpos_adr] = STRIDE_POSES["run_contact"].qpos[4:]
    env._feet_in_contact = np.ones(2, dtype=bool)  # both feet down: no stride reference
    command = 5.0
    _lean_to(env, 20.0)
    assert env._stride_step(command, supported=True, speed_toward=0.0) == pytest.approx((0.0, 1.0))
    _lean_to(env, 0.0)
    upright = env._stride_step(command, supported=True, speed_toward=0.0)[1]
    assert upright < 0.5
    stride_lean = np.degrees(env._stride_cycle[0, -1])
    share = reward.run_pose_min_speed_share
    _lean_to(env, stride_lean)
    assert env._stride_step(command, supported=True, speed_toward=share * command - 1e-6)[1] == pytest.approx(1.0, abs=1e-3)
    _lean_to(env, (20.0 + stride_lean) / 2.0)  # half way up: half way between
    assert env._stride_step(command, supported=True, speed_toward=share * command / 2.0)[1] == pytest.approx(1.0, abs=1e-3)
    assert env._stride_step(command, supported=True, speed_toward=share * command) == (0.0, 0.0)  # at speed: the stride's, none here
    env.cfg.reward = replace(env.cfg.reward, run_drive_lean=0.0)
    assert env._stride_step(command, supported=True, speed_toward=0.0) == (0.0, 0.0)  # off: nothing below the share, as before
    env.cfg.reward = replace(env.cfg.reward, run_drive_lean=reward.run_drive_lean)
