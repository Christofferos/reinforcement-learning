"""Start poses on the course's start (2026-12-02, the user): a sprinter's set in four variants
(``climb_starts.START_POSES``), the reset option ``start_pose``, training's share of them
(``EventCfg.start_pose_share``, the CrouchStart task), their jitter and their grace."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import START_POSES  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402

KNEES = ("right_shin", "left_shin", "right_thigh", "left_thigh")


@pytest.fixture(scope="module")
def still():
    """Procedural with its start poses unjittered: placed exactly as made, and a fall ending the
    episode as before getting up on a course (TerminationCfg.get_up), the rules these tests time.
    No stage starts, which a course's climbs or ledges would draw before a set (a requested one too)."""
    cfg = tasks.TASKS["Procedural"]()
    cfg.events = replace(cfg.events, start_pose_joint_noise=0.0, start_pose_yaw_range=0.0, start_pose_lateral_range=0.0,
                         climb_stage_share=0.0)
    cfg.termination = replace(cfg.termination, get_up=False)
    return ParkourEnv(cfg)


@pytest.fixture(scope="module")
def crouch():
    return ParkourEnv(tasks.TASKS["CrouchStart"]())


def touching(env) -> set[str]:
    m, d = env.model, env.data
    names = set()
    for c in d.contact[:d.ncon]:
        for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if g in env._robot_geom_ids and other not in env._robot_geom_ids:
                names.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]))
    return names


@pytest.mark.parametrize("name", sorted(START_POSES))
def test_each_set_starts_on_hands_and_feet_knees_clear(still, name):
    """Hands and feet on the start's floor and nothing else (the knees clear, unlike "on your
    marks"), the root low, the chest toward the course; either foot in front."""
    front = set()
    for seed in range(6):
        still.reset(seed=seed, options={"start_pose": name})
        assert still._start_pose == name and still._start_stage is None
        offset = still.data.qpos[0:3] - still.terrain.spawn_pos
        assert offset[0] == pytest.approx(START_POSES[name].offset[0], abs=0.03) and abs(offset[1]) < 0.05
        assert touching(still) == {"right_foot", "left_foot", "right_lower_arm", "left_lower_arm"}
        assert offset[2] < 0.7 and still.data.xmat[still._root_body_id, 2] > 0.5  # the head toward the course
        feet = {side: still.data.xpos[still.model.body(f"{side}_foot").id, 0] for side in ("right", "left")}
        front.add(max(feet, key=feet.get))
    assert front == {"right", "left"}
    still.reset(seed=0)
    assert still._start_pose is None and still.data.qpos[2] > 1.0


def test_training_starts_half_its_plain_starts_crouched_and_jittered(crouch):
    """CrouchStart: about half the resets without a stage start begin in a set, every variant
    drawn, no two alike (joints, heading, place across), nothing sunk into the floor."""
    drawn, poses, plain = set(), [], 0
    for seed in range(60):
        crouch.reset(seed=seed)
        if crouch._start_stage is not None:
            continue
        plain += 1
        if crouch._start_pose is not None:
            drawn.add(crouch._start_pose)
            poses.append(crouch.data.qpos[[1, 3, 6, *crouch._robot_qpos_adr[:4]]].copy())
            assert min([c.dist for c in crouch.data.contact[:crouch.data.ncon]] or [0.0]) > -0.01
            assert not touching(crouch) & set(KNEES)
    assert 0.3 < len(poses) / plain < 0.7
    assert drawn == set(START_POSES)
    assert len({tuple(np.round(p, 4)) for p in poses}) == len(poses)


def test_the_height_and_tilt_rules_wait_for_the_rise(still):
    """Held in the set (low and pitched) nothing ends the episode during the grace; after it and
    ``recovery_grace_steps`` the height or tilt rule does."""
    still.reset(seed=0, options={"start_pose": "sprint_set"})
    grace = int(np.floor(still.cfg.events.start_pose_grace / still.dt)) + still.cfg.termination.recovery_grace_steps
    ended = None
    for step in range(grace + 40):
        _, _, terminated, _, info = still.step(np.zeros(still.action_space.shape))
        if terminated:
            ended = (step, info["termination"])
            break
    assert ended and ended[0] >= grace - 1 and ended[1] in ("bad_height", "bad_orientation"), ended


def test_the_rise_is_no_teachers_and_is_logged(still):
    """Until the robot first stands, its steps are labelled ``start_pose`` (train.py --retain-skip
    keeps the retention teacher off them); the episode's end reports whether it rose."""
    still.reset(seed=0, options={"start_pose": "sprint_set"})
    _, _, _, _, info = still.step(np.zeros(still.action_space.shape))
    assert info["teacher_skill"] == "start_pose"
    while True:
        _, _, terminated, truncated, info = still.step(np.zeros(still.action_space.shape))
        if terminated or truncated:
            break
    assert info["start_risen"] == 0.0 and "start_rise_time" not in info and "start_x_1s" in info
    still.reset(seed=0)
    _, _, _, _, info = still.step(np.zeros(still.action_space.shape))
    assert info["teacher_skill"] != "start_pose"


def test_the_drive_is_the_start_pads_and_pays_steps_by_their_time(crouch):
    """CrouchStart's drive (``EventCfg.start_pose_drive``): after the rise, still unlabelled while on
    the start pad within the drive, a first module's teacher from its first waypoint; its steps paid
    for the time they took (``RewardCfg.feet_step_ahead_start_period``), a standing start's per step."""
    env = crouch
    env.reset(seed=0, options={"start_pose": "sprint_set"})
    env._start_rise_time = 0.5
    env._step_count = int(1.0 / env.dt)
    assert env._start_driving() and env._teacher_skill() == "start_pose"
    env._target_index = 1  # past the start pad's waypoint: the first module's
    assert not env._start_driving() and env._teacher_skill() != "start_pose"
    env._target_index = 0
    env._step_count = int(3.0 / env.dt)
    assert not env._start_driving()

    def step_pay(pose, step_time):
        env.reset(seed=0, options={"start_pose": "sprint_set"})
        env._start_pose = pose  # None: as a standing start, never driving
        env._step_count = 10
        feet = env.data.xpos[env._foot_body_ids, :2]
        direction = (feet[1] - feet[0]) / np.linalg.norm(feet[1] - feet[0])  # the left foot lands ahead
        env._feet_in_contact = np.array([True, False])
        env._last_touchdown_foot = 0
        env._touchdown_time = np.array([10 * env.dt - step_time, -np.inf])
        env._foot_contacts = lambda: np.array([True, True])
        try:
            return env._update_gait_state(direction, command_speed=0.0)[1]
        finally:
            del env._foot_contacts

    quick, full = step_pay("sprint_set", 0.1), step_pay("sprint_set", 0.3)
    assert full > 0 and quick == pytest.approx(full * 0.1 / 0.25)
    assert env._start_steps
    standing = step_pay(None, 0.3)
    assert standing > 0 and step_pay(None, 0.1) == pytest.approx(standing)


def test_starting_blocks_sit_behind_each_foot_sloped_back(crouch):
    """CrouchStart's blocks (``EventCfg.start_block_share``): most sets get them, each face behind
    its own foot along the set's heading, sloped back about ``start_block_angles`` (front flatter
    than rear), nothing of the robot's but that foot touching it; parked away otherwise. The stumble
    rule leaves them be."""
    from g1_parkour.scene import START_BLOCK_PARKED

    env, events = crouch, crouch.cfg.events
    sets = blocked = 0
    for seed in range(40):
        env.reset(seed=seed, options={"start_pose": "any"})
        if env._start_pose is None:
            continue  # a stage start drawn first
        sets += 1
        m, d = env.model, env.data
        if not env._start_blocks:
            assert all(np.allclose(d.geom_xpos[g], START_BLOCK_PARKED) for g in env._start_block_ids)
            continue
        blocked += 1
        hands = np.mean([d.geom_xpos[m.geom(f"{side}_hand").id, :2] for side in ("left", "right")], axis=0)
        feet = [min(ids) for ids in env._foot_geom_ids]
        heading = hands - np.mean(d.geom_xpos[feet, :2], axis=0)
        heading /= np.linalg.norm(heading)
        front, rear = sorted(feet, key=lambda g: -float(heading @ d.geom_xpos[g, :2]))
        slopes = []
        for block, foot in zip(env._start_block_ids, (front, rear)):
            normal = d.geom_xmat[block].reshape(3, 3)[:, 0]  # the sloped face's
            slopes.append(np.arccos(normal[2]))
            assert heading @ normal[:2] > 0.5  # facing along the run
            assert heading @ (d.geom_xpos[foot, :2] - d.geom_xpos[block, :2]) > 0.0  # behind its foot
            assert mujoco.mj_geomDistance(m, d, block, foot, 0.2, None) < 0.06
            for c in d.contact[:d.ncon]:
                pair = {int(c.geom1), int(c.geom2)}
                if block in pair and pair & env._robot_geom_ids and foot not in pair:
                    assert c.dist > -0.01
        for slope, angle in zip(slopes, events.start_block_angles):
            assert abs(slope - angle) <= events.start_block_angle_noise + 0.01
        assert not env._stumbling()
        # Pushed back into them, each foot collides with its block (a block moved by geom_pos on
        # the world body was culled from where it was parked, and the feet sank through it).
        pairs = [(block, max(ids, key=lambda g: m.geom_size[g, 0]))  # each foot's sphere
                 for block, ids in zip(env._start_block_ids, sorted(
                     env._foot_geom_ids, key=lambda ids: -float(heading @ d.geom_xpos[min(ids), :2])))]
        gap = max(mujoco.mj_geomDistance(m, d, block, sphere, 0.2, None) for block, sphere in pairs)
        d.qpos[0:2] -= (gap + 0.01) / np.sin(min(events.start_block_angles) - events.start_block_angle_noise) * heading
        mujoco.mj_forward(m, d)
        touching = {frozenset((int(c.geom1), int(c.geom2))) for c in d.contact[:d.ncon]}
        assert all(frozenset(pair) in touching for pair in pairs)
    assert sets >= 25 and 0.6 < blocked / sets < 0.95
    env.reset(seed=0, options=None)
    while env._start_pose is not None:  # a standing start: blocks parked
        env.reset(options=None)
    assert all(np.allclose(env.data.geom_xpos[g], START_BLOCK_PARKED) for g in env._start_block_ids)
