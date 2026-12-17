"""Events: domain randomisation and disturbances applied on reset / during rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class EventCfg:
    reset_noise_scale: float = 0.02
    reset_yaw_range: float = 0.0
    """Uniform yaw perturbation at spawn, radians."""
    reset_along_course: bool = False
    """Spawn at a random waypoint instead of the start (terrain curriculum trick)."""
    module_start_share: float = 0.0
    """Training only (terrain curriculum on): the share of resets, among courses with a practice
    start (``TerrainSpec.practice_starts``, such as a ledge's foot), that begin at one of them
    instead of the start pad, for more attempts at a hard skill without taking modules from the
    others: the course past it is run as usual."""
    climb_start_share: float = 0.0
    """Of those practice starts at a ledge, the share that begin mid-climb instead, from a state
    an earlier climb on a ledge of about the same height passed through (``climb_starts``),
    failed climbs' drawn more often; the ledge's foot when none is saved yet."""
    stage_sets: tuple[str, ...] = ("climb",)
    """The stage sets (``climb_starts.STAGE_SETS``) whose obstacles' poses starts are drawn from and
    climbs scored along: each staged obstacle (``LedgeActor``, ``StepActor``) names its own
    (``stage_set``), and one whose set is not here has none. The first is the task's own (its
    curriculum's frontier is logged): the ledge's mantle, ``"cat_leap"``, and Procedural's
    ``"step_climb"`` and ``"step_hurdle"``."""
    stage_set_weights: dict[str, float] = field(default_factory=dict)
    """How often a stage start goes to each set's obstacles, among those on the course (1 unless
    named): the share of training a set's poses get."""
    climb_stage_share: float = 0.0
    """Training only (terrain curriculum on): the share of resets, among courses with a ledge,
    that start from a hand-set pose on it (``climb_starts.CLIMB_STAGES``), drawn by the worker's
    stage curriculum (``ClimbStages``). Its results train the stages, not the ledge's height."""
    stage_start_always: bool = False
    """Draw ``climb_stage_share``'s stage starts with the terrain curriculum off too (playback,
    training's evaluation), not in training alone: a task whose course start only walks to the finish
    (the catastrophic fall's get-up, 2026-12-02)."""
    start_pose_share: float = 0.0
    """Of resets without a stage start, the share that start in a start pose on the course's start
    (``climb_starts.START_POSES``, one of ``start_poses`` at random), in training and evaluation alike:
    the crouch-start run's (2026-12-02)."""
    start_poses: tuple[str, ...] = ()
    """The start poses ``start_pose_share`` draws from; empty: all of them."""
    start_pose_joint_noise: float = 0.05
    """Radians each joint of a start pose is jittered by, drawn per start (domain randomization)."""
    start_pose_yaw_range: float = 0.25
    """Radians a start pose is turned by about the vertical, at most (as ``reset_yaw_range``)."""
    start_pose_lateral_range: float = 0.1
    """Metres a start pose is moved across the course, at most."""
    start_pose_grace: float = 1.0
    """Seconds the height and tilt rules wait at the start of an episode begun in a start pose
    (``climb_starts.START_POSES``, reset option ``start_pose``), then ``recovery_grace_steps`` as
    always: the sprinter's crouch has the torso 0.62 m up and pitched near level, under both limits,
    and passes 0.665 m on the way up long before it stands."""
    start_block_share: float = 0.0
    """Of starts in a sprinter's set (``climb_starts.START_POSES``), the share with starting blocks
    behind the feet (``scene.START_BLOCKS``): on the flat floor the push slipped, crouch_start_0.0.2
    (2026-12-03) using 61-74% of the friction cone, 15-21% of its foot contacts at its edge, the
    feet sliding back 7-8 cm in the first 0.8 s. A block's face takes the push as a shove instead."""
    start_block_angles: tuple[float, float] = (0.79, 1.05)
    """Radians from the floor of the front foot's block face and the rear one's (45 and 60 deg, as
    on a track: the front pedal flatter, the rear steeper)."""
    start_block_angle_noise: float = 0.09
    """Radians each face's angle is jittered by (~5 deg)."""
    start_block_gap: float = 0.02
    """Metres behind its foot a block may be placed, drawn from 0 (touching) to this."""
    start_block_lateral: float = 0.02
    """Metres a block may be shifted across its foot."""
    start_block_yaw: float = 0.05
    """Radians a block may be turned by about the vertical from the set's heading."""
    start_pose_drive: float = 0.0
    """Seconds from a start in a start pose that are its drive out of the blocks, ended early on
    leaving the start pad (3 m; a set start crosses it in ~1.6 s): its steps are paid
    by the time they take (``RewardCfg.feet_step_ahead_start_period``) and no teacher labels them
    (``info["teacher_skill"]`` "start_pose", as before the rise). 0: the rise alone. crouch_start_0.0.1
    (2026-12-02, the user: "shuffles its legs, feet and knees too much") rose in 0.5 s, then stepped
    every 0.18 s, 0.25-0.45 m a step, Procedural's run, which the retention teacher labels."""
    stage_motion_share: float = 0.0
    """Of stage starts from a stage with recorded pushes (``climb_motions.CLIMB_MOTIONS``), the
    share that begin partway along one instead of from the still pose, velocities and all:
    DeepMimic's starts along a reference motion. climb_0.0.6 held every still pose until the
    stall; a push that works was never felt. Their results count as the stage's."""
    stage_yaw_range: float = 0.0
    """Uniform yaw, radians, a stage pose is turned by about its root: Procedural reaches its
    ledges at an angle, and every stage start used to face the wall square on."""
    stage_lateral_range: float = 0.0
    """Uniform metres a stage pose is moved along the ledge, off its centre line."""
    stage_velocity_noise: float = 0.0
    """Uniform m/s added to each axis of the root's velocity at a start from a stage pose in
    motion (a pose with a velocity, not a recorded push's state): the cat leap's flight and its
    unstable moves up the wall, so no two starts move alike."""

    push_robot: bool = False
    push_interval_steps: int = 200
    """Mean control steps between pushes; each gap is drawn uniformly from 0.5-1.5x this."""
    push_velocity: float = 0.6
    """Maximum planar velocity kick in m/s; magnitude is drawn from 0.5-1x, direction uniform."""
    push_velocity_difficulty_shift: float = 0.0
    """Added to ``push_velocity`` at maximum terrain difficulty."""

    randomize_friction: bool = False
    friction_range: tuple[float, float] = (0.9, 1.1)
    randomize_mass: bool = False
    mass_scale_range: tuple[float, float] = (0.9, 1.1)
    randomize_gear: bool = False
    gear_scale_range: tuple[float, float] = (0.9, 1.1)

    action_delay_steps: int = 0

    get_up_assist: float = 0.0
    """The catastrophic fall's get-up: an upward pull on the torso while the robot is down on a fall
    pad (``GetUpActor.assist``), this share of its weight to start with, annealed toward none as its
    get-ups pass (``ParkourEnv._update_assist``): HoST's force curriculum (Huang et al. 2025). 0: none."""
    get_up_assist_step: float = 0.1
    """The share of the robot's weight the assist moves by at a time."""
    course_fall_share: float = 0.0
    """The share of episodes started down at one of Procedural's own falls (``climb_starts.course_falls``,
    ``scripts/make_fall_starts.py --course-falls``) on a course of one module like the one it fell on:
    its skill at the level it fell at, the robot set at its offset from the same waypoint, lifted clear
    of the surface. It gets up there as Procedural's get-up does (``TerminationCfg.get_up``, the pad's
    waypoints in the observation), and standing ``get_up_hold`` s is the episode's goal. The
    catastrophic-fall specialist's (2026-12-03): catastrophic_fall_0.0.2, trained on the flat 6 m pad,
    got up from 1 of 14 falls on Procedural's courses, beside pits, on stairs and rubble, at hurdles."""
    course_fall_by_failure: bool = False
    """Course falls drawn by their module's recent failures (``ParkourEnv._course_fall_weights``): a
    module ``REVIEW_FLOOR`` plus the failure rate of its last ``skill_window`` course falls
    (``failure_rate``, none tried as half failed), then one of its falls at random; else every
    fall alike, so modules come as often as Procedural falls on them (the user, 2026-12-16:
    catastrophic_fall_0.0.6 got up from 204 of 440, 3 of 20 on the tilt passage and water tank, 14-15
    on the vertical ramp and climb, each about as often)."""


# Friction-to-appearance mapping for rubble terrain sections: low friction renders icy
# (pale blue-white and glossy), high friction muddy (brown and matte), so the current
# ground friction is visible while playing. Only rubble-named geoms are re-tinted.
ICE_MATERIAL = "MatIce"
MUD_MATERIAL = "MatMud"
ICE_RGBA = np.array([0.82, 0.90, 0.98, 1.0])
MUD_RGBA = np.array([0.30, 0.21, 0.12, 1.0])


def rubble_section_key(name: str) -> str | None:
    """Section grouping key for a rubble geom name, or None for non-rubble geoms.

    Parkour rubble modules (``rubble_run_<i>`` floors and ``rubble_<i>_<j>`` blocks) share
    one key per module instance; the rough heightfield is a single section and each
    ``rough_block_<i>`` its own.
    """
    if name == "rough_terrain_geom":
        return "rough_terrain"
    if name.startswith("rough_block_"):
        return name
    if name.startswith("rubble_run_"):
        return f"rubble_{name.removeprefix('rubble_run_')}"
    if name.startswith("rubble_") and len(name.split("_")) == 3:
        return "_".join(name.split("_")[:2])
    return None


def randomize_rubble_sections(
    model, rng: np.random.Generator, cfg: EventCfg, nominal: dict
) -> None:
    """Give each rubble section its own friction draw and matching ice/mud appearance."""
    sections: dict[str, list[int]] = {}
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        key = rubble_section_key(name or "")
        if key is not None:
            sections.setdefault(key, []).append(geom_id)
    if not sections:
        return
    ice_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, ICE_MATERIAL)
    mud_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, MUD_MATERIAL)
    low, high = cfg.friction_range
    for geom_ids in sections.values():
        scale = rng.uniform(low, high)
        ids = np.asarray(geom_ids)
        model.geom_friction[ids, 0] = nominal["geom_friction"][ids, 0] * scale
        t = float(np.clip((scale - low) / max(high - low, 1e-9), 0.0, 1.0))
        model.geom_rgba[ids] = t * MUD_RGBA + (1.0 - t) * ICE_RGBA
        material_id = mud_id if t >= 0.5 else ice_id
        if material_id >= 0:
            model.geom_matid[ids] = material_id


def randomize_model(model, rng: np.random.Generator, cfg: EventCfg, nominal: dict, bodies=None) -> None:
    """Re-apply domain randomisation to a compiled model from its nominal values; masses of
    ``bodies`` alone (every body when None)."""
    if cfg.randomize_friction:
        scale = rng.uniform(*cfg.friction_range)
        model.geom_friction[:, 0] = nominal["geom_friction"][:, 0] * scale
        randomize_rubble_sections(model, rng, cfg, nominal)
    if cfg.randomize_mass:
        ids = np.arange(model.nbody) if bodies is None else np.asarray(bodies)
        scale = rng.uniform(*cfg.mass_scale_range, size=len(ids))
        model.body_mass[ids] = nominal["body_mass"][ids] * scale
        model.body_inertia[ids] = nominal["body_inertia"][ids] * scale[:, None]
    if cfg.randomize_gear:
        scale = rng.uniform(*cfg.gear_scale_range, size=model.nu)
        model.actuator_gear[:, 0] = nominal["actuator_gear"][:, 0] * scale


def schedule_push(
    rng: np.random.Generator, cfg: EventCfg, current_step: int, difficulty: float = 0.0,
) -> tuple[int, np.ndarray]:
    """Draw the control step and planar velocity kick of the next push."""
    interval = max(1, cfg.push_interval_steps)
    delay = int(rng.integers(max(1, interval // 2), interval + interval // 2 + 1))
    angle = rng.uniform(0.0, 2.0 * np.pi)
    maximum = cfg.push_velocity + cfg.push_velocity_difficulty_shift * float(np.clip(difficulty, 0.0, 1.0))
    magnitude = rng.uniform(0.5, 1.0) * maximum
    return current_step + delay, magnitude * np.array([np.cos(angle), np.sin(angle)])


def push(data, kick: np.ndarray) -> None:
    """Apply an instantaneous planar velocity kick to the floating base."""
    data.qvel[0:2] += kick
