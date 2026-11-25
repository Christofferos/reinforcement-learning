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


def randomize_model(model, rng: np.random.Generator, cfg: EventCfg, nominal: dict) -> None:
    """Re-apply domain randomisation to a compiled model from its nominal values."""
    if cfg.randomize_friction:
        scale = rng.uniform(*cfg.friction_range)
        model.geom_friction[:, 0] = nominal["geom_friction"][:, 0] * scale
        randomize_rubble_sections(model, rng, cfg, nominal)
    if cfg.randomize_mass:
        scale = rng.uniform(*cfg.mass_scale_range, size=model.nbody)
        model.body_mass[:] = nominal["body_mass"] * scale
        model.body_inertia[:] = nominal["body_inertia"] * scale[:, None]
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
