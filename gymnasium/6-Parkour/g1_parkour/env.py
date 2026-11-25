"""MuJoCo parkour environment with procedural terrain and swappable MDP terms."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.spaces import Box

from . import mdp, symmetry
from .env_cfg import ParkourEnvCfg, TerrainCfg
from .robots import get_robot
from .scene import SCAN_CLIPPED_RGBA, SCAN_MARKER_RGBA, build_scene_xml, default_build_dir
from .camera import EYE_MOUNT, LEGACY_NAMES, STABLE_EGOCENTRIC, StableEyeCamera, WallFade, camera_frame
from .water import WaterEffects, WaterPhysics
from .terrain import build_terrain
from .terrain.actors import LedgeActor, StepActor
from .terrain.parkour import DEFAULT_SKILLS
from .climb_motions import CLIMB_MOTIONS
from .cat_leap_motions import CAT_LEAP_MOTIONS
from .step_motions import STEP_MOTION_ACTIONS, STEP_MOTIONS
from .climb_starts import (
    STAGE_SETS, ClimbStages, ClimbStarts, ClimbState, StageSet, failure_rate, place_approach,
)

SUPPORT_NORMAL_Z = 0.5
"""A terrain contact whose normal has |z| above this supports weight (ground, a block top); at or
below it the contact is on a face steeper than 60 degrees (a block side, a stair riser)."""

DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 1,
    "distance": 6.0,
    "elevation": -20.0,
    "azimuth": 130.0,
}


def mean_curriculum_state(states, step: float = 0.0) -> float | dict[str, float]:
    """Training workers' curriculum states (``ParkourEnv.curriculum_state``) averaged into one,
    snapped to the ``step`` grid: a level, or each skill's level over the workers that have it."""
    snap = lambda level: round(round(level / step) * step, 6) if step > 0 else float(level)
    states = list(states)
    if states and all(isinstance(state, dict) for state in states):
        skills = sorted({skill for state in states for skill in state})
        return {skill: snap(np.mean([s[skill] for s in states if skill in s])) for skill in skills}
    return snap(float(np.mean(states)))


def _rms(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Root mean square distance between point sets along their last two axes."""
    return np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1), axis=-1))


class ParkourEnv(gym.Env):
    """Single-agent parkour env.

    The scene is generated from a :class:`~g1_parkour.env_cfg.TerrainCfg`, so the same
    class serves the flat, rough and procedural-parkour tasks.  Every MDP component
    (observation terms, reward weights, terminations, domain randomisation) is a config
    field, which is what the ablation scripts sweep.
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 66}

    def __init__(
        self,
        cfg: ParkourEnvCfg | None = None,
        render_mode: str | None = None,
        width: int = 1920,
        height: int = 1080,
        camera_name: str | None = None,
        default_camera_config: dict | None = None,
    ):
        self.cfg = copy.deepcopy(cfg) if cfg is not None else ParkourEnvCfg()
        if self.cfg.terrain.curriculum_window < 1 or not 0 < self.cfg.terrain.promote_success_rate <= 1:
            raise ValueError("curriculum window must be positive and success rate must be in (0, 1]")
        terrain = self.cfg.terrain
        if terrain.per_skill_difficulty and (
            terrain.kind != "parkour" or terrain.skill_window < 1
            or not 0 <= terrain.skill_demote_rate <= terrain.skill_promote_rate <= 1
        ):
            raise ValueError("per-skill difficulty needs parkour terrain, a positive window and "
                             "0 <= skill_demote_rate <= skill_promote_rate <= 1")
        if self.cfg.command_speed_range is not None:
            low, high = self.cfg.command_speed_range
            if not np.all(np.isfinite([low, high])) or low <= 0 or high < low:
                raise ValueError("command_speed_range must contain finite positive speeds in ascending order")
        if not np.isfinite(self.cfg.command_speed_difficulty_shift) or self.cfg.command_speed_difficulty_shift < 0:
            raise ValueError("command_speed_difficulty_shift must be finite and non-negative")
        if not 0.0 <= self.cfg.zero_command_prob <= 1.0:
            raise ValueError("zero_command_prob must be in [0, 1]")
        if self.cfg.control_mode not in ("position", "torque"):
            raise ValueError("control_mode must be 'position' or 'torque'")
        if not np.isfinite(self.cfg.position_action_scale) or self.cfg.position_action_scale <= 0:
            raise ValueError("position_action_scale must be finite and positive")
        self.render_mode = render_mode
        self._render_width = width
        self._render_height = height
        self._camera_name = LEGACY_NAMES.get(camera_name, camera_name)
        self._camera_config = default_camera_config or DEFAULT_CAMERA_CONFIG

        self.robot = get_robot(self.cfg.robot)
        self.build_dir: Path = default_build_dir(self.cfg.terrain.kind)
        self._np_random_seeded = np.random.default_rng()

        self._difficulty = float(self.cfg.terrain.difficulty)
        self._curriculum_successes = deque(maxlen=self.cfg.terrain.curriculum_window)
        self._curriculum_early_failures = deque(maxlen=self.cfg.terrain.curriculum_window)
        # Per-skill levels (empty unless cfg.terrain.per_skill_difficulty) and each skill's
        # recent module passes; this episode's module results wait for its end.
        self._skill_difficulty: dict[str, float] = {}
        self._skill_results: dict[str, deque] = {}
        if terrain.per_skill_difficulty:
            skills = terrain.params.get("skills", DEFAULT_SKILLS)
            self._skill_difficulty = {skill: self._clip_difficulty(terrain.difficulty) for skill in skills}
            self._skill_results = {skill: deque(maxlen=terrain.skill_window) for skill in skills}
        # Per skill whose review is drawn by failure, each height band's recent review attempts.
        self._review_results: dict[str, list[deque]] = {
            skill: [deque(maxlen=terrain.skill_window) for _ in range(int(round(1.0 / terrain.difficulty_step)))]
            for skill in terrain.skill_review_by_failure if skill in self._skill_difficulty
        }
        self._built_skill_difficulty: dict[str, float] = {}
        # The per-skill speed curriculum (cfg.skill_speed_curriculum): each capped skill's speed
        # level, m/s, and its recent module attempts passed at speed; filled by set_difficulty.
        self._speed_skills = tuple(
            skill for skill in self._skill_difficulty
            if skill in self.cfg.skill_speed_cap or skill in self.cfg.skill_speed_factor
        ) if self.cfg.skill_speed_curriculum else ()  # uncapped ones (the sprints) without a ceiling
        self._skill_speed: dict[str, float] = {}
        self._speed_results = {skill: deque(maxlen=terrain.skill_window) for skill in self._speed_skills}
        self._module_covered: dict[int, list[float]] = {}  # this episode's covered and asked speed per module
        self._module_results: list[tuple[str, bool, str, bool | None]] = []
        self._climb_starts = ClimbStarts()  # this worker's saved mid-climb states, kept across courses
        self._climb_saved: dict[str, ClimbState] = {}  # this climb's, by event, until it passes or fails
        # This worker's stage draws (events.climb_stage_share), judged like a skill's level: one per
        # stage set its obstacles may name (events.stage_sets); the first is the task's own.
        self._stage_sets = {name: STAGE_SETS[name] for name in self.cfg.events.stage_sets}
        self._stage_draws = {
            name: ClimbStages(stage_set.start_stages(CLIMB_MOTIONS), window=terrain.skill_window,
                              promote_rate=terrain.skill_promote_rate, entries=stage_set.entries, focus=stage_set.focus)
            for name, stage_set in self._stage_sets.items()}
        primary = self.cfg.events.stage_sets[0]
        self._stage_set = self._stage_sets[primary]  # the set of the obstacle in play (_activate_stage_set)
        self._climb_stages = self._stage_draws[primary]
        self._start_stage: str | None = None  # the stage pose this episode started from
        # Per recorded push (_motion_states' key), this worker's draws over its states, and the
        # one this episode started from: (key, index), or None.
        self._motion_draws: dict[tuple, ClimbStages] = {}
        self._start_motion: tuple[tuple, int] | None = None
        # motion_tracking's reference after such a start: (steps from it, joint angles), or None.
        self._motion_reference: tuple[np.ndarray, np.ndarray] | None = None
        # The recorded move's actions taught after such a start (_motion_action): (its step, actions), or None.
        self._taught_actions: tuple[int, np.ndarray] | None = None
        if terrain.per_skill_difficulty:
            self.set_difficulty({**self._skill_difficulty, **(terrain.skill_difficulty or {})})
        self._episode_credited = False
        self._reset_count = 0
        self._mujoco_renderer = None
        self._viewer_camera_set = False
        self._stable_eye = StableEyeCamera()
        self._episode_terms: dict[str, float] = {}

        self._build_world(self._np_random_seeded)

        self.action_space = Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)
        obs = self._compute_observation()
        self.observation_space = Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float64)
        self.metadata = dict(self.metadata, render_fps=int(round(1.0 / self.dt)))

    # ---------------------------------------------------------------- construction

    def actuator_factors(self, table: dict[str, float], default: float = 1.0) -> np.ndarray:
        """Per actuator, the value of the ``table`` key its name ends with (``hip_y`` matches both
        hips), else ``default``: the robot's torque, stiffness and target tables and the task's
        joint action scales all name actuators this way."""
        return np.array([
            next((value for key, value in table.items()
                  if name == key or name.endswith("_" + key)), default)
            for name in (self.model.actuator(i).name for i in range(self.model.nu))
        ], dtype=np.float64)

    def action_scales(self, position_action_scale: float, joint_action_scale: dict[str, float]) -> np.ndarray:
        """Radians of target offset per unit action, per actuator, under these settings; also
        what a checkpoint trained with other settings is rescaled from (``checkpoints``)."""
        return position_action_scale * self.actuator_factors(joint_action_scale)

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.cfg.frame_skip

    @property
    def max_episode_steps(self) -> int:
        return int(self.cfg.episode_length_s / self.dt)

    def _build_world(self, rng: np.random.Generator) -> None:
        """(Re)generate terrain, compile the model and cache derived quantities."""
        terrain_cfg: TerrainCfg = self.cfg.terrain
        params = dict(terrain_cfg.params)
        if self._skill_difficulty:
            params["skill_difficulty"] = dict(self._skill_difficulty)
            params["skill_weights"] = self._skill_sampling_weights()
            if terrain_cfg.curriculum:  # practice around the levels is for training only
                params.update(review_share=terrain_cfg.skill_review_share,
                              review_shares=dict(terrain_cfg.skill_review_shares),
                              preview_share=terrain_cfg.skill_preview_share,
                              preview_range=terrain_cfg.skill_preview_range)
                if self._review_results:
                    params["review_weights"] = self._review_weights()
        self.terrain = build_terrain(
            terrain_cfg.kind,
            rng,
            difficulty=self._difficulty,
            **params,
        )
        self._built_skill_difficulty = dict(self._skill_difficulty)
        num_markers = self.cfg.observation.num_scan_points if self.cfg.debug_scan_markers else 0
        num_overhead_markers = (
            len(self.cfg.observation.overhead_offsets)
            if self.cfg.debug_scan_markers and self.cfg.observation.overhead_scan else 0
        )
        xml_path = build_scene_xml(
            self.robot, self.terrain, self.build_dir, num_markers,
            num_overhead_markers=num_overhead_markers,
            visuals=self.render_mode is not None,
        )

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        ceilings = [box for box in self.terrain.boxes if box.ceiling]
        ceilings += [geom for body in self.terrain.bodies for geom in body.geoms if geom.ceiling and not geom.visual]
        self._ceiling_geom_ids = frozenset(  # moving ones too, such as an open vent grille
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, box.name) for box in ceilings
        )
        self._wall_geom_ids = frozenset(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, box.name)
            for box in self.terrain.boxes if box.wall
        )

        self._nominal = {
            "geom_friction": self.model.geom_friction.copy(),
            "body_mass": self.model.body_mass.copy(),
            "body_inertia": self.model.body_inertia.copy(),
            "actuator_gear": self.model.actuator_gear.copy(),
        }
        self._root_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot.root_body
        )
        if self._root_body_id < 0:
            raise RuntimeError(f"root body '{self.robot.root_body}' not found in the scene")
        self._water = (
            WaterPhysics(self.model, self.terrain.water, self._root_body_id)
            if self.terrain.water and self.cfg.water_physics else None
        )
        self._water_effects = None
        self._foot_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.robot.foot_bodies
        ]
        if any(body_id < 0 for body_id in self._foot_body_ids):
            raise RuntimeError("robot foot bodies not found in the scene")
        self._foot_geom_ids = [
            {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body_id}
            for body_id in self._foot_body_ids
        ]
        shin_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.robot.shin_bodies
        ]
        if any(body_id < 0 for body_id in shin_body_ids):
            raise RuntimeError("robot shin bodies not found in the scene")
        self._leg_geom_ids = set().union(*self._foot_geom_ids, *(
            {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body_id}
            for body_id in shin_body_ids
        ))
        arm_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.robot.arm_bodies]
        if any(body_id < 0 for body_id in arm_body_ids):
            raise RuntimeError("robot arm bodies not found in the scene")
        self._arm_geom_ids = frozenset(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in arm_body_ids)
        self._shin_geom_ids = frozenset(self._leg_geom_ids - set().union(*self._foot_geom_ids))
        self._lower_body_id = (self.model.body(self.robot.lower_body).id if self.robot.lower_body
                               else self._root_body_id)
        self._head_geom_ids = frozenset(self.model.geom(name).id for name in self.robot.head_geoms)
        # The points a climb's pose score compares (stage_pose): (id, whether a geom), and the
        # order that swaps left and right, for the mirrored poses.
        names = list(self.robot.climb_points)
        self._climb_points = [
            (body, False) if (body := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
            else (self.model.geom(name).id, True) for name in names
        ]
        swap = {"left": "right", "right": "left"}
        self._climb_point_mirror = [
            names.index("_".join(swap.get(part, part) for part in name.split("_"))) for name in names
        ]
        self._pose_data = mujoco.MjData(self.model)  # the stage poses' kinematics, off the live state
        self._motion_fit: dict[tuple, list[ClimbState]] = {}  # _motion_states', by (stage, made for, ledge)
        self._pose_order: tuple[str, ...] = self._stage_set.order  # the stages this climb passes (StageSet.path)

        self._ctrl_range = self.model.actuator_ctrlrange.copy()
        self._joint_range = self.model.jnt_range.copy()
        # Actuated hinge joints: qpos/qvel addresses, target limits and PD gains per actuator.
        act_joints = self.model.actuator_trnid[:, 0]
        self._act_qpos_adr = self.model.jnt_qposadr[act_joints]
        self._act_dof_adr = self.model.jnt_dofadr[act_joints]
        self._act_limited = self.model.jnt_limited[act_joints].astype(bool)
        # Position targets may pass a joint's range by the robot's target_beyond_limit.
        beyond = self.actuator_factors(self.robot.target_beyond_limit, default=0.0)
        self._act_target_range = self.model.jnt_range[act_joints] + np.stack([-beyond, beyond], axis=1)
        torque_limit = np.max(np.abs(self._ctrl_range), axis=1) * np.abs(self._nominal["actuator_gear"][:, 0])
        self._pd_kp = (self.robot.pd_stiffness_per_torque * torque_limit
                       * self.actuator_factors(self.robot.pd_stiffness_scale))
        self._pd_kd = self.robot.pd_damping_ratio * self._pd_kp
        # Raise torque ceilings only after the gains: stiffness set apart, more headroom.
        ceiling = self.actuator_factors(self.robot.torque_ceiling_scale)
        self.model.actuator_gear[:, 0] *= ceiling
        self._nominal["actuator_gear"][:, 0] *= ceiling
        # The robot's own joints below its free root, in qpos order. Terrain modules with moving
        # parts (a barrel's or seesaw's hinge, an elevator's slide) add joints after the robot's;
        # they are not observed, mirrored, randomised at reset or charged as joint limits.
        robot_tree = self.model.body_rootid[self._root_body_id]
        robot_joints = [
            j for j in range(self.model.njnt)
            if self.model.body_rootid[self.model.jnt_bodyid[j]] == robot_tree
        ]
        root_joint = robot_joints[0] if robot_joints else -1
        if root_joint < 0 or self.model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE or (
            self.model.jnt_qposadr[root_joint] != 0 or self.model.jnt_dofadr[root_joint] != 0
        ):
            raise RuntimeError("the robot's free root joint must come first in the scene")
        self._robot_joint_ids = robot_joints[1:]
        self._robot_geom_ids = frozenset(
            g for g in range(self.model.ngeom) if self.model.body_rootid[self.model.geom_bodyid[g]] == robot_tree
        )
        if any(self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in self._robot_joint_ids):
            raise RuntimeError("the robot's joints below its root must be hinges")
        self._robot_qpos_adr = self.model.jnt_qposadr[self._robot_joint_ids].astype(int)
        self._robot_dof_adr = self.model.jnt_dofadr[self._robot_joint_ids].astype(int)
        self._joint_groups = {group: np.array([i for i, j in enumerate(self._robot_joint_ids) if any(
            part in mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for part in parts)], dtype=int)
            for group, parts in self.JOINT_GROUPS.items()}
        """Each ``JOINT_GROUPS`` group's joints, as indices into the robot's (``_joint_reach``)."""
        self._push_actuators = [np.array([self.model.actuator(name).id for name in names], dtype=int)
                                for names in self.robot.push_actuators]
        self._joint_targets_cache: dict[tuple[str, str, str], np.ndarray] = {}
        robot_qpos = set(range(7)) | set(self._robot_qpos_adr.tolist())
        robot_dofs = set(range(6)) | set(self._robot_dof_adr.tolist())
        self._terrain_qpos_adr = np.array([i for i in range(self.model.nq) if i not in robot_qpos], dtype=int)
        self._terrain_dof_adr = np.array([i for i in range(self.model.nv) if i not in robot_dofs], dtype=int)
        self._hinge_jnt_ids = np.array(
            [j for j in self._robot_joint_ids if self.model.jnt_limited[j]], dtype=int,
        )
        self._hinge_qpos_adr = self.model.jnt_qposadr[self._hinge_jnt_ids].astype(int)
        self._actors = list(self.terrain.actors)
        for actor in self._actors:
            actor.bind(self)
        self._site_target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_marker")
        self._site_next = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_marker_next"
        )
        self._scan_marker_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"scan_viz_{i}")
            for i in range(num_markers)
        ]
        self._overhead_marker_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"overhead_viz_{index}")
            for index in range(num_overhead_markers)
        ]

        self._init_qpos = self.model.qpos0.copy()
        for name, angle in self.robot.default_joint_pos.items():
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise RuntimeError(f"default_joint_pos joint '{name}' not found in the scene")
            self._init_qpos[self.model.jnt_qposadr[joint_id]] = angle
        self._default_act_pos = self._init_qpos[self._act_qpos_adr].copy()
        self._action_scale = self.action_scales(self.cfg.position_action_scale, self.cfg.joint_action_scale)
        # A recorded move's taught actions mirrored for a start on the other side (_stage_pose): from
        # the nominal model, as a reset's strength randomisation leaves partner gears unequal. None
        # for a robot whose actuators do not mirror; a mirrored taught start then fails loudly.
        try:
            self._taught_mirror: symmetry.Mirror | None = symmetry.actuator_mirror(self.model)
        except ValueError:
            self._taught_mirror = None
        self._init_qvel = np.zeros(self.model.nv)
        self._waypoints = self._resolve_waypoints(self.terrain.waypoints)
        self._waypoint_speeds = np.zeros(len(self._waypoints))
        self._entry_speeds = np.zeros(len(self._waypoints))
        self._spawn_xy = np.zeros(2)
        self._velocity_error_sum = 0.0
        self._episode_speed_sum = 0.0
        self._episode_height_sum = 0.0
        self._episode_height_samples = 0
        self._min_course_z = float(self._waypoints[:, 2].min()) if len(self._waypoints) else 0.0

        self._prev_action = np.zeros(self.model.nu)
        self._target_index = 0
        self._start_target_index = 0
        self._goal_reached = False
        self._step_count = 0
        self._waypoints_reached = 0
        self._stall_counter = 0
        self._bad_height_steps = 0
        self._bad_orientation_steps = 0
        self._steps_since_ceiling = 10**9
        self._steps_since_low_ceiling = 10**9
        self._climbing = False  # an actor relaxes posture this step (a ledge climb)
        self._height_floor = self.robot.healthy_height_range[0] * self.cfg.termination.bad_height_scale
        self._orientation_limit = self.cfg.termination.orientation_limit
        self._best_distance = float("inf")
        self._feet_air_time = np.zeros(len(self._foot_body_ids))
        self._feet_contact_time = np.zeros(len(self._foot_body_ids))
        self._feet_in_contact = np.zeros(len(self._foot_body_ids), dtype=bool)
        self._last_touchdown_foot = -1
        self._last_step_length = np.full(len(self._foot_body_ids), np.nan)
        self._next_push_step = -1
        self._pending_push = np.zeros(2)
        self._last_push: tuple[int, np.ndarray] | None = None
        self._zero_command = False
        self._action_buffer = deque(
            [np.zeros(self.model.nu)] * max(1, self.cfg.events.action_delay_steps + 1),
            maxlen=max(1, self.cfg.events.action_delay_steps + 1),
        )
        self._scan_buffer = deque(maxlen=max(1, self.cfg.observation.exteroceptive_delay + 1))
        self._scan_hits: np.ndarray | None = None
        self._scan_clipped = False
        self._ceiling_seen = False
        self._overhead_buffer = deque(maxlen=max(1, self.cfg.observation.exteroceptive_delay + 1))
        self._obs_history = deque(maxlen=max(1, self.cfg.observation.history_length))

        self._rebind_renderer()

    def _rebind_renderer(self) -> None:
        """Point an open renderer at the rebuilt model instead of closing it.

        Closing destroys the viewer window and terminates GLFW, and the next render initialises
        both again, which on macOS could leave the screen black after a reset (Procedural
        rebuilds on every one). The window, its camera and the viewer options survive; only
        the scene and the GPU context are made again for the new model.
        """
        renderer = self._mujoco_renderer
        if renderer is None:
            return
        renderer.model, renderer.data = self.model, self.data
        for viewer in renderer._viewers.values():
            viewer.make_context_current()
            viewer.con.free()
            viewer.model, viewer.data = self.model, self.data
            viewer.scn = mujoco.MjvScene(self.model, viewer.scn.maxgeom)
            viewer.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            viewer._set_mujoco_buffer()

    def _resolve_waypoints(self, waypoints: np.ndarray) -> np.ndarray:
        waypoints = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3).copy()
        if not self.terrain.resolve_waypoint_z:
            return waypoints
        for i, point in enumerate(waypoints):
            dist = mdp.ground_ray(self.model, self.data, (point[0], point[1], 6.0), self._ceiling_geom_ids)
            waypoints[i, 2] = (6.0 - dist) + point[2] if dist >= 0 else point[2]
        return waypoints

    # ------------------------------------------------------------------- gym api

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random

        resample = self.cfg.terrain.resample_every_n_resets
        if (self._reset_count == 0 and seed is not None) or (
            self._reset_count > 0 and resample and self._reset_count % resample == 0
        ) or self.terrain.difficulty != self._difficulty or self._built_skill_difficulty != self._skill_difficulty:
            if self.cfg.terrain.kind == "flat" and self.terrain.difficulty == self._difficulty:
                self.terrain = build_terrain("flat", rng, difficulty=self._difficulty,
                                             **self.cfg.terrain.params)
                self._waypoints = self._resolve_waypoints(self.terrain.waypoints)
                self._waypoint_speeds = np.zeros(len(self._waypoints))
                self._min_course_z = float(self._waypoints[:, 2].min())
            else:
                self._build_world(rng)
        self._reset_count += 1

        mdp.randomize_model(self.model, rng, self.cfg.events, self._nominal)

        events = self.cfg.events
        qpos = self._init_qpos.copy()
        qvel = self._init_qvel.copy()
        noise = events.reset_noise_scale
        qpos += rng.uniform(-noise, noise, size=self.model.nq)
        qvel += rng.uniform(-noise, noise, size=self.model.nv)
        # Terrain parts start where their module put them, at rest.
        qpos[self._terrain_qpos_adr] = self._init_qpos[self._terrain_qpos_adr]
        qvel[self._terrain_dof_adr] = 0.0

        start_index = 0
        climb: ClimbState | None = None
        staged = self._draw_stage_start(rng, options)
        self._start_stage = None
        self._start_motion = None
        self._motion_reference = None
        self._taught_actions = None
        if events.reset_along_course and len(self._waypoints) > 2:
            start_index = int(rng.integers(0, len(self._waypoints) - 1))
            target = self._waypoints[start_index]
            qpos[0:3] = (target[0], target[1], target[2] + self.robot.spawn_height)
            start_index += 1
        elif staged is not None:  # a hand-set pose on a staged obstacle: a ledge, a step
            self._start_stage, start_index = staged
            ledge = self._staged_for(start_index)
            self._stage_set = self._stage_sets[ledge.stage_set]
            climb = self._stage_pose(self._start_stage, ledge.rise, rng, ledge)
        elif (events.module_start_share and self.cfg.terrain.curriculum and self.terrain.practice_starts
              and rng.random() < events.module_start_share):
            start_index, spawn = self.terrain.practice_starts[int(rng.integers(len(self.terrain.practice_starts)))]
            qpos[0:3] = (spawn[0], spawn[1], spawn[2] + self.robot.spawn_height)
            ledge = self._ledge_for(start_index)
            if ledge is not None and events.climb_start_share and rng.random() < events.climb_start_share:
                climb = self._climb_starts.sample(rng, ledge.rise)
        if climb is not None:  # mid-climb, as an earlier climb on a ledge this high was
            qpos[0:3] = climb.offset + (ledge.riser_x, ledge.y, ledge.top_z)
            if self._start_stage is not None and self._stage_set.starts_ahead:
                # Aimed at the obstacle's first waypoint ahead of the pose: the wall run's landing
                # starts past its wall waypoint, not run back to it.
                last = max(i for i in range(len(self._waypoints)) if self._staged_for(i) is ledge)
                while start_index < last and self._waypoints[start_index][0] < qpos[0]:
                    start_index += 1
            qpos[3:7] = climb.qpos[:4]
            qpos[self._robot_qpos_adr] = climb.qpos[4:]
            qvel[0:6] = climb.qvel[:6]
            qvel[self._robot_dof_adr] = climb.qvel[6:]
            if self._start_stage is not None:  # jittered like any start, not the same pose every time
                self._jitter_stage_pose(qpos, noise, rng)
                # Not a recorded state's, whose speeds are the move's own; a ladder's rung is a
                # hand-set pose's, noised as one, which also fills the gaps between rungs.
                laddered = self._start_stage in self._stage_set.laddered
                if ((self._start_motion is None or laddered) and np.any(climb.qvel[:3])
                        and events.stage_velocity_noise):
                    qvel[0:3] += rng.uniform(-events.stage_velocity_noise, events.stage_velocity_noise, 3)
        elif events.reset_yaw_range:
            yaw = rng.uniform(-events.reset_yaw_range, events.reset_yaw_range)
            qpos[3:7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))

        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self._stable_eye.time = None  # the view snaps to the new start instead of gliding there
        if self._water is not None:
            self._water.applying = False
        over_pit = self._start_stage in self._stage_set.over_pit or (climb is not None and climb.over_pit)
        pit = self._ledge_for(start_index) if over_pit else None
        for actor in self._actors:
            if isinstance(actor, LedgeActor):  # open only under a climb started over the pit
                actor.open_pit(self, actor is pit)
            actor.reset(self)
        mujoco.mj_forward(self.model, self.data)
        if climb is None:
            self._settle_feet_on_ground()
        elif self._start_stage in self._stage_set.planted:  # the take-off's push has the floor under it
            # Any obstacle's (a step's, the wall run's); a ledge's only until 2026-11-19, so the
            # step-ups' and the wall run's planted starts kept their feet where the jitter put them.
            self._settle_feet_on_ground(self.PLANT_CLEARANCE, max_shift=self.PLANT_MAX_SHIFT)
        if climb is not None and isinstance(ledge, LedgeActor):  # a start already over the edge does not get its milestone for free
            ledge.passed_edge = ledge.over_edge(self)
            if self._start_stage is not None and np.any(climb.qvel[:3]):
                # A pose started moving (the cat leap's moves up the wall) grips as it was made,
                # gripping: rising from the first step, its hands would leave the top before the
                # grip's first look at them. A still one grips on its first step as before.
                ledge.grip_where_resting(self)
        self._climb_saved = {}

        self._target_index = start_index
        self._start_target_index = start_index
        self._vertical_debt = 0.0
        self._ratchet_best = None  # ledge_ratchet's best (height, distance, knee) on this on-top waypoint
        self._knee_up_best = None  # the episode's best _knee_up (logged as knee_up), with ledge_knee
        self._ratchets_open = 0  # how many of them are short of their goals (ledge_forfeit)
        self._height_stall = None  # steps at the wall without a new best height or pose score (climb_stall_steps)
        self._reach_distance = None  # the hands' summed distance to a leap's lip last step (ledge_reach)
        self._joint_distance: dict[str, float | None] = {}  # each group's distance to its reach pose's last step (_joint_reach)
        self._since_wall_foot = None  # steps since a foot last pressed a face (ledge_wall_push)
        self._push_work_done = 0.0  # this episode's metres of ledge_push_power, to PUSH_WORK_CAP
        self._step_face_hits: set[int] = set()  # modules whose face a leg touched (clean_step_skills)
        self._step_face_touching = False  # a leg on a step's face last step (step_face_touch)
        self._knee_distance = None  # the nearer knee's distance to a leap's face point last step (ledge_knee_reach)
        self._ratchet_height_gain = 0.0
        if self._start_stage is not None:
            self._pose_order = self._stage_set.path(self._start_stage)
        else:
            self._activate_stage_set(start_index)  # a run-up's: run, takeoff, jump, ...
        self._reset_pose_score(self._pose_order.index(self._start_stage) if self._start_stage else -1)
        self._pose_targets_cache: dict[tuple[int, tuple[str, ...]], np.ndarray] = {}
        self._module_results = []
        self._module_covered = {}
        self._episode_credited = False
        self._zero_command = False
        if self.cfg.command_speed_range is not None:
            shift = self.cfg.command_speed_difficulty_shift * float(np.clip(self.terrain.difficulty, 0.0, 1.0))
            low, high = self.cfg.command_speed_range
            if self.cfg.skill_speed_factor:
                self._waypoint_speeds = self._module_speed_commands(rng)
            else:
                self._waypoint_speeds = rng.uniform(low + shift, high + shift, size=len(self._waypoints))
                boost = self.terrain.waypoint_speed_boost
                if len(boost) == len(self._waypoint_speeds):
                    self._waypoint_speeds += boost  # a module's sprint, such as a run
            if self.cfg.zero_command_prob and rng.random() < self.cfg.zero_command_prob:
                self._waypoint_speeds[:] = 0.0
                self._zero_command = True
        self._spawn_xy = self.data.qpos[0:2].copy()
        self._entry_speeds = self._profile_entry_speeds()
        self._velocity_error_sum = 0.0
        self._episode_speed_sum = 0.0
        self._episode_height_sum = 0.0
        self._episode_height_samples = 0
        self._goal_reached = False
        self._step_count = 0
        self._waypoints_reached = 0
        self._prev_action = np.zeros(self.model.nu)
        self._action_buffer.clear()
        for _ in range(self._action_buffer.maxlen):
            self._action_buffer.append(np.zeros(self.model.nu))
        self._scan_buffer.clear()
        self._overhead_buffer.clear()
        self._obs_history.clear()
        self._best_distance = self._distance_to_target()
        self._stall_counter = 0
        self._bad_height_steps = 0
        self._bad_orientation_steps = 0
        self._steps_since_ceiling = 10**9
        self._steps_since_low_ceiling = 10**9
        self._climbing = False  # an actor relaxes posture this step (a ledge climb)
        self._height_floor = self.robot.healthy_height_range[0] * self.cfg.termination.bad_height_scale
        self._orientation_limit = self.cfg.termination.orientation_limit
        self._feet_air_time[:] = 0.0
        self._feet_contact_time[:] = 0.0
        self._feet_in_contact[:] = False
        self._last_touchdown_foot = -1
        self._last_step_length[:] = np.nan
        self._last_push = None
        if self.cfg.events.push_robot:
            self._next_push_step, self._pending_push = mdp.schedule_push(
                rng, self.cfg.events, 0, self.terrain.difficulty,
            )
        self._episode_terms = {}

        obs = self._compute_observation()
        return obs, self._info(reward_terms={})

    PLANT_CLEARANCE = -0.002
    """Metres a planted stage start's lowest foot sits over the floor (``StageSet.planted``): 2 mm
    into it, so it is in contact from the first step."""
    PLANT_MAX_SHIFT = 0.05
    """Metres at most a planted start is moved to plant its foot: a foot jittered out over a pit
    is left where it is, not dropped to the pit's floor."""

    def _settle_feet_on_ground(self, clearance: float = 0.01, max_shift: float = np.inf) -> None:
        """Drop/raise the root so the lowest foot rests ``clearance`` m above the terrain under it
        (just above by default), unless that moves it more than ``max_shift``."""
        gaps = []
        for geom_ids in self._foot_geom_ids:
            for geom_id in geom_ids:
                bottom = float(self.data.geom_xpos[geom_id, 2] - self.model.geom_rbound[geom_id])
                surface = self._terrain_height_below(self.data.geom_xpos[geom_id, :2], bottom + 2.0)
                if np.isfinite(surface):
                    gaps.append(bottom - surface)
        if gaps and abs(min(gaps) - clearance) <= max_shift:
            self.data.qpos[2] -= min(gaps) - clearance
            mujoco.mj_forward(self.model, self.data)

    def _apply_action(self, applied: np.ndarray) -> None:
        """Advance physics by one control step under the configured actuation mode."""
        if self._water is not None:
            # Held for the control step's substeps: water forces change far more slowly than
            # the PD torques, and once per step costs a fifth as much.
            self._water.apply(self.data)
        low, high = self._ctrl_range[:, 0], self._ctrl_range[:, 1]
        if self.cfg.control_mode == "torque":
            self.data.ctrl[:] = low + (applied + 1.0) * 0.5 * (high - low)
            mujoco.mj_step(self.model, self.data, nstep=self.cfg.frame_skip)
            return
        target = self._default_act_pos + self._action_scale * applied
        target = np.where(
            self._act_limited,
            np.clip(target, self._act_target_range[:, 0], self._act_target_range[:, 1]),
            target,
        )
        gear = self.model.actuator_gear[:, 0]
        for _ in range(self.cfg.frame_skip):
            q = self.data.qpos[self._act_qpos_adr]
            qd = self.data.qvel[self._act_dof_adr]
            torque = self._pd_kp * (target - q) - self._pd_kd * qd
            self.data.ctrl[:] = np.clip(torque / gear, low, high)
            mujoco.mj_step(self.model, self.data, nstep=1)

    def _foot_contacts(self) -> np.ndarray:
        """Per-foot flag for contact with anything other than the robot itself."""
        contacts = np.zeros(len(self._foot_geom_ids), dtype=bool)
        for contact in self.data.contact[: self.data.ncon]:
            for index, geom_ids in enumerate(self._foot_geom_ids):
                if contact.geom1 in geom_ids and contact.geom2 not in geom_ids:
                    contacts[index] = True
                elif contact.geom2 in geom_ids and contact.geom1 not in geom_ids:
                    contacts[index] = True
        return contacts

    def _stumbling(self) -> bool:
        """Whether a foot or shin is pressing on a near-vertical terrain face."""
        groups = self.model.geom_group
        for contact in self.data.contact[: self.data.ncon]:
            if abs(contact.frame[2]) > SUPPORT_NORMAL_Z:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._leg_geom_ids and groups[g2] == 1) or (g2 in self._leg_geom_ids and groups[g1] == 1):
                return True
        return False

    EDGE_SAMPLE_DIRECTIONS = np.stack(
        [np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], axis=1,
    )

    def _feet_at_edge(self) -> int:
        """Number of feet whose support centre is within ``feet_edge_margin`` of a drop deeper than
        ``feet_edge_drop``.

        The support centre is the mean of the foot's supporting contact points. For the
        humanoid's sphere foot that is its one contact point; for a flat sole touching at heel and
        toe it is mid-sole, so a toe over a stair nose with the foot well placed does not count,
        while a sole centred near the nose has about half its length unsupported, the "more
        than half the sole unsupported" rule of humanoid stair work. The ground is sampled at
        eight points ``feet_edge_margin`` around the centre; a step up beside the foot, a seam
        between flush platforms or a gentle slope is not an edge.
        """
        reward = self.cfg.reward
        groups = self.model.geom_group
        count = 0
        for geom_ids in self._foot_geom_ids:
            points = [
                contact.pos.copy()
                for contact in self.data.contact[: self.data.ncon]
                if abs(contact.frame[2]) > SUPPORT_NORMAL_Z and (
                    (contact.geom1 in geom_ids and groups[contact.geom2] == 1)
                    or (contact.geom2 in geom_ids and groups[contact.geom1] == 1)
                )
            ]
            if not points:
                continue
            centre = np.mean(points, axis=0)[:2]
            surface = max(float(point[2]) for point in points)
            samples = centre + reward.feet_edge_margin * self.EDGE_SAMPLE_DIRECTIONS
            if any(
                self._terrain_height_below(xy, surface + 1.0) < surface - reward.feet_edge_drop
                for xy in samples
            ):
                count += 1
        return count

    def _update_gait_state(self, travel_direction: np.ndarray | None = None,
                           command_speed: float = 0.0) -> tuple[float, float, float, float]:
        """Advance per-foot swing/stance clocks; return (single-stance mode time, step-ahead, slide speed,
        step asymmetry).

        Steps are measured along ``travel_direction`` (unit vector toward the active waypoint), or the
        torso heading when none is given. Measuring on the torso heading let a gallop turn its body
        so the trailing foot's catch-up step projects to roughly zero instead of landing behind.
        """
        in_contact = self._foot_contacts()
        touchdown = np.flatnonzero(in_contact & ~self._feet_in_contact)
        self._feet_in_contact = in_contact
        self._feet_contact_time = np.where(in_contact, self._feet_contact_time + self.dt, 0.0)
        self._feet_air_time = np.where(in_contact, 0.0, self._feet_air_time + self.dt)
        mode_time = np.where(in_contact, self._feet_contact_time, self._feet_air_time)
        single_stance = int(in_contact.sum()) == 1
        flight = not in_contact.any() and command_speed >= self.cfg.reward.feet_air_time_flight_speed
        air_time_reward = float(np.min(mode_time)) if single_stance or flight else 0.0
        step_ahead = 0.0
        step_asymmetry = 0.0
        if len(touchdown) == 1 and len(self._foot_body_ids) == 2:
            foot = int(touchdown[0])
            if self._last_touchdown_foot not in (-1, foot):
                direction = mdp.quat_to_mat(self.root_quat)[:2, 0] if travel_direction is None else travel_direction
                offset = self.data.xpos[self._foot_body_ids[foot], :2] - self.data.xpos[self._foot_body_ids[1 - foot], :2]
                step = float(direction @ offset)
                reward = self.cfg.reward
                margin = max(reward.feet_step_ahead_margin, reward.feet_step_ahead_margin_time * command_speed)
                step_ahead = float(np.clip(step / margin, -1.0, 1.0))
                if np.isfinite(self._last_step_length[1 - foot]):
                    step_asymmetry = abs(step - self._last_step_length[1 - foot])
                self._last_step_length[foot] = step
            self._last_touchdown_foot = foot
        slide = 0.0
        velocity = np.zeros(6)
        for index, body_id in enumerate(self._foot_body_ids):
            if in_contact[index]:
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
                slide += float(np.linalg.norm(velocity[3:5]))
        return air_time_reward, step_ahead, slide, step_asymmetry

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._action_buffer.append(action)
        applied = self._action_buffer[0]

        if self.cfg.events.push_robot and self._step_count == self._next_push_step:
            mdp.push(self.data, self._pending_push)
            self._last_push = (self._step_count, self._pending_push.copy())
            self._next_push_step, self._pending_push = mdp.schedule_push(
                self.np_random, self.cfg.events, self._step_count, self.terrain.difficulty,
            )

        for actor in self._actors:
            actor.before_step(self)

        active_target = self._target().copy()
        active_speed = self.command_speed
        speed_held = self._speed_held()
        command_origin = self.root_pos.copy()
        distance_before = self._distance_to_target()
        # vertical_progress: the gap below standing height over the active waypoint, before and
        # after the step at the same target and standing height, as progress measures distance.
        standing = self._vertical_gap_standing() if self.cfg.reward.vertical_progress else None
        deadband = self.cfg.reward.vertical_progress_deadband
        gap_before = (max(0.0, active_target[2] + standing - self.root_pos[2] - deadband)
                      if standing is not None else 0.0)
        self._apply_action(applied)
        self._step_count += 1

        distance_after = float(np.linalg.norm(active_target[:2] - self.root_pos[:2]))
        progress = distance_before - distance_after
        vertical_rate = 0.0
        if standing is not None:
            gap_after = max(0.0, active_target[2] + standing - self.root_pos[2] - deadband)
            vertical_rate = (gap_before - gap_after) / self.dt
            # Drops not yet climbed back: what an ending repays (the gap a higher waypoint opens
            # is never charged, so it is never repaid either).
            self._vertical_debt = max(0.0, self._vertical_debt + gap_after - gap_before)
        reached = self._advance_waypoint()

        reward, reward_terms, terminated, reason = self._evaluate(
            action, progress, reached, active_target=active_target, target_speed=active_speed,
            speed_held=speed_held, command_origin=command_origin, vertical_rate=vertical_rate,
        )
        if not terminated:
            self._save_climb_states()
        truncated = self._step_count >= self.max_episode_steps
        if terminated and (reason != "stall" or self.cfg.reward.vertical_refund_on_stall):
            # An ending repays the drops charged and not climbed back, so a fall nets zero here
            # instead of a second fall penalty (~-50 for a torso dropping to the floor). A timeout
            # is no ending: training bootstraps its value; nor, without vertical_refund_on_stall,
            # is a stall, so letting go of a ledge and waiting it out costs the height let go.
            # A two-sided pose score's slips back from its best are repaid the same way, so an
            # attempt that slipped and fell costs no more than holding still.
            refunds = {"vertical_progress": self.cfg.reward.vertical_progress * self._vertical_debt / self.dt}
            if self.cfg.reward.stage_pose_two_sided and self._pose_best is not None:
                refunds["stage_pose"] = self.cfg.reward.stage_pose * (self._pose_best - self._pose_score)
            for key, refund in refunds.items():
                if refund:
                    reward_terms[key] = reward_terms.get(key, 0.0) + refund
                    reward += refund
        obs = self._compute_observation()

        for key, value in reward_terms.items():
            self._episode_terms[key] = self._episode_terms.get(key, 0.0) + value

        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, self._info(
            reward_terms, reason or ("timeout" if truncated else "")
        )

    def render(self):
        if self.render_mode is None:
            return None
        if self._mujoco_renderer is None:
            from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

            self._mujoco_renderer = MujocoRenderer(
                self.model,
                self.data,
                self._camera_config,
                self._render_width,
                self._render_height,
                camera_name=self._camera_name,
            )
        if self.render_mode == "human":
            viewer = self._mujoco_renderer._get_viewer(self.render_mode)
            if not self._viewer_camera_set:
                viewer.vopt.geomgroup[4] = 1
            viewer._add_marker_to_scene = lambda marker: self._add_waypoint_marker_to_scene(viewer, marker)
            for index, waypoint in enumerate(self._waypoints):
                completed = index < self._target_index or self._goal_reached
                active = index == self._target_index and not completed
                color = (0.2, 0.9, 0.3, 0.9) if completed else (
                    (1.0, 0.8, 0.0, 1.0) if active else (0.0, 0.8, 1.0, 0.8)
                )
                radius = 0.22 if active else 0.14
                label = ""
                if active:
                    label = f"WP {index + 1} (target)"
                    if self.cfg.command_speed_range is not None:
                        label += f" | {self._waypoint_speeds[index]:.2f} m/s"
                viewer.add_marker(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=waypoint + np.array([0.0, 0.0, 0.3]),
                    size=np.full(3, radius),
                    rgba=color,
                    emission=0.6,
                    label=label,
                )
            viewer.add_marker(
                type=mujoco.mjtGeom.mjGEOM_LABEL,
                pos=self.root_pos + np.array([0.0, 0.0, 0.3]),
                size=np.zeros(3),
                rgba=(1.0, 1.0, 1.0, 1.0),
                emission=0.0,
                label=f"Speed: {np.linalg.norm(self.data.qvel[:2]):.2f} m/s",
            )
            for marker in self._push_markers():
                viewer.add_marker(**marker)
        if (self.terrain.water or self._actors) and self.render_mode in ("human", "rgb_array"):
            viewer = self._mujoco_renderer._get_viewer(self.render_mode)
            viewer._add_marker_to_scene = lambda marker: self._add_waypoint_marker_to_scene(viewer, marker)
            if self.terrain.water and self._water_effects is None:
                self._water_effects = WaterEffects(self.model, self.terrain.water, self._root_body_id)
            markers = self._water_effects.markers(self.data) if self._water_effects is not None else []
            for actor in self._actors:
                markers += actor.markers(self)
            for marker in markers:
                viewer.add_marker(**marker)
        self._place_eye_camera()
        if self.render_mode in ("human", "rgb_array"):
            self._fade_walls(self._mujoco_renderer._get_viewer(self.render_mode))
        frame = self._mujoco_renderer.render(self.render_mode)
        if self.render_mode != "human" and self._mujoco_renderer._viewers.get(self.render_mode):
            # Gymnasium's window viewer drops its markers after each frame, the offscreen one
            # keeps them: without this they pile up to the scene's geom limit.
            self._mujoco_renderer._viewers[self.render_mode]._markers.clear()
        if self.render_mode == "human" and not self._viewer_camera_set:
            # Gymnasium's window viewer ignores camera_name for human rendering (it always
            # starts on the free camera), so point its interactive camera at the named fixed
            # camera once. TAB still cycles cameras afterwards.
            viewer = self._mujoco_renderer.viewer
            if self._camera_name:
                camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self._camera_name)
                if camera_id >= 0:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = camera_id
            # Hide the on-screen help/overlay menu by default (same as pressing H).
            viewer._hide_menu = True
            self._viewer_camera_set = True
        return frame

    def _fade_walls(self, viewer) -> None:
        """A wall run's wall between the camera and the robot drawn see-through (``WallFade``),
        the camera as the last frame drew it (the scene's eye; the course's first frame from the
        origin)."""
        if getattr(self, "_wall_fade", None) is None or self._wall_fade.model is not self.model:
            self._wall_fade = WallFade(self.model)
        if self._wall_fade.walls:
            eye = np.mean([viewer.scn.camera[i].pos for i in range(2)], axis=0)
            self._wall_fade.update(self.data, eye, (self.root_pos, self.root_pos + np.array([0.0, 0.0, 0.5])))

    def _gaze_cues(self) -> dict[str, bool]:
        """The first-person view's cues, from the scans the policy just acted on: look down at a
        magenta (clipped) ground reading or ground more than ``LOOK_DOWN_RISE`` above the floor,
        up at a ceiling, and glance only while the scanned ground is flat."""
        floor = self._floor_z()
        hits = self._scan_hits
        rise = self._obstacle_ahead(floor, window=(-np.inf, np.inf), lateral=np.inf) if np.isfinite(floor) else 0.0
        flat = (
            hits is not None and not self._scan_clipped and not self._ceiling_seen
            and float(np.ptp(hits[:, 2])) <= StableEyeCamera.FLAT_TOLERANCE
        )
        return dict(
            look_down=self._scan_clipped or rise > StableEyeCamera.LOOK_DOWN_RISE,
            look_up=self._ceiling_seen, glance=flat,
        )

    def _place_eye_camera(self) -> None:
        """Put the first-person camera at the steadied eye (``StableEyeCamera``), whichever camera
        the viewer shows, so TAB finds it in place. Writes the camera's pose for this frame and
        its mocap mount for the next forward pass; nothing else in the simulation changes."""
        mount = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, EYE_MOUNT)
        camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, STABLE_EGOCENTRIC)
        if mount < 0 or camera < 0:
            return
        lookat, distance, azimuth, elevation = self._stable_eye.update(
            self.data, self._root_body_id, self._course_heading(), **self._gaze_cues()
        )
        frame = camera_frame(azimuth, elevation, self._stable_eye.roll)
        eye = lookat - distance * -frame[:, 2]
        self.data.cam_xpos[camera] = eye
        self.data.cam_xmat[camera] = frame.ravel()
        mocap = self.model.body_mocapid[mount]
        quat = np.zeros(4)
        # The mount's frame is the camera's without its fixed xyaxes turn (look +x, up +z).
        mujoco.mju_mat2Quat(quat, (frame @ self.model.cam_mat0[camera].reshape(3, 3).T).ravel())
        self.data.mocap_pos[mocap], self.data.mocap_quat[mocap] = eye, quat

    PUSH_PREVIEW_STEPS = 20
    PUSH_BALL_SPEED_GAIN = 20.0
    """Incoming ball speed per m/s of push, so stronger pushes fly in faster."""
    PUSH_BALL_SPAWN_DISTANCE_GAIN = 10.0
    """Ball spawn distance beyond the impact point per m/s of push, so stronger pushes start farther out."""
    PUSH_BALL_IMPACT_DISTANCE = 0.1

    def _push_markers(self, schedule: tuple | None = None, origin: np.ndarray | None = None) -> list[dict]:
        """A ball flying in before a scheduled push and an arrow showing the kick just after it.

        ``schedule`` is ``(next_push_step, pending_push, last_push)``, the random pushes' own by
        default; a terrain module that pushes, like the wind turbine, passes its own and the
        ``origin`` its balls fly from instead of straight along the push.
        """
        if schedule is None:
            if not self.cfg.events.push_robot:
                return []
            schedule = (self._next_push_step, self._pending_push, self._last_push)
        next_push_step, pending_push, last_push = schedule
        markers = []
        incoming = next_push_step - self._step_count
        pending = float(np.linalg.norm(pending_push))
        # Both speed and spawn distance scale with the push, so their ratio sets how long the ball is in flight.
        flight_time = self.PUSH_BALL_SPAWN_DISTANCE_GAIN / self.PUSH_BALL_SPEED_GAIN
        time_to_impact = incoming * self.dt
        if 0 < incoming and time_to_impact <= flight_time + 1e-9 and pending > 1e-9:
            direction = np.append(pending_push / pending, 0.0)
            if origin is None:
                # Constant approach speed scaled by the push, arriving exactly on the push step.
                speed = self.PUSH_BALL_SPEED_GAIN * pending
                position = self.root_pos - direction * (self.PUSH_BALL_IMPACT_DISTANCE + speed * time_to_impact)
            else:
                impact = self.root_pos - direction * self.PUSH_BALL_IMPACT_DISTANCE
                position = impact + (np.asarray(origin) - impact) * (time_to_impact / flight_time)
            markers.append(dict(
                type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=position,
                size=np.full(3, 0.08), rgba=(1.0, 0.3, 0.1, 0.9), emission=0.5, label="",
            ))
        if last_push is not None and self._step_count - last_push[0] <= self.PUSH_PREVIEW_STEPS:
            kick = last_push[1]
            magnitude = float(np.linalg.norm(kick))
            if magnitude > 1e-9:
                z_axis = np.append(kick / magnitude, 0.0)
                y_axis = np.array([0.0, 0.0, 1.0])
                x_axis = np.cross(y_axis, z_axis)
                markers.append(dict(
                    type=mujoco.mjtGeom.mjGEOM_ARROW, pos=self.root_pos.copy(),
                    size=np.array([0.03, 0.03, 0.4 + magnitude]),
                    mat=np.column_stack([x_axis, y_axis, z_axis]).ravel(),
                    rgba=(1.0, 0.3, 0.1, 0.9), emission=0.5, label=f"Push {magnitude:.2f} m/s",
                ))
        return markers

    @staticmethod
    def _add_waypoint_marker_to_scene(viewer, marker):
        """Draw a marker if its geom group (4, the waypoints', unless it names another) is shown."""
        if not viewer.vopt.geomgroup[marker.get("group", 4)] or viewer.scn.ngeom >= viewer.scn.maxgeom:
            return
        geom = viewer.scn.geoms[viewer.scn.ngeom]
        mujoco.mjv_initGeom(
            geom, marker["type"], marker["size"], marker["pos"],
            np.asarray(marker.get("mat", np.eye(3).ravel()), dtype=np.float64),
            np.asarray(marker["rgba"], dtype=np.float32),
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.objid = -1
        geom.emission = marker["emission"]
        geom.label = marker["label"]
        viewer.scn.ngeom += 1

    def close(self):
        if self._mujoco_renderer is not None:
            self._mujoco_renderer.close()
            self._mujoco_renderer = None

    # ------------------------------------------------------------------ internals

    @property
    def root_pos(self) -> np.ndarray:
        return self.data.qpos[0:3]

    @property
    def root_quat(self) -> np.ndarray:
        return self.data.qpos[3:7]

    def _target(self, offset: int = 0) -> np.ndarray:
        index = min(self._target_index + offset, len(self._waypoints) - 1)
        return self._waypoints[index]

    COURSE_HEADING_BASELINE = 3.0
    """Metres of course ahead that ``_course_heading`` spans."""

    def _course_heading(self) -> float:
        """Direction (radians) of the course ahead: from the previous waypoint (or the spawn
        point) to the first waypoint at least ``COURSE_HEADING_BASELINE`` beyond it. A long
        baseline keeps waypoints that sit off the centre line, like stepping stones' up to
        0.2 m apart sideways, from swinging the direction from one to the next."""
        start = np.asarray(
            self._waypoints[self._target_index - 1] if self._target_index > 0 else self.terrain.spawn_pos
        )[:2]
        end = self._target()[:2]
        for waypoint in self._waypoints[self._target_index:]:
            end = waypoint[:2]
            if np.linalg.norm(end - start) >= self.COURSE_HEADING_BASELINE:
                break
        delta = end - start
        return float(np.arctan2(delta[1], delta[0])) if np.linalg.norm(delta) > 1e-6 else 0.0

    def _distance_to_target(self) -> float:
        return float(np.linalg.norm(self._target()[:2] - self.root_pos[:2]))

    @property
    def command_speed(self) -> float:
        """The speed asked of the robot now, which the speed terms judge: ``_course_speed``, but 0
        while an actor holds it (a climb)."""
        if self._speed_held():
            return 0.0  # a climb's vertical part (a ledge's LedgeActor)
        return self._course_speed()

    def _course_speed(self) -> float:
        """The course's speed now, before any hold: the target waypoint's, shaped by the speed
        profile (``ParkourEnvCfg.speed_accel``) when that is on. The observation shows this one,
        so a hold never reads as "stop": with the 0 in view, procedural_0.0.14's zero-command
        episodes had taught it to stand still, and climb_0.0.1 stopped short of the wall."""
        index = min(self._target_index, len(self._waypoint_speeds) - 1)
        if self.cfg.speed_accel is None or not self._waypoint_speeds.any():
            return float(self._waypoint_speeds[index])
        start, end = self._segment(index)
        length = float(np.linalg.norm(end - start))
        along = float((self.root_pos[:2] - start) @ (end - start)) / length if length > 1e-9 else 0.0
        return self._profiled_speed(index, along, self._entry_speeds[index])

    def _speed_held(self) -> bool:
        """Whether an actor holds the speed command at 0 now (``Actor.holds_speed``)."""
        return any(actor.holds_speed(self) for actor in self._actors)

    def _segment(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """The stretch towards waypoint ``index`` in the plane: from the previous waypoint (the
        spawn point for the first target) to it."""
        start = self._spawn_xy if index <= self._start_target_index else self._waypoints[index - 1, :2]
        return start, self._waypoints[index, :2]

    def _profiled_speed(self, index: int, along: float, entry: float) -> float:
        """The speed profile's command ``along`` metres into the stretch towards waypoint
        ``index``, entered at ``entry`` m/s: rising from it at ``speed_accel``, falling at
        ``speed_decel`` to a slower next stretch's speed by the waypoint switch, and rising over
        the module's run-out towards a faster one."""
        cfg = self.cfg
        accel = self._stretch_accel(index)
        decel = cfg.speed_decel if cfg.speed_decel is not None else cfg.speed_accel
        speeds = self._waypoint_speeds
        start, end = self._segment(index)
        length = float(np.linalg.norm(end - start))
        along = float(np.clip(along, 0.0, length))
        own = float(speeds[index])
        cap = own
        command = np.sqrt(entry**2 + 2.0 * accel * along)
        if index + 1 < len(speeds):
            ahead = float(speeds[index + 1])
            limits = getattr(self, "_switch_limits", None)
            if limits is not None and len(limits) == len(speeds):
                ahead = min(ahead, float(limits[index + 1]))  # slow enough to slow again in time after it
            if ahead < own:  # slow into the next module
                left = max(0.0, length - along - cfg.waypoint_radius)
                command = min(command, np.sqrt(ahead**2 + 2.0 * decel * left))
            elif ahead > own:  # fast out of this one, over its run-out
                flats = self.terrain.waypoint_exit_flat
                zone = (flats[index] if len(flats) == len(speeds) else 0.0) - cfg.speed_up_recovery
                into = along - (length - zone)
                if zone > 0.0 and into > 0.0:  # at the faster module's own rate
                    cap = min(ahead, np.sqrt(own**2 + 2.0 * self._stretch_accel(index + 1) * into))
        return float(min(cap, command))

    def _stretch_accel(self, index: int) -> float:
        """m/s² the profile speeds up at towards waypoint ``index``: its module's skill's
        ``speed_accel_skills`` rate, else ``speed_accel``."""
        rates = self.cfg.speed_accel_skills
        owners = self.terrain.waypoint_modules
        if rates and 0 <= index < len(owners) and owners[index] > 0:
            return float(rates.get(self.terrain.modules[owners[index]], self.cfg.speed_accel))
        return float(self.cfg.speed_accel)

    def _command_time(self, indices) -> float:
        """Seconds it takes to cover the stretches towards waypoints ``indices`` at exactly the
        commanded speed: the speed profile's ramps included, or each stretch at its waypoint's
        speed without it. A run's clock is set from this, so slowing down as the command asks
        before a slower module never runs it out."""
        total = 0.0
        for index in indices:
            start, end = self._segment(index)
            length = float(np.linalg.norm(end - start))
            if self.cfg.speed_accel is None:
                total += length / max(float(self._waypoint_speeds[index]), 1e-3)
                continue
            steps = max(1, int(np.ceil(length / 0.02)))
            for along in (np.arange(steps) + 0.5) * length / steps:
                total += length / steps / max(self._profiled_speed(index, along, self._entry_speeds[index]), 1e-3)
        return total

    def _profile_entry_speeds(self) -> np.ndarray:
        """Each stretch's speed where the robot enters it: the profile's at the previous
        waypoint's switch, ``waypoint_radius`` short of it. The first target's is its own
        speed, so the start asks for speed at once, as before."""
        speeds = self._waypoint_speeds
        entries = speeds.copy()
        self._switch_limits = None
        if self.cfg.speed_accel is None or not speeds.any():
            return entries
        # The fastest each stretch may be entered at and still slow to every slower one after it at
        # speed_decel: a short stretch before a slower one (a gap's 3 m/s into the finish pad) cannot
        # shed the whole difference by itself, and the command would jump at the next switch.
        decel = self.cfg.speed_decel if self.cfg.speed_decel is not None else self.cfg.speed_accel
        limits = speeds.astype(float).copy()
        for index in range(len(speeds) - 2, self._start_target_index - 1, -1):
            start, end = self._segment(index + 1)
            left = max(0.0, float(np.linalg.norm(end - start)) - self.cfg.waypoint_radius)
            limits[index + 1] = min(float(speeds[index + 1]), np.sqrt(limits[index + 2] ** 2 + 2.0 * decel * left)
                                    if index + 2 < len(speeds) else float(speeds[index + 1]))
        self._switch_limits = limits
        for index in range(self._start_target_index, len(speeds) - 1):
            start, end = self._segment(index)
            switch = float(np.linalg.norm(end - start)) - self.cfg.waypoint_radius
            entries[index + 1] = self._profiled_speed(index, switch, entries[index])
        return entries

    def _standing_at_target(self, on_top: bool = False) -> bool:
        """Within the waypoint radius, upright, with the torso at least its healthy height above
        the active waypoint: standing on it, as the finish requires.

        ``on_top`` (a ledge's top) is stricter: the standing height floor, not this step's (a
        ledge relaxes it to a crawl's 0.24 m, and a robot on the floor leaning its torso over a
        0.75 m top counted as standing on it), and a foot on the waypoint's surface."""
        floor = (self.robot.healthy_height_range[0] * self.cfg.termination.bad_height_scale
                 if on_top else self._height_floor)
        return (
            self._distance_to_target() < self.cfg.waypoint_radius
            and self.root_pos[2] - self._target()[2] >= floor
            and -mdp.projected_gravity(self.root_quat)[2] >= self.cfg.termination.orientation_limit
            and (not on_top or self._foot_on_surface(self._target()[2]))
        )

    def _foot_on_surface(self, z: float, tolerance: float = 0.05) -> bool:
        """Whether a foot rests on terrain at least as high as ``z`` less ``tolerance``."""
        return self._touching_terrain(set().union(*self._foot_geom_ids), z, tolerance, support=True)

    def _touching_terrain(self, geoms, z: float = -np.inf, tolerance: float = 0.05, support: bool = False) -> bool:
        """Whether any of the robot's ``geoms`` touches terrain at least as high as ``z`` less
        ``tolerance``; with ``support``, only on a face it can stand on (not a riser's side)."""
        groups = self.model.geom_group
        return any(
            ((c.geom1 in geoms and groups[c.geom2] == 1) or (c.geom2 in geoms and groups[c.geom1] == 1))
            and c.pos[2] >= z - tolerance and (not support or abs(c.frame[2]) > SUPPORT_NORMAL_Z)
            for c in self.data.contact[: self.data.ncon]
        )

    def _arm_on(self, z: float) -> bool:
        """Whether a forearm or hand rests on terrain at least as high as ``z`` (less the touch
        tolerance) or grips a ledge's top there (``LedgeActor``): a gripped hand hangs a millimetre
        over it, its contact coming and going."""
        return self._touching_terrain(self._arm_geom_ids, z) or any(
            isinstance(actor, LedgeActor) and any(actor.gripping) and abs(actor.top_z - z) < 1e-6
            for actor in self._actors)

    def _lower_body_com(self) -> np.ndarray:
        """Centre of mass of the legs and hips (``RobotSpec.lower_body``'s subtree)."""
        return self.data.subtree_com[self._lower_body_id]

    def _robot_weight(self) -> float:
        """Newtons the robot weighs, its mass as randomised at this reset."""
        return float(self.model.body_subtreemass[self._root_body_id]) * 9.81

    FACE_NORMAL_Z = 0.5
    """A contact whose normal's vertical part is at most this is on a face (a wall's riser), not
    on ground or a top: 60 deg or more from level."""

    def _terrain_contact_forces(self, geoms, z: float = -np.inf, tolerance: float = 0.05,
                                faces_only: bool = False) -> dict[int, float]:
        """Contact normal force in body weights between the robot's ``geoms`` and terrain at
        least as high as ``z`` less ``tolerance``, added per body; with ``faces_only``, only on
        faces (``FACE_NORMAL_Z``)."""
        weight = self._robot_weight()
        groups = self.model.geom_group
        force = np.zeros(6)
        per_body: dict[int, float] = {}
        for index, contact in enumerate(self.data.contact[: self.data.ncon]):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            robot = g1 if g1 in geoms and groups[g2] == 1 else (g2 if g2 in geoms and groups[g1] == 1 else -1)
            if robot < 0 or contact.pos[2] < z - tolerance:
                continue
            if faces_only and abs(float(contact.frame[2])) > self.FACE_NORMAL_Z:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force)
            body = int(self.model.geom_bodyid[robot])
            per_body[body] = per_body.get(body, 0.0) + abs(float(force[0])) / weight
        return per_body

    def _impact_excess(self, geoms, limit: float, faces_only: bool = False) -> float:
        """Body weights of contact force above ``limit`` body weights, summed over the bodies of
        ``geoms`` (their contact normal forces added per body), on faces alone with ``faces_only``."""
        return sum(max(0.0, f - limit) for f in self._terrain_contact_forces(geoms, faces_only=faces_only).values())

    def _body_impact_excess(self) -> float:
        """``body_impact``'s excess: over ``body_impact_threshold``, the robot's bodies other than
        the feet."""
        feet = set().union(*self._foot_geom_ids)
        return self._impact_excess(self._robot_geom_ids - feet, self.cfg.reward.body_impact_threshold)

    def _foot_wall_impact_excess(self) -> float:
        """``foot_wall_impact``'s excess: over ``foot_wall_impact_threshold``, the feet on faces."""
        feet = set().union(*self._foot_geom_ids)
        return self._impact_excess(feet, self.cfg.reward.foot_wall_impact_threshold, faces_only=True)

    WALL_PUSH_CARRY = 5
    """Steps after a foot last pressed a face that ``ledge_wall_push`` still pays the rise: a kick
    off the wall lifts the hips for a few steps after the feet leave it (0.0.3's: 4 steps on the
    face, 20 rising)."""
    WALL_PUSH_FORCE = 0.05
    """Body weights a foot presses a face with to count as braced on it (``ledge_wall_push``)."""

    def _wall_push(self) -> float:
        """``ledge_wall_push``'s metres this step: the lower body's new best height
        (``_ratchet_step``'s, short of its goal) while both hands grip the active ledge and a foot
        pressed its face within ``WALL_PUSH_CARRY`` steps; 0 otherwise, and on a ledge without a
        take-off (Climb's, in Procedural: a cat leap's alone, 2026-11-15)."""
        if not self.cfg.reward.ledge_wall_push:
            return 0.0
        feet = set().union(*self._foot_geom_ids)
        pressing = sum(self._terrain_contact_forces(feet, faces_only=True).values()) >= self.WALL_PUSH_FORCE
        self._since_wall_foot = 0 if pressing else (None if self._since_wall_foot is None else self._since_wall_foot + 1)
        ledge = self._ledge_for(self._target_index)
        if (ledge is None or ledge.takeoff_x is None or not all(ledge.gripping) or self._since_wall_foot is None
                or self._since_wall_foot > self.WALL_PUSH_CARRY):
            return 0.0
        return self._ratchet_height_gain

    PUSH_WORK_CAP = 0.5
    """Metres of the robot's weight lifted that ``ledge_push_power`` pays at most an episode: a
    leg's push up the wall, not pumping against it."""
    PUSH_FACE_NEAR = 0.15
    """Metres from the active ledge's riser within which a foot's face contact counts as on it
    (``_feet_on_face``), so the pit's own walls do not."""

    def _feet_on_face(self, ledge: LedgeActor) -> list[bool]:
        """Per foot, whether it presses ``ledge``'s face (within ``PUSH_FACE_NEAR`` of the riser)
        with at least ``WALL_PUSH_FORCE`` body weights."""
        weight, groups, force = self._robot_weight(), self.model.geom_group, np.zeros(6)
        pressed = [0.0] * len(self._foot_geom_ids)
        for index, contact in enumerate(self.data.contact[: self.data.ncon]):
            if abs(float(contact.frame[2])) > self.FACE_NORMAL_Z or abs(float(contact.pos[0]) - ledge.riser_x) > self.PUSH_FACE_NEAR:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            for foot, geoms in enumerate(self._foot_geom_ids):
                if (g1 in geoms and groups[g2] == 1) or (g2 in geoms and groups[g1] == 1):
                    mujoco.mj_contactForce(self.model, self.data, index, force)
                    pressed[foot] += abs(float(force[0])) / weight
        return [p >= self.WALL_PUSH_FORCE for p in pressed]

    def _push_work(self) -> float:
        """``ledge_push_power``'s metres this step: the positive work of each leg's
        ``RobotSpec.push_actuators`` while extending, for the legs whose foot presses the active
        ledge's face, over the robot's weight, while the robot rises and its lower body is not
        yet over the edge; at most ``PUSH_WORK_CAP`` an episode, 0 otherwise, and on a ledge
        without a take-off (a cat leap's alone)."""
        if not self.cfg.reward.ledge_push_power or not self._push_actuators:
            return 0.0
        ledge = self._ledge_for(self._target_index)
        if (ledge is None or ledge.takeoff_x is None or ledge.passed_edge or float(self.data.qvel[2]) <= 0.0
                or self._push_work_done >= self.PUSH_WORK_CAP):
            return 0.0
        power = 0.0
        for on_face, actuators in zip(self._feet_on_face(ledge), self._push_actuators):
            if on_face:
                force, velocity = self.data.actuator_force[actuators], self.data.actuator_velocity[actuators]
                power += float(np.sum(np.where((force > 0.0) & (velocity > 0.0), force * velocity, 0.0)))
        work = min(power * self.dt / self._robot_weight(), self.PUSH_WORK_CAP - self._push_work_done)
        self._push_work_done += work
        return work

    def _on_top_target(self, offset: int = 0) -> bool:
        """Whether the active waypoint (``offset`` ahead of it) is reached only standing on it."""
        flags = self.terrain.waypoint_on_top
        index = self._target_index + offset
        return len(flags) == len(self._waypoints) and 0 <= index < len(flags) and bool(flags[index])

    def _on_wall_target(self) -> bool:
        """Whether the active waypoint is reached only with a foot on a wall (``TerrainSpec.
        waypoint_on_wall``)."""
        flags = self.terrain.waypoint_on_wall
        return len(flags) == len(self._waypoints) and 0 <= self._target_index < len(flags) and bool(
            flags[self._target_index])

    WALL_FOOT_OVER = 0.40
    """Metres over the take-off platform (the waypoint before an on-the-wall one) a foot's contact
    on a face must be to count (``_foot_on_wall``): a step on it (the plant's is 0.46 m up). At 0.1 m
    up, procedural_0.0.28, never trained on a wall run, passed 4 of 8 take-offs by stumbling against
    its foot (2026-11-19). Measured from the on-the-wall waypoint (0.05 m over its 0.2 m) until it
    was raised to 0.9 m the same day. 0.25 until 2026-11-23 (the user): the take-off pose holds its
    left foot 0.30 m up beside the face, and wall_run_0.0.11 tapped it on the wall 3-5 steps in,
    never rising, from every take-off start (``WALL_ROOT_OVER``)."""
    WALL_ROOT_OVER = 1.35
    """Metres over the take-off platform the root must be at for a foot on the face to count
    (``_foot_on_wall``; 2026-11-23, the user): a plant reached by a jump. The take-off pose's root is
    1.25 m up, the plant's 1.435. wall_run_0.0.11 counted its wall waypoint at 1.25-1.28 from every
    take-off start and peaked there given no push; given the take-off's full push it peaked at
    1.36-1.46."""

    def _foot_on_wall(self) -> bool:
        """Whether a foot touches a scanned terrain face (a contact normal within ``FACE_NORMAL_Z`` of
        level) at least ``WALL_FOOT_OVER`` over the last waypoint before the active one that is not on
        a wall, the take-off platform's, and past the pit's start, the root at least
        ``WALL_ROOT_OVER`` over that platform."""
        flags, before = self.terrain.waypoint_on_wall, self._target_index - 1
        while 0 < before < len(flags) and flags[before]:
            before -= 1
        platform = float(self._waypoints[max(before, 0), 2])
        if float(self.root_pos[2]) < platform + self.WALL_ROOT_OVER:
            return False
        floor = platform + self.WALL_FOOT_OVER
        # Over the pit, past its start (a StepActor's riser_x, the wall run's take-off edge): from
        # 2026-11-19 a kick at the wall from the run-up no longer counts. wall_run_0.0.2 dove off
        # the edge, a foot brushing the face 0.25 m before it, and was paid the wall's waypoint.
        actor = self._staged_for(self._target_index)
        start = float(actor.riser_x) if isinstance(actor, StepActor) else -np.inf
        feet = {g for geoms in self._foot_geom_ids for g in geoms}
        groups = self.model.geom_group
        for contact in self.data.contact[: self.data.ncon]:
            if (abs(float(contact.frame[2])) > self.FACE_NORMAL_Z or float(contact.pos[2]) < floor
                    or float(contact.pos[0]) < start):
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in feet and groups[g2] == 1) or (g2 in feet and groups[g1] == 1):
                return True
        return False

    def _advance_waypoint(self) -> bool:
        if self._target_index >= len(self._waypoints) - 1:
            reached = self._standing_at_target()
            if reached and not self._goal_reached:
                self._waypoints_reached += 1
            self._goal_reached = reached
            return reached
        # A wall waypoint by its foot rule alone, at any distance (the user, 2026-11-20): its place
        # only steers the run-up into the wall. Within the radius too until then, wall_run_0.0.5's
        # recorded wall touch, 0.72 m from it, never counted.
        if (self._standing_at_target(on_top=True) if self._on_top_target() else self._foot_on_wall() if self._on_wall_target()
                else self._distance_to_target() < self.cfg.waypoint_radius):
            module = self._waypoint_module(self._target_index)
            if module > 0 and self._waypoint_module(self._target_index + 1) != module:
                self._record_module(module, True)
            if self._on_top_target():  # this climb passed: its saved states were not failures
                for state in self._climb_saved.values():
                    state.failed = False
                self._climb_saved = {}
            self._target_index += 1
            self._waypoints_reached += 1
            self._best_distance = self._distance_to_target()
            self._stall_counter = 0
            self._ratchet_best = None
            self._height_stall = None
            if self._staged_for(self._target_index) is None or (
                    self._staged_for(self._target_index) is not self._staged_for(self._target_index - 1)):
                self._activate_stage_set(self._target_index)  # a step's own next waypoint keeps its score
                self._reset_pose_score(-1)
            return True
        return False

    def _ledge_for(self, index: int) -> "LedgeActor | None":
        """The ledge whose top waypoint is waypoint ``index``, or None."""
        x = float(self._waypoints[index][0]) if 0 <= index < len(self._waypoints) else np.nan
        return next((a for a in self._actors if isinstance(a, LedgeActor) and abs(a.waypoint_x - x) < 1e-6), None)

    def _staged_for(self, index: int) -> "LedgeActor | StepActor | None":
        """The staged obstacle (a ledge, or a ``StepActor``'s module) whose waypoint is waypoint
        ``index`` and whose stage set this task uses (``events.stage_sets``), or None."""
        x = float(self._waypoints[index][0]) if 0 <= index < len(self._waypoints) else np.nan
        return next((a for a in self._actors if isinstance(a, (LedgeActor, StepActor)) and a.stage_set in self._stage_sets
                     and np.min(np.abs(np.array(getattr(a, "waypoint_xs", (a.waypoint_x,))) - x)) < 1e-6), None)

    def _draw_stage_start(self, rng: np.random.Generator, options: dict | None) -> tuple[str, int] | None:
        """This reset's stage start, (stage, its obstacle's waypoint), or None: the stage
        ``options["climb_stage"]`` names (to watch one) on an obstacle whose set has it, else in
        training at ``climb_stage_share``: an obstacle's set by ``stage_set_weights`` among those on
        the course, one of its obstacles, and a stage drawn by that set's curriculum, again while it
        cannot start there (``_starts_on``); only ``start_stages``'. Courses without a staged
        obstacle never get one."""
        staged, seen = [], set()
        for index in range(len(self._waypoints)):  # each obstacle at its first waypoint
            actor = self._staged_for(index)
            if actor is not None and id(actor) not in seen:
                seen.add(id(actor))
                staged.append((index, actor))
        stage = (options or {}).get("climb_stage")
        if not staged:
            return None
        if stage is not None:
            exact = [(i, a) for i, a in staged if stage in self._stage_draws[a.stage_set].stages]
            if not exact:
                # A module-generic name (2026-11-16): "step_up" is the climb's climb_step_up and the
                # hurdle's hurdle_step_up, whichever the course has; "plant" likewise.
                generic = [(i, a, s) for i, a in staged for s in self._stage_draws[a.stage_set].stages
                           if s.endswith(f"_{stage}")]
                if generic:
                    index, actor, stage = generic[int(rng.integers(len(generic)))]
                    staged = [(index, actor)]
            else:
                staged = exact
        index, actor = staged[int(rng.integers(len(staged)))]  # drawn first, as before sets (seeds replay)
        if stage is None:
            share = self.cfg.events.climb_stage_share
            if not (share and self.cfg.terrain.curriculum and rng.random() < share):
                return None
            names = sorted({a.stage_set for _, a in staged})
            if len(names) > 1:  # obstacles of several sets: one by its weight, then one of its own
                weights = np.array([self.cfg.events.stage_set_weights.get(n, 1.0) for n in names], dtype=float)
                if not weights.sum():
                    return None
                chosen = names[int(rng.choice(len(names), p=weights / weights.sum()))]
                ours = [(i, a) for i, a in staged if a.stage_set == chosen]
                index, actor = ours[int(rng.integers(len(ours)))]
            name = actor.stage_set
            for _ in range(self.STAGE_REDRAWS):
                stage = self._stage_draws[name].sample(rng)
                if self._starts_on(stage, actor.rise, self._stage_sets[name]):
                    break
            else:
                return None
        stage_set, draws = self._stage_sets[actor.stage_set], self._stage_draws[actor.stage_set]
        if stage not in draws.stages or not self._starts_on(stage, actor.rise, stage_set):
            raise ValueError(f"no climb starts from stage {stage!r} on a {actor.rise:.2f} m {actor.stage_set} obstacle; "
                             f"stages started from: {[s for s in draws.stages if self._starts_on(s, actor.rise, stage_set)]}")
        return stage, index

    STAGE_REDRAWS = 16

    def _starts_on(self, stage: str, rise: float, stage_set: "StageSet | None" = None) -> bool:
        """Whether a climb may start from ``stage`` on a ledge ``rise`` m high: any stage but a
        ``TARGET_ONLY`` one at rest with no push recorded for that height, which would start still
        (2026-11-06: jump's push is made for 0.55 m only, and from 0.75 m its pose is in mid-air).
        run's pose is itself in motion."""
        stage_set = stage_set or self._stage_set
        pose = stage_set.pose(stage, rise)
        return stage not in stage_set.target_only or bool(np.any(pose.qvel)) or bool(self._motion_states(stage, pose.rise, rise))

    def _stage_pose(self, stage: str, rise: float, rng: np.random.Generator,
                    ledge: LedgeActor | None = None) -> ClimbState:
        """``stage``'s pose for a ledge ``rise`` m high (``stage_pose``), or at ``stage_motion_share``
        a state along a push recorded out of that very pose (``CLIMB_MOTIONS``, made for the same
        ledge height; the 0.8 m crouch's push on a 0.75 m ledge would stand 5 cm under its floor),
        always for a ``TARGET_ONLY`` stage, never started still, mirrored left to right half the
        time, so a one-legged pose trains both legs: the joints swap sides, the lateral offset, the
        roll and yaw and their rates change sign, and the sideways velocity. Which state, the push's
        own reverse curriculum draws (``ClimbStages`` over its states, the last first,
        ``MOTION_WINDOW`` and ``MOTION_PROMOTE_RATE``): mostly the latest one whose climbs do not
        pass yet. Drawn evenly until 2026-11-04, climb_0.0.11's press passed 70% from the states
        after its knee began to lift and 0% from the four before, which got no more starts."""
        stage_set = self._stage_sets[ledge.stage_set] if ledge is not None else self._stage_set
        pose = stage_set.fit_to_pit(stage, stage_set.pose(stage, rise), getattr(ledge, "pit", None))
        if stage in stage_set.approach:  # placed by the run-up's edge and speed, not the riser
            pose = self._approach_pose(stage, ledge, rng)
        if stage in stage_set.start_x:  # anywhere along a stretch (the wall run's run-up)
            pose = replace(pose, offset=np.array([rng.uniform(*stage_set.start_x[stage]), *pose.offset[1:]]))
        if stage_set.module_speed and stage not in stage_set.own_speed:  # taken in stride, as fast as the module asks
            qvel = pose.qvel.copy()
            qvel[0] = self._module_speed(stage_set.skill)
            pose = replace(pose, qvel=qvel)
        states = (self._ladder_states(stage_set, stage, pose, rise, getattr(ledge, "pit", None))
                  or self._motion_states(stage, pose.rise, rise))
        share = self.cfg.events.stage_motion_share
        # A target-only stage is never started still, so a recorded move is its only start; an
        # approach pose (the cat leap's flight) is placed already moving, and keeps 1 - share. A
        # ladder's rung of the pose itself is on it, so a laddered stage is always drawn on it.
        always = (stage in stage_set.target_only and stage not in stage_set.approach) or stage in stage_set.laddered
        if states and (always or (share and rng.random() < share)):
            key = (stage, pose.rise, round(rise, 3))
            if key not in self._motion_draws:
                # A ladder's rungs besides the frontier by progress (``ClimbStages.by_progress``).
                self._motion_draws[key] = ClimbStages(tuple(range(len(states) - 1, -1, -1)), window=self.MOTION_WINDOW,
                                                      promote_rate=self.MOTION_PROMOTE_RATE,
                                                      by_progress=stage in stage_set.laddered)
            index = self._motion_draws[key].sample(rng)
            pose, self._start_motion = states[index], (key, index)
        mirrored = getattr(ledge, "mirror", None)  # a wall run's: as its wall's side
        if mirrored is None:
            mirrored = rng.random() >= 0.5
        if self._start_motion is not None:
            self._motion_reference = self._reference_after(states, self._start_motion[1], mirrored)
            step = states[self._start_motion[1]].step
            if stage in STEP_MOTION_ACTIONS and step is not None:
                taught = np.array(STEP_MOTION_ACTIONS[stage], dtype=np.float32)
                if mirrored:
                    if self._taught_mirror is None:
                        raise ValueError(f"{stage}'s taught actions cannot be mirrored: this robot's actuators do not mirror")
                    taught = np.array([self._taught_mirror(action) for action in taught], dtype=np.float32)
                self._taught_actions = (step, taught)
        return self._mirror_pose(pose) if mirrored else pose

    @staticmethod
    def _ladder_states(stage_set: "StageSet", stage: str, pose: ClimbState, rise: float,
                       pit: float | None) -> list[ClimbState]:
        """``pose`` on each rung of ``stage``'s ladder, the hardest first like a recorded move's
        states; empty for a stage without one. On a speed ladder (``StageSet.speed_ladder``) its
        sideways and upward speed scaled by the rung, its forward speed and the rest kept. On a
        pose ladder (``StageSet.pose_ladder``) its place and posture moved the rung's share of the
        way to the later stage's pose (placed the same way: ``fit_to_pit``), the root's turn by
        normalised blend, its sideways and upward speed moved the same share toward the later
        pose's, its forward speed and the rest kept: a start further along the push has made that
        much of it. Its own speeds kept until 2026-11-23: nearer the take-off's straightened stance
        leg, the last stride's sinking speed left no push to make. Searched open-loop actions
        peaked the root at 1.287 m from the 1.0 rung, under ``WALL_ROOT_OVER``'s 1.35, and
        wall_run_0.0.12 passed no rung while the 1.0 rung, its frontier, held half its starts."""
        states = []
        for share in stage_set.speed_ladder.get(stage, ()):
            qvel = pose.qvel.copy()
            qvel[1:3] *= share
            states.append(replace(pose, qvel=qvel))
        if stage in stage_set.pose_ladder:
            later, shares = stage_set.pose_ladder[stage]
            to = stage_set.fit_to_pit(later, stage_set.pose(later, rise), pit)
            turn = to.qpos[:4] if float(np.dot(to.qpos[:4], pose.qpos[:4])) >= 0.0 else -to.qpos[:4]
            for share in shares:
                quat = (1.0 - share) * pose.qpos[:4] + share * turn
                joints = (1.0 - share) * pose.qpos[4:] + share * to.qpos[4:]
                qvel = pose.qvel.copy()
                qvel[1:3] = (1.0 - share) * pose.qvel[1:3] + share * to.qvel[1:3]
                states.append(replace(pose, offset=(1.0 - share) * pose.offset + share * to.offset,
                                      qpos=np.concatenate([quat / np.linalg.norm(quat), joints]), qvel=qvel))
        return states

    def _mirror_pose(self, pose: ClimbState) -> ClimbState:
        """``pose`` mirrored left to right: the joints swap sides, the lateral offset, the roll and
        yaw and their rates change sign, and the sideways velocity."""
        w, x, y, z = pose.qpos[:4]
        mirror = symmetry.hinge_mirror(self.model, self._robot_joint_ids)
        return replace(
            pose, offset=pose.offset * (1.0, -1.0, 1.0), qpos=np.concatenate([(w, -x, y, -z), mirror(pose.qpos[4:])]),
            qvel=np.concatenate([pose.qvel[:6] * (1.0, -1.0, 1.0, -1.0, 1.0, -1.0), mirror(pose.qvel[6:])]),
        )

    def _motion_states(self, stage: str, made: float | None, rise: float) -> list[ClimbState]:
        """The states along ``stage``'s recorded pushes made for ledge height ``made`` (its
        pose's) that fit a ledge ``rise`` m high, then along one made for this very ledge: those of
        a push made for any ledge (``made`` None, recorded on a 1.0 m one) only where no foot is
        more than ``STAGE_START_DEPTH`` under this one's floor. press's push, run on from the
        crouch's jump on a 1.0 m ledge, starts with its feet up to 10 cm under a 0.75 m ledge's
        floor (2026-11-02). From 2026-11-04 the jump's pushes are run on at 0.75 m too: there they
        are drawn beside the ones for any ledge, which they would have cut from 9 states to 1.
        Fitted to the ledge rounded to the mm, the key the cache and ``_motion_draws`` share: fitted
        to its exact height, a rebuilt world's 0.7504 m ledge got fewer states than the 0.75 m one
        the draws were set up for, and climb_0.0.12 drew past its end (2026-11-04)."""
        rise = round(rise, 3)
        key = (stage, made, rise)
        if key not in self._motion_fit:
            if stage in CAT_LEAP_MOTIONS:
                # A cat leap's moves happen at its wall, whose face runs CAT_LEAP_FACE below the
                # take-off floor: the hang's feet are 0.9 m under the top, below a 0.8 m wall's floor.
                self._motion_fit[key] = list(CAT_LEAP_MOTIONS[stage])
                return self._motion_fit[key]
            if stage in STEP_MOTIONS:
                # A step-up's, made on a full-height step (0.42-0.43 m): on a lower one only the
                # states with no foot under its floor fit (STAGE_START_DEPTH). On a floor level
                # with the top (the wall run's platform, the floor its move was made on), a sole
                # may be as deep as the move's own stomp pressed it (MOTION_START_DEPTH).
                depth = self.MOTION_START_DEPTH if rise == 0.0 else self.STAGE_START_DEPTH
                d, fit = self._pose_data, []
                for state in STEP_MOTIONS[stage]:
                    d.qpos[0:3] = state.offset
                    d.qpos[3:7] = state.qpos[:4]
                    d.qpos[self._robot_qpos_adr] = state.qpos[4:]
                    mujoco.mj_kinematics(self.model, d)
                    if self._lowest_sole(d) >= -rise - depth:
                        fit.append(state)
                self._motion_fit[key] = fit
                return fit
            recorded = CLIMB_MOTIONS.get(stage, ())
            here = [state for state in recorded if state.rise is not None and abs(state.rise - rise) < 1e-6]
            same = made is not None and abs(made - rise) < 1e-6  # the pose's own height: those are here
            states = [] if same else [state for state in recorded if state.rise == made]
            if made is None:
                d, fit = self._pose_data, []
                for state in states:  # placed relative to the top: the floor at -rise
                    d.qpos[0:3] = state.offset
                    d.qpos[3:7] = state.qpos[:4]
                    d.qpos[self._robot_qpos_adr] = state.qpos[4:]
                    mujoco.mj_kinematics(self.model, d)
                    if self._lowest_sole(d) >= -rise - self.STAGE_START_DEPTH:
                        fit.append(state)
                states = fit
            self._motion_fit[key] = states + here
        return self._motion_fit[key]

    def _reference_after(self, states: list[ClimbState], index: int,
                         mirrored: bool) -> tuple[np.ndarray, np.ndarray] | None:
        """``motion_tracking``'s reference after a start from ``states[index]``: (the control steps
        from it to it and each later state, their joint angles, mirrored as the start was), or None
        where a state's step was not recorded (``ClimbState.step``) or none follows it."""
        later = states[index:]
        if len(later) < 2 or any(state.step is None for state in later):
            return None
        joints = np.array([state.qpos[4:] for state in later])
        if mirrored:
            mirror = symmetry.hinge_mirror(self.model, self._robot_joint_ids)
            joints = np.array([mirror(angles) for angles in joints])
        return np.array([state.step - later[0].step for state in later], dtype=float), joints

    def _motion_action(self) -> np.ndarray | None:
        """The recorded move's action for the coming step after a start along it, as the policy
        would command it (``STEP_MOTION_ACTIONS``, mirrored with the start), or None past its last
        (``make_step_motions.TAUGHT_UNTIL``) and after any other start: ``info["motion_action"]``,
        the label ``SymmetricPPO.motion_coef`` pulls the policy's mean toward. The state recorded at
        step ``k`` came after the move's ``k``-th action, so the next is its ``k + 1``-th."""
        if self._taught_actions is None:
            return None
        step, taught = self._taught_actions
        index = step + 1 + self._step_count
        return taught[index] if index < len(taught) else None

    def _motion_tracking(self) -> float:
        """``motion_tracking``'s share this step: ``exp(-(rms / motion_tracking_sigma)^2)`` of the
        joints' root-mean-square distance from the recorded move's as many steps after the start,
        between its states linearly; 0 past its last state and after any other start."""
        if self._motion_reference is None or not self.cfg.reward.motion_tracking:
            return 0.0
        steps, joints = self._motion_reference
        t = float(self._step_count)
        if t > steps[-1]:
            return 0.0
        i = max(1, min(int(np.searchsorted(steps, t, side="right")), len(steps) - 1))
        share = (t - steps[i - 1]) / (steps[i] - steps[i - 1])
        target = joints[i - 1] + share * (joints[i] - joints[i - 1])
        rms = float(np.sqrt(np.mean((self.data.qpos[self._robot_qpos_adr] - target) ** 2)))
        return float(np.exp(-(rms / self.cfg.reward.motion_tracking_sigma) ** 2))

    def _lowest_sole(self, data: mujoco.MjData) -> float:
        """The lowest foot sole's height (its sphere's bottom) in ``data``: a recorded state's, placed
        relative to its obstacle's top, is checked against ``STAGE_START_DEPTH``."""
        feet = [g for geoms in self._foot_geom_ids for g in geoms]
        return float(np.min(data.geom_xpos[feet, 2] - self.model.geom_size[feet, 0]))

    STAGE_START_DEPTH = 0.01
    """Metres a jittered stage pose may sink a contact into the terrain."""
    MOTION_START_DEPTH = 0.02
    """Metres a state recorded along a step move (``STEP_MOTIONS``) may have a sole under its floor
    where that floor is the one it was made on, level with the top (the wall run's take-off
    platform): the move's own contact, simulated, not a pose placed into the floor. A hurdle's
    states, made on a 0.42 m one, keep ``STAGE_START_DEPTH`` on lower ones, where a foot under the
    floor is the placement's. The wall run's last stride
    stomps 1.1-1.8 cm into the platform through its push (2026-11-24); at ``STAGE_START_DEPTH`` its
    states at 0.45 and 1.3 m/s up were cut, the reverse curriculum jumped from the lift-off to before
    the stomp, and wall_run_0.0.14 passed 0/16 from there after 5 h on it (16/16 from the lift-off
    on). Lifted onto the floor instead, they lost the stomp's rebound and no longer planted."""

    MOTION_WINDOW = 10
    MOTION_PROMOTE_RATE = 0.5
    """A recorded push's states' reverse curriculum (``_stage_pose``): a state passes once half of
    its last ``MOTION_WINDOW`` climbs did. At the stages' 0.75, climb_0.0.11's press states passing
    70% would have held the draws at the push's end."""

    def _jitter_stage_pose(self, qpos: np.ndarray, noise: float, rng: np.random.Generator) -> None:
        """Jitter the stage pose in ``qpos`` in place: its joints by up to ``noise``, its yaw about
        the root by up to ``stage_yaw_range`` and its place along the ledge by up to
        ``stage_lateral_range``, drawn again (at most 8 times, then left as it was) while that
        sinks a contact deeper than ``STAGE_START_DEPTH``: the support and leg_up poses lie on the
        top with their feet on the wall, and at 0.02 rad their legs' ends sank up to 3.3 cm,
        which the contacts would kick out. A stage of the set's ``jitter`` by its own (joint noise,
        yaw range)."""
        events = self.cfg.events
        noise, yaw_range = self._stage_set.jitter.get(self._start_stage, (noise, events.stage_yaw_range))
        pose = qpos.copy()
        for _ in range(8):
            yaw = rng.uniform(-yaw_range, yaw_range)
            candidate = pose.copy()
            candidate[self._robot_qpos_adr] += rng.uniform(-noise, noise, size=len(self._robot_qpos_adr))
            candidate[1] += rng.uniform(-events.stage_lateral_range, events.stage_lateral_range)
            mujoco.mju_mulQuat(candidate[3:7], np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), pose[3:7])
            self.data.qpos[:] = candidate
            mujoco.mj_forward(self.model, self.data)
            if min([c.dist for c in self.data.contact[: self.data.ncon]] or [0.0]) >= -self.STAGE_START_DEPTH:
                qpos[:] = candidate
                return

    def _save_climb_states(self) -> None:
        """Training with mid-climb starts: save the robot's state, relative to the ledge, the first
        time this climb puts an arm or a knee on the top and gets the lower body over the edge."""
        if not (self.cfg.events.climb_start_share and self.cfg.terrain.curriculum and self._on_top_target()):
            return
        ledge = self._ledge_for(self._target_index)
        if ledge is None:
            return
        events = {
            "arm": lambda: self._arm_on(ledge.top_z),
            "knee": lambda: self._touching_terrain(self._shin_geom_ids, ledge.top_z),
            "over": lambda: ledge.over_edge(self),
        }
        for event, happened in events.items():
            if event not in self._climb_saved and happened():
                self._climb_saved[event] = self._climb_starts.add(ClimbState(
                    rise=ledge.rise,
                    offset=self.root_pos - (ledge.riser_x, ledge.y, ledge.top_z),
                    qpos=np.concatenate([self.data.qpos[3:7], self.data.qpos[self._robot_qpos_adr]]),
                    qvel=np.concatenate([self.data.qvel[0:6], self.data.qvel[self._robot_dof_adr]]),
                    event=event,
                    over_pit=ledge.pit_open,  # replayed over it again
                ))

    RATCHET_MARGIN = 0.002
    """Metres by which a ratchet's measure must beat its best for a step to count as progress
    under ``ledge_ratchet``: less, and holding still while wobbling would pass."""
    RATCHET_HEIGHT_GOAL = 0.3
    """Metres over the top past which the lower body's height ratchet stops charging: kneeling up
    there (``vertical_progress`` pays the stand-up)."""
    RATCHET_DISTANCE_GOAL = 0.5
    """Metres from the top waypoint within which the centre of mass's ratchet stops charging:
    half a metre past the edge."""
    RATCHET_DISTANCE_FROM = 1.3
    """Metres from the top waypoint beyond which closing in gains ``ledge_best`` nothing: the
    wall's foot (the waypoint is 1 m past the edge, the torso 0.2-0.3 m before it), so the
    run-up is left to ``progress`` and only the climb itself is paid."""

    KNEE_FROM = -0.35
    """Metres under the top from which the knee ratchet (``RewardCfg.ledge_knee``) counts a knee's
    rise: a standing knee on a 0.75 m ledge is 0.33 m under it, so only the drive up is paid. No
    lower than ``KNEE_FLOOR`` over the floor (``_knee_from``)."""
    KNEE_FLOOR = 0.40
    """Metres over the floor before the riser under which the knee ratchet never counts, as
    ``KNEE_FROM`` puts it on a 0.75 m ledge: on a 0.55 m one (2026-11-06) a standing knee is 0.12 m
    under the top and the crouch's 0.28 m, so from 0.35 m under it standing up out of the crouch
    was paid as a knee drive."""
    KNEE_NEAR = 0.3
    """Metres before the riser within which a knee counts for the knee ratchet: a knee driven up
    at the wall, not one lifted in a running stride on the run-up."""
    KNEE_ON_GOAL = 0.25
    """Metres past the edge, at the top's height (within ``KNEE_LIP``), at which the knee ratchet
    reaches its goal: leg_up's knee is 0.29 m on."""
    KNEE_LIP = 0.02

    def _knee_up(self, ledge: LedgeActor) -> float:
        """The knee ratchet's measure: of the knees within ``KNEE_NEAR`` of ``ledge``'s riser or
        past it, the highest's height under the top (from ``_knee_from``) plus, once level with
        the top, how far past the edge it is (to ``KNEE_ON_GOAL``); ``_knee_from`` with none near."""
        knees = self.data.xpos[ledge.knees]
        z, x = knees[:, 2] - ledge.top_z, knees[:, 0] - ledge.riser_x
        start = self._knee_from(ledge)
        on = np.where(z >= -self.KNEE_LIP, np.clip(x, 0.0, self.KNEE_ON_GOAL), 0.0)
        up = np.where(x >= -self.KNEE_NEAR, np.clip(z, start, 0.0) + on, start)
        return float(up.max())

    def _knee_from(self, ledge: LedgeActor) -> float:
        """Metres under ``ledge``'s top from which the knee ratchet counts: ``KNEE_FROM``, or
        ``KNEE_FLOOR`` over the floor on a ledge lower than 0.75 m."""
        return max(self.KNEE_FROM, self.KNEE_FLOOR - ledge.rise)

    def _ratchet_step(self) -> tuple[int, float, bool]:
        """``ledge_ratchet``'s two ratchets, while the active waypoint is an on-top one: (how many
        did not beat their best by ``RATCHET_MARGIN`` and are short of their goal, the metres
        their new bests gained short of the goals for ``ledge_best``, whether either beat it).
        The lower body's height and the whole body's planar distance to the waypoint, and with
        ``ledge_knee`` a third, a knee's drive up and onto the top (``_knee_up``), charged only
        at the wall (2026-11-05: climb_0.0.12 never got a knee up from a run-up); the bests
        start at the waypoint switch (a stage start's pose), the first step only sets them. How
        many bests are still short of their goals, what each further step without one is
        charged, is kept for ``ledge_forfeit``; the steps at a ledge's wall since the last new best
        height, while it is short of its goal, for ``climb_stall_steps`` (None elsewhere; a new
        best pose score restarts it too, ``_pose_step``)."""
        self._ratchets_open = 0
        self._ratchet_height_gain = 0.0  # the new best height's metres this step (ledge_wall_push)
        stalled_for, self._height_stall = self._height_stall, None
        if not self._on_top_target():
            self._ratchet_best = None
            return 0, 0.0, False
        target = self._target()
        com = self.data.subtree_com[self._root_body_id]
        height = float(self._lower_body_com()[2])
        distance = float(np.linalg.norm(target[:2] - com[:2]))
        top = target[2] + self.RATCHET_HEIGHT_GOAL
        ledge = self._ledge_for(self._target_index)
        knee = self._knee_up(ledge) if self.cfg.reward.ledge_knee and ledge is not None and ledge.knees else None
        if knee is not None:
            self._knee_up_best = knee if self._knee_up_best is None else max(self._knee_up_best, knee)
        if self._ratchet_best is None:
            self._ratchet_best = (height, distance, knee)
            self._ratchets_open = (int(height < top) + int(distance > self.RATCHET_DISTANCE_GOAL)
                                   + int(knee is not None and knee < self.KNEE_ON_GOAL))
            return 0, 0.0, True
        best_height, best_distance, best_knee = self._ratchet_best
        rose = height > best_height + self.RATCHET_MARGIN
        closer = distance < best_distance - self.RATCHET_MARGIN
        kneed = knee is not None and knee > best_knee + self.RATCHET_MARGIN
        self._ratchet_best = (height if rose else best_height, distance if closer else best_distance,
                              knee if kneed else best_knee)
        self._ratchets_open = (int(self._ratchet_best[0] < top)
                               + int(self._ratchet_best[1] > self.RATCHET_DISTANCE_GOAL)
                               + int(knee is not None and self._ratchet_best[2] < self.KNEE_ON_GOAL))
        at_wall = ledge is not None and ledge.at_wall(self)
        if at_wall and self._ratchet_best[0] < top:
            self._height_stall = 0 if rose or kneed or stalled_for is None else stalled_for + 1
        gain = self._ratchet_height_gain = max(0.0, min(self._ratchet_best[0], top) - min(best_height, top))
        if knee is not None:
            gain += max(0.0, min(self._ratchet_best[2], self.KNEE_ON_GOAL) - min(best_knee, self.KNEE_ON_GOAL))

        def remaining(d: float) -> float:
            return max(min(d, self.RATCHET_DISTANCE_FROM), self.RATCHET_DISTANCE_GOAL)

        gain += max(0.0, remaining(best_distance) - remaining(self._ratchet_best[1]))
        stuck = int(not rose and best_height < top)
        stuck += int(not closer and best_distance > self.RATCHET_DISTANCE_GOAL)
        stuck += int(knee is not None and at_wall and not kneed and best_knee < self.KNEE_ON_GOAL)
        return stuck, gain, rose or closer or kneed

    def _stall_steps_left(self) -> int:
        """Steps until a stall ends the episode if nothing improves: the stall clock's, or at a
        ledge's wall the height clock's (``climb_stall_steps``) when that ends it sooner."""
        term = self.cfg.termination
        left = term.stall_steps - self._stall_counter
        if term.climb_stall_steps is not None and self._height_stall is not None:
            left = min(left, term.climb_stall_steps - self._height_stall)
        return max(0, left)

    POSE_STALL_MARGIN = 0.01
    """Stages (about 4 mm on a 0.4 m move) by which the pose score must beat its best to restart
    ``climb_stall_steps``' clock, as a new best height does: press's climbs often close on leg_up
    with the hips level (climb_0.0.8, 7 of 16 while the height clock read 20 or more)."""

    POSE_REACH_SHARE = 0.5
    """A stage pose counts reached for ``stage_pose`` within this share of the distance to its
    nearest neighbour on the climb's path (``_pose_order``; root mean square over the climb
    points), so no two
    reach overlap: neighbours are 0.14-0.31 m apart on ledges to 1.0 m (2026-10-30: press and
    lockout the least, on a 0.75 m ledge; leg_up and push_up, where the hands walk on, the most),
    the floor poses up to 0.42 m apart on higher ones."""

    def _activate_stage_set(self, index: int) -> None:
        """Make waypoint ``index``'s staged obstacle, if any, the one in play: its stage set's and
        its run-in's path (``_pose_order``). Otherwise the last one's stay (none acts off them)."""
        actor = self._staged_for(index)
        if actor is not None:
            self._stage_set = self._stage_sets[actor.stage_set]
        self._pose_order = self._stage_set.path(self._stage_set.run_in)

    def _reset_pose_score(self, stage: int) -> None:
        """Start ``stage_pose``'s score over, the climb at ``stage`` of its path, ``_pose_order``
        (-1 none)."""
        self._pose_stage = stage
        self._pose_best: float | None = None
        self._pose_score: float | None = None  # its last value, for stage_pose_two_sided
        self._pose_scale: float | None = None

    def _climb_point_positions(self, data: mujoco.MjData) -> np.ndarray:
        """World positions of the robot's climb points (``RobotSpec.climb_points``) in ``data``."""
        return np.array([data.geom_xpos[i] if geom else data.xpos[i] for i, geom in self._climb_points])

    def _pose_targets(self, ledge: LedgeActor) -> np.ndarray:
        """Each stage pose's climb points, along the climb's path (``_pose_order``), placed on
        ``ledge``, relative to its riser, the root's own lateral place and its top: (stages,
        points, 3)."""
        key = (id(ledge), self._pose_order)
        if key not in self._pose_targets_cache:
            self._pose_targets_cache[key] = np.array([self._stage_points(stage, ledge) for stage in self._pose_order])
        return self._pose_targets_cache[key]

    def _approach_pose(self, stage: str, ledge: LedgeActor, rng: np.random.Generator | None) -> ClimbState:
        """``stage`` (``StageSet.approach``) placed on ``ledge`` by its take-off edge and the
        run-up's speed (``climb_starts.place_approach``); nominally for ``rng`` None."""
        stage_set = self._stage_sets[ledge.stage_set]
        speed = self._module_speed(stage_set.skill)
        order, approach = stage_set.order, stage_set.approach
        catch = stage_set.pose(order[order.index(approach[-1]) + 1], ledge.rise)  # the first pose at the wall
        return place_approach(stage, stage_set.pose(stage, ledge.rise), edge_x=ledge.takeoff_x,
                              riser_x=ledge.riser_x, top_z=ledge.top_z, rise=ledge.rise, speed=speed,
                              catch=catch, rng=rng)

    def _module_speed(self, skill: str) -> float:
        """m/s ``skill``'s modules ask: its speed level under the skill speed curriculum, else
        ``base_speed`` times its factor, at most its speed cap. Until 2026-11-16 the speed level only
        capped that ask, so a stage start in stride (``StageSet.module_speed``) began a 2.15 m/s climb
        at 0.6 m/s (2 x 0.3), and step_up_0.0.1's step-up starts passed 11-16%."""
        if skill in self._skill_speed:
            return float(self._skill_speed[skill])
        return float(min(self.cfg.base_speed * self.cfg.skill_speed_factor.get(skill, self.cfg.default_speed_factor),
                         self._speed_cap(skill)))

    def _stage_points(self, stage: str, ledge: LedgeActor) -> np.ndarray:
        """``stage``'s pose's climb points placed on ``ledge``, relative to its riser, the root's
        own lateral place and its top: (points, 3)."""
        d = self._pose_data
        d.qpos[:] = self.data.qpos
        stage_set = self._stage_sets[ledge.stage_set]
        pose = stage_set.fit_to_pit(stage, stage_set.pose(stage, ledge.rise), getattr(ledge, "pit", None))
        if stage in stage_set.approach:
            pose = self._approach_pose(stage, ledge, None)
        if getattr(ledge, "mirror", None):  # a right wall's run: its poses as started there
            pose = self._mirror_pose(pose)
        d.qpos[0:3] = pose.offset + (ledge.riser_x, ledge.y, ledge.top_z)
        d.qpos[3:7] = pose.qpos[:4]
        d.qpos[self._robot_qpos_adr] = pose.qpos[4:]
        mujoco.mj_kinematics(self.model, d)
        line = ledge.y if stage_set.lateral else d.qpos[1]  # the wall's face, or the root's own line
        return self._climb_point_positions(d) - (ledge.riser_x, line, ledge.top_z)

    GRIP_SPREAD_WINDOW = 0.30
    """Metres narrower or wider than the jump pose's spread at which ``ledge_grip_spread`` pays
    nothing (the user's, 2026-11-10: on 1.45-1.55 m ledges nothing under 0.40 m or over 1.0 m, all of
    it at 0.70 m). Until then it rose from the shoulders' 0.34 m, and with nothing for catching wider
    than the pose's 0.65 m climb_0.0.20 caught 1.55 m tops 0.79-1.18 m apart, the arms straight with
    the shoulders at the edge, the hips unable to pass it, and stalled."""

    def _grip_spread(self) -> float:
        """``ledge_grip_spread``'s share this step: on a ledge's first catch (``LedgeActor.
        caught_now``) by a climb not yet past its jump pose, 1 with the grips as far apart across
        the ledge as the jump pose's hands, less a whole for each ``GRIP_SPREAD_WINDOW`` narrower or
        wider, at least 0; else 0."""
        catch = self._stage_set.catch  # the climb's jump pose, the cat leap's hang
        if not self.cfg.reward.ledge_grip_spread or catch not in self._pose_order:
            return 0.0
        ledge = next((a for a in self._actors if isinstance(a, LedgeActor) and a.caught_now), None)
        if ledge is None or self._pose_stage >= self._pose_order.index(catch):
            return 0.0
        grips = self.model.eq_data[[pin for _, pin in ledge.grips], 3:6]  # where each hand was pinned
        hands = self._stage_points(catch, ledge)[[self.robot.climb_points.index(g) for g in self.robot.grip_geoms]]
        spread, target = abs(grips[0, 1] - grips[1, 1]), abs(hands[0, 1] - hands[1, 1])
        return float(max(1.0 - abs(spread - target) / self.GRIP_SPREAD_WINDOW, 0.0))

    REACH_FROM = 1.0
    """Metres before a leap's take-off edge from which ``ledge_reach`` pays: the run-up's last
    strides, so the arms come up for the jump."""
    REACH_CAP = 3.0
    """Metres beyond which a hand's distance to the lip counts no further for ``ledge_reach``: past
    the hands' ~2.7 m at a 2.2 m gap's window start (at 1.0 m the long gaps paid nothing), short of
    a deep fall's."""
    REACH_PAST = 0.05
    """Metres past the face, on the top, that ``ledge_reach`` draws the hands to."""
    REACH_SPREAD = 0.35
    """Metres either side of the robot's line the hands are drawn to: the hang's 0.70 m catch."""

    def _reach_ledge(self, start: float | None = None) -> LedgeActor | None:
        """The leap (a ``LedgeActor`` with a ``takeoff_x``) whose approach the robot is on, from
        ``start`` metres before its take-off edge (``REACH_FROM`` if None) to its riser, through the
        step both hands grip (``LedgeActor.caught_now``: that step's closing still pays): where
        ``ledge_reach``, ``ledge_arms`` and ``ledge_legs`` pay. None elsewhere."""
        start = self.REACH_FROM if start is None else start
        ledge = next((a for a in self._actors if isinstance(a, LedgeActor) and a.takeoff_x is not None), None)
        if ledge is None or (ledge.caught and not ledge.caught_now) or not ledge.takeoff_x - start <= float(self.data.qpos[0]) <= ledge.riser_x:
            return None
        return ledge

    def _hand_reach(self) -> float:
        """``ledge_reach``'s metres this step: how much nearer the hands are to a leap's lip
        (``LedgeActor.takeoff_x``) than last step, in ``_reach_ledge``'s window, each hand's
        distance capped at ``REACH_CAP``, a gripping hand's from where it is pinned (2026-11-14:
        until then 0 wherever it gripped, and cat_leap_0.0.5 gripped 0.25-0.3 m back on the top,
        its body flat against the wall, paid as for the lip); 0 elsewhere, and on the first step
        of a window."""
        ledge = self._reach_ledge() if self.cfg.reward.ledge_reach else None
        if ledge is None:
            self._reach_distance = None
            return 0.0
        distance = 0.0
        for i, (geom, pin) in enumerate(ledge.grips):
            side = 1.0 if self.model.geom(geom).name.startswith("left") else -1.0
            target = np.array([ledge.riser_x + self.REACH_PAST, self.data.qpos[1] + side * self.REACH_SPREAD,
                               ledge.top_z + float(self.model.geom_size[geom][0])])
            hand = self.model.eq_data[pin, 3:6] if ledge.gripping[i] else self.data.geom_xpos[geom]  # where it is pinned
            distance += min(float(np.linalg.norm(hand - target)), self.REACH_CAP)
        last, self._reach_distance = self._reach_distance, distance
        return 0.0 if last is None else last - distance

    KNEE_REACH_FROM = 0.6
    """Metres before a leap's take-off edge from which ``ledge_knee_reach``'s window opens: the
    run-up's last stride, so the drive foot's push off the edge is the last ground contact in it."""
    KNEE_REACH_BACK = 0.12
    """Metres before the face the knee is drawn to: ``cat_reach``'s knees."""
    KNEE_REACH_BELOW = 0.38
    """Metres under the top the knee is drawn to: ``cat_reach``'s knees."""

    def _feet_on_ground(self) -> bool:
        """Whether a foot touches terrain that is not a face (``FACE_NORMAL_Z``): ground or a top."""
        groups = self.model.geom_group
        feet = set().union(*self._foot_geom_ids)
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if ((g1 in feet and groups[g2] == 1) or (g2 in feet and groups[g1] == 1)) and abs(
                    float(contact.frame[2])) > self.FACE_NORMAL_Z:
                return True
        return False

    def _knee_reach(self) -> float:
        """``ledge_knee_reach``'s metres this step: how much nearer the nearer knee is to a leap's
        face point (``KNEE_REACH_BACK`` before its riser, ``KNEE_REACH_BELOW`` under its top) than
        last step, capped at ``REACH_CAP``, in ``_reach_ledge``'s window from ``KNEE_REACH_FROM``
        with no foot on the ground; 0 elsewhere, and on the first step in the air, so a stride's
        landing starts it over and only the flight from the last push pays."""
        ledge = self._reach_ledge(self.KNEE_REACH_FROM) if self.cfg.reward.ledge_knee_reach else None
        if ledge is None or not ledge.knees or self._feet_on_ground():
            self._knee_distance = None
            return 0.0
        target = np.array([ledge.riser_x - self.KNEE_REACH_BACK, self.data.qpos[1], ledge.top_z - self.KNEE_REACH_BELOW])
        distance = min(float(np.min(np.linalg.norm(self.data.xpos[ledge.knees] - target, axis=1))), self.REACH_CAP)
        last, self._knee_distance = self._knee_distance, distance
        return 0.0 if last is None else last - distance

    JOINT_GROUPS = {"arms": ("shoulder", "elbow"), "legs": ("hip", "knee")}
    """Joint groups a leap's approach draws to a stage pose's (``StageSet.reach_joints``), by the
    parts of their joints' names."""
    JOINT_REACH_FROM = {"arms": REACH_FROM, "legs": 0.0}
    """Metres before a leap's take-off edge each group's ``_joint_reach`` starts: the arms come up
    on the run-up's last metre; the legs tuck only from the edge, after the drive foot's push."""

    def _joint_targets(self, stage_set: StageSet, group: str, rise: float) -> np.ndarray:
        """``group``'s joint angles in its ``StageSet.reach_joints`` pose and their mirror (a
        one-sided pose is started either way round): (2, group's joints)."""
        stage = dict(stage_set.reach_joints)[group]
        key = (group, stage, f"{rise:.3f}")
        if key not in self._joint_targets_cache:
            joints = stage_set.pose(stage, rise).qpos[4:]
            mirror = symmetry.hinge_mirror(self.model, self._robot_joint_ids)
            self._joint_targets_cache[key] = np.array([joints, mirror(joints)])[:, self._joint_groups[group]]
        return self._joint_targets_cache[key]

    def _joint_reach(self, group: str, weight: float) -> float:
        """``ledge_arms``' or ``ledge_legs``' radians this step (``group``'s, its reward weight
        ``weight``): how much nearer its joints are (root mean square, to the nearer of the pose
        and its mirror) to the leap's ``StageSet.reach_joints`` pose's than last step, in
        ``_reach_ledge``'s window from ``JOINT_REACH_FROM``; 0 elsewhere, and on a window's first step."""
        ledge = self._reach_ledge(self.JOINT_REACH_FROM[group]) if weight else None
        stage_set = self._stage_sets[ledge.stage_set] if ledge is not None else None
        if stage_set is None or group not in dict(stage_set.reach_joints):
            self._joint_distance[group] = None
            return 0.0
        joints = self.data.qpos[self._robot_qpos_adr][self._joint_groups[group]]
        distance = float(np.min(np.sqrt(np.mean((self._joint_targets(stage_set, group, ledge.rise) - joints) ** 2, axis=1))))
        last, self._joint_distance[group] = self._joint_distance.get(group), distance
        return 0.0 if last is None else last - distance

    def _pose_distances(self, ledge: LedgeActor, only: tuple[str, ...] | None = None) -> np.ndarray:
        """The climb points' distance (root mean square, m) from each stage pose's along the
        climb's path (``_pose_order``) placed on ``ledge``, on the nearer side (a ``lateral`` set's:
        from the wall's face, on its own side); ``only`` those climb points (``RobotSpec.
        climb_points``' names), or all."""
        targets = self._pose_targets(ledge)
        lateral = self._stage_sets[ledge.stage_set].lateral
        line = ledge.y if lateral else self.data.qpos[1]
        points = self._climb_point_positions(self.data) - (ledge.riser_x, line, ledge.top_z)
        mirrored = None if lateral else points[self._climb_point_mirror] * (1.0, -1.0, 1.0)
        if only is not None:
            keep = [self.robot.climb_points.index(name) for name in only]
            targets, points = targets[:, keep], points[keep]
            mirrored = None if mirrored is None else mirrored[keep]
        if mirrored is None:
            return _rms(targets, points)
        return np.minimum(_rms(targets, points), _rms(targets, mirrored))

    def _pose_reach(self, ledge: LedgeActor) -> tuple[np.ndarray, np.ndarray]:
        """(each stage pose's distance to the next, each one's reach: ``POSE_REACH_SHARE`` of the
        distance to its nearer neighbour) on ``ledge``."""
        targets = self._pose_targets(ledge)
        gaps = _rms(targets[:-1], targets[1:])
        return gaps, self.POSE_REACH_SHARE * np.minimum(np.append(gaps, np.inf), np.insert(gaps, 0, np.inf))

    def _on_leap(self, ledge) -> bool:
        """Whether the robot is on a leap's approach (a ``LedgeActor`` with a ``takeoff_x``), from
        ``REACH_FROM`` before its take-off edge: where ``stage_pose`` scores the take-off, launch
        and flight poses too (the user, 2026-11-15). Only at the wall, cat_leap_0.0.1-0.0.5 were
        never paid for going from one approach pose to the next."""
        takeoff = getattr(ledge, "takeoff_x", None)
        return takeoff is not None and float(self.data.qpos[0]) >= takeoff - self.REACH_FROM

    def _pose_step(self) -> float:
        """``stage_pose``'s gain this step, in stages: at a ledge's wall (``LedgeActor.at_wall``),
        or on a leap's approach (``_on_leap``), while its top is the active waypoint, the score is
        the furthest stage reached (its pose
        within reach, ``POSE_REACH_SHARE``, on either side) plus how far the climb points have
        closed on the next stage's, out of the two poses' distance plus the next one's reach
        (out of where the score began, before the first); only a new best pays, or with
        ``stage_pose_two_sided`` every change, rises and falls alike; the first step only sets it."""
        last = len(self._pose_order) - 1
        if not self.cfg.reward.stage_pose or not self._climb_points:
            return 0.0
        ledge = self._staged_for(self._target_index)
        if ledge is None or (isinstance(ledge, LedgeActor) and not self._on_top_target()):
            return 0.0
        if not (ledge.at_wall(self) or self._on_leap(ledge)) or self._pose_stage >= last:
            return 0.0
        distance = self._pose_distances(ledge)
        gaps, reach = self._pose_reach(ledge)
        reached = [j for j in range(self._pose_stage + 1, last + 1) if distance[j] <= reach[j]]
        if reached:
            self._pose_stage = max(reached)
        stage = self._pose_stage
        if stage < last:
            if stage >= 0:
                scale = float(gaps[stage] + reach[stage + 1])
            else:
                if self._pose_scale is None:
                    self._pose_scale = max(float(distance[0]), float(reach[0]))
                scale = self._pose_scale
            score = stage + float(np.clip(1.0 - distance[stage + 1] / scale, 0.0, 1.0))
        else:
            score = float(last)
        if self._pose_best is None:
            self._pose_best = self._pose_score = score
            return 0.0
        if self._height_stall is not None and score > self._pose_best + self.POSE_STALL_MARGIN:
            self._height_stall = 0
        if self.cfg.reward.stage_pose_two_sided:
            gain = score - self._pose_score
        else:
            gain = max(0.0, score - self._pose_best)
        self._pose_score = score
        self._pose_best = max(self._pose_best, score)
        return gain

    def _module_skill(self) -> str:
        """The skill of the module the active waypoint belongs to (``terrain.modules``), or "" on
        the start pad, the finish or a course without per-skill modules: what training's
        action-noise scale goes by (``info["module_skill"]``)."""
        module = self._waypoint_module(self._target_index)
        return self.terrain.modules[module] if module > 0 else ""

    def _teacher_skill(self) -> str:
        """The skill a distillation teacher's labels go by (``info["teacher_skill"]``):
        ``_module_skill``, but for a ledge only from where its wall is within the height scan's
        reach (``LedgeActor.relaxes_posture``: ``SCAN_REACH`` before the riser), and for a cat leap
        from ``SCAN_REACH`` before its take-off edge. On the run-in
        before that the observation is a run's like any other, and procedural_0.0.16, with the
        Climb teacher labelling it one way and the retention teacher every other run another,
        kept its own gait and arrived wrong for the catch (0/40 climbs from a run-up)."""
        skill = self._module_skill()
        if skill == "cat_leap":
            # From the scan's reach before the take-off edge (the user, 2026-11-15): the jump is
            # made there, 1.1-2.4 m before the wall, so the ledge's window from the riser would
            # leave the take-off unlabelled at the long gaps.
            leap = self._ledge_for(self._target_index) or self._ledge_for(self._target_index + 1)
            if leap is None or leap.takeoff_x is None:
                return skill
            return skill if float(self.data.qpos[0]) >= leap.takeoff_x - LedgeActor.SCAN_REACH else ""
        if skill != "ledge":
            return skill
        ledge = self._ledge_for(self._target_index) or self._ledge_for(self._target_index + 1)
        return skill if ledge is None or ledge.relaxes_posture(self) else ""

    def _action_noise_scale(self) -> float:
        """Training's action-noise scale for the module the active waypoint belongs to
        (``TerrainCfg.skill_action_noise``); 1 off modules or for skills it leaves out."""
        scales = self.cfg.terrain.skill_action_noise
        return float(scales.get(self._module_skill(), 1.0)) if scales else 1.0

    def _module_kind(self, module: int) -> str:
        """``"level"``, ``"review"`` or ``"preview"`` for module index ``module`` (``level`` when
        unknown), or ``"stage_<stage>"`` for the ledge a stage start began on."""
        if self._start_stage is not None and module == self._waypoint_module(self._start_target_index):
            return f"stage_{self._start_stage}"
        kinds = self.terrain.module_kinds
        return kinds[module] if 0 <= module < len(kinds) else "level"

    STEP_FACE_NEAR = 0.05
    """Metres from a step's face (``StepActor.riser_x``) within which a leg's contact on a face
    counts as touching it (``_step_face_touch``)."""

    def _step_face_touch(self) -> float:
        """1 on the step a foot or shin starts touching a hurdle's or climb's face (a ``StepActor``'s
        riser, a contact whose normal is within ``FACE_NORMAL_Z`` of level), else 0; the module is
        noted (``_step_face_hits``) for ``clean_step_skills``."""
        if not (self.cfg.reward.step_face_touch or self.cfg.clean_step_skills):
            return 0.0
        x = float(self.data.qpos[0])
        steps = [a for a in self._actors if isinstance(a, StepActor) and abs(x - a.riser_x) < 1.5]
        touching = None
        if steps:
            groups = self.model.geom_group
            for contact in self.data.contact[: self.data.ncon]:
                if abs(float(contact.frame[2])) > self.FACE_NORMAL_Z:
                    continue
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if not ((g1 in self._leg_geom_ids and groups[g2] == 1) or (g2 in self._leg_geom_ids and groups[g1] == 1)):
                    continue
                touching = next((a for a in steps if abs(float(contact.pos[0]) - a.riser_x) <= self.STEP_FACE_NEAR), None)
                if touching is not None:
                    break
        if touching is not None:
            index = int(np.argmin(np.abs(self._waypoints[:, 0] - touching.waypoint_xs[0])))
            self._step_face_hits.add(self._waypoint_module(index))
        onset = touching is not None and not self._step_face_touching
        self._step_face_touching = touching is not None
        return float(onset)

    def _record_module(self, module: int, passed: bool) -> None:
        """Note this episode's attempt at module ``module`` (``_module_results``), and a review
        attempt's in its height band for a skill whose review is drawn by failure."""
        skill, kind = self.terrain.modules[module], self._module_kind(module)
        clean = not (skill in self.cfg.clean_step_skills and module in getattr(self, "_step_face_hits", ()))
        # At speed only cleanly (no foot or shin on its face); its level and stages take any pass.
        self._module_results.append((skill, passed, kind, self._at_speed(module, passed and clean)))
        bands = self._review_results.get(skill)
        if kind == "review" and bands is not None:
            band = min(int(self.terrain.module_levels[module] * len(bands)), len(bands) - 1)
            bands[band].append(passed)

    REVIEW_FLOOR = 0.1
    """The review weight of a band that never fails, beside one that always does (1.1): every
    band below the level keeps some review, so a slip shows up."""

    def _review_weights(self) -> dict[str, np.ndarray]:
        """Per skill in ``skill_review_by_failure``, a weight per height band for its review
        draws (``parkour._review_level``): ``REVIEW_FLOOR`` plus the band's failure rate
        (``failure_rate``), so a band not yet tried counts as half failed."""
        return {
            skill: np.array([self.REVIEW_FLOOR + failure_rate(window) for window in bands])
            for skill, bands in self._review_results.items()
        }

    def _waypoint_module(self, index: int) -> int:
        """Index into ``terrain.modules`` of the module waypoint ``index`` belongs to: 0 for the
        start pad, -1 for the finish or a course without modules (or without per-skill levels)."""
        owners = self.terrain.waypoint_modules
        if not self._skill_difficulty or len(owners) != len(self._waypoints) or not 0 <= index < len(owners):
            return -1
        return int(owners[index])

    def _terrain_height_below(self, xy: np.ndarray, from_z: float) -> float:
        dist = mdp.ground_ray(self.model, self.data, (xy[0], xy[1], from_z), self._ceiling_geom_ids)
        return from_z - dist if dist >= 0 else -np.inf

    def _evaluate(self, action, progress, reached, *, active_target=None, target_speed=None,
                  speed_held: bool | None = None, command_origin=None, vertical_rate: float = 0.0):
        cfg = self.cfg
        speed_held = self._speed_held() if speed_held is None else speed_held
        gravity = mdp.projected_gravity(self.root_quat)
        upright = float(-gravity[2])
        rot = mdp.quat_to_mat(self.root_quat)
        lin_vel_local = rot.T @ self.data.qvel[0:3]
        ang_vel_local = self.data.qvel[3:6]

        target = self._target() if active_target is None else active_target
        speed = self.command_speed if target_speed is None else target_speed
        origin = self.root_pos if command_origin is None else command_origin
        to_target = target[:2] - origin[:2]
        norm = np.linalg.norm(to_target)
        heading_alignment = float(rot[:2, 0] @ (to_target / norm)) if norm > 1e-6 else 0.0
        desired_velocity = speed * to_target / norm if norm > 1e-6 else np.zeros(2)
        velocity_error_squared = float(np.sum(np.square(self.data.qvel[:2] - desired_velocity)))
        self._velocity_error_sum += np.sqrt(velocity_error_squared)
        speed_toward = float(self.data.qvel[:2] @ (to_target / norm)) if norm > 1e-6 else 0.0
        if speed > 0.0 and self._speed_skills:  # each module's own, for the skill speed curriculum
            module = self._waypoint_module(self._target_index)
            if module > 0:
                covered = self._module_covered.setdefault(module, [0.0, 0.0, 0, 0.0])
                covered[3] = max(covered[3], speed)  # the command's peak on it (skill_speed_reach)
                covered[0] += min(max(speed_toward, 0.0), speed)
                covered[1] += speed
                covered[2] += 1

        surface_z = self._terrain_height_below(self.root_pos[:2], self.root_pos[2] + 0.1)
        height_above_terrain = self.root_pos[2] - surface_z if np.isfinite(surface_z) else 99.0
        self._episode_speed_sum += float(np.linalg.norm(self.data.qvel[:2]))
        if np.isfinite(surface_z):
            self._episode_height_sum += float(height_above_terrain)
            self._episode_height_samples += 1

        if self._hinge_jnt_ids.size:
            qpos = self.data.qpos[self._hinge_qpos_adr]
            low = self._joint_range[self._hinge_jnt_ids, 0]
            high = self._joint_range[self._hinge_jnt_ids, 1]
            violation = float(
                np.sum(np.clip(low - qpos, 0, None) + np.clip(qpos - high, 0, None))
            )
        else:
            violation = 0.0

        torque_power = float(np.sum(np.abs(self.data.actuator_force * self.data.actuator_velocity)))

        distance = self._distance_to_target()
        stuck, ratchet_gain, progressed = self._ratchet_step()  # its bests update every step an on-top waypoint is active
        pose_gain = self._pose_step()
        if self._on_top_target():
            # A climb's progress is mostly up: stalled after stall_steps without a new best height
            # or distance (the ratchets'), where planar distance alone stopped at the wall.
            self._stall_counter = 0 if progressed else self._stall_counter + 1
        elif distance < self._best_distance - cfg.termination.stall_distance:
            self._best_distance = distance
            self._stall_counter = 0
        elif self._zero_command:
            self._stall_counter = 0  # standing still is the task in zero-command episodes
        elif any(actor.holds_stall(self) for actor in self._actors):
            pass  # waiting is the task here, as for a moving platform to arrive
        else:
            self._stall_counter += 1

        reached_goal = self._goal_reached and reached
        self._height_floor = self._update_height_floor(surface_z)
        low_height = height_above_terrain < self._height_floor
        tilted = upright < self._orientation_limit
        self._bad_height_steps = self._bad_height_steps + 1 if low_height else 0
        self._bad_orientation_steps = self._bad_orientation_steps + 1 if tilted else 0
        air_time_reward, step_ahead, slide_speed, step_asymmetry = self._update_gait_state(
            to_target / norm if norm > 1e-6 else None, command_speed=speed,
        )
        height_error = self._height_reward_error(surface_z)
        terminated, reason = mdp.check(
            cfg.termination,
            height_above_terrain=height_above_terrain,
            healthy_height_range=self.robot.healthy_height_range,
            upright=upright,
            position=tuple(self.root_pos),
            min_course_z=self._min_course_z,
            stall_counter=self._stall_counter,
            bad_height_steps=self._bad_height_steps,
            bad_orientation_steps=self._bad_orientation_steps,
            height_floor=self._height_floor,
            orientation_limit=self._orientation_limit,
        )
        if not terminated:  # a module's own rule, like a sprint's clock
            for actor in self._actors:
                reason = actor.terminates(self)
                if reason:
                    terminated = True
                    break
        fell = terminated and reason in ("bad_height", "bad_orientation", "fell_off_course")
        if terminated and cfg.reward.ledge_forfeit and self._on_top_target():
            # Any ending short of a ledge's top waypoint costs what waiting out the stall would:
            # a fall's penalty, and the ratchets' charges for the steps left on the stall clock.
            fell = True
            stuck += self._ratchets_open * self._stall_steps_left()
        reached_goal = reached_goal and not terminated
        mantling = any(actor.mantling(self) for actor in self._actors)

        terms = mdp.terms(
            cfg.reward,
            dt=self.dt,
            progress=progress,
            heading_alignment=heading_alignment,
            upright=upright,
            height_error=height_error,
            height_deficit=max(0.0, -height_error),
            vertical_rate=vertical_rate,
            lateral_speed=float(lin_vel_local[1]),
            ang_vel=ang_vel_local,
            action=action,
            prev_action=self._prev_action,
            torque_power=torque_power,
            joint_limit_violation=violation,
            waypoints_reached=int(reached and not reached_goal),
            reached_goal=reached_goal,
            fell=fell,
            target_speed=speed if cfg.command_speed_range is not None else None,
            speed_held=speed_held,
            velocity_error_squared=velocity_error_squared,
            speed_toward=speed_toward,
            feet_air_time=air_time_reward,
            feet_step_ahead=step_ahead,
            feet_step_asymmetry=step_asymmetry,
            feet_slide_speed=slide_speed,
            stumbling=bool(cfg.reward.feet_stumble) and not self._climbing and self._stumbling(),  # a riser is climbed
            feet_at_edge=self._feet_at_edge() if cfg.reward.feet_edge else 0,
            feet_clearance=self._feet_clearance(surface_z, lin_vel_local[0]) if cfg.reward.feet_clearance else 0.0,
            ceiling_overlap=self._ceiling_overlap() if cfg.reward.ceiling_clearance else 0.0,
            ceiling_touch=self._touching_ceiling() if cfg.reward.ceiling_contact and self._ceiling_geom_ids else False,
            ledge_stuck=stuck,
            ledge_gain=ratchet_gain,
            mantling=mantling,
            climbing=self._climbing,
            pose_gain=pose_gain,
            ledge_milestone=any(actor.milestone(self) for actor in self._actors),
            grip_spread=self._grip_spread(),
            hand_reach=self._hand_reach(),
            arm_reach=self._joint_reach("arms", cfg.reward.ledge_arms),
            leg_reach=self._joint_reach("legs", cfg.reward.ledge_legs),
            tracking=self._motion_tracking(),
            head_touch=bool(cfg.reward.head_contact) and self._touching_terrain(self._head_geom_ids),
            impact_excess=self._body_impact_excess() if cfg.reward.body_impact else 0.0,
            foot_wall_excess=self._foot_wall_impact_excess() if cfg.reward.foot_wall_impact else 0.0,
            wall_push=self._wall_push(),
            push_work=self._push_work(),
            knee_reach=self._knee_reach(),
            step_touch=self._step_face_touch(),
            supported=not (low_height or tilted),
        )
        self._prev_action = action.copy()
        if reached_goal:
            terminated = True
            reason = "goal"
        return float(sum(terms.values())), terms, terminated, reason

    def _support_surface_z(self) -> float | None:
        """Height of the highest terrain contact under a foot or shin holding the robot up, or None
        when no leg is on the ground.

        Ceilings are not support: an arm pressing on a tunnel bar's underside made the posture
        reward read the floor at bar height and ask the robot to stand up into it. Nor are the
        arms, the torso or the head: hands on a 1 m ledge made the posture terms ask for the torso
        1.25 m above the ledge, about -1.5 a step from the first touch of a climb.
        """
        groups = self.model.geom_group
        legs = self._leg_geom_ids
        heights = [
            float(contact.pos[2])
            for contact in self.data.contact
            if contact.geom1 >= 0 and contact.geom2 >= 0
            and {int(groups[contact.geom1]), int(groups[contact.geom2])} == {0, 1}
            and (contact.geom1 in legs or contact.geom2 in legs)
            and contact.geom1 not in self._ceiling_geom_ids and contact.geom2 not in self._ceiling_geom_ids
            and contact.dist <= 0.0 and abs(contact.frame[2]) > SUPPORT_NORMAL_Z
            and contact.pos[2] < self.root_pos[2]
        ]
        return max(heights) if heights else None

    def _obstacle_ahead(self, floor_z: float, window: tuple[float, float] | None = None,
                        lateral: float = 0.2) -> float:
        """Height above ``floor_z`` of the highest ground the latest scan saw from ``window[0]``
        to ``window[1]`` m ahead (``feet_clearance_window`` by default) and within ``lateral``
        m to either side; 0 without a scan."""
        hits = self._scan_hits
        if hits is None:
            return 0.0
        points = self.cfg.observation.scan_points
        low, high = self.cfg.reward.feet_clearance_window if window is None else window
        near = (points[:, 0] >= low - 1e-9) & (points[:, 0] <= high + 1e-9) & (np.abs(points[:, 1]) <= lateral + 1e-9)
        return max(0.0, float(hits[near, 2].max()) - floor_z) if near.any() else 0.0

    def _floor_z(self, fallback: float | None = None) -> float:
        """Height of the floor the robot stands on: its highest supporting contact, or when
        airborne ``fallback`` (by default the terrain below the root)."""
        support = self._support_surface_z()
        if support is not None:
            return support
        if fallback is not None:
            return fallback
        return self._terrain_height_below(self.root_pos[:2], self.root_pos[2] + 0.1)

    def _feet_clearance(self, surface_z: float, forward_speed: float) -> float:
        """Summed swing-foot lift as a share of the obstacle ahead plus a margin (see
        ``RewardCfg.feet_clearance``); 0 without an obstacle ahead or forward motion."""
        reward = self.cfg.reward
        floor_z = self._floor_z(surface_z)
        if not np.isfinite(floor_z) or forward_speed < 0.2:
            return 0.0
        obstacle = self._obstacle_ahead(floor_z)
        if obstacle < reward.feet_clearance_min_obstacle:
            return 0.0
        target = obstacle + reward.feet_clearance_margin
        total = 0.0
        for foot, geoms in enumerate(self._foot_geom_ids):
            if self._feet_in_contact[foot]:
                continue
            bottom = min(float(self.data.geom_xpos[g, 2] - self.model.geom_rbound[g]) for g in geoms)
            total += float(np.clip((bottom - floor_z) / target, 0.0, 1.0))
        return total

    def _update_height_floor(self, surface_z: float) -> float:
        """Lowest healthy root height above the terrain this step, for the height termination
        and the progress reward's support gate alike: ``ceiling_bad_height_scale`` while the
        upward rays see a ceiling and for ``ceiling_relief_steps`` after, else ``bad_height_scale``.

        Under a crawl-height ceiling (``crawl_ceiling_clearance``, an air vent) or on a climb (an
        actor's ``relaxes_posture``, a ledge) and as long after, ``crawl_bad_height_scale`` applies
        instead and ``_orientation_limit`` is relaxed to ``crawl_orientation_limit``, for the tilt
        termination and the support gate alike. On the ledge itself, not after,
        ``climb_bad_height_scale`` replaces the height scale.
        """
        termination = self.cfg.termination
        scale = termination.bad_height_scale
        self._orientation_limit = termination.orientation_limit
        crawl = termination.crawl_bad_height_scale is not None or termination.crawl_orientation_limit is not None
        self._climbing = False
        if termination.ceiling_bad_height_scale is None and not crawl:
            return self.robot.healthy_height_range[0] * scale
        ceiling = self._ceiling_z(surface_z) if np.isfinite(surface_z) else None
        self._steps_since_ceiling = 0 if ceiling is not None else self._steps_since_ceiling + 1
        low = ceiling is not None and ceiling - surface_z <= termination.crawl_ceiling_clearance
        # A climb under way (a ledge's LedgeActor) gets a crawl's floor and tilt limit too, and as
        # long after: hands on the top, the torso leans far over and passes low above it.
        self._climbing = any(actor.relaxes_posture(self) for actor in self._actors)
        low = low or self._climbing
        self._steps_since_low_ceiling = 0 if low else self._steps_since_low_ceiling + 1
        if termination.ceiling_bad_height_scale is not None and self._steps_since_ceiling <= termination.ceiling_relief_steps:
            scale = termination.ceiling_bad_height_scale
        if self._steps_since_low_ceiling <= termination.ceiling_relief_steps:
            if termination.crawl_bad_height_scale is not None:
                scale = termination.crawl_bad_height_scale
            if termination.crawl_orientation_limit is not None:
                self._orientation_limit = termination.crawl_orientation_limit
        if self._climbing and termination.climb_bad_height_scale is not None:
            scale = termination.climb_bad_height_scale
        return self.robot.healthy_height_range[0] * scale

    def _ceiling_z(self, surface_z: float) -> float | None:
        """World height of the lowest ceiling the upward rays see from ``surface_z``, or None."""
        observation = self.cfg.observation
        origin = self.root_pos.copy()
        origin[2] = surface_z + observation.overhead_origin_height
        depths, _ = mdp.overhead_scan(
            self.model, self.data, origin, mdp.yaw_from_quat(self.root_quat), observation,
        )
        if not len(depths) or np.min(depths) >= observation.overhead_max_depth:
            return None
        return float(origin[2] + np.min(depths))

    def _robot_top_z(self) -> float:
        """Highest point of the robot: exact for spheres and capsules, bounding sphere otherwise.

        A capsule's bounding sphere reaches its half-length above its centre whatever its
        angle, which put a level forearm ~0.1 m higher than it is.
        """
        robot = np.flatnonzero(self.model.geom_group == 0)
        size = self.model.geom_size[robot]
        top = self.data.geom_xpos[robot, 2] + self.model.geom_rbound[robot]
        capsule = self.model.geom_type[robot] == mujoco.mjtGeom.mjGEOM_CAPSULE
        axis_z = np.abs(self.data.geom_xmat[robot, 8])  # world z of each geom's local z axis
        top = np.where(capsule, self.data.geom_xpos[robot, 2] + size[:, 0] + size[:, 1] * axis_z, top)
        sphere = self.model.geom_type[robot] == mujoco.mjtGeom.mjGEOM_SPHERE
        top = np.where(sphere, self.data.geom_xpos[robot, 2] + size[:, 0], top)
        return float(np.max(top))

    def _height_reward_error(self, surface_z: float) -> float:
        """Torso height above the ground holding it up, less its standing height (``base_height``,
        ``base_height_low``); 0 when airborne."""
        reward = self.cfg.reward
        if not (reward.base_height or reward.base_height_low) or not np.isfinite(surface_z):
            return 0.0
        surface_z = self._support_surface_z()
        if surface_z is None:
            return 0.0
        return self.root_pos[2] - surface_z - self._standing_height(surface_z)

    def _standing_height(self, surface_z: float) -> float:
        """The torso height above ``surface_z`` the posture terms aim for: ``nominal_base_height``,
        lowered under a ceiling the upward rays see so the robot's top clears it."""
        target_height = self.cfg.nominal_base_height
        ceiling = self._ceiling_z(surface_z)
        if ceiling is not None:
            top_above_root = self._robot_top_z() - self.root_pos[2]
            target_height = min(target_height, max(
                0.0, ceiling - surface_z - top_above_root - self.cfg.reward.base_height_clearance_margin,
            ))
        return target_height

    def _vertical_gap_standing(self) -> float | None:
        """Standing height here (support surface, else the terrain below), for ``vertical_progress``."""
        surface_z = self._support_surface_z()
        if surface_z is None:
            surface_z = self._terrain_height_below(self.root_pos[:2], self.root_pos[2] + 0.1)
        return self._standing_height(surface_z) if np.isfinite(surface_z) else None

    def _touching_ceiling(self) -> bool:
        """Whether any robot geom is in contact with a ceiling (a tunnel bar or roof)."""
        ceilings, robot = self._ceiling_geom_ids, self._robot_geom_ids
        return any(
            (c.geom1 in ceilings and c.geom2 in robot) or (c.geom2 in ceilings and c.geom1 in robot)
            for c in self.data.contact[: self.data.ncon]
        )

    def _ceiling_overlap(self) -> float:
        """Metres the robot's top is above the lowest ceiling the upward rays see, less the margin."""
        surface_z = self._support_surface_z()
        if surface_z is None:
            surface_z = self._terrain_height_below(self.root_pos[:2], self.root_pos[2] + 0.1)
            if not np.isfinite(surface_z):
                return 0.0
        ceiling = self._ceiling_z(surface_z)
        if ceiling is None:
            return 0.0
        return max(0.0, self._robot_top_z() - (ceiling - self.cfg.reward.base_height_clearance_margin))

    def observation_slices(self) -> dict[str, slice]:
        """Where each observation term sits in one frame of the observation, as the policy sees it."""
        if not getattr(self, "_observation_slices", None):
            self._compute_observation()
        return dict(self._observation_slices)

    def _compute_observation(self) -> np.ndarray:
        cfg = self.cfg.observation
        rng = self.np_random
        rot = mdp.quat_to_mat(self.root_quat)
        parts: list[np.ndarray] = []
        slices: dict[str, slice] = {}

        def add(name: str, values: np.ndarray) -> None:
            start = sum(len(part) for part in parts)
            slices[name] = slice(start, start + len(values))
            parts.append(values)

        if cfg.base_lin_vel:
            add("base_lin_vel", rot.T @ self.data.qvel[0:3] + rng.normal(0, cfg.noise_lin_vel, 3))
        if cfg.base_ang_vel:
            add("base_ang_vel", self.data.qvel[3:6] + rng.normal(0, cfg.noise_ang_vel, 3))
        if cfg.projected_gravity:
            add("projected_gravity", mdp.projected_gravity(self.root_quat) + rng.normal(0, cfg.noise_gravity, 3))
        if cfg.base_height:
            surface = self._terrain_height_below(self.root_pos[:2], self.root_pos[2] + 0.1)
            height = self.root_pos[2] - surface if np.isfinite(surface) else cfg.scan_max_depth
            add("base_height", np.array([np.clip(height, -5.0, 5.0)]))
        if cfg.joint_pos:
            add("joint_pos", 
                self.data.qpos[self._robot_qpos_adr]
                + rng.normal(0, cfg.noise_joint_pos, len(self._robot_qpos_adr))
            )
        if cfg.joint_vel:
            add("joint_vel", 
                self.data.qvel[self._robot_dof_adr]
                + rng.normal(0, cfg.noise_joint_vel, len(self._robot_dof_adr))
            )
        if cfg.last_action:
            add("last_action", self._prev_action)
        if cfg.waypoint_command:
            command = []
            for offset in range(self.cfg.waypoint_lookahead):
                delta = self._target(offset) - self.root_pos
                command.append(rot.T @ delta)
            add("waypoint_command", np.concatenate(command))
        if cfg.speed_command:
            add("speed_command", np.array([self._course_speed()]))
        if cfg.height_scan:
            add("height_scan", self._height_scan_obs())
        if cfg.overhead_scan:
            overhead = self._overhead_scan_obs()
            if cfg.overhead_scan_observation:
                add("overhead_scan", overhead)

        obs = np.concatenate(parts) if parts else np.zeros(1)
        self._observation_slices = slices  # one frame's layout, for observation_slices()
        if cfg.history_length > 1:
            if not self._obs_history:
                for _ in range(cfg.history_length):
                    self._obs_history.append(obs)
            else:
                self._obs_history.append(obs)
            return np.concatenate(list(self._obs_history))
        return obs

    def observation_mirror(self) -> symmetry.Mirror:
        """Left/right mirror of :meth:`_compute_observation`, term by term in the same order."""
        cfg = self.cfg.observation
        joints = symmetry.hinge_mirror(self.model, self._robot_joint_ids)
        scalar = symmetry.Mirror.identity(1)
        terms = [
            (cfg.base_lin_vel, symmetry.VECTOR),
            (cfg.base_ang_vel, symmetry.PSEUDOVECTOR),
            (cfg.projected_gravity, symmetry.VECTOR),
            (cfg.base_height, scalar),
            (cfg.joint_pos, joints),
            (cfg.joint_vel, joints),
            (cfg.last_action, self.action_mirror()),
        ]
        terms += [(cfg.waypoint_command, symmetry.VECTOR)] * self.cfg.waypoint_lookahead
        terms += [
            (cfg.speed_command, scalar),
            (cfg.height_scan, symmetry.lateral_mirror(cfg.scan_points)),
            (cfg.overhead_scan and cfg.overhead_scan_observation,
             symmetry.Mirror.identity(len(cfg.overhead_offsets))),
        ]
        parts = [mirror for enabled, mirror in terms if enabled] or [scalar]
        return symmetry.Mirror.concat([symmetry.Mirror.concat(parts)] * cfg.history_length)

    def action_mirror(self) -> symmetry.Mirror:
        """Left/right mirror of the action vector (see :func:`symmetry.actuator_mirror`)."""
        mirror = symmetry.actuator_mirror(self.model)
        if self.cfg.control_mode == "position" and not np.allclose(
            mirror(self._default_act_pos), self._default_act_pos
        ):
            raise ValueError("position control needs a mirror-symmetric default pose")
        return mirror

    def _height_scan_obs(self) -> np.ndarray:
        cfg = self.cfg.observation
        yaw = mdp.yaw_from_quat(self.root_quat)
        origin = self.root_pos.copy()
        origin[2] += 0.1
        depths, hits = mdp.height_scan(self.model, self.data, origin, yaw, cfg, self._ceiling_geom_ids,
                                       self._wall_geom_ids)
        self._scan_hits = hits  # this step's, undelayed: what feet_clearance treats as ahead
        current = self.cfg.nominal_base_height - depths
        clipped = (current < cfg.scan_clip[0]) | (current > cfg.scan_clip[1])
        self._scan_clipped = bool(clipped.any())  # magenta dots: the first-person view looks down
        self._scan_buffer.append(depths)
        delayed = self._scan_buffer[0]
        relative = np.clip(
            self.cfg.nominal_base_height - delayed, cfg.scan_clip[0], cfg.scan_clip[1]
        )
        if cfg.noise_height_scan:
            relative = relative + self.np_random.normal(0, cfg.noise_height_scan, relative.shape)
        if self._scan_marker_ids:
            # Draw each dot where the policy reads the ground, not where the ray hit: a ray off the
            # course falls into the pit but reads scan_clip[0], so its dot sits that far down and
            # turns magenta.
            seen = np.clip(current, cfg.scan_clip[0], cfg.scan_clip[1])
            shown = hits.copy()
            shown[:, 2] = origin[2] - (self.cfg.nominal_base_height - seen)
            for geom_id, position, clipped in zip(self._scan_marker_ids, shown, clipped):
                if geom_id >= 0:
                    self.model.geom_pos[geom_id] = position
                    self.data.geom_xpos[geom_id] = position
                    self.model.geom_rgba[geom_id] = SCAN_CLIPPED_RGBA if clipped else SCAN_MARKER_RGBA
        return relative

    def _overhead_scan_obs(self) -> np.ndarray:
        cfg = self.cfg.observation
        floor_ray_z = float(self.data.xpos[self._foot_body_ids, 2].min()) + 0.2
        surface = self._terrain_height_below(self.root_pos[:2], floor_ray_z)
        if not np.isfinite(surface):
            surface = self.root_pos[2] - self.cfg.nominal_base_height
        origin = self.root_pos.copy()
        origin[2] = surface + cfg.overhead_origin_height
        depths, hits = mdp.overhead_scan(
            self.model, self.data, origin, mdp.yaw_from_quat(self.root_quat), cfg,
        )
        self._overhead_buffer.append(depths)
        self._ceiling_seen = bool(np.any(depths < cfg.overhead_max_depth))  # the first-person view looks up
        for geom_id, depth, hit in zip(self._overhead_marker_ids, depths, hits):
            position = hit if depth < cfg.overhead_max_depth else np.array([0.0, 0.0, -50.0])
            self.model.geom_pos[geom_id] = position
            self.data.geom_xpos[geom_id] = position
        return self._overhead_buffer[0].copy()

    def _info(self, reward_terms: dict, reason: str = "") -> dict:
        if self._site_target >= 0:
            self.model.site_pos[self._site_target] = self._target()
        if self._site_next >= 0:
            self.model.site_pos[self._site_next] = self._target(1)
        total = max(len(self._waypoints) - self._start_target_index, 1)
        info = {
            "x_position": float(self.root_pos[0]),
            "y_position": float(self.root_pos[1]),
            "waypoints_reached": self._waypoints_reached,
            "course_completion": self._waypoints_reached / total,
            "difficulty": self._difficulty,
            "terrain_modules": self.terrain.modules,
            "termination": reason,
            "is_success": reason == "goal",
            "zero_command": self._zero_command,
            "action_noise_scale": self._action_noise_scale(),
            "module_skill": self._module_skill(),
            "teacher_skill": self._teacher_skill(),
        }
        taught = self._motion_action()
        if taught is not None:
            info["motion_action"] = taught
        if self.cfg.command_speed_range is not None:
            info["command_speed"] = self.command_speed
            info["velocity_tracking_error"] = float(self._velocity_error_sum / max(self._step_count, 1))
        info.update({f"reward/{k}": v for k, v in reward_terms.items()})
        if reason:
            info["episode_reward_terms"] = dict(self._episode_terms)
            info["avg_speed"] = self._episode_speed_sum / max(self._step_count, 1)
            if self._knee_up_best is not None:  # how far a knee got up and onto a ledge's top
                info["knee_up"] = self._knee_up_best
                info["knee_up_from"] = self._start_stage or self._stage_set.run_in
            if self.cfg.ledge_grip:  # how much the hands gripped a ledge's top
                ledges = [actor for actor in self._actors if isinstance(actor, LedgeActor)]
                info["grip_share"] = sum(ledge.grip_steps for ledge in ledges) / max(self._step_count, 1)
            if self._episode_height_samples:
                info["avg_height"] = self._episode_height_sum / self._episode_height_samples
            if self._skill_difficulty:
                info["skill_difficulty"] = dict(self._skill_difficulty)
                if not self._episode_credited:
                    module = self._waypoint_module(self._target_index)
                    if reason != "goal" and module > 0:  # it ended short of this module's end
                        self._record_module(module, False)
                    # At the skills' levels (what promotion counts), and the review/preview rest.
                    info["module_results"] = [(s, p) for s, p, k, _ in self._module_results if k == "level"]
                    info["module_practice_results"] = [(s, p, k) for s, p, k, _ in self._module_results if k != "level"]
                    if self._skill_speed:
                        info["skill_speed"] = dict(self._skill_speed)
                        info["module_speed_results"] = [
                            (s, fast) for s, _, k, fast in self._module_results if k == "level" and fast is not None]
            if self.cfg.events.climb_stage_share:
                info["climb_stage_frontier"] = self._climb_stages.stages.index(self._climb_stages.frontier)
            if not self._zero_command and not (self._skill_difficulty and self._episode_credited):
                self._update_curriculum(info["course_completion"], success=info["is_success"])
            self._episode_credited = True  # each module result counts once per episode
        return info

    def _clip_difficulty(self, difficulty: float) -> float:
        low, high = self.cfg.terrain.difficulty_range
        return round(float(np.clip(difficulty, low, high)), 6)

    def _mean_skill_difficulty(self) -> float:
        """The course's difficulty under per-skill levels: their mean, weighted by the task's
        ``skill_weights`` (not the level-scaled ones courses sample by, so a skill's promotion
        always raises it). It sets the course length and is what ``difficulty`` logs show."""
        weights = self.cfg.terrain.params.get("skill_weights")
        skills = list(self._skill_difficulty)
        w = np.array([max(weights.get(s, 0.0), 0.0) if weights else 1.0 for s in skills])
        if w.sum() <= 0:
            w = np.ones(len(skills))
        return float(np.dot(w, [self._skill_difficulty[s] for s in skills]) / w.sum())

    def _skill_sampling_weights(self) -> dict[str, float] | None:
        """The course's skill weights: ``skill_weights`` (1 each without them), each scaled down
        by its skill's level when ``skill_maintain_share`` is set."""
        base = self.cfg.terrain.params.get("skill_weights")
        share = self.cfg.terrain.skill_maintain_share
        if share is None:
            return base
        return {
            skill: (base.get(skill, 0.0) if base else 1.0) * (1.0 - (1.0 - share) * level)
            for skill, level in self._skill_difficulty.items()
        }

    def set_difficulty(self, difficulty: float | dict[str, float]) -> None:
        """Pin the terrain difficulty; the next reset rebuilds the course if it changed.

        With per-skill levels, a number sets every skill (as an old one-level checkpoint
        restores) and a dict sets the skills it names, leaving the rest; skills outside this
        course's mix are ignored. Without them only a number is accepted.
        """
        if isinstance(difficulty, dict) and "pace" in difficulty:
            difficulty = dict(difficulty)
            difficulty.pop("pace")  # the pace curriculum a checkpoint before procedural_0.0.28 ran; gone
        if isinstance(difficulty, dict) and "climb_stage" in difficulty:
            difficulty = dict(difficulty)
            difficulty.pop("climb_stage")  # the stages a checkpoint before climb_0.0.2 had opened; all are open now
        if self._skill_difficulty:
            levels = difficulty if isinstance(difficulty, dict) else dict.fromkeys(self._skill_difficulty, difficulty)
            speeds = {key[len("speed:"):]: value for key, value in levels.items() if key.startswith("speed:")}
            for skill, level in levels.items():
                if skill in self._skill_difficulty:
                    self._skill_difficulty[skill] = self._clip_difficulty(level)
            # Speed levels: as saved, else (an older checkpoint, a new skill, a level set by hand)
            # the skill's cap at its level, where it starts.
            for skill in self._speed_skills:
                if skill in speeds:
                    self._skill_speed[skill] = float(np.clip(speeds[skill], self._speed_floor(skill),
                                                             self._speed_ceiling(skill)))
                elif skill in levels or skill not in self._skill_speed:
                    self._skill_speed[skill] = self._starting_speed(skill)
            for window in (*self._skill_results.values(), *self._speed_results.values()):
                window.clear()
            self._difficulty = self._mean_skill_difficulty()
        elif isinstance(difficulty, dict):
            raise ValueError("per-skill levels need TerrainCfg.per_skill_difficulty")
        else:
            low, high = self.cfg.terrain.difficulty_range
            self._difficulty = float(np.clip(difficulty, low, high))
        self._curriculum_successes.clear()
        self._curriculum_early_failures.clear()

    def curriculum_state(self) -> float | dict[str, float]:
        """What a checkpoint saves and ``set_difficulty`` restores: the course's level, or each
        skill's and each skill's speed level (``"speed:<skill>"``)."""
        if not self._skill_difficulty:
            return self._difficulty
        state = dict(self._skill_difficulty)
        state.update({f"speed:{skill}": speed for skill, speed in self._skill_speed.items()})
        return state

    def _speed_cap(self, skill: str) -> float:
        """m/s ``skill``'s commands never exceed: its speed level under the skill speed
        curriculum, else ``_static_speed_cap``."""
        if skill in self._skill_speed:
            return self._skill_speed[skill]
        return self._static_speed_cap(skill)

    def _starting_speed(self, skill: str) -> float:
        """Where a skill's speed level starts: ``base_speed`` times its factor, at most its cap."""
        factor = self.cfg.skill_speed_factor.get(skill, self.cfg.default_speed_factor)
        speed = min(self.cfg.base_speed * factor, self._static_speed_cap(skill))
        return round(float(np.clip(speed, self._speed_floor(skill), self._speed_ceiling(skill))), 6)

    def _speed_ceiling(self, skill: str) -> float:
        """The highest a skill's speed level goes: its cap plus ``skill_speed_headroom``, or its
        ``skill_speed_fixed`` speed; never past ``skill_speed_max``."""
        if skill in self.cfg.skill_speed_fixed:
            return float(self.cfg.skill_speed_fixed[skill])
        return min(self._static_speed_cap(skill) + self.cfg.skill_speed_headroom, self.cfg.skill_speed_max)

    def _speed_floor(self, skill: str) -> float:
        """The lowest a skill's speed level goes: where it starts (``base_speed`` times its factor,
        at most its cap), at least ``skill_speed_floor`` and its own
        ``skill_speed_floors`` entry; or its ``skill_speed_fixed`` speed."""
        cfg = self.cfg
        if skill in cfg.skill_speed_fixed:
            return float(cfg.skill_speed_fixed[skill])
        factor = cfg.skill_speed_factor.get(skill, cfg.default_speed_factor)
        floor = max(cfg.skill_speed_floor, min(cfg.base_speed * factor, self._static_speed_cap(skill)))
        return round(float(min(max(floor, cfg.skill_speed_floors.get(skill, 0.0)), cfg.skill_speed_max)), 6)

    def _static_speed_cap(self, skill: str) -> float:
        """``skill_speed_cap`` for ``skill``: fixed, or for a (level 0, level 1) pair rising with
        the skill's level, so promotion speeds a skill up and demotion slows it back down."""
        cap = self.cfg.skill_speed_cap.get(skill, np.inf)
        if isinstance(cap, (tuple, list)):
            level = self._skill_difficulty[skill] if skill in self._skill_difficulty else self.terrain.difficulty
            cap = cap[0] + (cap[1] - cap[0]) * float(np.clip(level, 0.0, 1.0))
        return float(cap)

    def _module_speed_commands(self, rng) -> np.ndarray:
        """Each waypoint's speed command: its module's speed level (or, ``skill_speed_slow_share`` of
        the time, a slower speed for the whole module), else ``_module_speed``; the pads
        ``base_speed`` times ``default_speed_factor``."""
        cfg = self.cfg
        owners = self.terrain.waypoint_modules
        speeds = np.full(len(self._waypoints), cfg.base_speed * cfg.default_speed_factor)
        self._slow_modules: set[int] = set()
        slow_speeds: dict[int, float | None] = {}  # each module's slow speed, decided once (None: at its level)
        if len(owners) == len(self._waypoints):
            for i, owner in enumerate(owners):
                if owner > 0:
                    skill = self.terrain.modules[owner]
                    if skill in self._skill_speed:  # its own speed level
                        speeds[i] = self._skill_speed[skill]
                        if owner not in slow_speeds:
                            slow = (cfg.skill_speed_slow_share and skill not in cfg.skill_speed_fixed
                                    and rng.random() < cfg.skill_speed_slow_share)
                            low = min(self._speed_floor(skill), speeds[i])
                            slow_speeds[owner] = float(rng.uniform(low, speeds[i])) if slow else None
                        if slow_speeds[owner] is not None:  # one slow speed for the whole module
                            speeds[i] = slow_speeds[owner]
                            self._slow_modules.add(owner)
                    else:
                        speeds[i] = self._module_speed(skill)
        jitter = rng.uniform(1.0 - cfg.speed_jitter, 1.0 + cfg.speed_jitter, size=len(speeds))
        return speeds * jitter

    def _update_skill_levels(self) -> None:
        """Move each skill whose window of module attempts is full: up a step at
        ``skill_promote_rate`` passes or more, down one below ``skill_demote_rate``."""
        cfg = self.cfg.terrain
        for skill, passed, kind, fast in self._module_results:
            if kind.startswith("stage_"):  # a climb from a stage pose tests the stage, not the level
                for draws in self._stage_draws.values():  # the set whose stage it is
                    draws.record(kind[len("stage_"):], passed)
                if self._start_motion is not None:
                    key, index = self._start_motion
                    self._motion_draws[key].record(index, passed)
                continue
            if kind != "level":
                continue  # review and preview modules are practice, not the level's test
            self._update_skill_speed(skill, fast)
            window = self._skill_results.get(skill)
            if window is None:
                continue
            window.append(passed)
            if len(window) < cfg.skill_window:
                continue
            rate = sum(window) / len(window)
            level = self._skill_difficulty[skill]
            if rate >= cfg.skill_promote_rate:
                level = self._clip_difficulty(level + cfg.difficulty_step)
            elif rate < cfg.skill_demote_rate:
                level = self._clip_difficulty(level - cfg.difficulty_step)
            level = max(level, cfg.skill_level_floor.get(skill, 0.0))
            if level != self._skill_difficulty[skill]:
                self._skill_difficulty[skill] = level
                window.clear()
                if skill in self._speed_results:  # its attempts at speed were on the old level
                    self._speed_results[skill].clear()
        self._difficulty = self._mean_skill_difficulty()

    def _at_speed(self, module: int, passed: bool) -> bool | None:
        """Whether a module attempt counts as passed at speed for the skill speed curriculum:
        passed, covering ``skill_speed_covered`` of the speed it asked for and averaging within
        ``skill_speed_gap`` m/s of it. None, counting neither way, when it asked for none (a
        zero-command episode), on a slow module (``skill_speed_slow_share``), or when the speed
        profile's command never reached ``skill_speed_reach`` of the module's target: then the robot
        was not asked for its speed level, and passing says nothing about it."""
        if not self._speed_skills or module in getattr(self, "_slow_modules", ()):
            return None
        covered, asked, steps, peak = (list(self._module_covered.get(module, ())) + [0.0, 0.0, 0, 0.0])[:4]
        if asked <= 0.0:
            return None
        if self.cfg.skill_speed_reach:
            owners = self.terrain.waypoint_modules
            target = max((float(self._waypoint_speeds[i]) for i, owner in enumerate(owners) if owner == module),
                         default=0.0)
            if peak < self.cfg.skill_speed_reach * target - 1e-9:
                return None
        close = (asked - covered) / steps <= self.cfg.skill_speed_gap
        return bool(passed and covered / asked >= self.cfg.skill_speed_covered and close)

    def _update_skill_speed(self, skill: str, fast: bool | None) -> None:
        """One module attempt for ``skill``'s speed level: a full window moves it a step up at
        ``skill_speed_promote_rate`` passed at speed, a step down below ``skill_speed_demote_rate``
        (the difficulty levels' rates when None), between ``_speed_floor`` and ``_speed_ceiling``."""
        window = self._speed_results.get(skill)
        if window is None or fast is None:
            return
        window.append(fast)
        terrain = self.cfg.terrain
        if len(window) < terrain.skill_window:
            return
        rate = sum(window) / len(window)
        speed = self._skill_speed[skill]
        promote, demote = self.cfg.skill_speed_promote_rate, self.cfg.skill_speed_demote_rate
        if rate >= (terrain.skill_promote_rate if promote is None else promote):
            speed = min(self._speed_ceiling(skill), speed + self.cfg.skill_speed_step)
        elif rate < (terrain.skill_demote_rate if demote is None else demote):
            speed = max(self._speed_floor(skill), speed - self.cfg.skill_speed_step)
        if speed != self._skill_speed[skill]:
            self._skill_speed[skill] = round(speed, 6)
            window.clear()

    def _update_curriculum(self, completion: float, *, success: bool = False) -> None:
        cfg = self.cfg.terrain
        if not cfg.curriculum:
            return
        if self._skill_difficulty:
            self._update_skill_levels()
            return
        self._curriculum_successes.append(
            success and completion >= cfg.promote_completion and self._start_target_index == 0
        )
        self._curriculum_early_failures.append(completion <= cfg.demote_completion)
        if len(self._curriculum_successes) < cfg.curriculum_window:
            return
        low, high = cfg.difficulty_range
        difficulty = self._difficulty
        if sum(self._curriculum_successes) / cfg.curriculum_window >= cfg.promote_success_rate:
            difficulty = min(high, self._difficulty + cfg.difficulty_step)
        elif sum(self._curriculum_early_failures) / cfg.curriculum_window >= cfg.promote_success_rate:
            difficulty = max(low, self._difficulty - cfg.difficulty_step)
        if difficulty != self._difficulty:
            self._difficulty = difficulty
            self._curriculum_successes.clear()
            self._curriculum_early_failures.clear()
