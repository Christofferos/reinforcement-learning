"""Environment configuration dataclasses (terrain + MDP + runtime)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .mdp import EventCfg, ObservationCfg, RewardCfg, TerminationCfg


@dataclass
class TerrainCfg:
    kind: str = "parkour"
    """One of ``flat``, ``rough``, ``parkour``."""
    difficulty: float = 0.5
    params: dict[str, Any] = field(default_factory=dict)
    """Extra kwargs forwarded to the terrain generator."""

    resample_every_n_resets: int = 1
    """0 keeps a single fixed course (fastest); 1 regenerates on every reset."""

    curriculum: bool = False
    difficulty_range: tuple[float, float] = (0.1, 1.0)
    promote_completion: float = 1.0
    """Completion required for a successful full-course curriculum episode."""
    curriculum_window: int = 15
    promote_success_rate: float = 0.8
    """Promote when at least this fraction of the window are full successes; demote when at
    least this fraction end with completion <= ``demote_completion``. Both decisions need a
    full window, which is cleared on every level change."""
    demote_completion: float = 0.25
    difficulty_step: float = 0.05

    per_skill_difficulty: bool = False
    """Parkour only: a level per skill instead of one for the course. Every module is built at
    its skill's level, which the curriculum moves on how often that skill's modules are passed
    (``skill_*`` below), so one weak skill no longer holds back the rest. A module is passed
    when the robot reaches its last waypoint and failed when the episode ends short of it.
    ``difficulty`` is then the starting level of every skill, and the course's own difficulty
    (its length) the skill-weighted mean level."""
    skill_difficulty: dict[str, float] | None = None
    """Starting levels for named skills, over ``difficulty`` (playback of a trained model)."""
    skill_window: int = 20
    """Module attempts per skill and worker before a promote or demote decision."""
    skill_maintain_share: float | None = None
    """Per-skill only: practice for a skill at the top level, as a share of what it gets at
    level 0. Each skill's ``skill_weights`` entry is scaled by ``1 - (1 - share) * level`` when a
    course is built, so a mastered skill is kept up with fewer modules and the ones still
    climbing get more. None samples by ``skill_weights`` alone."""
    skill_action_noise: dict[str, float] = field(default_factory=dict)
    """Per-skill only: scale on the policy's action noise in training while the robot is on that
    skill's module (its waypoints are the active target), 1 for skills it leaves out. The
    environment reports it as ``info["action_noise_scale"]``; ``SymmetricPPO`` samples with it
    and evaluates the update under it. Evaluation and playback use no noise at all."""
    skill_review_share: float = 0.0
    """Per-skill training only: the share of modules built at a random easier level (uniform
    below the skill's), so easier instances are not forgotten. They do not count toward the
    skill's promotion. Off while the curriculum is off (evaluation, playback)."""
    skill_preview_share: float = 0.0
    skill_preview_range: float = 0.1
    """Per-skill training only: the share of modules built up to ``skill_preview_range`` above
    the skill's level, a look at what promotion brings. Also not counted, also off without the
    curriculum."""
    skill_promote_rate: float = 0.85
    skill_demote_rate: float = 0.6
    """Promote a skill when at least ``skill_promote_rate`` of its window passed; demote it
    when fewer than ``skill_demote_rate`` did. The window clears on every level change."""


@dataclass
class ParkourEnvCfg:
    robot: str = "humanoid"
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
    observation: ObservationCfg = field(default_factory=ObservationCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    termination: TerminationCfg = field(default_factory=TerminationCfg)
    events: EventCfg = field(default_factory=EventCfg)

    frame_skip: int = 5
    episode_length_s: float = 25.0
    waypoint_radius: float = 0.7
    waypoint_lookahead: int = 2
    command_speed_range: tuple[float, float] | None = None
    """Sample a requested walking speed per waypoint; None keeps legacy rewards/observations."""
    command_speed_difficulty_shift: float = 0.0
    """Shift both speed bounds by this amount at maximum terrain difficulty."""
    zero_command_prob: float = 0.0
    """Fraction of episodes whose waypoint speeds are all zero (stand-and-balance practice)."""
    skill_speed_factor: dict[str, float] = field(default_factory=dict)
    """Per-skill speed commands (parkour courses): each waypoint asks for ``pace`` times its
    module's factor (``default_speed_factor`` on the start and finish pads), within
    ``speed_jitter``. Replaces ``command_speed_range``'s sampling and the modules' speed boosts
    (``command_speed_range`` still turns the speed command on). Empty keeps those."""
    skill_speed_cap: dict[str, float | tuple[float, float]] = field(default_factory=dict)
    """m/s a skill's commands never exceed, whatever the pace: obstacles to take slowly stay
    slow as the pace rises, and only the open, fast modules keep growing with it. A (level 0,
    level 1) pair rises with the skill's level instead."""
    default_speed_factor: float = 0.6
    speed_jitter: float = 0.15
    pace: float = 2.0
    """Starting pace, m/s: what a factor-1 module (a run) asks for."""
    pace_range: tuple[float, float] = (1.0, 5.0)
    skill_speed_curriculum: bool = False
    """Per-skill training: each skill with a speed factor or cap gets its own speed level, its
    commanded speed in place of the pace's, starting at what it asked for (the pace times its
    factor, at most its cap) and moved by its module attempts like its level: up
    ``skill_speed_step`` once ``skill_promote_rate`` of a window passed *at speed* (passed,
    covering at least ``skill_speed_covered`` of the commanded speed on the module), down one
    below ``skill_demote_rate``, between ``skill_speed_floor`` and the cap plus
    ``skill_speed_headroom`` (no ceiling for a skill without a cap, such as a run). The pace
    then still sets the start and finish pads. A skill then speeds up only while it keeps passing at speed.
    Saved with the levels as ``"speed:<skill>"``."""
    skill_speed_gap: float = 1.0
    """An attempt is at speed only if the robot also averaged within this many m/s of the
    command over the module: the binding rule for fast commands (above 4 m/s), where 75% would
    let a 7 m/s command run 1.75 m/s ahead of the robot."""
    skill_speed_headroom: float = 1.5
    skill_speed_step: float = 0.25
    skill_speed_covered: float = 0.75
    skill_speed_floor: float = 0.5
    pace_step: float = 0.1
    pace_window: int = 20
    pace_promote: float = 0.8
    pace_demote: float = 0.6
    """With the terrain curriculum on, each worker raises its pace a step once a window of
    ``pace_window`` episodes covered at least ``pace_promote`` of the commanded speed, and lowers
    it under ``pace_demote``. Covered speed is command-weighted: each step's speed toward its
    waypoint, capped at the command, over the commands' sum, so a slow module walked fast does
    not hide a run walked slowly."""
    speed_accel: float | None = None
    speed_decel: float | None = None
    """m/s² of the speed profile at waypoint boundaries; None keeps each waypoint's command
    constant up to it. A faster stretch's command rises from the speed it was entered at, as
    sqrt(entry² + 2 * accel * distance along it), and a stretch before a slower one starts
    falling early enough to reach that speed by the waypoint switch (``waypoint_radius`` short of
    the boundary), as sqrt(next² + 2 * decel * distance left): slow into the next module. Before
    a faster module, a module's last ``TerrainSpec.waypoint_exit_flat`` metres (its flat run-out,
    less ``speed_up_recovery``) already speed up towards it: fast out of the module."""
    speed_up_recovery: float = 0.6
    """Metres of a module's flat run-out kept at its own speed, past its last hazard, before
    the robot speeds up for a faster module ahead."""
    control_mode: str = "position"
    """``position``: actions are joint-position targets around the robot's standing pose,
    tracked by a per-substep PD loop and clipped to the motor torque limits.
    ``torque``: actions map directly to the actuator control range (legacy)."""
    position_action_scale: float = 1.0
    """Radians of joint-target offset per unit action in ``position`` mode."""
    joint_action_scale: dict[str, float] = field(default_factory=dict)
    """Multiplies ``position_action_scale`` for the actuators whose names end in a key (``hip_y``
    matches both hips), widening the targets those joints can reach; the joints' own limits
    still clip them."""
    pace_skills: tuple[str, ...] = ()
    """The skills whose modules judge the pace (their steps alone count toward the covered
    share); empty counts every step with a command."""
    nominal_base_height: float = 1.25
    debug_scan_markers: bool = False
    water_physics: bool = True
    """Buoyancy and drag inside the terrain's water volumes (``water_tank``). Courses without
    water never compute them; turning this off is for benchmarking."""

    def replace(self, **kwargs) -> "ParkourEnvCfg":
        return replace(self, **kwargs)
