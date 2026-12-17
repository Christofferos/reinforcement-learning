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
    skill_review_shares: dict[str, float] = field(default_factory=dict)
    """Per skill, its own ``skill_review_share`` in place of the shared one."""
    skill_review_by_failure: tuple[str, ...] = ()
    """Skills whose review level is drawn by how often it fails instead of uniformly: a
    ``difficulty_step`` wide band below the level, weighted by its recent review attempts'
    failure rate (``ParkourEnv._review_weights``), then uniform inside it. Uniform draws gave
    climb_0.0.17's lowest ledges ~1% of its modules at level 0.8, and its tall-ledge climb pitched
    over the 0.55 m one (37/40 -> 11/40)."""
    skill_preview_share: float = 0.0
    skill_preview_range: float = 0.1
    """Per-skill training only: the share of modules built up to ``skill_preview_range`` above
    the skill's level, a look at what promotion brings. Also not counted, also off without the
    curriculum."""
    skill_level_floor: dict[str, float] = field(default_factory=dict)
    """Per skill, the lowest its difficulty level goes, at the start, on a resumed checkpoint's
    restore and on demotion (the user, 2026-11-16): StepUp keeps its hurdles and climbs at 0.7 or
    more, so they stay tall. step_up_0.0.2 demoted both to 0 on unclean passes and fell from 15/30
    to 5/20 top-level hurdles in 3.5 h. A floor of 1.0 pins the level, its review share drawing the
    rest of the range (Procedural's ledge from procedural_0.0.39)."""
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
    """Per-skill speed commands (parkour courses): each waypoint asks for ``base_speed`` times its
    module's factor (``default_speed_factor`` on the start and finish pads), within
    ``speed_jitter``. Replaces ``command_speed_range``'s sampling and the modules' speed boosts
    (``command_speed_range`` still turns the speed command on). Empty keeps those."""
    skill_speed_cap: dict[str, float | tuple[float, float]] = field(default_factory=dict)
    """m/s a skill's commands never exceed: obstacles to take slowly stay slow, and only the open,
    fast modules (no cap) keep speeding up. A (level 0, level 1) pair rises with the skill's level
    instead."""
    default_speed_factor: float = 0.6
    start_speed: float | None = None
    """m/s the start pad's waypoint (the course's first, WP 1 in the viewer) asks, exactly, in place of
    the pads' ``base_speed`` times ``default_speed_factor``. The first target is asked at its full
    speed from the spawn (``ParkourEnv._profile_entry_speeds``), so the run starts fast at once (the
    user, 2026-12-12: 5 m/s in RecoveryRoll). None keeps the pad's speed."""
    finish_speed: float | None = None
    """m/s the course's finish (its last waypoint, on the finish pad) asks, exactly, in place of the
    pads' ``base_speed`` times ``default_speed_factor``: the course ends in a sprint (the user,
    2026-12-10: 5 m/s for Procedural and RecoveryRoll, the pad's length unchanged). The speed profile
    speeds up for it over the last module's run-out. None keeps the pads' speed."""
    module_exit_speed: float | None = None
    """m/s each module's exit (its last waypoint, the run-out past its last hazard) asks, exactly, in
    place of the module's own speed: out of every obstacle at a sprint (the user, 2026-12-10: 5 m/s in
    Procedural). The speed profile still slows in time for a slower module after it. Only modules with
    more than one waypoint, so the exit is a stretch of its own (all of Procedural's; the roll's one
    waypoint is its whole module). The skill speed curriculum judges a module on its own stretches only
    (``ParkourEnv._at_speed``). None keeps the module's speed."""
    sprint_jitter: float = 0.0
    """Fraction ``start_speed``, ``module_exit_speed`` and ``finish_speed`` vary by, drawn per waypoint
    each episode, as ``speed_jitter`` varies the modules' (RecoveryRoll's 0.1, 4.5-5.5 m/s about its
    5: the user, 2026-12-12, randomize the target speeds slightly). 0 asks them exactly."""
    course_speed_range: tuple[float, float] | None = None
    """m/s the speed commands are drawn from each episode (``ParkourEnv._course_speed_draw``): one
    speed per module, uniform in the range, the start pad sharing the first module's and the finish
    the last's, then each waypoint within ``course_speed_jitter`` of its module's, kept in the range
    (the user, 2026-12-14: neighbouring targets close, not each on its own). In place of the modules'
    speeds, the pads', ``speed_jitter`` and the sprints (``start_speed``, ``module_exit_speed``,
    ``finish_speed``). Needs ``command_speed_range`` to turn the speed command on. A climb still asks 0
    at the wall (``LedgeActor.holds_speed``). Climb's 2-5 m/s, CatLeap's 3-6. None keeps those."""
    course_speed_jitter: float = 0.1
    """Fraction each waypoint's ``course_speed_range`` command varies by about its module's speed."""
    course_skill_speed_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    """``course_speed_range`` for a skill's modules in its place, by skill (Procedural's recovery roll:
    its run-up must carry it over the pit)."""
    speed_jitter: float = 0.15
    base_speed: float = 2.0
    """m/s a factor-1 module (a run) asks for before any speed level: where each skill's speed level
    starts and its floor (times its factor, at most its cap), and the start and finish pads (times
    ``default_speed_factor``). It was the pace until procedural_0.0.27, a course-wide speed
    curriculum that rose 0.1 m/s when the sprints covered 80% of their commands; once each skill had
    its own speed level it set only the pads and sat at its 2.0 floor (2.05 in 0.0.27), so it went
    (the user, 2026-11-19)."""
    skill_speed_curriculum: bool = False
    """Per-skill training: each skill with a speed factor or cap gets its own speed level, its
    commanded speed, starting at ``base_speed`` times its factor (at most its cap) and moved by
    its module attempts like its level: up
    ``skill_speed_step`` once ``skill_promote_rate`` of a window passed *at speed* (passed,
    covering at least ``skill_speed_covered`` of the commanded speed on the module), down one
    below ``skill_demote_rate``, between ``skill_speed_floor`` and the cap plus
    ``skill_speed_headroom`` (no ceiling for a skill without a cap, such as a run). A skill then
    speeds up only while it keeps passing at speed.
    Saved with the levels as ``"speed:<skill>"``."""
    skill_speed_gap: float = 1.0
    """An attempt is at speed only if the robot also averaged within this many m/s of the
    command over the module: the binding rule for fast commands (above 4 m/s), where 75% would
    let a 7 m/s command run 1.75 m/s ahead of the robot."""
    skill_speed_headroom: float = 1.5
    skill_speed_step: float = 0.25
    skill_speed_covered: float = 0.75
    skill_speed_floor: float = 0.5
    """The lowest any skill's speed level goes. A skill's own floor is higher where it starts
    higher: ``base_speed`` times its factor, at most its cap (the env's ``_speed_floor``;
    stairs up 0.7 m/s, a run 2.0), so failing never slows a skill below where it began.
    procedural_0.0.16's stairs up sank 1.34 -> 0.62 m/s and its climb 1.11 -> 0.75 while their
    levels slipped, every failure counting against the speed too."""
    skill_speed_floors: dict[str, float] = field(default_factory=dict)
    """m/s floors for named skills, over the rule above: obstacles that need momentum. Played on
    single modules at level 0.9 (40 each, 2026-11-11), procedural_0.0.14 passed climbs 4 at 0.6 m/s
    and 13 at 1.1, hurdles 14 at 0.8 and 20 at 2.15, stairs up 33 at 0.7 and 37 at 1.35
    (0.0.16: 8 and 10, 5 and 25, 31 and 33): a slow command, not a lost skill, failed them."""
    skill_speed_promote_rate: float | None = None
    skill_speed_demote_rate: float | None = None
    """The speed levels' own promote and demote rates (shares of a window passed at speed); None
    takes the difficulty levels' (``TerrainCfg.skill_promote_rate`` / ``skill_demote_rate``). At
    those (0.75 / 0.5) every skill settled where ~60% of attempts passed at speed (0.0.14 and
    0.0.16); 0.7 / 0.4 (the user's, 2026-11-11) settles nearer 55% at a higher speed."""
    skill_speed_fixed: dict[str, float] = field(default_factory=dict)
    """Skills whose speed level is held at this many m/s whatever their attempts: the ledge's
    run-up (1.8 m/s, what the Climb teacher trained at), which the curriculum sank to the 0.5 m/s
    floor in procedural_0.0.16 while no whole climb passed."""
    skill_rewards: dict[str, dict[str, Any]] = field(default_factory=dict)
    """``RewardCfg`` overrides while the robot is on a module of that skill (the active waypoint's,
    ``ParkourEnv.reward_cfg``), the rest of ``reward`` as it is: a module distilled from a specialist
    pays what its teacher was paid there (train.py fills them from each ``--distill-from`` run's
    rewards, ``distill.with_taught_rewards``; a task's own entries win). From 2026-12-07: Procedural's
    double wall run and vertical ramp had paid no ``wall_plant_speed``, the plant their teachers only
    learned for 40."""
    skill_speed_max: float = float("inf")
    """The hard ceiling on every speed level, whatever a skill's cap and headroom (the user,
    2026-11-16: 5 m/s). Without one procedural_0.0.23's run level climbed to 17.5 m/s."""
    skill_speed_reach: float = 0.0
    """A module attempt counts for its skill's speed level only if the speed profile's command on it
    reached this share of the module's target (its speed level, jittered); else neither way. The
    profile ramps the command at ``speed_accel`` from the speed the robot entered at, so on a short
    module it may never ask for the level: procedural_0.0.23's runs were asked ~3.7 m/s at a 17.5 m/s
    level and passed "at speed" against the ramp, so the level never stopped climbing."""
    skill_speed_at_plant: dict[str, float] = field(default_factory=dict)
    """Skills whose speed level moves on their run-up alone (``ParkourEnv._at_speed``): an attempt
    is at speed when its first foot on the curve (a vertical ramp's, ``ParkourEnv._curve_plant``)
    lands at this share of the module's target speed or faster, whether the module then passes or
    not. The vertical ramp (2026-12-01): vertical_ramp_0.0.3's robot climbed the curve from stage
    starts but fell on its run-up at 4.5 m/s and stalled low on the curve at 3.0, so promoting on
    passes at speed left its level stuck at whatever it started from."""
    skill_speed_slow_share: float = 0.0
    """Share of a speed-curriculum skill's modules commanded slower (the user, 2026-11-16: to keep
    the skill stable at any speed): uniform between its floor and its level. They count for its
    difficulty level, never for its speed level. Not for ``skill_speed_fixed`` skills."""
    speed_accel: float | None = None
    speed_decel: float | None = None
    """m/s² of the speed profile at waypoint boundaries; None keeps each waypoint's command
    constant up to it. A faster stretch's command rises from the speed it was entered at, as
    sqrt(entry² + 2 * accel * distance along it), and a stretch before a slower one starts
    falling early enough to reach that speed by the waypoint switch (``waypoint_radius`` short of
    the boundary), as sqrt(next² + 2 * decel * distance left): slow into the next module. Before
    a faster module, a module's last ``TerrainSpec.waypoint_exit_flat`` metres (its flat run-out,
    less ``speed_up_recovery``) already speed up towards it: fast out of the module."""
    clean_step_skills: tuple[str, ...] = ()
    """Skills whose module attempts count as at speed only if no foot or shin touched its face (a
    hurdle's or climb's riser, within ``ParkourEnv.STEP_FACE_NEAR``) on the way (the user,
    2026-11-16: a clean step, not a stumble saved after the obstacle): a stumble never speeds the
    skill up, and a skill that stumbles slows down. For the speed level only: step_up_0.0.2 also
    failed such passes for the difficulty level, and both skills were demoted to 0, a 0.20 m
    hurdle touched on 11/20 runs."""
    speed_accel_skills: dict[str, float] = field(default_factory=dict)
    """m/s² the profile ramps up at on these skills' modules instead of ``speed_accel`` (the user,
    2026-11-16): open sprint modules whose target was never reached on the module at 2 m/s².
    procedural_0.0.24's runs, at a 4.15 m/s level, were asked 3.81 m/s on average and 4.73 at
    most. Used rising within such a module and speeding up over the run-out before one; slowing
    down stays at ``speed_decel``."""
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
    joint_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Degrees, by full joint name: the joint ranges this task gives the robot in place of its
    model XML's, set on the compiled model before anything reads them (the targets' clip, the
    joint-limit penalty, the left/right mirror's check). parkour_cfg's shoulders reach straight
    overhead (``tasks.HUMAN_RANGE_JOINTS``), every parkour task's."""
    joint_torque_scale: dict[str, float] = field(default_factory=dict)
    """Multiplies the robot's ``torque_ceiling_scale`` for the actuators whose names end in a key,
    after the gains are set like it (``tasks.HUMAN_TORQUE_SCALE``: the trunk's)."""
    joint_stiffness: dict[str, float] = field(default_factory=dict)
    """Nm/rad, by joint name (``abdomen_y``) or a suffix both sides share (``hip_y``): the passive
    springs this task gives the robot in place of its model XML's (``tasks.HUMAN_JOINT_STIFFNESS``)."""
    nominal_base_height: float = 1.25
    debug_scan_markers: bool = False
    ledge_grip: bool = False
    """Hands that grip a ledge's top (``LedgeActor``): a hand landing on it is pinned there, free
    to turn, until both knees are on the top and the hips past its edge, whatever it carries;
    lifting the arm does not let go (2026-11-01).
    The robot's hands are spheres that can only push; gripping, they can pull and cannot slide."""
    water_physics: bool = True
    """Buoyancy and drag inside the terrain's water volumes (``water_tank``). Courses without
    water never compute them; turning this off is for benchmarking."""

    def replace(self, **kwargs) -> "ParkourEnvCfg":
        return replace(self, **kwargs)
