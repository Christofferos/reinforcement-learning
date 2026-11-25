"""Reward terms and weights.  Set a weight to 0.0 to ablate the term."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardCfg:
    progress: float = 20.0
    """Potential-based shaping: distance closed toward the active waypoint, per second."""
    progress_per_second: bool = True
    """False rewards metres travelled instead of progress rate on every control step."""
    velocity_tracking: float = 0.0
    """Maximum reward for matching the waypoint's commanded planar velocity. Nothing while an
    actor holds the command at 0 (a climb's vertical part): holding still at a ledge's wall paid
    ~1.5 a step against the ratchets' 0.5, and climb_0.0.1 learned to wait there (2026-10-28).
    A zero-command episode, where standing still is the task, still pays it."""
    velocity_tracking_sigma: float = 0.35
    velocity_tracking_sigma_rel: float = 0.0
    """Widens the tracking kernel with the command: its width is the larger of
    ``velocity_tracking_sigma`` and this share of the commanded speed. At a fixed 0.5 m/s width a
    robot 1.1 m/s short of a sprint earned 1% of the term, nearly nothing for speeding up."""
    speed_shortfall: float = 0.0
    """Penalty per m/s that the speed toward the waypoint falls short of the command, every step
    with a command. Linear, so it pulls however far short the robot is; the tracking kernel's
    pull fades with the gap. Faster than the command costs nothing here."""
    """Velocity-error tolerance in m/s for the exponential tracking reward."""
    waypoint_bonus: float = 10.0
    goal_bonus: float = 50.0
    heading: float = 0.3
    """Alignment of the base forward axis with the direction to the waypoint."""
    alive: float = 0.5
    upright: float = 0.5
    base_height: float = 0.0
    base_height_clearance_margin: float = 0.05
    """Safety gap above the robot when lowering its posture target for overhead clearance."""
    base_height_low: float = 0.0
    """Penalty per metre per step that the torso is below its standing height (``nominal_base_height``
    over the ground holding it up, lowered under a ceiling, the ``base_height`` target) beyond
    ``base_height_low_deadband``. Linear and charged every step, so a crouched gait keeps costing:
    procedural_0.0.7 walked flat ground with its torso at 1.15 m and its knees at a median -83
    degrees (the action range allows -87), which the quadratic ``base_height`` charged 0.004 a
    step. Zero under a tunnel or vent roof that asks for the crouch."""
    base_height_low_deadband: float = 0.03
    vertical_progress: float = 0.0
    """Pay per m/s that the torso closes its height gap to standing height over the active
    waypoint (``progress``'s vertical twin, measured against the same target across the step).
    ``base_height`` measures against the ground under the torso, so with a foot on a climb's top
    and the torso still over the floor below it asked for nothing more; procedural_0.0.6-0.0.7
    failed climbs exactly there. The gap counts only beyond ``vertical_progress_deadband``, so
    descents, flat ground and gait bobbing pay nothing. It is the change of one height measure,
    rises and drops alike (a potential), so any stumble, crouch or jump and its recovery nets
    zero, and an ending repays the drops it charged and the robot did not climb back, so a fall
    costs nothing extra here (the gap a higher waypoint opens is never charged, so a failed climb
    is not paid as if it had climbed). Paying
    rises only with a foot down made it one-sided: replaying procedural_0.0.7 it then netted -9
    to -17 per module, charging every landing of a running stride; without the repayment a fall
    cost a second ~-50 on top of ``fall_penalty``, making an attempt dearer than a stall. Not
    clipped, which would break the balance."""
    vertical_progress_deadband: float = 0.15
    """Metres of gap ignored: procedural_0.0.7's gait rode 0.10 m below standing height on flat
    ground; a 0.35 m climb leaves 0.3 m, a 0.2 m stair step about 0.15 m."""
    ledge_ratchet: float = 0.0
    """Penalty per step and per ratchet, while the active waypoint is an on-top one (a ledge's
    top), for each of two that did not beat its best (the env's ``_ratchet_step``): the lower
    body's height, until it is ``RATCHET_HEIGHT_GOAL`` over the top, and the whole body's planar
    distance to the waypoint, until within ``RATCHET_DISTANCE_GOAL``. APEX's two ratchets (Wang
    et al., IROS 2026, arXiv 2602.11143: lower-body height and centre of mass past the edge),
    with which a G1 learned to climb 0.8 m with its arms and no demonstrations: a velocity reward
    left it stuck at the edge, paying each step's progress let it oscillate there, and one
    ratchet on the torso would pass stretching or hopping against the wall while the legs never
    rose. Rising or closing in pays nothing here, which ``vertical_progress`` and ``progress``
    already do; standing at the wall costs both."""
    ledge_best: float = 0.0
    """Pay per metre a ratchet's new best gains (the env's ``_ratchet_step``): the lower body's
    height up to ``RATCHET_HEIGHT_GOAL`` over the top, the centre of mass's distance from the
    wall's foot (``RATCHET_DISTANCE_FROM``) to ``RATCHET_DISTANCE_GOAL``. Only beating the best
    pays, so the most an episode earns is the climb itself (~1.5 m from the wall's foot), a
    rise slipped back from and climbed again is paid once, and nothing is charged for sinking
    or waiting. ``ledge_ratchet``'s positive twin, for partial climbs: at its -0.25 per ratchet
    and step climb_0.0.3 earned -0.5 almost every step at the wall (its ratchets seldom beat a
    best), with nothing for a push that slipped back, and let go or toppled off the ledge. A
    stage start's best is its own pose, so each pays only for getting past where it began."""
    ledge_knee: bool = False
    """Give ``ledge_ratchet`` and ``ledge_best`` a third ratchet (the env's ``_knee_up``): the
    higher knee near the wall, its rise from 0.35 m under the top to it, then how far past the edge
    it gets, to 0.25 m, paid per metre of new best and charged at the wall while it does not rise
    (the user, 2026-11-05). From a knee on the top climb_0.0.12 climbed 93-100% of the time, and
    from a run-up or takeoff never: the hips ratchet paid the hop, nothing paid the knee drive."""
    stage_pose: float = 0.0
    """Pay per stage pose (``climb_starts.CLIMB_STAGES``) a new best ``pose score`` gains (the
    env's ``_pose_step``), at the wall while the active waypoint is a ledge's top: the stages
    reached so far, in climb order, plus how close hands, pelvis, knees, feet and chest are, relative
    to the ledge, to the next stage's (either side). Only beating the best pays, so the most an
    episode earns is the six stages, and holding or rocking about a pose earns nothing after its
    first time. Kept under ``ledge_best`` (about 10 per stage against ~150 for a whole climb), so
    getting higher and over the edge always pays more than looking like the next pose, and a
    better route than the poses' is not charged."""
    stage_pose_two_sided: bool = False
    """Pay ``stage_pose`` for every change in the pose score, rises and falls alike (a potential,
    as ``vertical_progress`` is for height), and repay at an ending its falls from the best not
    made good: closing on the next pose pays each step, drawing back costs as much, and rocking
    about a pose nets zero, while an episode still earns, in all, its best score less where it
    began. climb_0.0.6 got nothing for a push short of a new best, so it held its start pose
    until the stall."""
    ledge_forfeit: bool = False
    """Make an ending short of a ledge's top waypoint (a fall, a stall, a touch timeout; any
    ending while it is the active waypoint) cost what waiting out the stall would: the fall
    penalty, a stall's too, and ``ledge_ratchet`` for each step left on the stall clock times
    each ratchet short of its goal. Waiting and quitting then cost the same, and only progress,
    which the ratchets do not charge, costs less. climb_0.0.3 was charged at the wall and toppled
    off to end it; climb_0.0.6, with nothing charged and a stall free, held still until the stall:
    waiting earned -26 to +15 an episode, falling -14 to -121, and no attempt ever passed."""
    mantle_climb_only: bool = False
    """While mantling (``LedgeActor.mantling``: at the wall, the lower body not yet over the
    edge), keep only ``MANTLE_TERMS``: the climb's progress and the costs of falling and
    hitting; living, posture, gait and effort earn and cost nothing. climb_0.0.4 let go at the
    wall and stood there facing the waypoint until the stall at +0.16-0.22 a step (alive,
    upright and heading +0.49 against costs it learned to keep low); climb_0.0.3, charged ~1-2
    a step there, toppled off the ledge on purpose. Replayed, both now end below zero (waiting
    -40 to 0, falling -25 to -45), and only climbing pays."""
    ledge_survival: bool = True
    """Whether ``alive``, ``upright`` and ``heading`` pay on a ledge module (an actor's
    ``relaxes_posture``): False pays them nothing there, so standing about near a ledge is not
    worth anything (climb_0.0.4)."""
    vertical_refund_on_stall: bool = True
    """Whether a stall, like a fall, repays ``vertical_progress``'s drops not climbed back (and a
    two-sided ``stage_pose``'s falls from its best). False charges them: climb_0.0.3 let go of the
    ledge, knelt at the wall's foot until the stall and lost nothing for the height."""
    ledge_milestone: float = 0.0
    """One-off bonus when the lower body's centre of mass first passes a ledge's edge above its
    top (``LedgeActor.over_edge``): the climb proper is done, standing up is the next phase.
    APEX ends its climb-up prone and stands up as a separate skill; the top waypoint alone asks
    for both at once, so early on it was almost never paid."""
    ledge_grip_spread: float = 0.0
    """One-off bonus on the step a climb's hands first both grip a ledge (``LedgeActor.caught_now``)
    before its jump pose, for how far apart they are (the env's ``_grip_spread``): all of it at the
    jump pose's spread on that ledge (0.48 m, from 1.45 m 0.70 m), nothing 0.3 m narrower or wider,
    linear between. The hands stay where they land, and a knee driven up between them needs room:
    climb_0.0.19 caught tall ledges 0.33-0.38 m apart, its legs on a gripping arm in most climbs;
    climb_0.0.20, paid in full for any spread past the pose's, caught 1.55 m tops 0.8-1.2 m apart
    and stalled on straight arms (the user, 2026-11-09/10)."""
    ledge_reach: float = 0.0
    """Pay per metre the hands close on a leap's lip on its approach (the env's ``_hand_reach``):
    from ``ParkourEnv.REACH_FROM`` before the take-off edge until both hands grip, each hand's
    distance (at most ``REACH_CAP``) to a point on the top just past the face, as wide as the
    hang's; a gripping hand counts from where it is pinned, so a grip far back on the top leaves
    the rest unpaid. A potential, so drawing the hands back or down costs
    what reaching pays, and an episode earns in all how much nearer they end than they began.
    cat_leap_0.0.2 started its flight with the hands 0.34 m over the top and 0.12 m short of the
    face, dropped them below the top within 4 steps and in 8 h never caught (the pose score paid
    ~0.3 an episode); nothing else paid the arms before a catch."""
    ledge_arms: float = 0.0
    """Pay per radian the arm joints close on a leap's ``StageSet.reach_joints`` arms pose's (the env's
    ``_joint_reach``; the cat leap's flight: overhead and forward), root mean square over the
    shoulders and elbows, in ``ledge_reach``'s window (the run-up's last metre to the catch). A
    potential like ``ledge_reach``: dropping the arms costs what raising them paid. cat_leap_0.0.3,
    with ``ledge_reach`` alone, dropped its hands from 0.16 m over the top to its height in three
    steps from the take-off and never caught from there (2026-11-14)."""
    ledge_legs: float = 0.0
    """``ledge_arms`` for the legs (hips and knees), drawn to the ``StageSet.reach_joints`` legs
    pose's (the cat leap's reach: knees tucked up so the feet meet the face) from the take-off
    edge, after the drive foot's push, until the catch. cat_leap_0.0.4 met the wall with its knees
    ~3 deg bent, bounced 0.4 m off it, caught and stalled in a straight-legged dead hang; from the
    tucked flight start it kicked off the face and climbed 94% (2026-11-14)."""
    motion_tracking: float = 0.0
    """Pay per step for following a recorded move after a start from one of its states (the env's
    ``_motion_tracking``): ``exp(-(rms / motion_tracking_sigma)^2)`` of the joints' root-mean-square
    distance (rad) from the move's own at as many steps after that state, interpolated between its
    recorded states (``ClimbState.step``), until its last state; nothing on any other start. The
    wall run's last stride (2026-11-24): wall_run_0.0.15 passed 16/16 from the push's states from
    step 13 on and 0/16 from step 12 and before for 6 h, lifting the stance foot instead of
    stomping, though the dense rewards already paid the recorded push ~+34 against its ~-33 over 25
    steps: ``stage_pose`` scores closing on the next stage's fixed pose, never the stomp's timing."""
    motion_tracking_sigma: float = 0.3
    """Radians of ``motion_tracking``'s joint distance where it pays 1/e of its weight."""
    head_contact: float = 0.0
    """Penalty per step that the head (``RobotSpec.head_geoms``) touches terrain. APEX charges head
    contact force from 0 N; with ``feet_stumble`` off at a ledge nothing else would."""
    body_impact: float = 0.0
    """Penalty per body weight of contact force above ``body_impact_threshold`` body weights, summed
    over the robot's bodies other than the feet. APEX charges forces above 500 N on a ~35 kg G1
    (~1.5 body weights); ANYmal Parkour found an impact limit essential (without it, it jumped
    down). The feet are left out: a run's landings reach 2-3 body weights."""
    body_impact_threshold: float = 1.5
    foot_wall_impact: float = 0.0
    """Penalty per body weight of a foot's contact force on a face (a wall's riser, the env's
    ``FACE_NORMAL_Z``) above ``foot_wall_impact_threshold``, summed over the feet: ``body_impact``
    leaves the feet out for the run's landings, and cat_leap_0.0.3 met the wall feet first at up to
    8 body weights, the friction (1.0) turning the 2.6 m/s impact straight into ~3.5 m/s up, and
    from a take-off with straight legs bounced 0.4 m back off it (2026-11-14)."""
    foot_wall_impact_threshold: float = 3.0
    ledge_wall_push: float = 0.0
    """Pay per metre of a ledge climb's new best height (``ledge_best``'s height ratchet) gained
    while both hands grip and a foot is braced on the face (the env's ``_wall_push``: pressing it
    now or a few steps ago), on top of ``ledge_best``: the legs pushing up the wall, as the
    cat leap's pull and transition do. Only new height pays, so standing on the face does not.
    cat_leap_0.0.4 caught from a run-up every time and stalled in a straight-legged dead hang, the
    feet on the face with 0.1 body weights (2026-11-14)."""
    ledge_push_power: float = 0.0
    """Pay per metre of the legs' push off a ledge's face (the env's ``_push_work``): while a foot
    presses the face and the robot rises, until its lower body is over the edge, that leg's
    extension work (``RobotSpec.push_actuators``' positive power while extending), in metres of
    the robot's own weight lifted, at most ``PUSH_WORK_CAP`` an episode. Pays the push itself,
    gripping or not, where ``ledge_wall_push`` pays height gained near any light touch of the
    face (the user, 2026-11-15)."""
    ledge_knee_reach: float = 0.0
    """Pay per metre the nearer knee closes on a point on a leap's face (the env's ``_knee_reach``:
    where ``cat_reach``'s knees are, 0.12 m before it and 0.38 m under the top) in the air, from
    the last foot contact on the ground within ``KNEE_REACH_FROM`` of the take-off edge to the
    catch. A potential like ``ledge_reach``: an episode earns how much nearer the knee ends than at
    the drive foot's push, so a knee driven up toward the wall pays and a dangling one does not
    (the user, 2026-11-15)."""
    step_face_touch: float = 0.0
    """Penalty once each time a foot or shin starts touching a hurdle's or climb's face (the env's
    ``_step_face_touch``): a stumble at the step, however it is saved afterwards. ``feet_stumble``
    charges each step of contact on any face, ~1 a stumble at its -1, against 10 a waypoint."""
    ceiling_clearance: float = 0.0
    """Penalty per metre per step that the robot's top is above the lowest ceiling the upward
    rays see, less ``base_height_clearance_margin``. Zero without a ceiling. Linear, so it keeps
    pulling the robot down all the way, where the quadratic ``base_height`` target charged only
    0.072 per step for standing 0.38 m too tall under a d=1 tunnel bar."""
    ceiling_contact: float = 0.0
    """Penalty per step that any part of the robot touches a ceiling. ``ceiling_clearance``
    cannot charge for scraping under one: pressed against the roof, the robot's top is level
    with it. procedural_0.0.5 shoved under every d = 0.9 tunnel roof with its torso and arms,
    wedged at the front edge on 3 of 12 and pitched over past the end on 6."""
    lateral_velocity: float = -0.1
    angular_velocity: float = -0.02
    action_rate: float = -0.05
    ctrl_cost: float = -0.1
    energy: float = 0.0
    joint_limit: float = -0.1
    fall_penalty: float = -10.0
    clip_progress: float = 3.0
    """Upper bound on the raw progress rate (m/s) before weighting."""
    feet_air_time: float = 0.0
    """Biped single-stance reward: the shorter of the two feet's current swing/stance
    durations while exactly one foot is on the ground, capped at ``feet_air_time_threshold``.
    Only paid when a non-zero speed is commanded."""
    feet_air_time_threshold: float = 0.4
    feet_air_time_flight_speed: float = float("inf")
    """From this commanded speed (m/s) a flight phase, both feet off the ground, counts as well:
    a run's stride has one, and paying only single stance favoured walking."""
    feet_step_ahead: float = 0.0
    """Touchdown reward for alternating steps: paid when a foot lands and the other foot was
    the last to land, scaled by how far ahead it lands relative to the stance foot along the
    direction to the active waypoint, saturating at ``feet_step_ahead_margin`` and negative
    when it lands behind. A skip (same foot always leading) nets zero per stride whichever way
    the torso faces; a repeated hop on one foot earns nothing. Only paid when a non-zero speed
    is commanded."""
    feet_step_ahead_margin: float = 0.15
    feet_step_ahead_margin_time: float = 0.0
    """Seconds of the commanded speed the step-ahead saturation also allows: the margin is the
    larger of ``feet_step_ahead_margin`` and this times the command, so a sprint's longer steps
    keep paying (0.15 s: 0.3 m at 2 m/s, 0.75 m at 5 m/s, where steps are ~1 m)."""
    feet_step_symmetry: float = 0.0
    """Penalty per metre of difference between consecutive left and right step lengths (along
    the direction to the waypoint), paid at each alternating touchdown. A gallop or limp, where
    one foot lands far ahead and the other only catches up, pays on every step; an even walk or
    run pays almost nothing. Unlike ``feet_step_ahead`` it never saturates, so it keeps a
    gradient toward even steps. Only paid when a non-zero speed is commanded."""
    feet_slide: float = 0.0
    """Penalty on the planar speed of feet that are in contact with the ground."""
    feet_stumble: float = 0.0
    """Penalty per control step on which a foot or shin presses on a near-vertical terrain face,
    such as the side of a rubble block or a stair riser: the immediate cost of a trip, which
    otherwise only shows up later as a fall. Zero on flat ground and gentle slopes."""
    feet_edge: float = 0.0
    """Penalty per foot per control step standing within ``feet_edge_margin`` of a drop deeper
    than ``feet_edge_drop``: the edge of a block top, a stair nose, a gap or a stepping stone.
    A sphere foot there rolls off. Extreme Parkour's clearance term (Cheng et al. 2023), with
    the edges found by sampling the ground around the foot instead of a precomputed mask."""
    feet_edge_margin: float = 0.05
    feet_edge_drop: float = 0.05
    feet_clearance: float = 0.0
    """Swing-foot lift, paid only with an obstacle ahead: while the ground scan shows terrain at
    least ``feet_clearance_min_obstacle`` above the floor the robot stands on, within
    ``feet_clearance_window`` m ahead (and 0.2 m to either side), each foot in the air earns its
    height above that floor as a share of the obstacle plus ``feet_clearance_margin``, at most
    1. Nothing on flat ground, for a planted foot, or without forward motion, so it never pays
    for high-stepping in general or for lifting a foot in place in front of a hurdle.
    procedural_0.0.2-0.0.4 stalled at hurdles and climbs of 0.24, 0.30 and 0.33 m."""
    feet_clearance_min_obstacle: float = 0.1
    feet_clearance_margin: float = 0.05
    feet_clearance_window: tuple[float, float] = (-0.2, 0.6)
    gate_on_support: bool = True
    """Pay ``progress`` and ``velocity_tracking`` only while the base is in a healthy pose
    (height and tilt inside the termination band), so a slow fall earns nothing."""


MANTLE_TERMS = frozenset({
    "progress", "vertical_progress", "ledge_best", "stage_pose", "ledge_ratchet", "ledge_milestone",
    "ledge_grip_spread", "ledge_reach", "ledge_arms", "ledge_legs", "ledge_wall_push", "ledge_push_power", "ledge_knee_reach", "waypoint_bonus", "goal_bonus", "fall_penalty",
    "body_impact", "foot_wall_impact", "head_contact", "joint_limit",
})
"""What still counts while mantling under ``mantle_climb_only``: the climb's progress and the
costs of falling, hitting and straining a joint."""


def terms(
    cfg: RewardCfg,
    *,
    dt: float,
    progress: float,
    heading_alignment: float,
    upright: float,
    height_error: float,
    lateral_speed: float,
    ang_vel: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    torque_power: float,
    joint_limit_violation: float,
    waypoints_reached: int,
    reached_goal: bool,
    fell: bool,
    target_speed: float | None = None,
    speed_held: bool = False,
    velocity_error_squared: float = 0.0,
    feet_air_time: float = 0.0,
    feet_step_ahead: float = 0.0,
    feet_step_asymmetry: float = 0.0,
    feet_slide_speed: float = 0.0,
    stumbling: bool = False,
    feet_at_edge: int = 0,
    feet_clearance: float = 0.0,
    ceiling_overlap: float = 0.0,
    ceiling_touch: bool = False,
    supported: bool = True,
    speed_toward: float = 0.0,
    height_deficit: float = 0.0,
    vertical_rate: float = 0.0,
    ledge_stuck: int = 0,
    ledge_gain: float = 0.0,
    mantling: bool = False,
    climbing: bool = False,
    pose_gain: float = 0.0,
    ledge_milestone: bool = False,
    grip_spread: float = 0.0,
    hand_reach: float = 0.0,
    arm_reach: float = 0.0,
    leg_reach: float = 0.0,
    tracking: float = 0.0,
    head_touch: bool = False,
    impact_excess: float = 0.0,
    foot_wall_excess: float = 0.0,
    wall_push: float = 0.0,
    push_work: float = 0.0,
    knee_reach: float = 0.0,
    step_touch: float = 0.0,
) -> dict[str, float]:
    progress_limit = cfg.clip_progress if target_speed is None else min(cfg.clip_progress, target_speed)
    progress_rate = float(np.clip(progress / dt, -progress_limit, progress_limit))
    gate = 1.0 if (supported or not cfg.gate_on_support) else 0.0
    moving = target_speed is None or target_speed > 0.1
    out = {
        "progress": gate * cfg.progress * progress_rate * (1.0 if cfg.progress_per_second else dt),
        "velocity_tracking": gate * cfg.velocity_tracking * float(
            np.exp(-velocity_error_squared / max(
                cfg.velocity_tracking_sigma, cfg.velocity_tracking_sigma_rel * (target_speed or 0.0)) ** 2)
        ) if target_speed is not None and not speed_held else 0.0,
        "feet_air_time": cfg.feet_air_time * min(feet_air_time, cfg.feet_air_time_threshold)
        if moving else 0.0,
        "feet_step_ahead": cfg.feet_step_ahead * feet_step_ahead if moving else 0.0,
        "feet_step_symmetry": cfg.feet_step_symmetry * feet_step_asymmetry if moving else 0.0,
        "feet_slide": cfg.feet_slide * feet_slide_speed,
        "feet_stumble": cfg.feet_stumble * float(stumbling),
        "feet_edge": cfg.feet_edge * feet_at_edge,
        "feet_clearance": cfg.feet_clearance * feet_clearance if moving else 0.0,
        "ceiling_clearance": cfg.ceiling_clearance * ceiling_overlap,
        "ceiling_contact": cfg.ceiling_contact * float(ceiling_touch),
        "waypoint_bonus": cfg.waypoint_bonus * waypoints_reached,
        "goal_bonus": cfg.goal_bonus * float(reached_goal),
        "heading": cfg.heading * heading_alignment,
        "alive": cfg.alive,
        "upright": cfg.upright * upright,
        "base_height": cfg.base_height * -(height_error**2),
        "speed_shortfall": cfg.speed_shortfall * -max(0.0, target_speed - speed_toward)
        if target_speed is not None and moving else 0.0,
        "base_height_low": cfg.base_height_low * -max(0.0, height_deficit - cfg.base_height_low_deadband),
        "vertical_progress": cfg.vertical_progress * vertical_rate,
        "ledge_ratchet": cfg.ledge_ratchet * float(ledge_stuck),
        "ledge_best": cfg.ledge_best * ledge_gain,
        "stage_pose": cfg.stage_pose * pose_gain,
        "ledge_milestone": cfg.ledge_milestone * float(ledge_milestone),
        "ledge_grip_spread": cfg.ledge_grip_spread * grip_spread,
        "ledge_reach": cfg.ledge_reach * hand_reach,
        "ledge_arms": cfg.ledge_arms * arm_reach,
        "ledge_legs": cfg.ledge_legs * leg_reach,
        "motion_tracking": cfg.motion_tracking * tracking,
        "head_contact": cfg.head_contact * float(head_touch),
        "body_impact": cfg.body_impact * impact_excess,
        "foot_wall_impact": cfg.foot_wall_impact * foot_wall_excess,
        "ledge_wall_push": cfg.ledge_wall_push * wall_push,
        "ledge_push_power": cfg.ledge_push_power * push_work,
        "ledge_knee_reach": cfg.ledge_knee_reach * knee_reach,
        "step_face_touch": cfg.step_face_touch * step_touch,
        "lateral_velocity": cfg.lateral_velocity * abs(lateral_speed),
        "angular_velocity": cfg.angular_velocity * float(np.sum(np.square(ang_vel[:2]))),
        "action_rate": cfg.action_rate * float(np.sum(np.square(action - prev_action))),
        "ctrl_cost": cfg.ctrl_cost * float(np.sum(np.square(action))),
        "energy": cfg.energy * torque_power,
        "joint_limit": cfg.joint_limit * joint_limit_violation,
        "fall_penalty": cfg.fall_penalty * float(fell),
    }
    if climbing and not cfg.ledge_survival:
        out.update(alive=0.0, upright=0.0, heading=0.0)
    if mantling and cfg.mantle_climb_only:
        out = {k: (v if k in MANTLE_TERMS else 0.0) for k, v in out.items()}
    return {k: v for k, v in out.items() if v != 0.0 or k in ("progress", "alive")}
