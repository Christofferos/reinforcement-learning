"""Termination terms."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TerminationCfg:
    bad_height: bool = True
    """Root height relative to the terrain below drops under the healthy lower bound.

    Only the lower bound is checked: a large height above terrain means the robot is
    airborne over a gap, which is legitimate, and actually falling into a pit is
    already caught by ``fell_off_course`` (which uses absolute z).
    """
    bad_height_scale: float = 1.0
    """Multiplier on the healthy lower bound; values below 1 tolerate deeper crouches
    and stumble-recoveries before terminating (used by the play script)."""
    ceiling_bad_height_scale: float | None = None
    """Replaces ``bad_height_scale`` while the upward rays see a ceiling, and for
    ``ceiling_relief_steps`` after, so the robot may crouch low under a tunnel bar and stand
    back up. It also sets the support gate on the progress reward. None keeps one scale."""
    ceiling_relief_steps: int = 60
    """Steps (0.9 s) the relaxed floor lasts after the upward rays last saw a ceiling. At 30,
    procedural_0.0.5 fell at d = 0.9 tunnel exits 50 steps after (30 plus the 20-step grace),
    still rising from its crouch: the rays reach 0.4 m ahead, so they clear the roof first."""
    crawl_ceiling_clearance: float = 1.22
    """A ceiling at most this high above the floor (an air vent's 1.2 m or lower, not a
    tunnel's 1.25 m or more) allows a crawl: ``crawl_bad_height_scale`` and ``crawl_orientation_limit`` apply
    while the upward rays see it and for ``ceiling_relief_steps`` after, so the robot can
    stand back up."""
    crawl_bad_height_scale: float | None = None
    """Replaces the height scale under a crawl-height ceiling; None leaves the ceiling one."""
    crawl_orientation_limit: float | None = None
    """Replaces ``orientation_limit`` under a crawl-height ceiling (on hands and knees the torso
    is about horizontal, upright 0); None leaves it."""
    climb_bad_height_scale: float | None = None
    """Replaces the height scale while on a ledge module (an actor's ``relaxes_posture``), not
    after it: mid-mantle the hips cross the edge 0.17-0.21 m above the top with the legs still
    hanging, and the terrain below the root turns from the floor to the top. climb_0.0.2's
    plant, press, support and leg_up starts all ended there at a crawl's 0.24 m. None keeps
    the crawl scale on a ledge too."""
    bad_orientation: bool = True
    recovery_grace_steps: int = 0
    """Consecutive unhealthy steps tolerated before a height or tilt termination."""
    climb_tilt_grace: dict[str, float] = field(default_factory=dict)
    """Per module, seconds tipped past the tilt limit tolerated before a tilt ending while climbing it
    (an actor's ``relaxes_posture``: a ledge's wall and top), in place of ``recovery_grace_steps``
    (the user, 2026-12-17): time to finish the flip or right itself. At speed procedural_0.0.38 went
    over its pinned hands on the vertical ramp's lip and the cat leap's (7/40 and 11/40 of their
    noise-free runs ended so, after 0.3 s); the ledge's with them."""
    orientation_limit: float = 0.4
    """Terminate when the base z-axis tilts more than acos(limit) from vertical."""
    out_of_bounds: bool = True
    lateral_limit: float = 8.0
    backward_limit: float = 4.0
    fell_off_course: bool = True
    pit_margin: float = 1.0
    """Terminate once the root drops this far below the lowest waypoint."""
    stall: bool = True
    stall_steps: int = 250
    stall_distance: float = 0.5
    """Terminate if the robot has not closed this much distance in ``stall_steps``."""
    ledge_touch_steps: int | None = None
    """A stall once this many steps pass at a ledge's wall, the lower body below its edge, with no
    hand or forearm on its top (``LedgeActor.terminates``); None never."""
    get_up: bool = False
    """A height or tilt ending becomes a fall to get up from (2026-12-03, the user): the episode
    goes on with those two rules off until the robot has stood ``get_up_hold`` s, while getting up
    is all that pays (as on the catastrophic-fall specialist's pad: ``mantle_climb_only``'s terms,
    ``get_up_time``) and the CatastrophicFall teacher labels it (``ParkourEnv._teacher_skill``).
    The stall, off-course and bounds rules still end it, the stall clock started afresh at the
    fall: no get-up within ``stall_steps`` ends the episode. Not where lying low is part of the
    move or getting up cannot work (``ParkourEnv._may_get_up``): there the fall ends it as before."""
    get_up_exempt_skills: tuple[str, ...] = ()
    """Modules (by the active waypoint's) where a fall still ends the episode: under a roof, on a
    climb, over a pit."""
    get_up_tilt_only_skills: tuple[str, ...] = ()
    """Modules where a tilt ending (``bad_orientation``, past ``recovery_grace_steps``) is a fall to get
    up from even in ``get_up_exempt_skills`` or under a roof, while a height ending still ends the
    episode (the user, 2026-12-16): in a tunnel the crouch under the bar is low on purpose, a torso
    tipped past the (crawl-relaxed) tilt limit is a fall, also when it is low too (``ParkourEnv.step``
    passes a height ending with the torso tipped past the limit on as a tilt)."""
    get_up_pit_depth: float = 0.3
    """Metres below the floor of the waypoints either side under which the robot is in a pit,
    where a fall still ends the episode (``fell_off_course`` waits for ``pit_margin``)."""
    get_up_stall_steps: int | None = None
    """``stall_steps`` while down after a fall (``get_up``); None keeps ``stall_steps``. Getting up in
    place closes no distance, so the stall clock is the time it has to get up: catastrophic_fall_0.0.2
    took 3-4 s from its back or side on the pad, and ``get_up_hold`` more to count as standing."""
    get_up_hold: float = 0.5
    """Seconds standing (``GetUpActor.standing_on``) that end a get-up: the course's own rules and
    rewards and the student's own moves take over again."""
    climb_stall_steps: int | None = None
    """A stall once this many steps pass at a ledge's wall, its top the active waypoint, without
    a new best height of the lower body (``ledge_ratchet``'s, short of its goal) or a new best
    pose score (``stage_pose``'s, closer to the next stage pose); None never."""


def check(
    cfg: TerminationCfg,
    *,
    height_above_terrain: float,
    healthy_height_range: tuple[float, float],
    upright: float,
    position: tuple[float, float, float],
    min_course_z: float,
    stall_counter: int,
    bad_height_steps: int = 1,
    bad_orientation_steps: int = 1,
    height_floor: float | None = None,
    orientation_limit: float | None = None,
    stall_steps: int | None = None,
    orientation_grace_steps: int | None = None,
) -> tuple[bool, str]:
    """``height_floor`` overrides the lowest healthy height (the environment's, relaxed under
    a ceiling); by default it is ``healthy_height_range[0] * bad_height_scale``.
    ``orientation_limit`` likewise overrides ``cfg.orientation_limit`` (relaxed for a crawl),
    ``stall_steps`` ``cfg.stall_steps`` (``get_up_stall_steps`` while down) and
    ``orientation_grace_steps`` ``recovery_grace_steps`` for the tilt (``climb_tilt_grace``)."""
    if orientation_grace_steps is None:
        orientation_grace_steps = cfg.recovery_grace_steps
    if stall_steps is None:
        stall_steps = cfg.stall_steps
    if orientation_limit is None:
        orientation_limit = cfg.orientation_limit
    if height_floor is None:
        height_floor = healthy_height_range[0] * cfg.bad_height_scale
    if (
        cfg.bad_height
        and height_above_terrain < height_floor
        and bad_height_steps > cfg.recovery_grace_steps
    ):
        return True, "bad_height"
    if (cfg.bad_orientation and upright < orientation_limit
            and bad_orientation_steps > orientation_grace_steps):
        return True, "bad_orientation"
    if cfg.out_of_bounds and (
        abs(position[1]) > cfg.lateral_limit or position[0] < -cfg.backward_limit
    ):
        return True, "out_of_bounds"
    if cfg.fell_off_course and position[2] < min_course_z - cfg.pit_margin:
        return True, "fell_off_course"
    if cfg.stall and stall_counter >= stall_steps:
        return True, "stall"
    return False, ""
