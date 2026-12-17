"""Mid-climb start states: robot states saved during training climbs, to start later episodes from.

A climb's hard part, from the arms on the top to the body over the edge, comes after the approach
every episode starts with, so it is reached rarely; Perceptive Humanoid Parkour (RSS 2026) found
its high-wall expert "fails to converge" without starts sampled where failures happen, and the
Attention-based Contacts work (2026) starts near a move's end and widens backward. Each training
environment keeps its own buffer: when a climb first puts an arm or knee on a ledge's top, or the
lower body over its edge, the robot's state is saved relative to that ledge (its riser, centre
line and top), and marked passed if the climb then reaches the top waypoint. A later episode may
start from one saved on a ledge of about the same height, failed climbs drawn more often.

Those only reach stages the robot already finds on its own, so the Climb task also starts climbs
from hand-set poses (``CLIMB_STAGES``, made by ``scripts/make_climb_keyframes.py``), all of them
from the start, most often the one nearest the top that does not pass yet (``ClimbStages``): a
reverse curriculum, as the Attention-based Contacts work widens its starts backward from a move's
end, without its gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .get_up_poses import GET_UP_POSES
from .recovery_roll_poses import RECOVERY_ROLL_POSES
from .run_poses import RUN_POSES as _RUN_POSES
from .start_poses import START_POSES as _START_POSES
from .vertical_ramp_poses import VERTICAL_RAMP_POSES


@dataclass
class ClimbState:
    rise: float | None
    """The ledge's height above the floor before it; None for a pose that fits any ledge."""
    offset: np.ndarray
    """Root position minus (riser x, ledge centre y, top z)."""
    qpos: np.ndarray
    """The robot's root orientation (4) and joint angles, in the env's robot qpos order."""
    qvel: np.ndarray
    """The robot's root (6) and joint velocities."""
    event: str
    """What saved it: ``"arm"`` or ``"knee"`` on the top, or ``"over"`` the edge."""
    failed: bool = True
    """Until its climb reaches the top waypoint."""
    over_pit: bool = False
    """Saved over the open pit of a climb started there (``OVER_PIT``), so started from again
    over it. climb_0.0.7 replayed hang states with the floor back: the hips sank up to 15 cm into
    it, 150-550 body weights every step until the stall, -70k to -250k body_impact an episode."""
    pit: float | None = None
    """Metres of pit after the obstacle's face it was saved over (the wall run's arrivals), or None:
    ``ClimbStarts.sample`` then draws it only for a pit within ``pit_tolerance`` of that."""
    step: int | None = None
    """A recorded move's control steps from its start to this state, None where not recorded: what
    ``motion_tracking`` times the move's later states by, after a start from this one."""
    turn: float | None = None
    """A reference clip's state's head angle (``keyframe_clip.head_angle``) unwrapped along the clip
    from its first pose, None elsewhere: what a roll started here has turned already
    (``RollActor.turn``); the shoulder's stretch is past head-down, which the angle alone wraps to
    below 0 (2026-12-09)."""


class ClimbStarts:
    """A bounded buffer of ``ClimbState`` s, sampled for a ledge of about the same height."""

    def __init__(self, capacity: int = 256, failure_weight: float = 3.0, rise_tolerance: float = 0.02,
                 pit_tolerance: float = 0.15):
        self.states: deque[ClimbState] = deque(maxlen=capacity)
        self.failure_weight = failure_weight
        """How much more often a failed climb's state is drawn than a passed one's."""
        self.rise_tolerance = rise_tolerance
        """Metres a saved ledge's height may differ from the new one's: the state is placed
        against the top, so the feet start up to this far off the floor."""
        self.pit_tolerance = pit_tolerance
        """Metres a saved state's pit may differ from the new one's: a wall run's pit varies ~0.1 m
        within a level, its plant sits by the pit's start and its landing moves with the far edge."""

    def __len__(self) -> int:
        return len(self.states)

    def add(self, state: ClimbState) -> ClimbState:
        self.states.append(state)
        return state

    def sample(self, rng: np.random.Generator, rise: float, pit: float | None = None) -> ClimbState | None:
        """A state saved on a ledge within ``rise_tolerance`` of ``rise`` (and a pit within
        ``pit_tolerance`` of ``pit``, for one saved over a pit), or None if there is none."""
        matches = [s for s in self.states if abs(s.rise - rise) <= self.rise_tolerance and (
            s.pit is None or pit is None or abs(s.pit - pit) <= self.pit_tolerance)]
        if not matches:
            return None
        weights = np.array([self.failure_weight if s.failed else 1.0 for s in matches])
        return matches[int(rng.choice(len(matches), p=weights / weights.sum()))]


def _stage(offset, qpos, rise: float | None = None, qvel=None) -> ClimbState:
    qvel = np.zeros(6 + len(qpos) - 4) if qvel is None else np.array(qvel)
    return ClimbState(rise=rise, offset=np.array(offset), qpos=np.array(qpos), qvel=qvel, event="stage")


CLIMB_STAGES: dict[str, tuple[ClimbState, ...]] = {
    # The last stage first, each one pose or one per ledge height (``stage_pose``). Made by
    # scripts/make_climb_keyframes.py, relative to the riser, the centre line and the top, at rest.
    # From the floor up they follow a mantle (2026-10-29): crouch at the wall's foot, in mid-air
    # reaching onto the top (press), still in the air leaning in over it with a knee drawn up
    # (jump), a knee up on the top, push up over it, kneel, squat, stand (squat after frame 6 of
    # PARC's climb, 2026-10-30). Press, jump and leg_up are passed through, never started still
    # (``TARGET_ONLY``, 2026-11-02). Lockout, support, knee and the hang are shelved
    # (``SHELVED_STAGES``). Crouch stands on the floor, one per 5 cm of ledge height; the rest were
    # made against a 1.0 m ledge and hang clear of the floor of any from 0.75 m (``ANY_LEDGE_FROM``),
    # and press, jump and leg_up have one for 0.55 m beside it, the trailing feet on the floor
    # (2026-11-06, when the ledges went down to 0.55 m).
    # Each one started still balances where it starts (held rigid, it moves at most 4 cm in
    # a second, the hands gripping where a climb grips them, ``ParkourEnvCfg.ledge_grip``) and
    # needs less torque than each joint has to hold (``make_climb_keyframes.hold_load``): the
    # abdomen is the hardest, kneel's at 95%.
    # Up off the knees into a deep squat on the top, both feet under the hips, hands planted ahead,
    # the torso leaning over the knees 0.54 m over the top, short of standing (2026-10-30).
    "squat": (_stage(
        (0.6677, 0.0002, 0.5445),
        (0.7861, -0.0001, 0.6181, 0.0003, 0.0028, -0.7901, -0.0011, -0.1609, -0.2398, -1.9361, -2.5778, -0.1566,
         -0.2343, -1.9362, -2.5772, -0.0800, 0.3423, -0.8245, 0.0795, -0.3427, -0.8246)),),
    # Kneeling on the top, both shins on it, hands planted ahead: the torso 0.55 m over the top,
    # short of the 0.665 m the top waypoint takes as standing.
    "kneel": (_stage(
        (0.6277, 0.0000, 0.5547),
        (0.8450, 0.0000, 0.5347, -0.0000, 0.0000, -0.2332, -0.0000, -0.0257, -0.0318, -1.6993, -2.4928, -0.0257,
         -0.0318, -1.6993, -2.4928, -0.0321, 0.4768, -1.1971, 0.0321, -0.4768, -1.1971)),),
    # Made between leg_up and knee (2026-10-30): the arms pushed straight, the chest up over the
    # right knee, its shin along the top, the hands halfway from the old leg_up's to knee's, the
    # left leg hanging. Straight on to kneel since knee was shelved (2026-11-02).
    "push_up": (
        _stage((0.4180, -0.0379, 0.5536),
            (0.9557, -0.0140, 0.2939, -0.0091, -0.3061, 0.4522, -0.2360, 0.0902, 0.2132, -1.9193, -2.4965, -0.2601, -0.1281, -0.4813, -0.5676, 0.6691, -0.4196, -1.0873, -0.5031, 0.5200, -1.1294)),
        # From 1.45 m the hands 0.70 m apart, where jump's caught (2026-11-10); set 3 cm further
        # back, as far on as jump's, it did not come to rest.
        _stage((0.4512, -0.0473, 0.5414),
            (0.9468, -0.0172, 0.3200, -0.0305, -0.3064, 0.4459, -0.2328, 0.0921, 0.2298, -1.9359, -2.4882, -0.2715, -0.1335, -0.4584, -0.5693, 0.4871, -0.4119, -1.1852, -0.3057, 0.5075, -1.2807), rise=1.45),
    ),
    # Target only (``TARGET_ONLY``, 2026-11-02): the right knee up on the top, 0.24 m on, its
    # thigh and shin along it, the chest low over it, the hands where push_up's settled, the left leg hanging. Climbs
    # started still from the old leg_up (the hands at the edge, made from the support pose) slid
    # back off the wall within a second under the joints' motors. The hips under the grip's 0.15 m
    # over the top, so the hands still grip.
    "leg_up": (
        _stage((0.3190, 0.0064, 0.2940),
            (0.8122, 0.0809, 0.5689, -0.1014, -0.1165, -0.4128, -0.5017, -0.4385, -0.5883, -1.9291, -2.8011, -0.4366, -0.1520, -0.8464, -0.2716, -0.0425, -0.3604, 0.2776, -0.2974, 0.7443, 0.2195)),
        # On a 0.55 m ledge the left foot stands on the floor behind, the knee bent: a step up.
        _stage((0.3230, -0.0006, 0.3055),
            (0.7701, 0.0878, 0.6250, -0.0927, 0.0961, -0.4394, -0.4388, -0.4383, -0.6760, -1.9268, -2.8133, -0.0732, -0.0356, -0.9778, -1.0750, -0.0838, -0.2993, 0.2851, -0.2349, 0.6470, 0.1872), rise=0.55),
        # From 1.45 m the hands 0.70 m apart, where jump's caught (2026-11-10).
        _stage((0.3229, 0.0075, 0.2876),
            (0.8119, 0.0800, 0.5684, -0.1067, -0.0969, -0.3792, -0.5148, -0.4386, -0.6351, -1.9284, -2.8012, -0.4336, -0.1349, -0.8790, -0.2651, -0.3650, -0.5299, 0.1381, -0.0920, 0.9232, 0.0560), rise=1.45),
    ),
    # Target only (``TARGET_ONLY``, the user's, 2026-11-02): between press and leg_up, still in
    # the air: the arms straight, pushing the body up for height, the chest out over the top, the
    # hips in at the riser 0.14 m over the top (so the hands grip), the right knee driven up over
    # the edge, the left leg straight below, as it pushed off the floor. In one push from press no
    # search reached leg_up (0.16 m short; 0.13 m in two segments).
    "jump": (
        _stage((0.2060, 0.0050, 0.4216),
            (0.9040, -0.0662, 0.4157, -0.0751, -0.7938, 0.0084, 0.3020, 0.0888, 0.5895, -1.9389, -2.7793, -0.3088, -0.0946, -0.2461, -0.0291, 0.3964, -0.0907, -0.5355, -0.0534, 0.4307, -0.2365)),
        # On a 0.55 m ledge the left foot is on the floor, the knee bent: the knee driven up from standing.
        _stage((0.2030, 0.0033, 0.4281),
            (0.8957, -0.0654, 0.4384, -0.0356, -0.7887, -0.0656, 0.3901, 0.0445, 0.6167, -1.9297, -2.7623, -0.1219, -0.6684, -0.4911, -1.0810, 0.3381, -0.1105, -0.5108, -0.0516, 0.3069, -0.2885), rise=0.55),
        # From 1.45 m (2026-11-09, the user's) the hands 0.70 m apart, not 0.48, and as far on: wider
        # than the shoulders, out of the driven knee's way; leg_up's and push_up's for 1.45 m too,
        # as the hands grip where they land. 0.72 m, then 0.65 m, for a day (the user, 2026-11-10).
        # climb_0.0.19 caught 1.55 m tops 0-0.14 m from the edge, a leg on a gripping arm in most climbs.
        _stage((0.2115, -0.0001, 0.4169),
            (0.9003, -0.0713, 0.4198, -0.0907, -0.7935, 0.0197, 0.3115, 0.0889, 0.6002, -1.9397, -2.7781, -0.3131, -0.0920, -0.2366, -0.0285, 0.2372, -0.1282, -0.6456, 0.1585, 0.6387, -0.3305), rise=1.45),
    ),
    # Target only (``TARGET_ONLY``, 2026-11-02): the jump out of the crouch, in the air, reaching
    # onto the top, the hands landing where push_up's settled, the chest over the edge, the hips a
    # little under the top, the legs trailing, the feet off the floor of any ledge from 0.75 m: a
    # climb's pose score pays for leaving the floor, which taller ledges will need. Until then it
    # stood on the toes at the wall's foot, the hands at the edge, one per 5 cm of ledge to 1.1 m.
    "press": (
        _stage((0.1210, -0.0000, 0.2527),
            (0.9289, -0.0000, 0.3704, 0.0000, -0.0000, -0.1250, 0.0000, -0.0108, -0.0233, -0.8670, -1.2410, -0.0107, -0.0233, -0.8670, -1.2410, -0.0377, -0.3100, 0.1222, 0.0377, 0.3100, 0.1222)),
        # On a 0.55 m ledge the hips near the top's height, the trailing feet on the floor, about to leave it.
        _stage((0.1249, -0.0000, 0.2915),
            (0.9178, -0.0000, 0.3971, 0.0000, 0.0000, 0.0030, -0.0000, -0.0127, -0.0212, -1.3015, -1.7527, -0.0127, -0.0212, -1.3015, -1.7527, -0.0172, -0.2806, 0.0594, 0.0172, 0.2806, 0.0594), rise=0.55),
    ),
    # Squatting deep at the wall's foot, hands at the edge, elbows bent: the dip before the jump
    # (the user's pose, 2026-10-29; 0.2 m deeper from 10-30, the knees bent 105-115 deg), leaning
    # on the hands. It replaced plant, standing with soft knees, the hands 0.22 m onto the top and
    # the shoulders 0.16 m short of the edge. The feet stand on the floor, so one per 5 cm of
    # ledge height, to 1.5 m: made for 1.55 m, the feet hung off the floor, the shins on the riser.
    "crouch": (
        _stage((-0.2502, 0.0000, 0.3294),
            (0.9710, -0.0000, 0.2392, -0.0000, -0.0000, 0.0719, -0.0000, -0.0075, -0.0259, -1.5753, -2.0010, -0.0075, -0.0259, -1.5753, -2.0010, 0.2900, -0.2476, -0.2945, -0.2900, 0.2476, -0.2945), rise=0.55),
        _stage((-0.2421, -0.0000, 0.2846),
            (0.9755, 0.0000, 0.2200, 0.0000, 0.0000, 0.1103, 0.0000, -0.0081, -0.0258, -1.5450, -1.9985, -0.0081, -0.0258, -1.5450, -1.9985, 0.2526, -0.2783, -0.1726, -0.2525, 0.2783, -0.1726), rise=0.6),
        _stage((-0.2373, -0.0000, 0.2384),
            (0.9791, 0.0000, 0.2033, 0.0000, 0.0000, 0.1432, 0.0000, -0.0086, -0.0256, -1.5213, -1.9970, -0.0086, -0.0256, -1.5213, -1.9970, 0.2060, -0.2931, -0.0555, -0.2060, 0.2931, -0.0555), rise=0.65),
        _stage((-0.2330, -0.0000, 0.1941),
            (0.9825, 0.0000, 0.1865, 0.0000, 0.0000, 0.1796, 0.0000, -0.0089, -0.0253, -1.4989, -1.9873, -0.0089, -0.0253, -1.4989, -1.9873, 0.1413, -0.2855, 0.0466, -0.1413, 0.2855, 0.0466), rise=0.7),
        _stage((-0.2410, -0.0000, 0.1500),
            (0.9870, 0.0000, 0.1604, 0.0000, 0.0000, 0.2225, -0.0000, -0.0093, -0.0251, -1.4823, -1.9857, -0.0093, -0.0251, -1.4823, -1.9857, 0.0574, -0.2571, 0.1363, -0.0574, 0.2571, 0.1363), rise=0.75),
        _stage((-0.2415, -0.0000, 0.1058),
            (0.9887, -0.0000, 0.1497, 0.0000, 0.0000, 0.2277, -0.0000, -0.0098, -0.0248, -1.4527, -1.9790, -0.0098, -0.0248, -1.4527, -1.9790, -0.1063, -0.2567, 0.2163, 0.1063, 0.2567, 0.2163), rise=0.8),
        _stage((-0.2351, -0.0000, 0.0558),
            (0.9891, -0.0000, 0.1473, -0.0000, 0.0000, 0.2333, -0.0000, -0.0101, -0.0247, -1.4384, -1.9787, -0.0101, -0.0247, -1.4384, -1.9787, -0.3376, -0.2208, 0.2767, 0.3376, 0.2208, 0.2767), rise=0.85),
        _stage((-0.2227, -0.0000, 0.0035),
            (0.9895, -0.0000, 0.1448, 0.0000, 0.0000, 0.2539, 0.0000, -0.0103, -0.0246, -1.4324, -1.9789, -0.0103, -0.0246, -1.4324, -1.9789, -0.5969, -0.1606, 0.2981, 0.5969, 0.1606, 0.2981), rise=0.9),
        _stage((-0.2107, -0.0000, -0.0473),
            (0.9932, -0.0000, 0.1163, -0.0000, 0.0000, 0.3416, 0.0000, -0.0104, -0.0245, -1.4264, -1.9751, -0.0104, -0.0245, -1.4264, -1.9751, -0.7798, -0.0967, 0.2968, 0.7798, 0.0967, 0.2968), rise=0.95),
        _stage((-0.2002, 0.0000, -0.0965),
            (0.9973, -0.0000, 0.0728, -0.0000, 0.0000, 0.4634, 0.0000, -0.0104, -0.0244, -1.4137, -1.9623, -0.0104, -0.0244, -1.4137, -1.9623, -0.9143, -0.0447, 0.2677, 0.9143, 0.0447, 0.2677), rise=1.0),
        _stage((-0.1954, 0.0000, -0.1392),
            (0.9990, -0.0000, 0.0455, -0.0000, 0.0000, 0.5332, 0.0000, -0.0102, -0.0240, -1.3925, -1.9323, -0.0102, -0.0240, -1.3925, -1.9323, -1.0388, -0.0021, 0.2067, 1.0388, 0.0021, 0.2067), rise=1.05),
        _stage((-0.1995, 0.0000, -0.1747),
            (0.9991, -0.0000, 0.0415, -0.0000, 0.0000, 0.5388, 0.0000, -0.0095, -0.0235, -1.3808, -1.8892, -0.0095, -0.0235, -1.3808, -1.8892, -1.1647, 0.0029, 0.1260, 1.1647, -0.0029, 0.1259), rise=1.1),
        _stage((-0.1970, 0.0000, -0.2222),
            (0.9993, -0.0000, 0.0382, -0.0000, 0.0000, 0.5409, 0.0000, -0.0095, -0.0233, -1.3733, -1.8836, -0.0095, -0.0233, -1.3733, -1.8836, -1.3396, -0.0503, 0.0442, 1.3396, 0.0503, 0.0442), rise=1.15),
        _stage((-0.1944, -0.0000, -0.2654),
            (0.9991, -0.0000, 0.0419, -0.0000, 0.0000, 0.5395, 0.0000, -0.0055, -0.0213, -1.3897, -1.8615, -0.0055, -0.0213, -1.3897, -1.8615, -1.4921, -0.0991, -0.0377, 1.4921, 0.0991, -0.0377), rise=1.2),
        _stage((-0.1941, -0.0000, -0.2950),
            (1.0000, -0.0000, 0.0030, -0.0000, 0.0000, 0.5396, 0.0000, -0.0066, -0.0208, -1.3234, -1.8406, -0.0066, -0.0208, -1.3234, -1.8406, -1.4931, -0.0295, -0.1387, 1.4931, 0.0295, -0.1387), rise=1.25),
        _stage((-0.2065, 0.0000, -0.3345),
            (0.9995, -0.0000, -0.0314, -0.0000, 0.0000, 0.5413, 0.0000, -0.0082, -0.0201, -1.2533, -1.8356, -0.0082, -0.0201, -1.2533, -1.8356, -1.4937, -0.0181, -0.2190, 1.4937, 0.0181, -0.2190), rise=1.3),
        _stage((-0.2276, 0.0000, -0.3789),
            (0.9987, -0.0000, -0.0518, 0.0000, -0.0000, 0.5454, 0.0000, -0.0106, -0.0195, -1.1828, -1.8253, -0.0106, -0.0195, -1.1828, -1.8253, -1.4964, -0.0033, -0.3362, 1.4964, 0.0033, -0.3362), rise=1.35),
        _stage((-0.2254, 0.0000, -0.4111),
            (0.9970, 0.0000, -0.0775, 0.0000, -0.0000, 0.5429, -0.0000, -0.0113, -0.0182, -1.1436, -1.7886, -0.0113, -0.0182, -1.1436, -1.7886, -1.4972, 0.0560, -0.4452, 1.4972, -0.0560, -0.4452), rise=1.4),
        _stage((-0.2309, -0.0000, -0.4411),
            (0.9953, -0.0000, -0.0973, -0.0000, 0.0000, 0.5418, 0.0000, -0.0126, -0.0185, -1.0871, -1.7318, -0.0126, -0.0185, -1.0871, -1.7318, -1.4972, 0.1343, -0.5605, 1.4972, -0.1343, -0.5605), rise=1.45),
        _stage((-0.2554, 0.0000, -0.4990),
            (0.9942, 0.0000, -0.1078, -0.0000, -0.0000, 0.5334, -0.0000, -0.0144, -0.0166, -1.1040, -1.7686, -0.0143, -0.0166, -1.1040, -1.7686, -1.4858, 0.1773, -0.6266, 1.4858, -0.1773, -0.6266), rise=1.5),
    ),
    # Target only, off the line (``CLIMB_ENTRIES``, the user's, 2026-11-04): a running jump, a
    # pose in motion, its velocities kept. climb_0.0.11's own run-up at 1.86 m/s, 1.04 m before the
    # riser, the left foot planted under the hips (raised 2 cm onto the floor) and the right
    # swinging through: room to slow down and jump off both feet (the user). Its run-ups ran on
    # into the wall and hung from the grip, the knees 0.2 m under the edge, every one of them. Its
    # push (``CLIMB_MOTIONS``) slows into takeoff's two-footed gather. On the floor, so one per
    # 5 cm of ledge height, as crouch's.
    "run": (
        _stage((-1.0367, 0.0000, 0.6847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.55, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.6347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.6, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.5847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.65, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.5347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.7, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.4847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.75, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.4347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.8, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.3847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.85, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.3347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.9, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.2847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=0.95, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.2347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.0, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.1847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.05, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.1347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.1, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.0847),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.15, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, 0.0347),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.2, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.0153),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.25, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.0653),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.3, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.1153),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.35, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.1653),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.4, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.2153),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.45, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.2653),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.5, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
        _stage((-1.0367, 0.0000, -0.3153),
            (0.9989, 0.0084, -0.0434, 0.0126, 0.0747, 0.4432, -0.0078, -0.0121, -0.1113, -0.6335, -1.7507, 0.0429, -0.1773, -0.7037, -0.6687, 0.9829, -0.9812, 0.7303, -0.9899, 0.7789, 0.7586),
            rise=1.55, qvel=(1.8605, -0.1387, 0.5612, 1.1034, -0.2902, -2.9981, 5.6578, 2.0164, 0.3410, -0.3904, -1.6479, -2.7214, -3.9867, -0.0340, 3.3202, 1.1879, 2.2590, -0.0192, -6.4848, -0.8536, -1.2788, -6.6698, 0.2730)),
    ),
    # Off the line (``CLIMB_ENTRIES``, the user's, 2026-11-04): the run gathered into
    # a two-footed take-off 0.55 m before the riser, the feet side by side, the knees bent, the hips
    # back, the torso leaning in, the arms swung back; the hands off the ledge. A moment of the
    # jump, it does not stand on its own (scripts/make_climb_keyframes.py, ``held``). run's push
    # gathers into it, its own jumps off both feet to jump's pose. Started still too since
    # 2026-11-06 (target only before), the moment before the jump.
    "takeoff": (
        _stage((-0.3849, -0.0000, 0.4798),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.55),
        _stage((-0.3849, -0.0000, 0.4298),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.6),
        _stage((-0.3849, -0.0000, 0.3798),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.65),
        _stage((-0.3849, -0.0000, 0.3298),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.7),
        _stage((-0.3849, -0.0000, 0.2798),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.75),
        _stage((-0.3849, -0.0000, 0.2298),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.8),
        _stage((-0.3849, -0.0000, 0.1798),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.85),
        _stage((-0.3849, -0.0000, 0.1298),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.9),
        _stage((-0.3849, -0.0000, 0.0798),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=0.95),
        _stage((-0.3849, -0.0000, 0.0298),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.0),
        _stage((-0.3849, -0.0000, -0.0202),
            (0.9621, -0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.05),
        _stage((-0.3849, -0.0000, -0.0702),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, 0.0000, -0.0006, -0.0242, -1.4514, -1.3799, -0.0006, -0.0242, -1.4514, -1.3799, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.1),
        _stage((-0.3849, 0.0000, -0.1202),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4514, -1.3800, -0.0006, -0.0242, -1.4514, -1.3800, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.15),
        _stage((-0.3849, 0.0000, -0.1702),
            (0.9621, 0.0000, 0.2728, 0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4513, -1.3801, -0.0006, -0.0242, -1.4513, -1.3801, 0.7381, -1.2362, -0.7935, -0.7381, 1.2362, -0.7935), rise=1.2),
        _stage((-0.3849, 0.0000, -0.2202),
            (0.9621, 0.0000, 0.2728, 0.0000, 0.0000, 0.0713, -0.0000, -0.0006, -0.0242, -1.4513, -1.3801, -0.0006, -0.0242, -1.4513, -1.3801, 0.7381, -1.2362, -0.7935, -0.7381, 1.2362, -0.7935), rise=1.25),
        _stage((-0.3849, 0.0000, -0.2702),
            (0.9621, 0.0000, 0.2728, 0.0000, 0.0000, 0.0713, -0.0000, -0.0006, -0.0242, -1.4513, -1.3801, -0.0006, -0.0242, -1.4513, -1.3801, 0.7381, -1.2362, -0.7935, -0.7381, 1.2362, -0.7935), rise=1.3),
        _stage((-0.3849, 0.0000, -0.3202),
            (0.9621, 0.0000, 0.2728, 0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4513, -1.3800, -0.0006, -0.0242, -1.4513, -1.3800, 0.7381, -1.2362, -0.7935, -0.7381, 1.2362, -0.7935), rise=1.35),
        _stage((-0.3849, 0.0000, -0.3702),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4514, -1.3800, -0.0006, -0.0242, -1.4514, -1.3800, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.4),
        _stage((-0.3849, 0.0000, -0.4202),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4514, -1.3800, -0.0006, -0.0242, -1.4514, -1.3800, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.45),
        _stage((-0.3849, 0.0000, -0.4702),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4514, -1.3800, -0.0006, -0.0242, -1.4514, -1.3800, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.5),
        _stage((-0.3849, 0.0000, -0.5202),
            (0.9621, 0.0000, 0.2729, -0.0000, 0.0000, 0.0712, -0.0000, -0.0006, -0.0242, -1.4514, -1.3800, -0.0006, -0.0242, -1.4514, -1.3800, 0.7381, -1.2361, -0.7935, -0.7381, 1.2361, -0.7935), rise=1.55),
    ),
}


CAT_LEAP_STAGES: dict[str, tuple[ClimbState, ...]] = {
    # The cat leap's own keyframes (2026-11-12/13, scripts/make_climb_keyframes.py against a 1.3 m
    # wall over a pit), relative to the riser, the centre line and the top like the climb's, the
    # last first. The hands 0.70 m apart, as the tall ledges' (the user, 2026-11-13: a knee comes
    # up between them).
    # The press-out: the elbows turned up 0.26 m over the top, the chest out over it, the hips at the
    # edge's height, the right foot stepped up the face with its knee folded up beside the edge,
    # driving, the left leg down the face. Still, 119% of the abdomen's side bend:
    # it starts moving, 0.4 m/s up, 0.2 m/s in.
    "cat_press": (_stage(
        (0.1289, 0.0141, 0.2277),
        (0.8941, -0.0216, 0.4368, -0.0964, -0.7842, -0.0121, 0.6114, 0.0910, 0.2001, -1.9038, -1.9943, -0.2011,
         -0.0482, -0.6106, -0.3270, -0.1258, -0.8758, -0.0019, -0.2545, 1.5102, 0.2241),
        qvel=(0.2, 0.0, 0.4, *([0.0] * 20))),),
    # The transition, between the pull and the press-out (the user's sketch and notes,
    # 2026-11-13): the torso close to the wall and starting to bend over the edge, the elbows bent
    # out behind the hands, the right knee coming up wide to the side, the legs spread like a
    # climber's so the hips stay against the wall, the left foot low on the face. Passed through:
    # still, 214% of the abdomen's torque, so it starts moving: 0.4 m/s up, 0.2 m/s in.
    "cat_transition": (_stage(
        (-0.0933, 0.0021, 0.0437),
        (0.9451, 0.0156, 0.3263, -0.0033, 0.0885, -0.3458, -0.2290, -0.0722, -1.0835, -1.9129, -2.1879, 0.0205,
         -0.3672, -1.2167, -1.1206, -0.9089, -0.4890, 0.3078, 0.8260, 0.5251, 0.3153),
        qvel=(0.2, 0.0, 0.4, *([0.0] * 20))),),
    # The pull with a kick off the wall (the user's sketch, 2026-11-13): the legs drive the body up
    # off the face as the arms pull, the shoulders up over the top, the head 0.4 m over it, the
    # arms reaching forward and down to the hands at the edge, the hips back from the wall 0.3 m
    # under the top, the thighs near level, the knees forward to the wall, the feet on the face,
    # the shins 15 deg off it. Passed through: still, 201% of the abdomen's torque,
    # so it starts moving: rising 0.6 m/s (the user, 2026-11-13: moving starts for the unstable moves).
    "cat_pull": (_stage(
        (-0.3913, -0.0000, 0.0820),
        (0.9970, -0.0000, 0.0778, 0.0000, -0.0000, 0.2226, 0.0000, 0.0706, -0.0822, -1.6154, -0.9886, 0.0706,
         -0.0822, -1.6154, -0.9886, -0.2649, 0.1959, -0.9612, 0.2649, -0.1959, -0.9612),
        qvel=(0.1, 0.0, 0.6, *([0.0] * 20))),),
    # Braced and absorbed: the hands gripping the top at the edge, the feet on the face ~0.8 m under
    # it, the knees folded up and out from it so the shins lean 13 deg off it and push into it (the
    # user's: friction and push), the hips sat back. Started from still, though held rigid it needs
    # 231% of the abdomen's torque (82% with the shins along the face): the catch is a moment.
    "cat_hang": (_stage(
        (-0.4236, 0.0037, -0.3010),
        (0.9772, -0.0002, 0.2115, -0.0200, -0.3726, -0.7248, 0.1969, 0.0962, 0.2482, -1.9590, -2.0083, -0.3029,
         -0.5146, -1.9484, -2.1723, -1.5202, 0.1605, -0.9751, 1.5242, -0.0544, -0.8956)),),
    # In the air at the wall, flying at it (1.6 m/s, sinking 0.2 m/s): the hands over the lip, 0.04 m
    # past the face and 0.03 m clear of the top, about to land on it (2026-11-14; before, 0.10 m short
    # and under the top, so they met the face), the feet meeting the face, the body leaning back.
    "cat_reach": (_stage(
        (-0.3855, -0.0000, -0.0940),
        (0.9687, 0.0000, 0.2481, 0.0000, 0.0000, -0.6007, -0.0000, -0.0273, -0.0824, -1.9306, -1.9155, -0.0273,
         -0.0824, -1.9306, -1.9155, -1.2663, -0.0463, -0.3523, 1.2663, 0.0463, -0.3523),
        qvel=(1.6, 0.0, -0.2, *([0.0] * 20))),),
    # Mid-flight (the user, 2026-11-13): arms overhead and reaching forward for the top, chest up,
    # knees tucked forward with the shins hanging so the feet meet the wall first. Placed on the
    # flight's arc at each start (``place_approach``); the offset and speed here are nominal.
    "cat_flight": (_stage(
        (-1.1341, 0.0000, 0.2435),
        (0.9910, 0.0000, 0.1340, -0.0000, 0.0000, -0.2966, 0.0000, -0.0128, -0.0737, -1.6641, -1.6379, -0.0128,
         -0.0737, -1.6641, -1.6379, -1.1760, 0.4503, -1.2165, 1.1760, -0.4503, -1.2165),
        qvel=(3.0, 0.0, 0.0, *([0.0] * 20))),),
    # Just off the edge, rising (2026-11-14): the drive leg trailing from its last push, the lead
    # knee up, the arms already overhead and forward as in the flight. Between the take-off and the
    # flight, splitting what cat_leap_0.0.3 could not cross: it caught from the flight 79% of the
    # time, from the take-off never (its arms dropped). Placed on the flight's arc at each start,
    # ``LAUNCH_SHARE`` of the way to the flight's place (``place_approach``); nominal here.
    "cat_launch": (_stage(
        (-1.4178, -0.0026, 0.3339),
        (0.9985, -0.0037, 0.0544, 0.0108, 0.1905, 0.0044, 0.0485, 0.0095, -0.0606, 0.2633, -0.4282, 0.0624,
         0.1085, -1.6113, -1.6340, -0.9650, 0.3005, -0.9565, 0.9621, -0.3514, -0.9747),
        qvel=(2.6, 0.0, 0.0, *([0.0] * 20))),),
    # The one-footed take-off (the user, 2026-11-13: keep the run-up's momentum): the right foot's
    # last push, the left knee driven up to hip height, both arms swung forward and up. Its offset
    # is relative to the take-off edge (x), the centre line and the floor; placed with the drive
    # foot 0.05-0.25 m before the edge at each start (``place_approach``), planted on the floor
    # (``StageSet.planted``).
    "cat_takeoff": (_stage(
        (0.1533, -0.0019, 1.2695),
        (0.9981, 0.0022, 0.0601, 0.0149, 0.2259, 0.0603, 0.0652, -0.0494, 0.0038, 0.1086, -0.0363, 0.0875, 0.2079,
         -1.6422, -1.7449, -0.6352, -0.1826, -0.0164, 0.5948, 0.1251, -0.0397),
        qvel=(2.6, 0.0, 0.0, *([0.0] * 20))),),
}
CAT_LEAP_TAKEOFF = CAT_LEAP_STAGES["cat_takeoff"][0]


WALL_RUN_LINE = 0.45
"""Metres off the wall's face of the wall run's run-up line: its start (``wall_run_up``) and the
run-up's last waypoint (``terrain.parkour.WALL_RUN_APPROACH_OFF``), between the last stride's
0.48 m and the take-off's 0.41 m (the user, 2026-11-20; 0.3 m until then)."""
WALL_RUN_STAGES: dict[str, tuple[ClimbState, ...]] = {
    # The wall run's poses (2026-11-18, the user; ``terrain.parkour.mod_wall_run``), made by
    # scripts/make_climb_keyframes.py on a 1.2 m pit from the concept sketches in
    # results/wall_run_poses/ (sketch_wall_run_poses.py), themselves from parkour coaching (take off
    # the outside foot at a shallow angle, airborne before the wall; the inside foot plants
    # ball-first a little below the hip and the inside hand takes the impact; lean away from the wall
    # so the feet push into it; short quick steps; push off forward and out with the arms thrown at
    # the landing; land under the knee and run on). Relative to the pit's start (x), the wall's face
    # (y, the course to its right) and the platforms' top (z), the last first. Each is a moment of a
    # run, held in the air where the points put it, so each starts moving, forward at the run's
    # speed (``StageSet.module_speed``) and, from 2026-11-19 (the user: a wall run works only with
    # momentum into the wall, upward and forward), into the wall (+y) and up by the stage, m/s:
    #   take-off 1.0 in, 1.0 up (run into the wall with force, rising off the push)
    #   plant    0.8 in, 0.5 up (the foot's landing takes a little of it)
    #   stride   0.5 in, 0.4 up (each step turns some of it outward)
    #   cross    0.25 in, 0.3 up
    #   push    -0.8 in, 0.3 up (all of it turned outward, toward the landing)
    #   land    -0.3 in, -0.6 up
    # Until then plant and stride started with nothing into the wall (0.6 m/s at the take-off).
    # Landing: the right foot on the ball under its knee 0.69 m past the pit, the knees bent, the
    # left leg swinging through, arms forward and low; sinking 0.6 m/s.
    "wall_land": (_stage(
        (1.8889, -0.7350, 1.1583),
        (0.9920, 0.0253, 0.1214, -0.0222, -0.0970, -0.1010, -0.1394, 0.0882, 0.2076, -0.8732, -0.9912, -0.1212,
         -0.1133, 0.0230, -1.7760, 0.1275, -0.4019, -0.0878, -0.2118, 0.3743, -0.0545),
        qvel=(2.8, -0.3, -0.6, *([0.0] * 20))),),
    # Push-off: the left foot's last push off the face behind, the leg near straight, the right knee
    # driven forward for the landing, the body upright again, both arms thrown at the landing;
    # moving out from the wall. 12 cm further on from 2026-11-19, off the foot ``wall_cross``
    # plants.
    "wall_push": (_stage(
        (1.6217, -0.7070, 1.5134),
        (0.9947, 0.0175, 0.1011, -0.0068, 0.2779, 0.0286, 0.2936, -0.4384, -0.4815, -1.5160, -1.7342, -0.4394,
         0.0217, -0.1421, -0.3357, -0.0338, -0.1040, -0.3503, -0.1898, -0.1484, -0.3335),
        qvel=(3.0, -0.8, 0.3, *([0.0] * 20))),),
    # Second wall step (the user, 2026-11-19): the left foot swung forward past the right leg onto
    # the face 0.6 m up, 0.27 m past the right's plant, the right foot trailing just off the face
    # behind, the left hand still on the wall, the right arm forward, leaning away over the pit.
    "wall_cross": (_stage(
        (1.0511, -0.5905, 1.4681),
        (0.9704, 0.2047, 0.0538, 0.1165, -0.0490, -0.2283, -0.1503, 0.0917, -0.6048, 0.1180, -0.9968, -0.2087,
         0.1930, -0.9065, -1.3481, -0.4631, -0.4287, -0.6716, -0.0435, 0.4643, -0.7322),
        qvel=(2.9, 0.25, 0.3, *([0.0] * 20))),),
    # Wall stride: the right foot planted on the face ahead, 0.6 m up, the body turned ~35 deg to the
    # wall (a runner's hips open to it; square, the hips cannot cross a foot over) and leaning away
    # over the pit, the left hand on the wall at shoulder height, the left foot just off the face
    # behind, the right arm back and out for balance.
    "wall_stride": (_stage(
        (0.8365, -0.5710, 1.4761),
        (0.9478, 0.1976, 0.1559, 0.1958, 0.1511, -0.3457, -0.0692, 0.0878, 0.0217, -0.9831, -1.2063, 0.0880,
         0.2979, -0.1119, -1.0569, -0.6269, -1.5020, -1.4834, 0.0418, -0.0386, -0.9140),
        qvel=(2.8, 0.5, 0.4, *([0.0] * 20))),),
    # First wall step: the left (inside) foot planted on the face 0.46 m up, a little below the hip,
    # the left hand flat on the wall at shoulder height with the elbow bent to take the impact, the
    # body leaning away over the pit, the right knee driving forward close beside the left (0.16 m
    # between the knees from 2026-11-19, 0.36 m before), the right arm out over the pit.
    "wall_plant": (_stage(
        (0.3028, -0.5914, 1.4347),
        (0.9779, 0.1676, -0.0713, 0.1031, -0.0045, 0.2341, -0.1588, 0.0875, 0.1965, -1.2120, -1.7889, -0.3606,
         0.1452, -0.7764, -1.1851, -1.3182, -1.1444, -0.5516, -0.0692, 0.7365, -0.6201),
        qvel=(2.8, 0.8, 0.5, *([0.0] * 20))),),
    # Take-off: the right (outside) foot's last push on the platform 0.5 m before the pit, the left
    # knee driven up toward the wall, the arms swung forward and up; rising, running
    # into the wall. Aimed at it (the user, 2026-11-19): the hips turned ~10 deg and the chest
    # ~18 deg toward the wall, the hips 0.46 m from its face (square to the course 0.57 m out until
    # then).
    "wall_takeoff": (_stage(
        (-0.2338, -0.4086, 1.2501),
        (0.9857, -0.0601, 0.0286, 0.1546, -0.1276, 0.0390, 0.0081, 0.0923, -0.0610, 0.1048, -0.0980, -0.2931,
         -0.3121, -1.5619, -1.6295, -0.2266, -0.7015, 0.3518, -0.5370, -0.4238, 0.0216),
        qvel=(3.0, 1.0, 1.0, *([0.0] * 20))),),
    # The last stride (the user, 2026-11-20): the outside foot touching down for the take-off where
    # the take-off pushes off it, the hips lowered behind it, turned ~10 deg toward the wall 0.48 m
    # off it, the inside leg trailing, the inside arm forward; heading into the wall, sinking onto
    # the foot. The stride between the run-up and the take-off: wall_run_0.0.3 passed the take-off
    # 95% and the run-up 0%, whose run reached the take-off's spot 0.1-0.2 m too close to the wall,
    # 10-18 cm low and falling, bent forward, mostly on the wrong foot. Tilted 10 deg back
    # (2026-11-22, the user: more upright; ``make_climb_keyframes`` ``tilt``): pelvis pitch 19.5 ->
    # 9.7 deg, trunk 13 -> 3 deg off vertical, legs and planted foot kept. wall_run_0.0.9-0.0.10
    # held its 20-25 deg lean through the stance and sank into the pit; the take-off is at 4 deg.
    # From 2026-11-25 (the user, after wall_run_0.0.17) the pose is the policy's own run-up instead:
    # the outside (right) foot's touchdown 0.49 m before the pit, the medoid of the 17 of 64
    # wall_run_0.0.17 run-ups touching down there (offsets within 6 cm, joints 0.10 rad RMS of it),
    # joints' velocities and all, at its own 2.6 m/s (``StageSet.own_speed``). 0.0.17 learnt the
    # push recorded out of the keyframe (7-15/16 from its states) but its run-up never reached that
    # pose: turned 14 deg toward the wall, 0.75 m/s into it and leaning 14 deg forward, where the
    # run-up ran square at -1 deg, 0.06 m/s and 4 deg back, its joints 0.47 rad RMS off; the push
    # replayed from those touchdowns reached the wall 0/9. The push is recorded again out of this
    # pose (scripts/make_step_motions.py), so it starts where the run-up goes.
    "wall_last_stride": (_stage(
        (-0.7939, -0.4762, 1.1668),
        (0.9960, -0.0082, -0.0778, 0.0442, -0.1191, 0.0937, -0.0855, -0.0906, -0.1134, -0.6567, -0.6896, 0.0784,
         -0.2405, -0.4410, -1.6674, 0.8369, -1.3321, 0.7871, -1.0663, -0.0343, 0.8698),
        qvel=(2.5906, 0.1436, -0.4674, -2.0551, -0.2104, 0.0025, 2.2052, 1.6343, 4.8064, -0.7221, -2.7825, 4.2628,
              19.7755, 4.0050, 3.2602, -7.2867, -12.2045, 4.5983, 10.3002, 4.2329, -2.9284, -0.6919, 2.3587)),),
    # Run-up (the user, 2026-11-19): the climb's running stride (``CLIMB_STAGES["run"]``, recorded
    # mid-run, its joints' velocities kept), on the floor 1.1-3 m before the pit
    # (``StageSet.start_x``), on the run-up's line ``WALL_RUN_LINE`` off the face (0.3 m until
    # 2026-11-20: closer than any pose, and wall_run_0.0.3 ran along the wall with its arm on it), at
    # the run's speed: the run into the last stride. Its recorded moves (``step_motions``) run on
    # through the take-off onto the wall.
    "wall_run_up": (replace(CLIMB_STAGES["run"][0], rise=None, offset=np.array(
        [-2.5, -WALL_RUN_LINE, CLIMB_STAGES["run"][0].offset[2] + CLIMB_STAGES["run"][0].rise])),),
}

TAKEOFF_BEFORE_EDGE = (0.05, 0.25)
"""Metres before the take-off edge a ``cat_takeoff`` start puts the drive foot (the user,
2026-11-13: close to the edge; the root at 0.3-0.6 m left the foot 0.6-0.8 m short of it)."""
TAKEOFF_FOOT_LAG = 0.27
"""Metres the take-off pose's drive foot trails its root (0.25-0.30 m with the joints' jitter)."""
TAKEOFF_RISE_SHARE = 0.5
"""Share of the flight arc's launch speed up a ``cat_takeoff`` start already has (2026-11-14): the
push half done, the planted foot to finish it. Until then it started at 2 m/s with none, the drive
foot 5 mm over the floor, and cat_leap_0.0.3 fell off the edge from it every time."""
TAKEOFF_RISE_MIN = 0.3
"""m/s up a ``cat_takeoff`` start has at the least: some rise even on the short gaps, whose arc
falls from the edge all the way."""
LAUNCH_SHARE = 0.5
"""How far along the arc from the take-off's root (nominal, already ~0.12 m past the edge) to the
flight's place a ``cat_launch`` start is, by time: halfway, rising on the long gaps (~0.40 m past
the edge, ~1.3 m/s up at 2.2 m)."""
GRAVITY = 9.81


def _approach_arc(*, edge_x: float, z0: float, riser_x: float, top_z: float, speed: float,
                  catch: ClimbState) -> tuple[float, float]:
    """(launch speed up, seconds from the edge to the flight's place) of a cat leap's arc: from the
    root over the take-off edge at ``z0`` to ``catch``'s root at ``speed``, thrown up as much as
    reaching it needs; the flight's place is the arc's top where it rises, else halfway."""
    x1, z1 = riser_x + catch.offset[0], top_z + catch.offset[2]
    t = max(x1 - edge_x, 1e-3) / speed
    up = max(0.0, (z1 - z0 + GRAVITY * t * t / 2) / t)
    return up, (up / GRAVITY if up > 0 else t / 2)


def place_approach(stage: str, pose: ClimbState, *, edge_x: float, riser_x: float, top_z: float, rise: float,
                   speed: float, catch: ClimbState, rng: np.random.Generator | None = None) -> ClimbState:
    """``pose`` (``cat_takeoff``, ``cat_launch`` or ``cat_flight``) placed on a cat leap whose
    take-off edge is at ``edge_x`` and whose wall's riser and top are at ``riser_x``, ``top_z``,
    ``rise`` over the take-off floor: its offset relative to the riser and top like any stage's,
    and its root's forward and vertical speed. ``rng`` None places it nominally (the pose reward's
    target).

    All three ride one arc (``_approach_arc``): from the take-off (the root over the edge at the
    take-off pose's height) to ``catch`` (the reach's root, the hands just over the top) at
    ``speed``, the run-up's, thrown up as much as reaching the catch needs. The flight: at the
    arc's top where it rises (the user, 2026-11-13: the top of the arc), else, falling from the
    edge all the way (short gaps), halfway. At 2.6 m/s over a 2.2 m gap: ~2.1 m/s up, the top
    ~0.24 m over the take-off's height 0.55 m past the edge; over 1.5 m ~0.6 m/s up, 0.02 m; 0.8 m
    none. The launch: ``LAUNCH_SHARE`` of the way there from the take-off's root. The take-off: its drive foot on the
    floor ``TAKEOFF_BEFORE_EDGE`` before the edge (the middle when nominal; the reset plants it,
    ``StageSet.planted``) at ``speed``, rising at ``TAKEOFF_RISE_SHARE`` of the arc's launch
    speed, at least ``TAKEOFF_RISE_MIN``."""
    floor = top_z - rise
    z0 = floor + CAT_LEAP_TAKEOFF.offset[2]  # the take-off pose's root over the edge
    up, flight_at = _approach_arc(edge_x=edge_x, z0=z0, riser_x=riser_x, top_z=top_z, speed=speed, catch=catch)
    if stage == "cat_takeoff":
        before = np.mean(TAKEOFF_BEFORE_EDGE) if rng is None else rng.uniform(*TAKEOFF_BEFORE_EDGE)
        x, z, vx, vz = edge_x - before + TAKEOFF_FOOT_LAG, z0, speed, max(TAKEOFF_RISE_SHARE * up, TAKEOFF_RISE_MIN)
    elif stage in ("cat_launch", "cat_flight"):
        takeoff_at = max(TAKEOFF_FOOT_LAG - np.mean(TAKEOFF_BEFORE_EDGE), 0.0) / speed  # its root past the edge
        at = flight_at if stage == "cat_flight" else takeoff_at + LAUNCH_SHARE * max(flight_at - takeoff_at, 0.0)
        x, z, vx, vz = edge_x + speed * at, z0 + up * at - GRAVITY * at * at / 2, speed, up - GRAVITY * at
    else:
        raise ValueError(f"{stage!r} is not placed by the approach")
    qvel = pose.qvel.copy()
    qvel[0], qvel[2] = vx, vz
    return replace(pose, offset=np.array([x - riser_x, pose.offset[1], z - top_z]), qvel=qvel)


SHELVED_STAGES: dict[str, tuple[ClimbState, ...]] = {
    # Stage poses out of the climb, kept for when they fit again (all 2026-11-02, the user).
    # Knee: after leg_up (its knee on the edge since then) it did not differ enough from it.
    # Hands on the top, the right knee on it with the shin along it, the left leg hanging, the body
    # forward between knee and hands (2026-10-29). As first made, with the hips behind the edge
    # (the centre of mass 0.08 m past it, the knee at 0.27 m and the hands at 0.44 m), it rolled
    # off the ledge's side on its own, as climb_0.0.3-0.0.4's policies did from it.
    "knee": (_stage(
        (0.5478, -0.0274, 0.5722),
        (0.8386, 0.0107, 0.5446, -0.0092, 0.1314, -0.1163, -0.2052, 0.0866, -0.0368, -1.6209, -2.3914, -0.1695,
         -0.0079, -0.5920, 0.0369, 0.2262, 0.1314, -0.9888, -0.1485, -0.1069, -1.0755)),),
    # The hang, until the ledges are taller: its hands grip at the edge until the hips are 0.15 m
    # over the top, where leg_up's are 0.36 m on, so its pull-up could not reach leg_up (the push
    # search came 0.193 m from it, reach 0.101). Off the line, it joined leg_up (``CLIMB_ENTRIES``).
    # Hanging from the edge over a pit (2026-11-01, after frame 2 of PARC's climb; ``OVER_PIT``):
    # the hands gripping at the edge, the elbows a little bent, the thighs against the wall, the
    # knees bent, the feet free; off the mantle's line, it climbs to leg_up (``CLIMB_ENTRIES``;
    # to support until 2026-11-02), with nothing but the arms (and the thighs on the wall) to lift
    # it until a knee comes up. The abdomen needs 87% of
    # its torque; pressed on the wall, the feet needed 1.1-1.6x.
    "hang": (_stage(
        (-0.2651, 0.0000, -0.4763),
        (0.9820, -0.0000, -0.1891, 0.0000, -0.0000, 0.3805, -0.0000, -0.0073, 0.0089, -0.4171, -1.0012, -0.0073,
         0.0089, -0.4171, -1.0012, -1.2772, 0.4279, -0.7395, 1.2772, -0.4279, -0.7395)),),
    # Lockout and support: between press and leg_up they broke the climb's momentum.
    # Support's lower body sits 9-16 cm under lockout's, so the path gave up height the ratchet
    # and the height stall punish, while the pose score paid for heading there; the push search
    # reached leg_up straight from press (and never from lockout), and in climb_0.0.7 no climb
    # from lockout ever reached support. Kept for ledges where the arms must lift the hips first:
    # at 1.35 m press's lower body is 0.56 m under leg_up's.
    # Up on straight arms at the end of the press, the hands at the edge, the shoulders over and a
    # little ahead of them, the hips at the edge and the legs down the wall, about to fold forward
    # (2026-10-29). Hanging from the hands, the centre of mass sits at least 0.1 m behind them, so
    # the wall pushes the legs back and the abdomen carries it: 73% of its torque leaning forward.
    "lockout": (
        _stage((0.0762, -0.0000, 0.5737),
            (0.9892, 0.0000, 0.1466, -0.0000, -0.0000, 0.0616, -0.0000, -0.0179, 0.0054, -0.3708, -0.0272, -0.0179, 0.0054, -0.3708, -0.0272, 0.7729, -0.5701, -1.3246, -0.7729, 0.5701, -1.3246)),
    ),
    # Folded forward out of the lockout (the user's pose, 2026-10-29; frame 3 of PARC's climb,
    # 2026-10-30): the hands where the lockout put them, near the edge, the elbows over them and the
    # forearms upright, the chest forward over the top and the hips at the edge: a muscle-up's
    # transition, aligned to press the body up. The hands grip, the hips under 0.15 m over the top
    # (settled so). For a day (2026-10-30) it lay over the top with the hands 0.42 m on and the
    # elbows bent out, misaligned for pushing up. Its legs hang 0.79 m below the top, so below
    # 0.85 m the feet stand on the floor.
    "support": (
        _stage((0.3371, 0.0000, 0.1475),
            (0.7315, -0.0000, 0.6819, -0.0000, -0.0000, -0.2828, 0.0000, -0.0089, -0.0132, -1.2084, -0.3964, -0.0089, -0.0132, -1.2084, -0.3964, 0.6036, -1.2700, 0.3594, -0.6036, 1.2700, 0.3594), rise=0.75),
        _stage((0.3205, -0.0000, 0.1063),
            (0.7216, -0.0000, 0.6923, -0.0000, 0.0000, -0.3788, 0.0000, 0.0033, -0.0192, -1.2225, -0.4857, 0.0033, -0.0192, -1.2225, -0.4857, 0.6989, -1.3982, 0.4176, -0.6989, 1.3982, 0.4176), rise=0.8),
        _stage((0.2624, 0.0006, 0.1512),
            (0.7761, 0.0104, 0.6304, -0.0147, 0.0673, -0.3852, -0.1235, -0.0277, -0.0431, -1.2162, -0.4349, 0.0314, 0.0028, -1.2630, -0.4276, 0.5947, -1.3219, 0.4957, -0.6627, 1.3059, 0.4865), rise=0.85),
    ),
}


RECORDING_POSES: dict[str, tuple[ClimbState, ...]] = {
    # Poses only scripts/make_climb_motions.py's push search aims for (``VIA``), never started
    # from or scored in a climb. Made by scripts/make_climb_keyframes.py, as the stages' are.
    # The top of takeoff's jump (the user, 2026-11-05): the hips 0.13 m over standing, one leg
    # straight below, the other's thigh driven up, its knee bent tight at the top's height over
    # the corner, the torso upright and the arms reaching for the top.
    "knee_drive": (
        _stage((-0.3000, -0.0001, 0.8232),
            (0.9978, 0.0009, 0.0663, 0.0026, 0.0444, -0.0264, -0.0003, -0.0345, -0.0667, -1.3260, -2.2634, -0.0103, -0.0004, -0.0374, -0.0328, 0.2822, -0.5241, -0.1565, -0.2899, 0.5155, -0.1606), rise=0.55),
        _stage((-0.3009, 0.0000, 0.6225),
            (0.9969, -0.0006, 0.0784, -0.0030, -0.0465, -0.0166, 0.0153, -0.0353, 0.0206, -1.2950, -2.2310, -0.0030, -0.0033, -0.0762, -0.0324, 0.2768, -0.4962, -0.1575, -0.2690, 0.5063, -0.1535), rise=0.75),
    ),
}


TARGET_ONLY: tuple[str, ...] = ("press", "jump", "leg_up", "run")
"""Stages passed through, never held (the user, 2026-11-02): press, in mid-air reaching onto the
top, jump, still in the air with the chest down over the top and a knee drawn up, and leg_up, a
knee up on the top, on the way to push_up. A climb never starts still in them, only partway along a push recorded out of them (``CLIMB_MOTIONS``), already moving; one
without a recorded push is not started from (``start_stages``). The crouch's recorded push jumps
to press. All have their hands where push_up's settle, so the hands land once (the old
leg_up's, at the edge, had to walk 0.25 m on to push_up's, which no push search found, and it
slid off the wall held still). run, the running jump's run-up (2026-11-04), is a pose in motion,
so on a ledge without a push recorded for it a climb starts from the pose, running. takeoff was
too until 2026-11-06, when the user asked for still starts right before the jump as well: its
crouch, held still, can only jump or fall."""


def start_stages(motions: dict[str, tuple[ClimbState, ...]]) -> tuple[str, ...]:
    """The stages climbs start from, the last first, as ``CLIMB_STAGES``: all but a
    ``TARGET_ONLY`` stage with no push recorded out of it in ``motions``."""
    return tuple(stage for stage in CLIMB_STAGES if stage not in TARGET_ONLY or motions.get(stage))


CLIMB_ENTRIES: dict[str, str] = {"run": "takeoff", "takeoff": "jump"}
"""Stages off the mantle's line, each with the stage its climb goes on to, until one on the line:
the running jump, run, takeoff, then jump (the user, 2026-11-04: a jump off both feet out of the
run-up, landing in jump's pose); the hang joined leg_up until it was shelved (2026-11-02,
``SHELVED_STAGES``). Not in ``CLIMB_ORDER``: a climb from the line that drops into one has not
got any further."""
RUN_IN = "run"
"""The side entry a climb that runs in from the course, not started from a stage pose, is scored
along (``stage_pose``): run, takeoff, jump, ... (the user, 2026-11-04: the crouch's recorded
jumps were retired for the run's two-footed jump; until then a run-up was scored from crouch, a
deep squat at the wall's foot leaning on the hands)."""
OVER_PIT = ("hang",)
"""Stages started over a pit at the wall's foot (``LedgeActor.open_pit``), the floor
``LEDGE_PIT_FLOOR`` under the top, so the legs hang free on any ledge."""
CLIMB_ORDER: tuple[str, ...] = tuple(stage for stage in reversed(CLIMB_STAGES) if stage not in CLIMB_ENTRIES)
"""The stages in the order a climb passes them, crouch first: a climb's pose score (``stage_pose``)."""


def climb_path(stage: str | None) -> tuple[str, ...]:
    """The stages a climb from ``stage`` passes, in order: ``CLIMB_ORDER``, or for a side entry
    (``CLIMB_ENTRIES``) it and the entries it goes on to, then the line from the stage they join:
    run, takeoff, jump, leg_up, ..."""
    entries = []
    while stage in CLIMB_ENTRIES:
        entries.append(stage)
        stage = CLIMB_ENTRIES[stage]
    return (*entries, *CLIMB_ORDER[CLIMB_ORDER.index(stage):]) if entries else CLIMB_ORDER


ANY_LEDGE_FROM = 0.75
"""The lowest ledge a pose made for any ledge (``rise`` None) fits: its legs hang clear of the
floor from there up. Under it, on the 0.55-0.7 m ledges (2026-11-06), a hanging pose has one made
for that height beside it, its trailing foot on the floor."""


def made_for(states: tuple[ClimbState, ...], rise: float) -> list[ClimbState]:
    """Of ``states``, those made for the highest ledge no higher than ``rise``, so the arms rest on
    the top and the feet start at most one 5 cm step above the floor, never inside it; those made
    for any ledge (``rise`` None) when none is, or from ``ANY_LEDGE_FROM`` up unless one made for a
    ledge from there up fits (jump's, leg_up's and push_up's for 1.45 m, 2026-11-09/10); the lowest's on a ledge lower than
    all."""
    made = [state.rise for state in states if state.rise is not None]
    fitting = [r for r in made if r <= rise + 1e-6]
    if any(state.rise is None for state in states) and rise >= ANY_LEDGE_FROM - 1e-6:
        tall = [r for r in fitting if r >= ANY_LEDGE_FROM - 1e-6]
        chosen = max(tall) if tall else None
    elif fitting:
        chosen = max(fitting)
    elif any(state.rise is None for state in states):
        chosen = None
    else:
        chosen = min(made)
    return [state for state in states if state.rise == chosen]


def stage_pose(stage: str, rise: float) -> ClimbState:
    """``stage``'s pose for a ledge ``rise`` m high (``made_for``): its one pose, or of those made
    per height the one for the highest ledge no higher (crouch, made to 1.35 m, starts higher
    above the floor of a taller one). A ``RECORDING_POSES`` one too, for the push search."""
    return made_for(CLIMB_STAGES[stage] if stage in CLIMB_STAGES else RECORDING_POSES[stage], rise)[0]


def failure_rate(results) -> float:
    """``results``' (passes as True) failure rate as (failures + 1) / (attempts + 2): none tried
    counts as half failed. The ledge review's band weights (``ParkourEnv._review_weights``) and the
    ladders' rung weights (``ClimbStages.by_progress``) share it."""
    return (len(results) - sum(results) + 1) / (len(results) + 2)


class ClimbStages:
    """A worker's draws over ``stages`` (``start_stages``): which poses climbs start from.

    Every stage is open from the start. The frontier, the stage nearest the top whose last
    ``window`` climbs did not pass at ``promote_rate``, gets ``frontier_share`` of the starts and
    the other stages the rest, evenly: practice works backward from the top, as a reverse
    curriculum, while the moves before the frontier are practised too and the ones after it stay
    in practice. Until climb_0.0.1 (2026-10-27) a stage opened only once the one after it passed:
    the knee stage never did, so in 8 h no climb started from the support pose. DeepMimic (2018)
    likewise starts episodes anywhere along a motion.

    The frontier walks the mantle's line only (``CLIMB_ORDER``) and of it the stages started from:
    a side entry (``CLIMB_ENTRIES``; the hang until it was shelved) is practised in the even
    share but never the frontier (the user, 2026-11-02).
    climb_0.0.8 let it skip a stage whose climbs never reached the next pose: leg_up was skipped
    for press, which cannot pass without leg_up's move either, so leg_up lost its starts (removed
    2026-11-02).

    The same draws pick a state along a recorded push (``ParkourEnv._stage_pose``), its states'
    indices for stages, the last first (2026-11-04)."""

    def __init__(self, stages: tuple[str, ...] = tuple(CLIMB_STAGES), window: int = 20,
                 promote_rate: float = 0.75, frontier_share: float = 0.5,
                 entries: dict[str, str] | None = None, focus: tuple[str, ...] = (), focus_share: float = 0.8,
                 by_progress: bool = False):
        self.stages = stages
        self.by_progress = by_progress
        """Draw the stages besides the frontier by ``progress_weight`` instead of evenly: a ladder's
        rungs (``ParkourEnv._stage_pose``), whose rungs passing sometimes get the most starts."""
        self.entries = CLIMB_ENTRIES if entries is None else entries
        """The side entries off the line (``StageSet.entries``), never the frontier."""
        self.results: dict[str, deque[bool]] = {stage: deque(maxlen=window) for stage in stages}
        self.promote_rate = promote_rate
        self.frontier_share = frontier_share
        self.focus = tuple(stage for stage in stages if stage in focus)
        """``StageSet.focus``'s stages started from, the last first: ``focus_share`` of the draws,
        the frontier walking them alone; the other stages the rest, evenly."""
        self.focus_share = focus_share

    PROGRESS_FLOOR = 0.1
    """A rung's weight beside 4 p (1 - p) (``progress_weight``): every rung keeps some starts."""

    def progress_weight(self, stage: str) -> float:
        """``PROGRESS_FLOOR`` plus 4 p (1 - p) of ``stage``'s failure rate p (``failure_rate``):
        1.1 for a stage passing half its starts or not yet tried, ~0.4 for one passing all or none
        of a full window. wall_run_0.0.10 (2026-11-22): the last stride's 0.9 and 0.95 rungs
        hovered at 7/16 beside the frontier while the five rungs from 0 to 0.7, at 0/16 with
        nothing to learn there yet, took most of the even share. A plain failure weighting (the
        ledge review's, whose bands are all below its level) would have given them more still. The
        reverse curriculum of Florensa et al. (2017) likewise trains from starts of middling
        success."""
        p = failure_rate(self.results[stage])
        return self.PROGRESS_FLOOR + 4.0 * p * (1.0 - p)

    def _other(self, others: list[str], rng: np.random.Generator) -> str:
        """One of ``others``: evenly, or by ``progress_weight`` with ``by_progress``."""
        if not self.by_progress:
            return others[int(rng.integers(len(others)))]
        weights = np.array([self.progress_weight(stage) for stage in others])
        return others[int(rng.choice(len(others), p=weights / weights.sum()))]

    def passes(self, stage: str) -> bool:
        """Whether ``stage``'s full window passed at ``promote_rate``."""
        results = self.results[stage]
        return len(results) == results.maxlen and sum(results) >= self.promote_rate * len(results)

    @property
    def frontier(self) -> str:
        """The stage on the mantle's line nearest the top not yet passing; the first stage once
        all pass."""
        line = [stage for stage in (self.focus or self.stages) if stage not in self.entries]
        return next((stage for stage in line if not self.passes(stage)), line[-1])

    def sample(self, rng: np.random.Generator) -> str:
        if self.focus:
            # A focus on every stage (the double wall run's first wall, 2026-11-29) has no rest.
            rest = [stage for stage in self.stages if stage not in self.focus]
            if rest and rng.random() >= self.focus_share:
                return rest[int(rng.integers(len(rest)))]
            frontier = self.frontier
            others = [stage for stage in self.focus if stage != frontier]
            return frontier if not others or rng.random() < self.frontier_share else others[int(rng.integers(len(others)))]
        frontier = self.frontier
        others = [stage for stage in self.stages if stage != frontier]
        if not others or rng.random() < self.frontier_share:
            return frontier
        return self._other(others, rng)

    def record(self, stage: str, passed: bool) -> None:
        if stage in self.results:
            self.results[stage].append(passed)


@dataclass(frozen=True)
class StageSet:
    """A specialist's stage poses and how its climbs pass them (``EventCfg.stage_set``): the ledge's
    mantle (``CLIMB``), or the cat leap's from the air to standing (``CAT_LEAP``), all placed
    relative to a ``LedgeActor``'s riser, centre line and top."""

    stages: dict[str, tuple[ClimbState, ...]]
    """Name to its pose(s), the last first (``CLIMB_STAGES``' layout)."""
    entries: dict[str, str]
    """Side entries off the line, each with the stage it goes on to (``CLIMB_ENTRIES``)."""
    target_only: tuple[str, ...]
    """Stages passed through, never started still (``TARGET_ONLY``)."""
    run_in: str
    """The stage a climb that runs in from the course is scored from (``RUN_IN``)."""
    over_pit: tuple[str, ...]
    """Stages started over a ledge's pit (``OVER_PIT``)."""
    catch: str = ""
    """The stage whose hands set the catch's spread (``ledge_grip_spread``); "" for none (no grip)."""
    never_started: tuple[str, ...] = ()
    """Stages on the line as poses to reach only, never started from (``start_stages``), so never
    the curriculum's frontier either: a stage that cannot start can never pass and would hold the
    frontier for good."""
    approach: tuple[str, ...] = ()
    """Stages before the wall placed by the run-up's edge and speed (``place_approach``), not by the
    riser alone."""
    skill: str = "ledge"
    """The module skill whose run-up speed the approach's flight takes."""
    focus: tuple[str, ...] = ()
    """Stages the curriculum puts ``ClimbStages.focus_share`` of the starts on, the frontier walking
    them alone; the rest share what is left, to stay in practice. Empty: the whole line."""
    module_speed: bool = False
    """Started moving forward at ``skill``'s commanded speed (its speed level) instead of its
    pose's own: a step taken in stride, as fast as the module asks."""
    own_speed: tuple[str, ...] = ()
    """Stages started at their pose's own forward speed even under ``module_speed``: a pose taken
    from a policy's own run (the wall run's last stride, 2026-11-25), whose speed is the run's at
    that moment of its stride (2.6 m/s at the touchdown of a 3.0 m/s run), not the module's mean."""
    planted: tuple[str, ...] = ()
    """Stages started with the lowest foot planted on the floor under it (``ParkourEnv.
    _settle_feet_on_ground``), so its push has ground to push off: cat_leap_0.0.3's take-off, made
    with the drive foot 5 mm over the floor, never touched it."""
    reach_joints: tuple[tuple[str, str], ...] = ()
    """(joint group, stage) pairs: the stage whose joints of that group (``ParkourEnv.JOINT_GROUPS``)
    a leap's approach draws them to, until the catch: ``ledge_arms`` the arms', ``ledge_legs`` the
    legs'. Empty: none."""
    lateral: bool = False
    """Scored (``stage_pose``) by the climb points' place across from the obstacle's own line
    (``StepActor.y``: the wall run's face), not the robot's, and only on the side its obstacle
    starts the poses (``StepActor.mirror``), not the nearer one: how far from the wall the body is
    counts. Every other set's poses are scored from the robot's own line, on either side."""
    pit_made: float | None = None
    """Metres of the pit the poses were made over (the wall run's 1.2 m), which a ``StepActor``
    with a ``pit`` fits them to (``fit_to_pit``); None: placed as made."""
    stretched: tuple[str, ...] = ()
    """Stages over the pit whose distance along it scales with its length (``fit_to_pit``)."""
    beyond: tuple[str, ...] = ()
    """Stages past the pit, moved on by its extra length (``fit_to_pit``)."""
    starts_ahead: bool = False
    """A start from a stage targets its obstacle's first waypoint ahead of the pose, not the
    obstacle's first: the wall run's landing starts past its wall waypoint (``ParkourEnv.reset``)."""
    start_x: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Stages started anywhere in this range of x (metres, relative to the obstacle like the
    offsets), drawn per start, instead of at their pose's own: the wall run's run-up, 0.8-3 m
    before the pit."""
    speed_ladder: dict[str, tuple[float, ...]] = field(default_factory=dict)
    """Stages started on a ladder of shares of their pose's own sideways and upward speed, the
    lowest first, its forward speed kept (``ParkourEnv._ladder_states``): drawn by the reverse
    curriculum a recorded move's states are (``ParkourEnv._stage_pose``), the full speed first, a
    rung lower once it passes, so the policy makes more of the push itself on each. The wall run's
    take-off (2026-11-21, the user): given 1.0 m/s into the wall and up, wall_run_0.0.6 passed
    ~100% from it and 0% from the last stride, never having pushed off the floor itself."""
    pose_ladder: dict[str, tuple[str, tuple[float, ...]]] = field(default_factory=dict)
    """Stages started on a ladder of poses between their own and a later stage's: the later stage
    and the shares of the way to it, the pose's own (0) first (``ParkourEnv._ladder_states``): its
    place, posture, sideways and upward speed blended, drawn like ``speed_ladder``'s rungs, nearest
    the later pose first. The wall run's last stride to its take-off (2026-11-22): one stance on
    the right foot, over which the body moves 0.46 m on, rises 6 cm and straightens from 19 deg
    forward to 4; wall_run_0.0.8 passed its take-off from the floor 12/16 but lifted that foot
    mid-stance from the last stride, unpushed, and sat down into the pit (0% all run). Its rungs
    are finer toward the take-off: 0.0.8 passed 5/16 from the take-off pose at the last stride's
    speeds, 0/16 at 0.9 and 0.8 of the way there. From 2026-11-23 its sideways and upward speed
    are blended too, and the 0.4, 0.6 and 0.7 rungs are gone: searched open-loop actions peaked
    the root at 1.548, 1.386, 1.324, 1.336, 1.354, 1.370, 1.441 and 1.479 m from the 0, 0.2, 0.4,
    0.6, 0.7, 0.8, 0.95 and 1.0 rungs, against the 1.35 a plant needs (``ParkourEnv.
    WALL_ROOT_OVER``). Mid-blend the stance leg is nearly straight with the push still to make;
    blending the speed ahead of the posture (its share's square root) left 0.4 at 1.324."""
    arrivals: dict[str, str] = field(default_factory=dict)
    """Stages also started from the policy's own arrivals there (``ParkourEnv._save_arrival``):
    stage to the event that saves one, ``"touchdown"`` (the pose's planted foot landing within
    ``ParkourEnv.ARRIVAL_WINDOW`` of where the pose has it, the other in the air; on an obstacle
    started either way round, either foot, the other's arrival mirrored) or ``"plant"`` (the wall
    waypoint counting, or the vertical ramp's first foot on its curve, ``ParkourEnv._curve_plant``),
    on an episode started before that stage; several stages may share an event. ``arrival_share`` of the
    stage's starts come from them once some are kept, failed ones drawn more (``ClimbStarts``). The
    wall run (2026-11-26): through 0.0.18 every hand-off between a hand-made start and a state the
    policy reached itself failed (the push's start in 0.0.17, the plant and the take-off in 0.0.18),
    the policy finishing only within its starts' jitter of them."""
    arrival_speed: dict[str, float] = field(default_factory=dict)
    """Stages whose arrivals need this share of the speed their module asks (``ParkourEnv.
    _module_speed``, its speed level) or more (``ParkourEnv._arrives_fast``), in place of
    ``ParkourEnv.ARRIVAL_SPEED_SHARE`` of the pose's (a touchdown's) or none (a plant's). The
    vertical ramp's entry (2026-12-01): its run-up's speed level starts at 3.0 m/s, and
    vertical_ramp_0.0.3's robot stalled low on the curve from plants that slow. Until 2026-12-02 a
    share of the pose's own speed, made for the first plan's 4.5-5.5 m/s: at the 3.2 m lip 4.24 m/s,
    which vertical_ramp_0.0.5's plants (3.5-4.3 at a 4.3 m/s level) seldom made."""
    arrival_share: float = 0.5
    """The share of an ``arrivals`` stage's starts drawn from the policy's own arrivals."""
    arrival_only: tuple[str, ...] = ()
    """``arrivals`` stages started only from the policy's own arrivals once some are kept, their
    hand-made pose only before (``arrival_share`` 1 for them)."""
    stance: dict[str, str] = field(default_factory=dict)
    """Stages whose planted foot (a ``foot_bodies`` name) is not their lowest, which
    ``ParkourEnv._planted_foot`` takes otherwise: up the vertical ramp's curve the swing foot hangs
    lower on it than the one standing on it."""
    focus_share: float = 0.8
    """``ClimbStages.focus_share``: the share of the starts on ``focus``."""
    jitter: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Stages jittered more than ``reset_noise_scale`` / ``stage_yaw_range`` say: (joint noise, yaw
    range), radians (``ParkourEnv._jitter_stage_pose``). The wall run's run-up, last stride and
    take-off, off the wall, turned too (2026-11-22): wall_run_0.0.8's push worked from a narrow
    set of take-off postures, failing from one turned 5 deg less with joints 0.3 rad off."""
    variants: dict[str, tuple[ClimbState, ...]] = field(default_factory=dict)
    """Stages also started from these states in place of their hand-made pose, ``variant_share`` of
    their starts, one drawn evenly (``ParkourEnv._stage_pose``): the get-up's falls recorded from
    other tasks' policies and its limp drops, each under the start its posture is nearest
    (``scripts/make_fall_starts.py``). Their passes count as the stage's."""
    variant_share: float = 0.6
    """The share of a ``variants`` stage's starts drawn from its variants."""
    heading_free: bool = False
    """Scored (``stage_pose``) about the root's own place and in whichever heading fits each pose
    best (``ParkourEnv._pose_distances``), not from the obstacle's riser and the course's heading:
    the get-up, whose robot lies and stands up facing any way, a little off its spot."""
    reach_floor: float = 0.0
    """Metres within which a stage pose counts reached (``stage_pose``) however near its neighbours
    on the path are (``ParkourEnv._pose_reach``; otherwise half the distance to the nearer). The
    get-up's (2026-12-02): its face-down poses lie 0.17-0.24 m apart, so their reach was
    0.08-0.12 m, and catastrophic_fall_0.0.1's own side, prone, push-up and hands and knees came no
    nearer than 0.18-0.26 m. No stage between the start and standing ever counted, and the score,
    two-sided, then only paid closing on the start's next pose, against the rest of the route."""
    clip: tuple[str, ...] = ()
    """Poses, in order, a kinematic reference clip runs through (``keyframe_clip``; imitation, the
    user 2026-12-09): each stage's starts along a recorded move (``EventCfg.stage_motion_share``) are
    its stretch of the clip, and after one the whole rest of the clip is tracked
    (``RewardCfg.motion_tracking``, ``motion_tracking_root``). The recovery roll's, from the drop to
    standing: no run had got the head over."""
    clip_recorded_at: float | None = None
    """The rise (the roll's drop) a move recorded out of one of the clip's poses (``step_motions.
    STEP_MOTIONS``, every step) was made at: from that pose on the clip is the recorded move, shifted
    to the pose's place at the clip's own rise (``ParkourEnv._clip``). None: kinematic throughout."""

    @property
    def laddered(self) -> set[str]:
        """The stages started on a ladder (``speed_ladder``, ``pose_ladder``)."""
        return {*self.speed_ladder, *self.pose_ladder}

    def fit_to_pit(self, stage: str, pose: "ClimbState", pit: float | None) -> "ClimbState":
        """``pose`` placed on a pit ``pit`` m long instead of the ``pit_made`` it was made on: a
        ``stretched`` stage's distance along the pit scaled to it, a ``beyond`` one moved on by the
        difference, others (the take-off, before it) as made."""
        if pit is None or self.pit_made is None or stage not in (*self.stretched, *self.beyond):
            return pose
        x = pose.offset[0] * pit / self.pit_made if stage in self.stretched else pose.offset[0] + pit - self.pit_made
        return replace(pose, offset=np.array([x, pose.offset[1], pose.offset[2]]))

    @property
    def order(self) -> tuple[str, ...]:
        """The line's stages in the order a climb passes them (``CLIMB_ORDER``)."""
        return tuple(stage for stage in reversed(self.stages) if stage not in self.entries)

    def path(self, stage: str | None) -> tuple[str, ...]:
        """The stages a climb from ``stage`` passes, in order (``climb_path``)."""
        entries = []
        while stage in self.entries:
            entries.append(stage)
            stage = self.entries[stage]
        order = self.order
        return (*entries, *order[order.index(stage):]) if entries else order

    def pose(self, stage: str, rise: float) -> ClimbState:
        """``stage``'s pose for a ledge ``rise`` m high (``stage_pose``)."""
        return made_for(self.stages[stage] if stage in self.stages else RECORDING_POSES[stage], rise)[0]

    def start_stages(self, motions: dict[str, tuple[ClimbState, ...]]) -> tuple[str, ...]:
        """The stages climbs start from, the last first (``start_stages``): all but a target-only
        one with neither a push recorded out of it in ``motions`` nor a pose in motion."""
        return tuple(stage for stage in self.stages if stage not in self.never_started and (
            stage not in self.target_only or motions.get(stage) or any(np.any(state.qvel) for state in self.stages[stage])))


CLIMB = StageSet(CLIMB_STAGES, CLIMB_ENTRIES, TARGET_ONLY, RUN_IN, OVER_PIT, catch="jump")
CAT_LEAP = StageSet(
    {**{stage: CLIMB_STAGES[stage] for stage in ("squat", "kneel", "push_up", "leg_up", "jump")}, **CAT_LEAP_STAGES},
    entries={}, target_only=("cat_takeoff", "cat_launch", "cat_flight", "cat_reach", "cat_pull", "cat_transition",
                             "cat_press", "jump", "leg_up"),
    run_in="cat_takeoff", over_pit=(), catch="cat_hang", never_started=("jump", "leg_up"),
    approach=("cat_takeoff", "cat_launch", "cat_flight"), skill="cat_leap",
    focus=("cat_reach", "cat_flight", "cat_launch", "cat_takeoff"), planted=("cat_takeoff",),
    reach_joints=(("arms", "cat_flight"), ("legs", "cat_reach")),
)
"""The cat leap (2026-11-13): its own poses from the take-off through the flight, the reach, the
pull and the transition to the press-out, then Climb's from the knee driven over the edge (jump)
to the squat on the top. A run from the course is scored from the take-off. The catch's spread is
the hang's, 0.70 m.

Climb's jump and leg_up are poses to reach only (``never_started``): their pushes are recorded for
Climb's ledges, jump's for none of a cat leap's walls, and cat_leap_0.0.1's frontier sat on it
all 8 h, never started, so never passed. Climbed through from the hang they work (6-7/8 out).
The curriculum focuses on the reach, the flight and the take-off, the frontier at the catch
first and walking back only once it passes (the user, 2026-11-14: the climb out from the hang is
solved). cat_leap_0.0.2 focused on the flight and the take-off alone: neither can pass without a
catch, the reach (0/8 in 0.0.1) was left out, and in 8 h not one start caught the edge.
cat_leap_0.0.3 caught from the reach 98% and the flight 79%, from the take-off never: its drive
foot never touched the floor and its arms dropped. Since 2026-11-14 the take-off is planted and
rising, a launch pose just off the edge splits the way to the flight, and ``ledge_arms`` draws the
arms to the flight's overhead reach until the catch. cat_leap_0.0.4 then caught every time and
stalled in a straight-legged dead hang (knees ~3 deg bent at the wall), while flight starts, tucked,
kicked off the face and climbed 94%: ``ledge_legs`` draws the legs to the reach's tuck from the
take-off edge to the catch."""
STEP_STAGES: dict[str, tuple[ClimbState, ...]] = {
    # The poses around the step-ups (2026-11-16, the user: hurdle and climb need poses to meet;
    # procedural_0.0.23 passed hurdles 8/20): made on the modules themselves at full difficulty (a
    # 0.43 m climb, a 0.42 m hurdle 0.24 m deep) by scripts/make_climb_keyframes.py, relative to the
    # face and top, each within 9 cm of its targets. Listed the last first, as a stage set's are.
    # The climb's last: on the top, the lead leg carrying the body up, the trailing knee driven
    # forward past the edge.
    "climb_drive": (_stage(
        (0.3764, 0.0053, 1.2460),
        (0.9839, -0.0284, 0.1754, 0.0191, 0.1257, -0.1489, -0.1110, 0.0884, 0.0950, -0.4679, -0.2901, -0.1677,
         0.0288, -1.3126, -1.6384, 0.2342, -0.3802, -0.3516, -0.7347, 1.0801, -0.9266),
        qvel=(1.0, 0.0, 0.0, *([0.0] * 20))),),
    # The hurdle's last: the lead foot landing on the floor past the far face, the trailing leg
    # coming back over the wall.
    "hurdle_step_down": (_stage(
        (0.7923, 0.0052, 0.8286),
        (0.9878, -0.0076, 0.1537, -0.0256, -0.0077, -0.1088, -0.0824, 0.0792, 0.0462, 0.3498, -1.5522, -0.1127,
         -0.1007, -0.6724, -0.4938, 0.0963, -0.3169, -0.1257, -0.9641, 1.4246, -0.7504),
        qvel=(1.5, 0.0, 0.0, *([0.0] * 20))),),
    # Over the hurdle: the body above the lead foot on its top, the trailing knee driven up and over.
    "hurdle_over": (_stage(
        (0.1886, 0.0057, 1.2457),
        (0.9840, -0.0246, 0.1708, 0.0442, 0.0418, -0.1269, -0.1144, 0.0896, 0.1927, -0.4558, -0.2985, -0.1698,
         -0.0131, -1.3047, -1.5610, 0.2008, -0.3465, -0.4350, -0.7592, 1.1354, -0.9724),
        qvel=(1.5, 0.0, 0.0, *([0.0] * 20))),),
    # Procedural's step-ups (2026-11-13, the user): made by scripts/make_climb_keyframes.py against a
    # 0.43 m / 0.42 m ledge, relative to the face and the top. procedural_0.0.20 lifted its feet to
    # the top's height and clipped the edge (a foot on the face 2 cm under it, 10-13/30). The
    # leading knee driven high, its foot planted on the top; the trailing foot pushing off the floor
    # behind; the torso into the step, the arms against the legs. Started in stride
    # (``StageSet.module_speed``); the forward speed here is nominal.
    "climb_step_up": (_stage(
        (0.2522, 0.0055, 1.0778),
        (0.9693, -0.0111, 0.2442, -0.0258, 0.2294, 0.1260, -0.1487, 0.0876, -0.0851, -1.4134, -1.0879, -0.2121,
         0.0501, -1.0415, -1.6616, -0.0204, -0.2447, -0.0765, -0.8740, 1.2933, -0.7650),
        qvel=(1.0, 0.0, 0.0, *([0.0] * 20))),),
    # The hurdle's: the foot in the middle of the 0.24 m-deep wall's top, to step down its far side.
    "hurdle_step_up": (_stage(
        (0.1922, 0.0059, 1.0778),
        (0.9692, -0.0100, 0.2445, -0.0263, 0.2306, 0.1279, -0.1605, 0.0874, -0.0861, -1.4070, -1.0906, -0.2208,
         0.0488, -1.0455, -1.6627, -0.0234, -0.2431, -0.0766, -0.8774, 1.2908, -0.7657),
        qvel=(1.5, 0.0, 0.0, *([0.0] * 20))),),
    # The last stride before each face: the trailing foot planted on the floor, about to push; the
    # lead knee past hip height, its foot tucked under it ~0.13 m over the top's height (from
    # 2026-11-16; 0.01 m until then, and the move on to the step-up pulled the foot into the face).
    "climb_plant": (_stage(
        (-0.4333, -0.0009, 0.8106),
        (0.9643, 0.0130, 0.2644, -0.0123, -0.1989, -0.4148, 0.1500, 0.0036, 0.1425, -1.9266, -1.6677, 0.0749,
         -0.0090, -0.1438, -0.2759, 0.7844, -1.2052, -0.8258, -0.0485, 0.2317, -0.2549),
        qvel=(1.0, 0.0, 0.0, *([0.0] * 20))),),
    # Both feet down (the user, 2026-11-17): the trailing foot on the floor, the lead foot planted on
    # the top just past the face, the body between them about to shift onto the top.
    "climb_hover": (_stage(
        (-0.1322, -0.0010, 0.8293),
        (0.9749, 0.0311, 0.2176, 0.0360, 0.0434, -0.4008, -0.1994, 0.0598, -0.1182, -1.6936, -1.8508, -0.1333,
         0.0180, 0.0015, -0.2982, 0.8356, -1.3548, -0.7006, -0.1364, 0.3041, -0.1098),
        qvel=(1.0, 0.0, 0.0, *([0.0] * 20))),),
    "hurdle_plant": (_stage(
        (-0.1551, -0.0023, 0.8098),
        (0.9614, 0.0297, 0.2736, -0.0055, -0.0854, -0.3617, 0.0185, -0.0057, 0.0179, -1.9276, -1.6523, 0.0572,
         0.0306, -0.0968, -0.2237, 0.7830, -1.2214, -0.8621, -0.0979, 0.2770, -0.2195),
        qvel=(1.5, 0.0, 0.0, *([0.0] * 20))),),
    # A stride before the plant (2026-11-16, the user): the lead knee halfway up, its foot just off
    # the floor, the trailing foot planted behind: the lift starts early.
    "climb_lift": (_stage(
        (-0.4955, -0.0033, 0.8293),
        (0.9854, 0.0167, 0.1686, 0.0174, -0.0998, -0.2432, 0.0536, -0.0901, 0.0022, -0.9341, -1.4908, 0.0733,
         0.0041, 0.0480, -0.0960, 0.8304, -1.3143, -0.7209, -0.2318, 0.4606, -0.1602),
        qvel=(1.0, 0.0, 0.0, *([0.0] * 20))),),
    "hurdle_lift": (_stage(
        (-0.5639, -0.0037, 0.8383),
        (0.9859, 0.0140, 0.1652, 0.0208, -0.0627, -0.2654, 0.0583, -0.1022, -0.0313, -0.9264, -1.5057, 0.0795,
         0.0028, 0.0859, -0.0981, 0.8357, -1.3131, -0.7096, -0.2246, 0.4360, -0.1723),
        qvel=(1.5, 0.0, 0.0, *([0.0] * 20))),),
}


def step_set(stages: tuple[str, ...], skill: str) -> StageSet:
    """A module's step-up sequence (``stages``, in the order they are passed) as a stage set: each
    started in stride (``module_speed``) and scored on the way to the next; the lift and the plant,
    the trailing foot pushing off the floor, started with that foot planted."""
    planted = tuple(stage for stage in stages if stage.endswith(("_lift", "_plant")))
    return StageSet({stage: STEP_STAGES[stage] for stage in reversed(stages)}, entries={}, target_only=stages,
                    run_in=stages[0], over_pit=(), skill=skill, module_speed=True, planted=planted)


STEP_CLIMB = step_set(("climb_lift", "climb_plant", "climb_hover", "climb_step_up", "climb_drive"), "climb")
"""Procedural's climb (``mod_climb``, its ``StepActor``): stepped up onto at speed, from the last
stride's knee lift and push, the stamp onto the top and the trailing knee driven past the edge
(2026-11-16; the step-up alone until then). Remade 2026-11-17 (the user): the lift closer to the
climb, the plant leaning forward with the lead shin pointing down, a hover with both feet down (one
on the floor, one on the top), and the step-up leaning forward over the top foot, the trailing knee
pulled up. The hurdle's likewise (2026-11-17): its lift closer, its plant like the climb's with the
lead foot hovering just over the wall's top, its step-down 0.25 m further on so the trailing foot
never goes back behind where the over pose had it."""
STEP_HURDLE = step_set(("hurdle_lift", "hurdle_plant", "hurdle_step_up", "hurdle_over", "hurdle_step_down"),
                      "hurdle")
"""Procedural's hurdle (``mod_hurdle``, its ``StepActor``): stepped onto, over and down its far
side at speed (2026-11-16; the step-up alone until then)."""
WALL_RUN_POSE_PIT = 1.2
"""Metres of pit the wall run's poses were made over (``make_climb_keyframes.WALL_RUN_POSE_D``)."""
WALL_RUN = StageSet(
    WALL_RUN_STAGES, entries={"wall_run_up": "wall_last_stride"},
    target_only=tuple(stage for stage in WALL_RUN_STAGES if stage != "wall_run_up"),
    run_in="wall_last_stride", over_pit=(), skill="wall_run", module_speed=True, own_speed=("wall_last_stride",),
    planted=("wall_run_up", "wall_last_stride", "wall_takeoff"),
    pit_made=WALL_RUN_POSE_PIT, stretched=("wall_plant", "wall_stride", "wall_cross"),
    beyond=("wall_push", "wall_land"), starts_ahead=True, lateral=True, start_x={"wall_run_up": (-3.0, -1.1)},
    focus=("wall_plant", "wall_takeoff", "wall_last_stride", "wall_run_up"), focus_share=0.9,
    arrivals={"wall_last_stride": "touchdown", "wall_plant": "plant"},
    jitter={stage: (0.05, 0.1) for stage in ("wall_run_up", "wall_last_stride", "wall_takeoff")},
)
"""The wall run (2026-11-19, the user): its six poses from the take-off to the landing, every one
started moving at the run's commanded speed (``module_speed``), the take-off with its drive foot
planted. Made on a 1.2 m pit; on others the wall steps spread with the pit and the push and
landing keep their place past it (``fit_to_pit``). Made on a left wall, mirrored on a right one
(``StepActor.mirror``), and scored from the wall's face, so the distance from it counts
(``lateral``). From 2026-11-19 also started on the run-up 1.1-3 m before the pit (``wall_run_up``,
an entry onto the take-off, as Climb's run is; 0.8-3 m until 2026-11-20), and from 2026-11-20 its
last stride between them. The run-up alone is not target-only: it starts on its stretch. Its
move recorded through the take-off (scripts/make_step_motions.py) was retired 2026-11-21: slower
than the take-off pose's start and planting before the edge, 0/56 after wall_run_0.0.6's 8 h. The
take-off instead starts on a speed ladder (``speed_ladder``), its given push lowered as it passes.
From 2026-11-21 (the user, after wall_run_0.0.7) the starts focus (``focus``) on the stages not
yet learnt, the take-off from the floor, the last stride and the run-up: 0.0.7 passed ~100% from
the plant on and its take-off, the frontier, held half the starts, so the last stride got ~7%.
From 2026-11-22 the last stride starts on a pose ladder toward the take-off (``pose_ladder``),
and the stages before the wall are jittered more, turned up to 0.1 rad (``jitter``). From
2026-11-23 the take-off starts given its full push again, its speed ladder (0, 0.2, 0.4, 0.6, 0.8,
1.0) retired: its posture ends the push, the stance leg straight, and once a plant needed a jump
(``ParkourEnv.WALL_ROOT_OVER``) searched open-loop actions peaked the root at 1.298 m given no
push, under the 1.35 needed. The last stride's ladder, its speed blended too, ends there instead.
From 2026-11-23 (the user, after wall_run_0.0.13) the last stride starts along its push recorded
onto the wall instead (``step_motions.STEP_MOTIONS``, scripts/make_step_motions.py), the latest
state first: its pose ladder (0, 0.2, 0.8, 0.9, 0.95, 1.0) retired. 0.0.13 passed 14-16/16 from
0.8 up, given most of the take-off's push, and 0/16 from 0.2 and the pose itself after 5 h there,
lifting the planted foot unpushed; nothing between could plant, the posture's leg straightening
ahead of the speed. Each recorded state has the posture and speed the push really has there.
From 2026-11-26 (wall_run_0.0.19) the last stride and the plant also start from the policy's own
arrivals there (``arrivals``): its run-up's touchdowns, taught the recorded push from them, and
its own plants, from which 0.0.18 fell off the wall. The plant joins the focus, 90% of the starts
(``focus_share``; 80% until then), so it is the frontier while its own plants fail."""
WALL_RUN_DOUBLE_A_STAGES = ("wall_run_up", "wall_last_stride", "wall_takeoff", "wall_plant")
"""The single wall run's stages the double wall run's first wall keeps: up to the plant on it."""
WALL_RUN_DOUBLE_A = replace(
    WALL_RUN, stages={stage: poses for stage, poses in WALL_RUN.stages.items() if stage in WALL_RUN_DOUBLE_A_STAGES},
    target_only=tuple(stage for stage in WALL_RUN.target_only if stage in WALL_RUN_DOUBLE_A_STAGES),
    skill="wall_run_double", stretched=(), beyond=())
"""The double wall run's first wall (``terrain.parkour.mod_wall_run_double``, 2026-11-29): the single
wall run's run-up, last stride, take-off and plant, placed at it as made (its ``StepActor`` sets the
1.2 m pit they were made on), with their focus, ladders, recorded run-up and arrivals (its own
touchdowns and plants). The kick across to the second wall has no pose: from the plant the score
moves on to the second wall's (``WALL_RUN_DOUBLE_B``)."""
WALL_RUN_DOUBLE_B_NAMES = {"wall_plant": "wall_b_plant", "wall_stride": "wall_b_stride", "wall_cross": "wall_b_cross",
                           "wall_push": "wall_b_push", "wall_land": "wall_b_land"}
"""The single wall run's stages the double wall run's second wall takes, from the plant on, under
names of their own: each wall's plants are kept and logged apart (``ParkourEnv._arrivals``)."""
WALL_RUN_DOUBLE_B = StageSet(
    {WALL_RUN_DOUBLE_B_NAMES[stage]: poses for stage, poses in WALL_RUN.stages.items() if stage in WALL_RUN_DOUBLE_B_NAMES},
    entries={}, target_only=tuple(WALL_RUN_DOUBLE_B_NAMES.values()), run_in="wall_b_plant", over_pit=(),
    skill="wall_run_double", module_speed=True, pit_made=WALL_RUN_POSE_PIT,
    stretched=("wall_b_plant", "wall_b_stride", "wall_b_cross"), beyond=("wall_b_push", "wall_b_land"),
    starts_ahead=True, lateral=True, arrivals={"wall_b_plant": "plant"},
)
"""The double wall run's second wall (2026-11-29): the single wall run's plant, stride, cross, push-off
and landing, mirrored onto the far side and stretched over the pit left past its ``StepActor``'s riser
(``WALL_RUN_DOUBLE_B_RISER``), a level lower (``WALL_RUN_DOUBLE_DROP``). A run in from the course
is scored from the plant; its plants, reached from the first wall's kick, are kept as its own
arrivals."""
VERTICAL_RAMP_STAGES: dict[str, tuple[ClimbState, ...]] = {
    stage: tuple(_stage(offset, qpos, rise=lip, qvel=(*velocity, *([0.0] * (3 + len(qpos) - 4))))
                 for lip, offset, qpos, velocity in states)
    for stage, states in VERTICAL_RAMP_POSES.items()
}
"""The vertical ramp's own poses (2026-11-30, the user's review of the first guesses): the first
foot on the curve, the second step, the top step and the launch off it, one per 0.05 of level,
each made for its lip (``made_for`` takes the one for the highest lip no higher) and started
moving at its level's run up the curve (``vertical_ramp_poses``)."""
VERTICAL_RAMP = StageSet(
    {**{stage: CLIMB_STAGES[stage] for stage in ("squat", "kneel", "push_up", "leg_up", "jump")},
     **{stage: CAT_LEAP_STAGES[stage] for stage in ("cat_press", "cat_transition", "cat_pull", "cat_hang", "cat_reach")},
     **VERTICAL_RAMP_STAGES},
    entries={}, target_only=(*VERTICAL_RAMP_STAGES, "cat_reach", "cat_pull", "cat_transition", "cat_press", "jump", "leg_up"),
    run_in="ramp_entry", over_pit=(), catch="cat_hang", never_started=("ramp_launch", "jump", "leg_up"), skill="vertical_ramp",
    focus=("cat_transition", "cat_pull", "cat_reach", "ramp_top_step", "ramp_step", "ramp_entry"),
    arrivals={"ramp_entry": "plant", "ramp_step": "touchdown", "ramp_top_step": "touchdown"},
    arrival_speed={"ramp_entry": 0.8}, arrival_only=("ramp_entry",),
    stance={"ramp_entry": "left_foot", "ramp_step": "right_foot", "ramp_top_step": "left_foot", "ramp_launch": "left_foot"},
)
"""The vertical ramp (a warped wall, 2026-11-30): its own poses up the curve to the launch, then the
cat leap's from the reach at the lip to the press-out, then Climb's to the squat on the top. Every
pose up the curve and at the lip is started moving. The curriculum focuses on the reach and the
curve, from the reach back, the frontier walking down the curve as each passes: the catch and the
climb-out are the cat leap's, which its checkpoint knows (cat_leap_0.0.6: 85-90% at level 1).
From 2026-11-30 (the user) the entry, step and top step are also started from the policy's own
arrivals there (``arrivals``): the entry from a run's first foot on the curve, the step and top
step from its own touchdowns where their poses plant. vertical_ramp_0.0.1 passed the top step 9/10
at 2.4 h and nothing below it, every hand-made start below running into the steep part and stopping.
vertical_ramp_0.0.2 (6 h) still passed nothing below the top step: its own touchdowns there landed
the foot 0.12 m ahead of the hips (the pose: 0.38), and ~40% of those kept were slides back down
from the face. From 2026-11-30 a touchdown arrives only moving on (``ParkourEnv._touchdown_at``),
and the reach of the foot ahead of the hips as it lands pays (``RewardCfg.touchdown_reach``).
vertical_ramp_0.0.3 (12 h) then climbed the curve: entry 51%, step 71%, top step 80%. Its launch
passed 0% in every run, the robot climbing on from the top step without it: started at 0.6 m/s
forward and 1.7-2.9 up, against ~3.3 up where the robot gets there itself. From 2026-12-01 (the
user) it is a pose to reach only (``never_started``), as Climb's jump and leg_up are: still on
``stage_pose``'s path between the top step and the reach, as 0.0.3 learned the curve with. From then the entry keeps only plants at
0.8 of its pose's forward speed or more (``arrival_speed``, ~3.5 m/s at level 0): the run-up's
speed level now starts at 3.0 m/s, from which 0.0.3's robot stalled low on the curve. From 2026-12-02
the entry starts only from those arrivals once some are kept (``arrival_only``), each judged against
the asked speed: vertical_ramp_0.0.5's robot passed 0/10 from the hand-made entry at the 3.2 m lip
(started at 5.4 m/s, made for the first plan's 5.5, it ran along the curve low into the vertical part
and slid back) and 62% from its own plants there. From 2026-12-02 (the user) the transition and the
pull are in the focus too, the transition first on the line, so the frontier while it fails: off
it, they shared ~2% of the starts with the climb-out's other poses, and the transition, the knee
coming up beside the hands, fell from 70% to 26% over vertical_ramp_0.0.4, ~48% in 0.0.5 and
18% to 2% in 0.0.6 (the pull 90% to 56%), the robot practising only its arms-only lift from the
pad."""
GET_UP_STAGES: dict[str, tuple[ClimbState, ...]] = {
    stage: (_stage(offset, qpos),) for stage, (offset, qpos) in GET_UP_POSES.items()}
"""The get-up's hand-made poses, at rest on the fall pad (``get_up_poses``, 2026-12-02)."""
START_POSES: dict[str, ClimbState] = {name: _stage(offset, qpos) for name, (offset, qpos) in _START_POSES.items()}
"""Poses an episode can start from on the course's start instead of standing (``start_poses``,
reset option ``start_pose``, play.py --start-pose): a sprinter's set (2026-12-02), relative to
the start's floor point, at rest, facing +x."""
STRIDE_POSES: dict[str, ClimbState] = {name: _stage(offset, qpos, qvel=qvel)
                                       for name, (offset, qpos, qvel) in _RUN_POSES.items()}
"""A running stride's poses (``run_poses``, 2026-12-02, after the user's gait-analysis figure), the
right foot's half in order (``STRIDE_ORDER``), the left's their mirror: an episode can start from
one in stride on the course's start (``start_pose``; the root moving at its run's commanded speed,
the joints at the stride's own), and the Run task's arms and legs are drawn to them along the
gait's phase (``RewardCfg.run_arm_pose``, ``run_leg_pose``). Relative to the start's floor point,
facing +x."""
STRIDE_ORDER: tuple[str, ...] = tuple(_RUN_POSES)
"""Initial contact, mid stance and toe-off of the right foot, then the float before the left's
contact: a stance spans the first three, a float the last two and the next foot's contact."""
FALL_STARTS = Path(__file__).with_name("fall_starts.npz")


COURSE_FALLS = Path(__file__).with_name("course_falls.npz")


@dataclass(frozen=True)
class CourseFall:
    """One of Procedural's falls handed to its get-up, where it lay (``EventCfg.course_fall_share``)."""

    skill: str
    """The module of the waypoint it was making for."""
    level: float
    """The level that module was built at."""
    waypoint: int
    """That waypoint's place among its module's."""
    offset: np.ndarray
    """Root position minus that waypoint's."""
    qpos: np.ndarray
    """The robot's root orientation (4, world: courses run along +x) and joint angles."""
    qvel: np.ndarray
    """The robot's root (6) and joint velocities."""
    source: str = ""


def course_falls(path: Path = COURSE_FALLS) -> tuple[CourseFall, ...]:
    """CatastrophicFall's course starts (``scripts/make_fall_starts.py --course-falls``), or none
    before they are made."""
    if not path.exists():
        return ()
    data = np.load(path)
    return tuple(CourseFall(str(skill), float(level), int(waypoint), offset, qpos, qvel, str(source))
                 for skill, level, waypoint, offset, qpos, qvel, source in zip(
                     data["skill"], data["level"], data["waypoint"], data["offset"], data["qpos"], data["qvel"],
                     data["source"]))


def fall_starts(path: Path = FALL_STARTS) -> dict[str, tuple[ClimbState, ...]]:
    """The get-up's recorded starts (``scripts/make_fall_starts.py``) by start stage, or none
    before they are made."""
    if not path.exists():
        return {}
    data = np.load(path)
    starts: dict[str, list[ClimbState]] = {}
    for stage, offset, qpos, qvel in zip(data["stage"], data["offset"], data["qpos"], data["qvel"]):
        starts.setdefault(str(stage), []).append(ClimbState(rise=None, offset=offset, qpos=qpos, qvel=qvel,
                                                            event="fall"))
    return {stage: tuple(states) for stage, states in starts.items()}


GET_UP = StageSet(
    GET_UP_STAGES,
    entries={"getup_sit": "getup_supine", "getup_supine": "getup_side", "getup_roll": "getup_side",
             "getup_side": "getup_prone", "getup_side_prop": "getup_hands_knees", "getup_kneel": "getup_half_kneel"},
    target_only=(), run_in="getup_prone", over_pit=(), never_started=("getup_stand",), skill="fall_pad",
    variants=fall_starts(), heading_free=True, jitter={stage: (0.1, np.pi) for stage in GET_UP_STAGES},
    reach_floor=0.25,  # under the hand-made lying poses' 0.34-0.45 m from each other face up and down
)
"""The catastrophic fall's get-up (2026-12-02, the user's approved plan): face down, pushed up on
straight arms, on hands and knees, one knee down, a deep squat, standing; kneeling it puts one
foot forward. From 2026-12-02 (catastrophic_fall_0.0.1) the other starts join the face-down line
the way the robot itself got up: sitting it lies back, on its back it rolls onto its side (the
tucked roll on to it), on its side it rolls face down; propped on an arm it goes to hands and
knees. The plan's routes (sitting into the squat, on its back through the tucked roll and the
prop) went unused: the robot rolled face down from every start, and stage_pose, scored two-sided
along the start's own path only, then paid against its route. Deterministic play stalled where
those paths stopped paying, 5 of 9 sit failures on hands and knees (within the pose's reach but
off sit -> squat), the supine ones rocking between lying and sitting up, short of the roll; the
starts already on the line (push_up, hands_knees, half_kneel) passed 20/20. Each start pose also
starts from the real falls and limp drops nearest it (``variants``), turned any way about the
vertical (``jitter``, with joints 0.1 rad off), and scored in the robot's own heading
(``heading_free``). Every pose is started, the frontier walking the face-down line back from the
squat; standing is the end only."""
ROLL_DROP_RANGE = (3.0, 11.0)
"""Metres the recovery roll's run-up platform can stand over its landing (``terrain.parkour.
mod_recovery_roll``): a running long jump off a tower (2026-12-10, the user: dramatic to watch;
5-7 m asked first, then 7-11 m). Each course draws its drop at random from the bottom up to its
level's (``roll_drop_draw``; 3 m at level 0, 11 m at level 1): from 2026-12-12 (the user: way more
varied) 3-11 m, where until then the level alone set it, 7 m at level 0 to 11 m at level 1, so a
policy at level 1 only ever met 11 m (recovery_roll_0.0.16). Until then 0.6-1.6 m, the parkour-landing study's roll
drops: recovery_roll_0.0.10 learned the roll there, and started just before touchdown falling as
from 5, 7, 9 and 11 m at 4.5-5 m/s it rolled and stood 11/12, untrained (peak contact 30-85 body
weights, the simulation stable)."""
ROLL_DROP_STEP = 0.5
"""Metres between the drops the poses are laid out for (``ROLL_DROPS``); the module's drop is one of
them (``roll_drop_draw``), so every course's poses fit it exactly and the reverse curricula split over
17 drops, not 81."""
ROLL_DROPS: tuple[float, ...] = tuple(round(ROLL_DROP_RANGE[0] + ROLL_DROP_STEP * i, 2) for i in range(
    int(round((ROLL_DROP_RANGE[1] - ROLL_DROP_RANGE[0]) / ROLL_DROP_STEP)) + 1))
"""The drops the roll's poses are laid out for (``made_for`` takes the pose for the highest drop no
higher than the module's)."""
ROLL_GAP_RANGE = (3.0, 5.0)
"""Metres of pit between the take-off edge and the landing, growing with the drop over
``ROLL_GAP_DROPS`` (2026-12-10, the user; 3-6 m asked first): the jump must carry over it. With the
drop's flight (``roll_flight``) the feet land ~4.3 m out from 3 m, ~6.1 m from 7 m and ~7.4 m from
11 m at ``ROLL_RUN_SPEED``: 1.3, 3.1 and 2.4 m to spare."""
ROLL_GAP_DROPS = (7.0, 11.0)
"""The drops the pit grows over, ``ROLL_GAP_RANGE``'s 3 m up to 7 m and 5 m from 11 m: tied to the
drop as when the drops were 7-11 m (the user, 2026-12-12, widening the drops to 3-11 m)."""
ROLL_RUN_SPEED = 4.5
"""m/s the roll's run-up asks and its take-off leaves at (its module's speed, ``tasks.
recovery_roll_cfg``): fast, for the length of the jump and the roll (the user, 2026-12-10: forward
momentum makes the roll easier). 2.5 until then, walked off a 0.6-1.6 m drop."""
ROLL_TAKEOFF_UP = 1.0
"""m/s up the take-off launches at: a long jump's spring, ~0.1 s more in the air from 7 m."""
ROLL_TAKEOFF_BEFORE = 0.15
"""Metres before the edge the take-off's drive foot pushes from (the cat leap's 0.05-0.25 m, their
middle): its root ``TAKEOFF_FOOT_LAG`` ahead of it."""
ROLL_DROP_AIR = 0.25
"""Metres the drop pose's soles hang over the landing (``make_climb_keyframes.ROLL_POSES``)."""
ROLL_ALONG: dict[str, float] = {"roll_land": 0.0, "roll_reach": 0.05, "roll_shoulder": 0.05, "roll_over": 0.30,
                                "roll_back": 0.45, "roll_sit": 1.20, "roll_push": 1.25, "roll_squat": 1.42, "roll_stand": 1.45}
"""Metres past the landing feet each pose on the floor is laid out (each made about its own feet,
hands or seat), so that each follows from the last by what stays put (the user, 2026-12-04): the
feet stay where they landed through the reach and the shoulder entry, and the hands planted at the
reach (0.45 m ahead of the feet) stay through the entry; the shoulder blade takes the floor 0.15 m
past the shoulder's contact with the hips over it, then the upper back 0.15 m further, the hips coming over to ~1.1 m past the feet; the seat comes down just ahead
of where those hips were (1.2 m), the push lifts the seat a little ahead of it (made about the
seat), the squat comes up over the push's feet, tucked in 0.17 m ahead of its seat (made about the
feet; 0.52 m, the legs out, 2026-12-11), and standing is over those feet (from 2026-12-11; the exit
over the far foot until then): ~9.2 m past the edge from 11 m (``ROLL_LANDING``)."""
ROLL_TURNING: dict[str, tuple[float, float]] = {"roll_land": (3.0, 0.0), "roll_reach": (2.5, 0.0), "roll_shoulder": (2.0, 3.0),
                                                 "roll_over": (2.0, 4.0), "roll_back": (2.0, 4.0), "roll_sit": (1.5, 2.5),
                                                 "roll_push": (1.0, 0.0), "roll_squat": (0.8, 0.0)}
"""The poses started in motion: (m/s forward, rad/s turning forward about the world's y). The
landing and the reach keep much of the jump's forward speed, slowing (a roll landing's point, per
the kinematics study: the most forward speed kept of any landing; recovery_roll_0.0.2's first 1.5 h
never once dived from a reach started at rest, 2026-12-05); the mid-roll poses turn at a roll's
~1 turn in 1.5 s over the top, slowing as it comes down onto the seat; the push and the squat
carry what is left of it forward over the feet. 1.5/1.2/1.2/1.0 m/s until
2026-12-10, off a 2.5 m/s walk-off; from a 4.5 m/s run more is kept (the user: momentum makes the
roll easier)."""
GRAVITY = 9.81


def roll_drop_at(d: float) -> float:
    """The highest drop at level ``d``: ``ROLL_DROP_RANGE`` interpolated, down to a ``ROLL_DROPS`` step."""
    drop = ROLL_DROP_RANGE[0] + (ROLL_DROP_RANGE[1] - ROLL_DROP_RANGE[0]) * float(np.clip(d, 0.0, 1.0))
    return max(r for r in ROLL_DROPS if r <= drop + 1e-6)


def roll_drop_draw(rng, d: float) -> float:
    """A course's drop at level ``d``: any of ``ROLL_DROPS`` up to the level's highest (``roll_drop_at``),
    each as likely (the user, 2026-12-12: way more varied)."""
    top = roll_drop_at(d)
    return float(rng.choice([r for r in ROLL_DROPS if r <= top + 1e-6]))


def roll_gap(drop: float) -> float:
    """Metres of pit before the landing with a ``drop`` m drop: ``ROLL_GAP_RANGE`` over ``ROLL_GAP_DROPS``."""
    share = (drop - ROLL_GAP_DROPS[0]) / (ROLL_GAP_DROPS[1] - ROLL_GAP_DROPS[0])
    return ROLL_GAP_RANGE[0] + (ROLL_GAP_RANGE[1] - ROLL_GAP_RANGE[0]) * float(np.clip(share, 0.0, 1.0))


def roll_flight(drop: float, root_z: float) -> tuple[float, float, float, float]:
    """(seconds, root x past the edge, m/s forward, m/s up) of the take-off's flight when its root
    has come down to ``root_z`` over the landing, from the take-off (``roll_takeoff``: its root
    ``TAKEOFF_FOOT_LAG`` past a drive foot ``ROLL_TAKEOFF_BEFORE`` before the edge, its take-off
    height over the run-up's floor) launched at ``ROLL_RUN_SPEED`` and ``ROLL_TAKEOFF_UP``."""
    z0 = drop + CAT_LEAP_TAKEOFF.offset[2]
    fall = z0 - root_z
    t = (ROLL_TAKEOFF_UP + float(np.sqrt(ROLL_TAKEOFF_UP ** 2 + 2.0 * GRAVITY * fall))) / GRAVITY
    return t, TAKEOFF_FOOT_LAG - ROLL_TAKEOFF_BEFORE + ROLL_RUN_SPEED * t, ROLL_RUN_SPEED, ROLL_TAKEOFF_UP - GRAVITY * t


def roll_landing_x(drop: float) -> float:
    """Metres past the edge the feet land after the take-off over a ``drop`` m drop (``roll_flight``
    down to the drop pose's root height less its soles' ``ROLL_DROP_AIR``)."""
    return roll_flight(drop, RECOVERY_ROLL_POSES["roll_drop"][0][2] - ROLL_DROP_AIR)[1]


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """The rotation matrix of a (w, x, y, z) quaternion: body axes as columns, in the world."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _roll_state(stage: str, drop: float) -> ClimbState:
    """``stage``'s pose laid out for a ``drop`` m drop, relative to (the edge's x, the centre line,
    the landing's floor): the take-off (the cat leap's one-footed take-off pose, ``CAT_LEAP_TAKEOFF``)
    at the edge, up on the run-up's floor, launching; the drop pose on the flight's arc where its
    soles are ``ROLL_DROP_AIR`` over the landing, falling as the arc has it then (``roll_flight``);
    the rest at their place along the roll from where the feet land (``ROLL_ALONG``), the mid-roll
    poses turning forward (``ROLL_TURNING``; a free root's angular velocity is in its own frame).
    ``rise`` is the drop, so ``made_for`` picks the layout for the module's."""
    if stage == "roll_takeoff":
        qvel = CAT_LEAP_TAKEOFF.qvel.copy()
        qvel[0], qvel[2] = ROLL_RUN_SPEED, ROLL_TAKEOFF_UP
        offset = np.array([TAKEOFF_FOOT_LAG - ROLL_TAKEOFF_BEFORE, CAT_LEAP_TAKEOFF.offset[1],
                           drop + CAT_LEAP_TAKEOFF.offset[2]])
        return ClimbState(rise=drop, offset=offset, qpos=CAT_LEAP_TAKEOFF.qpos.copy(), qvel=qvel, event="stage")
    offset, qpos = RECOVERY_ROLL_POSES[stage]
    offset, qpos = np.array(offset, dtype=float), np.array(qpos, dtype=float)
    qvel = np.zeros(6 + len(qpos) - 4)
    if stage == "roll_drop":
        _, x, qvel[0], qvel[2] = roll_flight(drop, offset[2])
        offset = offset + (x, 0.0, 0.0)
    else:
        offset = offset + (roll_landing_x(drop) + ROLL_ALONG[stage], 0.0, 0.0)
        if stage in ROLL_TURNING:
            speed, rate = ROLL_TURNING[stage]
            qvel[0] = speed
            if rate:
                qvel[3:6] = _quat_to_mat(qpos[:4]).T @ (0.0, rate, 0.0)  # a forward turn about the world's y
    return ClimbState(rise=drop, offset=offset, qpos=qpos, qvel=qvel, event="stage")


ROLL_STAGES = ("roll_stand", "roll_squat", "roll_push", "roll_sit", "roll_back", "roll_over", "roll_shoulder",
               "roll_reach", "roll_land", "roll_drop", "roll_takeoff")
"""The recovery roll's stages, the last first. The crouch at the edge (``roll_edge``, kept in
``recovery_roll_poses``) went 2026-12-10 for the running take-off: the drop is a long jump now. The
exit over the far hip onto one knee (``roll_exit``, kept there too) went 2026-12-11 for the push and
the squat (the user: up from the seat by pressing both hands into the floor behind, onto both feet):
recovery_roll_0.0.11 turned face down from the seat and pushed up."""
RECOVERY_ROLL_STAGES: dict[str, tuple[ClimbState, ...]] = {
    stage: tuple(_roll_state(stage, drop) for drop in ROLL_DROPS) for stage in ROLL_STAGES}
"""The recovery roll's poses (``recovery_roll_poses``, the last stage first), one layout per drop in
``ROLL_DROPS``."""
RECOVERY_ROLL = StageSet(
    RECOVERY_ROLL_STAGES, entries={"roll_over": "roll_back"},
    target_only=("roll_drop", "roll_shoulder", "roll_over", "roll_back", "roll_sit"),
    run_in="roll_takeoff", over_pit=(), never_started=("roll_stand",), skill="recovery_roll", reach_floor=0.2,
    planted=("roll_takeoff",),
    clip=("roll_takeoff", "roll_drop", "roll_land", "roll_reach", "roll_shoulder", "roll_back", "roll_sit", "roll_push",
          "roll_squat", "roll_stand"),
)
"""The recovery roll (2026-12-04, the user's four-frame figure of a shoulder roll and the parkour
roll as coached and measured): the one-footed take-off at the edge of a tower 3-11 m over a landing
3-5 m out (``ROLL_DROP_RANGE``, ``ROLL_GAP_RANGE``; 7-11 m until 2026-12-12; from 2026-12-10, the user: run fast, jump far,
land on the feet and go straight into the roll; until then crouched at the edge of a 0.6-1.6 m
drop), in the air about to land, the landing with the knees and hips folding and
the hands coming down, the crouch with the lead hand planted ahead and across and the chin tucked
(frame 1), the back of the lead shoulder down with the hips driven up over it from legs still long
(frame 2), the hips over the top with the shoulder blade down and the legs bent and tilted back over
the head (``roll_over``, the user, 2026-12-04), that roll a half turn on with the back down along
the course on the same side and the legs following over the top from behind, bending (frame 3), down onto the seat, the trunk
upright, both arms straight to the floor behind the hips and the legs out, the knees up over both
feet flat 0.55 m ahead (``roll_sit``, the get-up's sit, as the policy sits; the user, 2026-12-12;
tucked forward with one leg folded aside from 2026-12-04, beyond the robot's hips and abdomen), the tuck, the feet pulled in to the butt with
the knees fully bent and the hands pressing into the floor behind as the seat lifts (``roll_push``;
the user, 2026-12-12, the feet 0.53 m out until then), the hips over both feet in a deep squat, the arms swinging forward
(``roll_squat``; the two in place of frame 4's exit over the far leg onto one knee from 2026-12-11,
the user), standing. Roll landings keep the most forward speed and spread the vertical
deceleration longest (Kinematic Analyses of Parkour Landings from as High as 2.7 Meters), and
coaches put the hands first, the chin tucked and the head and knees off the ground.

The poses in motion are targets only (``target_only``, the user: a pose nothing can start from):
the drop is started falling as the drop has it fall by then, moving on at the run-off's speed, and
the over, back and sit poses turning forward at a roll's rate, all plainly in motion. The shoulder
pose had no start at all until recovery_roll_0.0.4 (its weight is on the shoulder and the hands with
the hips going over: started still it would collapse); from 0.0.5 (the user, 2026-12-06) it too is
started moving on and turning (``ROLL_TURNING``): through 0.0.4 the shoulder-to-over transition was
the one piece of the line no start ever showed, and three runs never found it from the reach (0.0.4
belly-flopped from a reach in motion and stood back up). Standing is the end only
(``never_started``). From 2026-12-08 (the user) the over pose is a side entry onto the back
(``entries``), started but off the line a run from the course or the shoulder is scored on: it asks
the hips stacked over the shoulders, which this body never does from a real shoulder entry (0.0.4's
tumble came no nearer than 0.54 m, going over sideways onto the hip), and under
``stage_pose_max_leap`` it blocked every pose after it; the back, 0.25 m from that tumble, is the
next target now. A run from the course is scored from the edge (``run_in``); each pose's reach
is at least 0.2 m (``reach_floor``, the user, 2026-12-06; 0.1 until 0.0.4: the reach and the shoulder
entry lie 0.18 m apart, so they can now count together, and a dive is paid for passing the shoulder).

The clip is kinematic throughout from 2026-12-12 (no ``clip_recorded_at``): the seat's recorded
get-up (``step_motions.STEP_MOTIONS["roll_sit"]``, spliced in from the seat 2026-12-10 to 12-12)
started from the old tucked-forward seat, and with the seat the policy's own, legs out (the user),
it no longer joins it; from the seat the clip draws the feet in to the tuck, over them and up.
recovery_roll_0.0.14 got up from the tuck 8/8 but never tucked from its own seat."""
STAGE_SETS: dict[str, StageSet] = {"climb": CLIMB, "cat_leap": CAT_LEAP, "step_climb": STEP_CLIMB,
                                  "step_hurdle": STEP_HURDLE, "wall_run": WALL_RUN,
                                  "wall_run_double_a": WALL_RUN_DOUBLE_A, "wall_run_double_b": WALL_RUN_DOUBLE_B,
                                  "vertical_ramp": VERTICAL_RAMP, "get_up": GET_UP, "recovery_roll": RECOVERY_ROLL}
CAT_LEAP_ORDER = CAT_LEAP.order
