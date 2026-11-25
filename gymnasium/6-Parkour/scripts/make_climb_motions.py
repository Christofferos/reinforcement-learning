"""Record the Climb task's moving stage starts (``climb_motions.CLIMB_MOTIONS``): states along a
push that carries the robot from one stage pose to the next.

For each move, a cross-entropy search over open-loop action targets (phases of targets and when
each starts: three for the two-handed moves, the arms mirrored left to right; four for the
one-legged ones, ``ONE_SIDED``, each arm and hip its own; six for ``WALKS``) looks for the push
that brings the
climb points closest to the next stage's (the distance ``stage_pose`` scores, either side) with
a hand or forearm on the top all the way (``HANDS_OFF_STEPS``): every stage's pose from press up
has them there, and a push scored on closeness alone let go (2026-10-30). A push that comes
close enough to the next pose (``close_enough``) is replayed and every ``EVERY``-th state along it, and its closest
one, recorded relative to the ledge, velocities and all: DeepMimic's (2018) starts along a
reference motion, and Perceptive Humanoid Parkour (2026) found its high-wall expert would not
converge without starts along its references. A stage start (``EventCfg.stage_motion_share``)
can then begin mid-push, moving the way a push that works moves, where the still pose shows only
where it ends up: climb_0.0.6 held every still pose until the stall. A move whose search comes no
closer than its reach gets no moving starts. The hands stay planted (``HAND_SLIDE``), but for
push_up's, which walk them forward one at a time (``WALKS``); crouch's push is a jump, through
the air from the deep squat to the mid-air press, the hands landing on the top where they come
down (``JUMPS``). run's, out of a run-up, gathers on the floor into takeoff's two-footed crouch
(``GROUNDED``), and takeoff's jumps off both feet together (``TAKEOFF``) to jump's knee over the
edge. A jump that sinks back to hang from the hands stops counting there (``FALL_BACK``). The hands grip the top as in a climb (``ParkourEnvCfg.ledge_grip``) until both
knees are on it and the hips past the edge. A target-only stage (``climb_starts.TARGET_ONLY``), never started
still, is searched from where the push recorded into it came closest, moving as it was
(``lead_in``; from its pose, at rest, when there is none), so the pushes from the crouch's jump
on run as one motion and every start along them moves as a jump does (the user, 2026-11-02);
its recorded push is the only way a climb starts there.

Writes ``g1_parkour/climb_motions.py``, keeping the moves of stages not made this time; floor
poses' moves are made per ledge height, a hanging pose's (made for any ledge) on a 1.0 m one;
``--jobs`` searches run at once, one per ``--seeds`` seed for each move, and with ``--add`` the
pushes already recorded at the heights searched stay, the new ones beside them. ``--bridge`` runs
each stage's last recorded push on from its end to the pose it makes for, the jump over and the
hands planted, and adds that after it: takeoff's, which ended hanging with a straight leg 0.34 m
under the top, on to leg_up's foot on it (2026-11-06).

    python scripts/make_climb_motions.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_parkour.climb_motions import CLIMB_MOTIONS  # noqa: E402
from g1_parkour.climb_starts import (  # noqa: E402
    CLIMB_ENTRIES, CLIMB_ORDER, CLIMB_STAGES, TARGET_ONLY, ClimbState, climb_path, stage_pose,
)
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import LedgeActor  # noqa: E402
from make_climb_keyframes import ledge_env  # noqa: E402

GROUPS = ("abdomen_y", "right_hip_y", "left_hip_y", "right_knee", "left_knee", "shoulder1", "shoulder2", "elbow")
"""Action groups a two-handed push sets: an actuator by name, or both arms' (``ARMS``), mirrored
left to right (the shoulders' sign flipped)."""
ARMS = ("shoulder1", "shoulder2", "elbow")
ONE_SIDED = ("press", "jump", "leg_up", "hang", "push_up", "run", "takeoff")
"""Stages whose move brings one leg up while the other hangs: searched with ``ONE_SIDED_GROUPS``
over four phases, longer. Three mirrored phases came no closer than 0.15 m from leg_up (reach
0.10) out of the support pose (shelved since 2026-11-02); these 0.12 m."""
ONE_SIDED_GROUPS = ("abdomen_y", "abdomen_x", "right_hip_y", "left_hip_y", "right_hip_x", "left_hip_x",
                    "right_knee", "left_knee", "right_shoulder1", "right_shoulder2", "right_elbow",
                    "left_shoulder1", "left_shoulder2", "left_elbow")
SECONDS = 1.5
EVERY = 4
"""Control steps between recorded states (60 ms); the closest state is recorded too, last."""
HANDS_OFF_STEPS = 3
"""Consecutive control steps (45 ms) a push may have no hand or forearm on the top: past them it
counts as let go, and nothing after it counts. ``JUMPS`` may leave it longer."""
RECORD_WITHIN = 0.1
"""Metres from the next pose a push must end within to be recorded, or that pose's reach if it is
wider (``close_enough``). The reach (``ParkourEnv.POSE_REACH_SHARE``) is the pose score's: half
the gap to the nearest neighbour, so it shrinks as poses are added close together, and with jump
0.11 m from leg_up both had 0.056 m (2026-11-02), which failed pushes ending 0.067-0.079 m from
them. A moving start only has to head for the next pose as a push that works does; the pose score
pays the rest of the way."""


JUMP_WITHIN = 0.25
"""``RECORD_WITHIN`` for the jump's pushes (``RISING``, the user, 2026-11-04: wider if needed to
record them): stopped where the hips sink back (``FALL_BACK``), at 0.75 m the crouch's came no
nearer than 0.177 m to press's shape, press's on from it 0.176 m to jump's and jump's on from that
0.201 m to leg_up's. Their rise is what the moving starts are for."""


WITHIN = {"takeoff": 0.2}
"""Stages' own ``RECORD_WITHIN`` (the user, 2026-11-05): takeoff's first push ended 0.196 m from
jump's pose, one hand on the corner, and no climb from any of its states passed (climb_0.0.12,
0 of 90), where jump's pass 96%. At 0.15 m to leg_up's pose none of four searches was recorded;
seed 2's, 0.192 m, both hands on and straight-legged, was accepted at 0.2 m."""


def close_enough(distance: float, reach: float, stage: str | None = None) -> bool:
    """Whether ``stage``'s push ending ``distance`` m from the next pose, of ``reach``, is recorded."""
    return distance <= max(reach, WITHIN.get(stage, JUMP_WITHIN if stage in RISING else RECORD_WITHIN))


HANDS_ON = {"takeoff": 0.05}
"""Pushes that must land both hands resting on the top, at least these metres past the edge and
``HAND_SPREAD`` apart, as jump's pose has them (0.36-0.38 m on, 0.48 m apart; the user,
2026-11-05). takeoff's first push landed the right hand 0.34 m on under the body and the left on
the corner, 0.56 m out to the side: one hand gripped and every climb from it sank into a hang.
Each metre short, of either, adds ``HANDS_WEIGHT`` m to the push's distance, and any miss
``HANDS_MISS`` more, past ``WITHIN``: still ranked, never recorded."""
HAND_SPREAD = (0.35, 0.65)
HANDS_WEIGHT = 1.0
HANDS_MISS = 0.15
DRIFT = {"takeoff": 0.1}
"""Metres the hips may stray to either side of the ledge's centre line in these pushes; each
metre further, at its furthest so far, adds ``DRIFT_WEIGHT`` m to the distance (the user,
2026-11-05). takeoff's first push drifted from 0.10 m one side to 0.35 m the other."""
DRIFT_WEIGHT = 1.0


HAND_SLIDE = 0.05
"""Metres a hand on the top may move from where the push began: planted, as a push's hands are.
support's push to leg_up slid the right hand back to the edge (0.15 to 0.00 m on), press's at
1.0 m 0.11 m."""
TARGETS: dict[str, str] = {"takeoff": "leg_up"}
"""Moves that skip a stage. Crouch's whole jump, up on to straight arms, came within reach of
lockout at no height (2026-10-30: 0.10-0.26 m against 0.08-0.11 m reach, the hands to land
planted), so its jump was recorded to the old press, on the toes. takeoff's jump lands the knee
as far up as it can, on the top as leg_up's is (0.29 m on, jump's 0.12 m), the hands on the
ledge (the user, 2026-11-05: jump's push at 1.0 m was retired as degenerate)."""
JUMPS = {"crouch": 27, "takeoff": 33}
"""Stages whose push is a jump: the control steps (0.4 s) the hands may be off the top, in the
air, before they must land again, planted where they land: the mid-air press has them 0.36 m
on, where push_up's are. In 0.2 or 0.3 s no jump from a 0.75 m ledge's crouch reached press
(0.145-0.157 m; 0.069 m in 0.4 s, 2026-11-02): the hands move 0.3 m on while the feet leave. A jump counts only once both feet have left the floor for
``AIRBORNE_STEPS``, and stops if a foot swings ``KICK_BACK`` behind the hips (the user,
2026-11-02: the hands land on the top at once, the feet push off, the hips thrust up and over;
with 0.6 s hands off and closeness alone, the crouch's push lunged with its legs kicked out
level behind it, the feet hardly off the floor on a 1.0 m ledge)."""
AIRBORNE_STEPS = 3
KICK_BACK = 0.45
"""Metres a foot may be behind the hips during a jump."""
TAKEOFF = {"takeoff": (1.5, 1.0)}
"""Jumps that must leave the floor upward, off both feet together (the user, 2026-11-04): the
most forward and the least upward m/s at take-off, when both feet have left the floor for
``AIRBORNE_STEPS``; each m/s past either, and each control step past ``STAGGER_STEPS`` between
the two feet leaving, adds ``TAKEOFF_WEIGHT`` m (a step, a tenth of it) to the push's distance,
so the search is led to them and one far past them is too far to record. Searched whole out of
the run-up, ended at once past either, no push of 1,920 left the floor slow and up enough; scored
so, the best ran in, dived chest first onto the edge with a leg kicked up behind and climbed on
from standing. The legs push off straight (the user, 2026-11-05: crouch's jumps sprang off bent
legs): each radian either knee is bent past ``STRAIGHT_KNEE`` the step both feet leave the floor
adds ``STRAIGHT_WEIGHT`` m. takeoff's first push left with them bent 0.37 and 0.27 rad. It
leaves at once, out of run's gather (the user, 2026-11-05): each control step past
``LEAVE_STEPS`` before both feet are off adds ``LEAVE_WEIGHT`` m; the first crouched 24 first."""
TAKEOFF_WEIGHT = 1.0
STAGGER_STEPS = 2
STRAIGHT_KNEE = 0.4
STRAIGHT_WEIGHT = 0.25
LEAVE_STEPS = 15
LEAVE_WEIGHT = 0.02
GROUNDED = ("run",)
"""Pushes that end on the floor, the hands off the ledge: scored only while both feet are down
and no hand or forearm is on the top, with no limit on the hands being off it. run's gathers
the run-up into takeoff's crouch (2026-11-04)."""
RISING = ("crouch", "press", "jump", "takeoff")
FALL_BACK = 0.05
"""Metres the hips (the lower body's origin) may sink under their highest, once off the floor, in
the jump's pushes (``RISING``): past them nothing more counts (the user, 2026-11-04). The crouch's
jump at 0.75 m rose to 0.19 m over the top and sank back to 0.00 m, scored on how close it ended
to press's shape alone, so every one of its starts hung from the grip under the edge, where
climb_0.0.11's climbs and run-ups all stalled."""
WALKS = ("push_up",)
"""Stages whose push walks the hands forward, one at a time (the user, 2026-10-30): a hand may
lift off the top and land further on while the other stays down, planted from where it lands.
push_up's hands are 0.42 m on and knee's 0.62 m. Searched like ``ONE_SIDED`` stages, over
``WALK_PHASES`` phases and ``WALK_SECONDS``: a hand each to lift, carry and put down."""
WALK_PHASES = 6
WALK_SECONDS = 2.5
FROM_POSE = ("press", "jump", "leg_up", "hang", "push_up")
"""Stages searched around their own pose: action 0 holds it (the joint targets are where it
starts) and the first draws are ``FROM_POSE_SPREAD`` as wide. Around the standing pose, as the
rest are, the first random pushes from these slid or lifted the hands within 30 ms (2026-10-30),
and press's on 0.75-0.8 m ledges came no nearer than 0.07-0.11 m to lockout once the grip held to
0.15 m over the top; around its pose, 0.01-0.03 m. Only the states are recorded, so the policy
never sees this action origin."""
FROM_POSE_SPREAD = 0.3
CHAINS: dict[str, tuple[tuple[str, ...] | None, ...]] = {"takeoff": (None, None)}
"""Moves searched in segments, each from where the last one's best push came closest (placed as
a moving start is, velocities and all) and scored on its climb points' closeness to the next
pose's (``RobotSpec.climb_points``' names; None all of them); the states along every segment are
recorded, in order (the user, 2026-11-02). Made for the old leg_up's to push_up, the hands
walked on first, then the knee and body: searched whole, in any budget, it came no closer than
0.21 m (reach 0.088); in two segments the hands came within 0.12 m but the body 0.28 m, the
pose sliding off the wall behind them. That leg_up is target only now, its hands on push_up's.
takeoff's jump off both feet (2026-11-04) lands the hands and body first, then drives the knee:
searched whole, it came no nearer than 0.288 m to jump's pose, in two segments 0.196 m. From
2026-11-05 its first segment aims for the top of the jump (``VIA``), the second lands on leg_up."""
RUN_ON = ("takeoff",)
"""Stages whose push only runs on from the one before it (``lead_in``), never searched again from
their own pose: takeoff's jump goes on out of run's gather at once (the user, 2026-11-05)."""
VIA = {"takeoff": "knee_drive"}
"""Moves whose first segment (``CHAINS``) aims for a pose only this search uses
(``climb_starts.RECORDING_POSES``): takeoff's for the top of its jump, knee_drive, scored while
both feet are off the floor, the hands still in the air (no hand need be on the top, and their
time off it starts with the next segment), each metre the hips are short of rising ``HIP_RISE``
over where the push began adding a metre; the next segment lands on leg_up (the user,
2026-11-05). Aimed at leg_up alone, the closest of four searches leaned onto the top and, back on
one foot, swung a knee up to the edge. Asked for both soles 0.3 m over the floor, the only push
recorded tucked both legs up, its hips 0.02 m over standing, and dived: the jump leaves at ~1.5
m/s, which lifts the hips ~0.12 m."""
HIP_RISE = 0.12
PLACED = (*TARGET_ONLY, *RUN_ON)
"""Stages a search puts the robot in (from the push before it, or its pose) instead of starting a
climb there: the target-only ones and those run on (takeoff, which climbs start still in too)."""
LEAD_AT = {"takeoff": 3}
"""Which state of the push before it a run-on search starts from (``lead_in``; else its last):
takeoff's from run's fourth, landing from the last stride on slightly bent legs (0.67 and 0.53
rad), not its gather's 1.26 (the user, 2026-11-05: push off slightly bent legs, shoot up straight).
Each radian the knees then bend past ``DIP_KNEE`` before the feet leave adds ``STRAIGHT_WEIGHT`` m."""
DIP_KNEE = 0.9
ITERATIONS = {"hang": 80, "takeoff": 60}
"""Search iterations for stages whose move needs more than their kind's: hang's pull-up to a knee
on the top came 1 mm short of leg_up's reach in 40 (2026-11-02) and 16 mm inside it in 80; twice
the population in 40 came 11 mm short. takeoff's two segments had 60 each (2026-11-04)."""


def before(stage: str) -> str:
    """The stage whose push leads into ``stage``: the side entry that goes on to it, for one off
    the line (run, for takeoff), else the one before it on the line."""
    if stage not in CLIMB_ORDER:
        return next(entry for entry, joins in CLIMB_ENTRIES.items() if joins == stage)
    return CLIMB_ORDER[CLIMB_ORDER.index(stage) - 1]


def to_top(stage: str) -> int:
    """The stages a climb from ``stage`` has left, itself among them: what orders a chain."""
    return len(CLIMB_ORDER) - CLIMB_ORDER.index(stage) if stage in CLIMB_ORDER else len(climb_path(stage))


CHAINED = tuple(stage for stage in PLACED if stage in CLIMB_ORDER[1:]
                or (stage not in CLIMB_ORDER and stage in CLIMB_ENTRIES.values()))
"""Target-only stages a push leads into (``before``), searched from where it came closest
(``lead_in``): at each ledge height in ``--heights`` that push is made for, in the same run or
already (the jump at 0.75 m, takeoff out of run's gather, 2026-11-04), else, as made for any
ledge, on a 1.0 m one."""


def move_target(stage: str) -> int:
    """The index, along a climb from ``stage`` (``climb_path``; the pose score's), of the stage its
    push makes for: the next one (support, for a hang), or ``TARGETS``'."""
    path = climb_path(stage)
    return path.index(TARGETS.get(stage, path[path.index(stage) + 1]))
OUT = Path(__file__).resolve().parents[1] / "g1_parkour" / "climb_motions.py"


def search_env(height: float) -> ParkourEnv:
    """A Climb course at ``height`` whose climbs end only in a fall: the stalls and the touch
    timeout would cut a push short."""
    env = ledge_env(height)
    env.cfg.termination = replace(env.cfg.termination, stall=False, ledge_touch_steps=None, climb_stall_steps=None)
    return env


def plan(stage: str) -> tuple[tuple[str, ...], int, int, int]:
    """The search for ``stage``'s move: (its action groups, phases, iterations, population)."""
    if stage in WALKS:
        groups, phases, iterations, population = ONE_SIDED_GROUPS, WALK_PHASES, 40, 48
    else:
        groups, phases, iterations, population = (ONE_SIDED_GROUPS, 4, 40, 48) if stage in ONE_SIDED else (GROUPS, 3, 20, 32)
    return groups, phases, ITERATIONS.get(stage, iterations), population


def actions(env: ParkourEnv, theta: np.ndarray, stage: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Each phase's start time (s) after the first and its action vector, from ``theta``."""
    groups, phases_n, _, _ = plan(stage)
    names = [env.model.actuator(a).name for a in range(env.model.nu)]
    times = np.cumsum(0.1 + 0.5 * (np.tanh(theta[-(phases_n - 1):]) + 1) / 2)
    phases = []
    for values in np.tanh(theta[:-(phases_n - 1)]).reshape(phases_n, len(groups)):
        a = np.zeros(env.model.nu)
        for group, v in zip(groups, values):
            for i, name in enumerate(names):
                if name == group:
                    a[i] = v
                elif group in ARMS and name.endswith("_" + group):
                    a[i] = -v if name.startswith("left") and group.startswith("shoulder") else v
        phases.append(a)
    return times, phases


def place(env: ParkourEnv, ledge: LedgeActor, state: ClimbState) -> None:
    """Put the robot in ``state`` (relative to ``ledge``), velocities and all."""
    d = env.data
    d.qpos[0:3] = state.offset + (ledge.riser_x, ledge.y, ledge.top_z)
    d.qpos[3:7] = state.qpos[:4]
    d.qpos[env._robot_qpos_adr] = state.qpos[4:]
    d.qvel[:] = 0.0
    d.qvel[0:6] = state.qvel[:6]
    d.qvel[env._robot_dof_adr] = state.qvel[6:]
    mujoco.mj_forward(env.model, d)


def rollout(env: ParkourEnv, theta: np.ndarray, stage: str, record: bool = False,
            start: ClimbState | None = None, only: tuple[str, ...] | None = None, via: str | None = None,
            bridge: bool = False):
    """The push ``theta`` from ``stage``'s pose, or from ``start`` (a chain's later segment,
    ``CHAINS``, or a target-only stage's lead-in, ``lead_in``): (its closest distance to the next pose's, ``only`` those climb points or all,
    that pose's reach, if ``record`` the states along it: every ``EVERY``-th and the closest last).
    With ``via`` the pose aimed for is that one, airborne (``VIA``). A ``bridge`` (``--bridge``)
    runs on from a recorded push's end with the jump over: none of its rules, the hands planted."""
    seed, begin = 0, CLIMB_ORDER[0] if stage in PLACED else stage  # placed below
    while True:
        env.reset(seed=seed, options={"climb_stage": begin})
        seed += 1
        if env._start_stage == begin:
            break
    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    origin = np.array([ledge.riser_x, ledge.y, ledge.top_z])
    if start is None and stage in PLACED:
        start = stage_pose(stage, ledge.rise)
    if start is not None:
        place(env, ledge, start)
    if stage in FROM_POSE or bridge:
        env._default_act_pos = env.data.qpos[env._act_qpos_adr].copy()
    env._pose_order = (stage, via) if via else climb_path(stage)  # a side entry's (run's) path, though reset as crouch
    j = 1 if via else move_target(stage)
    reach = env._pose_reach(ledge)[1][j]
    times, phases = actions(env, theta, stage)
    hands = [env.model.geom(name).id for name in ("right_hand", "left_hand")]
    planted = env.data.geom_xpos[hands, :2].copy()
    best, closest, states, off, up = np.inf, -1, [], 0, 0
    feet = [env.model.geom(f"{side}_foot").id for side in ("right", "left")]
    floor = ledge.top_z - ledge.rise
    soles = env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0]
    # a jump's later segment (``CHAINS``) or lead-in may start where the one before left it, in the air
    air, lifted, peak, late = 0, bridge or stage not in JUMPS or bool(np.all(soles > floor + 0.01)), -np.inf, 0.0
    left = [None, None]  # the step each foot last left the floor
    strayed = 0.0  # the hips' furthest past DRIFT
    knees = [env.model.joint(f"{side}_knee").qposadr[0] for side in ("right", "left")]
    bent, slow = 0.0, 0  # as both feet leave the floor: radians the more bent knee is past STRAIGHT_KNEE, steps past LEAVE_STEPS
    dip = 0.0  # radians the knees bent most before the feet left
    hips_from = env.data.xpos[env._lower_body_id, 2]  # where the hips began (HIP_RISE)
    for step in range(int((WALK_SECONDS if stage in WALKS else SECONDS) / env.dt)):
        phase = min(int(np.searchsorted(times, step * env.dt, side="right")), len(phases) - 1)
        _, _, terminated, _, _ = env.step(phases[phase])
        # The push keeps a hand or forearm on the top, as every pose from press up has: scored on
        # closeness alone, lockout's let go and dived chest first onto the top, and crouch's
        # jumped with the hands off the edge, even scored only where a hand was down.
        off = 0 if env._arm_on(ledge.top_z) else off + 1
        if off > (HANDS_OFF_STEPS if bridge else JUMPS.get(stage, HANDS_OFF_STEPS)) and stage not in GROUNDED and not via:
            break
        # resting on it, not lifted: over the top, not beside the riser at its height (takeoff's swung back)
        on_top = (env.data.geom_xpos[hands, 2] < ledge.top_z + 0.06) & (env.data.geom_xpos[hands, 0] > ledge.riser_x)
        if stage in WALKS:
            up = 0 if on_top.any() else up + 1
            if up > HANDS_OFF_STEPS:
                break  # both hands up: a walk moves one at a time (a moment's swap is fine)
        if stage in WALKS or stage in JUMPS:
            planted[~on_top] = env.data.geom_xpos[hands, :2][~on_top]  # a lifted hand plants where it lands
        if np.any(on_top & (np.linalg.norm(env.data.geom_xpos[hands, :2] - planted, axis=1) > HAND_SLIDE)):
            break  # a hand slid
        soles = env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0]
        for i, down in enumerate(soles <= floor + 0.01):
            left[i] = None if down else step if left[i] is None else left[i]
        if stage in JUMPS:
            air = air + 1 if np.all(soles > floor + 0.01) else 0
            if not lifted and air == 0:
                dip = max(dip, -float(env.data.qpos[knees].min()))
            if air == 1 and not lifted:  # flexion is negative
                bent = max(0.0, -float(env.data.qpos[knees].min()) - STRAIGHT_KNEE)
                slow = max(0, step - LEAVE_STEPS)
            if not lifted and air >= AIRBORNE_STEPS and stage in TAKEOFF:
                forward, up = TAKEOFF[stage]  # ran on into the wall, or skimmed along, or off one foot
                stagger = max(0, abs(left[0] - left[1]) - STAGGER_STEPS)
                late = (max(0.0, env.data.qvel[0] - forward) + max(0.0, up - env.data.qvel[2]) + 0.1 * stagger
                        + STRAIGHT_WEIGHT * (bent + max(0.0, dip - DIP_KNEE)) + LEAVE_WEIGHT * slow)
            lifted = lifted or air >= AIRBORNE_STEPS
            if np.any(env.data.geom_xpos[feet, 0] < env.data.xpos[env._lower_body_id, 0] - KICK_BACK):
                break  # a foot kicked out behind: a dive, not a jump
        if stage in RISING and lifted and not bridge:
            hips = env.data.xpos[env._lower_body_id, 2]
            peak = max(peak, hips)
            if hips < peak - FALL_BACK:
                break  # sinking back to hang from the hands: the jump has stopped
        if record:
            d = env.data
            states.append((d.qpos[0:3] - origin, np.concatenate([d.qpos[3:7], d.qpos[env._robot_qpos_adr]]),
                           np.concatenate([d.qvel[0:6], d.qvel[env._robot_dof_adr]])))
        if stage in GROUNDED:  # gathered on both feet, the hands off the ledge
            counts = off > 0 and np.all(soles <= floor + 0.02)
        elif via:  # in the air, the hands still up
            counts = lifted and air > 0
        else:
            counts = off == 0 and lifted
        miss = 0.0
        if stage in DRIFT:
            strayed = max(strayed, abs(env.data.xpos[env._lower_body_id, 1] - ledge.y) - DRIFT[stage])
            miss += DRIFT_WEIGHT * strayed
        if via:
            miss += max(0.0, HIP_RISE - float(env.data.xpos[env._lower_body_id, 2] - hips_from))
        elif stage in HANDS_ON:
            x, y, z = env.data.geom_xpos[hands].T
            short = (np.maximum(0.0, ledge.riser_x + HANDS_ON[stage] - x).sum() + np.maximum(0.0, z - ledge.top_z - 0.06).sum()
                     + max(0.0, HAND_SPREAD[0] - abs(y[0] - y[1]), abs(y[0] - y[1]) - HAND_SPREAD[1]))
            miss += HANDS_WEIGHT * short + (HANDS_MISS if short > 0 else 0.0)
        distance = env._pose_distances(ledge, only)[j] + TAKEOFF_WEIGHT * late + miss if counts else np.inf
        if distance < best:
            best, closest = distance, step
        if terminated:
            break
    kept = [states[i] for i in [*range(EVERY - 1, closest, EVERY), closest]] if record and closest >= 0 else []
    return best, reach, kept


def search(env: ParkourEnv, stage: str, start: ClimbState | None = None, only: tuple[str, ...] | None = None,
           seed: int = 0, via: str | None = None, bridge: bool = False):
    """The cross-entropy search's best push from ``stage`` (or ``start``, scored on ``only``, aimed
    for ``via``, a ``bridge``; ``rollout``), its draws seeded with ``seed``: (theta, closest distance, reach)."""
    groups, phases, iterations, population = plan(stage)
    elite = population // 6
    rng = np.random.default_rng(seed)
    dim = phases * len(groups) + phases - 1
    mean, std = np.zeros(dim), np.full(dim, FROM_POSE_SPREAD if stage in FROM_POSE or bridge else 1.0)
    top = (None, np.inf, None)
    for _ in range(iterations):
        thetas = mean + std * rng.standard_normal((population, dim))
        results = [rollout(env, theta, stage, start=start, only=only, via=via, bridge=bridge)[:2] for theta in thetas]
        distances = np.array([r[0] for r in results])
        order = np.argsort(distances)[:elite]
        mean, std = thetas[order].mean(0), thetas[order].std(0) + 0.05
        if distances[order[0]] < top[1] or top[0] is None:  # none close at all: the best tried
            top = (thetas[order[0]], distances[order[0]], results[order[0]][1])
    return top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", default=[*CLIMB_ENTRIES, *CLIMB_ORDER[:CLIMB_ORDER.index("push_up")]],
                        choices=[*CLIMB_ENTRIES, *CLIMB_ORDER[:-1]],
                        help="stages whose move to the next to record (from push_up on, on the top, they are learned)")
    parser.add_argument("--heights", nargs=2, type=float, default=(0.75, 1.0), metavar=("LOW", "HIGH"),
                        help="ledge heights a floor pose's moves are made for")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="searches to run at once, one per process")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0],
                        help="one search per seed for each move, each push recorded that comes close enough")
    parser.add_argument("--add", action="store_true",
                        help="keep the pushes already recorded at the heights searched, the new ones beside them")
    parser.add_argument("--bridge", action="store_true",
                        help="run each stage's last recorded push on from its end (per height) to the pose it "
                             "makes for, the hands planted, and add it after it; keeps every push")
    args = parser.parse_args()
    fmt = lambda values: "(" + ", ".join(f"{v:.4f}" for v in values) + ")"

    def entry(state) -> str:
        return (f"        _motion({fmt(state.offset)},\n            {fmt(state.qpos)},\n"
                f"            {fmt(state.qvel)}, rise={state.rise}),")

    blocks = {}  # each stage's lines; the moves of stages not made this time are kept, if still started from
    for stage, states in CLIMB_MOTIONS.items():
        if stage not in args.stages and stage in CLIMB_STAGES:
            rises = sorted({s.rise for s in states}, key=lambda r: -1 if r is None else r)
            kept = []
            for rise in rises:
                group = [s for s in states if s.rise == rise]
                kept.append(f"        # at {rise or 1.0} m: {len(group)} states (kept)")
                kept.extend(entry(s) for s in group)
            blocks[stage] = [f'    "{stage}": (\n' + "\n".join(kept) + "\n    ),"]
    jobs = []
    for stage in args.stages:
        made = sorted({pose.rise for pose in CLIMB_STAGES[stage]}, key=lambda r: -1 if r is None else r)
        heights = [r for r in made if r is not None and args.heights[0] - 1e-6 <= r <= args.heights[1] + 1e-6] or [None]
        if heights == [None] and stage in CHAINED:  # run on, per height, from the push before it
            made = [rise for made_by, rise, _ in jobs if made_by == before(stage)] or sorted(
                {state.rise for state in CLIMB_MOTIONS.get(before(stage), ())}, key=lambda r: -1 if r is None else r)
            heights = [r for r in made if r is not None and args.heights[0] - 1e-6 <= r <= args.heights[1] + 1e-6] or [None]
        jobs += [(stage, rise, seed) for rise in heights for seed in args.seeds]
    ends = {}  # with --bridge, the last state of each stage's pushes per height, run on from instead
    if args.bridge:
        for stage in args.stages:
            for rise in sorted({s.rise for s in CLIMB_MOTIONS.get(stage, ())}, key=lambda r: -1 if r is None else r):
                if rise is None or args.heights[0] - 1e-6 <= rise <= args.heights[1] + 1e-6:
                    ends[stage, rise] = [s for s in CLIMB_MOTIONS[stage] if s.rise == rise][-1]
        jobs = [(stage, rise, seed) for stage, rise in ends for seed in args.seeds]
    # each stage's pushes per height: (closest distance, reach, states, status) each
    done: dict[str, dict[float | None, list]] = {stage: {} for stage in args.stages}
    for stage in args.stages:  # heights of a stage not searched this time keep their pushes; with --add all do
        searched = set() if args.add or args.bridge else {rise for s, rise, _ in jobs if s == stage}
        for rise in {s.rise for s in CLIMB_MOTIONS.get(stage, ())} - searched:
            kept = [(s.offset, s.qpos, s.qvel) for s in CLIMB_MOTIONS[stage] if s.rise == rise]
            done[stage][rise] = [(0.0, np.inf, kept, f"{len(kept)} states (kept)")]
    def record(result) -> None:
        stage, rise, seed, best, reach, states, seconds = result
        status = f"{best:.3f} m from the next pose (reach {reach:.3f}), {len(states)} states, seed {seed}, {seconds:.0f} s"
        print(f"{stage} at {rise or 1.0} m: {status}", flush=True)
        done[stage].setdefault(rise, []).append((best, reach, states, status))
        lines, entries = [], []
        for r in sorted(done[stage], key=lambda r: -1 if r is None else r):
            for best, reach, states, status in done[stage][r]:
                if not close_enough(best, reach, stage):
                    lines.append(f"    # {stage} at {r or 1.0} m: no push came within reach ({status})")
                    continue
                entries.append(f"        # at {r or 1.0} m: {status}")
                for offset, qpos, qvel in states:
                    entries.append(entry(ClimbState(rise=r, offset=offset, qpos=qpos, qvel=qvel, event="motion")))
        if entries:
            lines.append(f'    "{stage}": (\n' + "\n".join(entries) + "\n    ),")
        blocks[stage] = lines
        write(blocks)  # after each search, so show_climb_motions.py can show it at once

    def lead_in(stage: str, rise: float | None) -> ClimbState | None:
        """Where the push recorded into ``stage`` came closest to it (this run's, else
        ``CLIMB_MOTIONS``'), at its ledge height (1.0 m for a pose made for any): a
        ``TARGET_ONLY`` stage's search starts there, moving, so the recorded pushes run on as one."""
        lead = before(stage)
        for r in (rise, 1.0 if rise is None else rise):
            pushes = [push for push in done.get(lead, {}).get(r, ()) if close_enough(push[0], push[1], lead) and push[2]]
            if pushes:  # the closest
                state = min(pushes, key=lambda push: push[0])[2][LEAD_AT.get(stage, -1)]
                return ClimbState(rise=r, offset=state[0], qpos=state[1], qvel=state[2], event="motion")
            states = [state for state in CLIMB_MOTIONS.get(lead, ()) if state.rise == r]
            if states:
                return states[LEAD_AT.get(stage, -1)]
        return None

    chained = [job for job in jobs if job[0] in CHAINED and not args.bridge]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(make, job, ends[job[:2]], True) for job in jobs if args.bridge]):
            record(future.result())
        for future in as_completed([pool.submit(make, job) for job in jobs if job not in chained and not args.bridge]):
            record(future.result())
        for stage in sorted({job[0] for job in chained}, key=lambda stage: -to_top(stage)):  # each after the one before
            for future in as_completed([pool.submit(make, job, lead_in(*job[:2])) for job in chained if job[0] == stage]):
                record(future.result())
    print(f"wrote {OUT}")


def make(job: tuple[str, float | None, int], lead: ClimbState | None = None, bridge: bool = False):
    """One move's search (seeded) and its recorded push, from ``lead`` (``lead_in``, or a recorded
    push's end for a ``bridge``, one segment) if given, else the stage's pose; from the pose too
    when the push from ``lead`` is not close enough (never for a bridge), the closer kept (jump's from press's push came to 0.139 m of leg_up, from its pose at rest 0.067 m,
    2026-11-02): (stage, rise, seed, closest distance, reach, states, seconds)."""
    stage, rise, seed = job
    started = time.time()
    env = search_env(1.0 if rise is None else rise)

    def push(start: ClimbState | None):
        states = []
        for k, only in enumerate((None,) if bridge else CHAINS.get(stage, (None,))):
            via = VIA.get(stage) if k == 0 and not bridge else None
            theta, best, reach = search(env, stage, start, only, seed, via, bridge)
            _, _, kept = rollout(env, theta, stage, record=True, start=start, only=only, via=via, bridge=bridge)
            if not kept:
                break
            states += kept
            start = ClimbState(rise=rise, offset=kept[-1][0], qpos=kept[-1][1], qvel=kept[-1][2], event="motion")
        return best, reach, states

    best, reach, states = push(lead)
    if lead is not None and not close_enough(best, reach, stage) and stage not in RUN_ON and not bridge:
        print(f"{stage}: {best:.3f} m from the next pose from the push before it; again from its pose", flush=True)
        best, reach, states = min((best, reach, states), push(None), key=lambda result: result[0])
    env.close()
    return stage, rise, seed, best, reach, states, time.time() - started


def write(blocks: dict[str, list[str]]) -> None:
    """Write ``OUT`` from each stage's lines, in climb order."""
    lines = [line for stage in reversed(CLIMB_STAGES) if stage in blocks for line in blocks[stage]]
    OUT.write_text(
        '"""States along pushes from one Climb stage pose to the next, to start climbs from mid-push\n'
        '(``EventCfg.stage_motion_share``). Written by scripts/make_climb_motions.py; do not edit."""\n\n'
        "from __future__ import annotations\n\nimport numpy as np\n\nfrom g1_parkour.climb_starts import ClimbState\n\n\n"
        "def _motion(offset, qpos, qvel, rise: float | None = None) -> ClimbState:\n"
        '    return ClimbState(rise=rise, offset=np.array(offset), qpos=np.array(qpos), qvel=np.array(qvel), event="motion")\n\n\n'
        "CLIMB_MOTIONS: dict[str, tuple[ClimbState, ...]] = {\n" + "\n".join(lines) + "\n}\n"
    )


if __name__ == "__main__":
    main()
