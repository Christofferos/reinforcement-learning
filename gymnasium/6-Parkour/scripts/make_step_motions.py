"""Record StepUp's and WallRun's moving stage starts (``step_motions.STEP_MOTIONS``): states along a
clean step-up, from the last stride's plant over a hurdle or onto a climb, joint velocities and all,
as ``make_cat_leap_motions.py`` does for the cat leap (the user, 2026-11-16); and along the wall
run's run-up into its take-off and onto the wall (the user, 2026-11-20: wall_run_0.0.3 passed 95%
from the take-off and 0% from the run-up, which reached it on the wrong foot, low and falling).

The step poses (``climb_starts.STEP_CLIMB`` / ``STEP_HURDLE``) are frames: the body moving forward,
every joint still. step_up_0.0.1-0.0.2 passed 11-16% of the step-up's starts, and on whole runs a
shin dragged over the top's edge or a toe hit the face on most steps (19/20 climbs at level 1). Each
move here is a cross-entropy search over open-loop action targets (``PHASES`` phases of the legs',
arms' and trunk's joints and when each starts, around the plant pose: action 0 holds it), scored by
the env's pose score (``stage_pose``: the stages reached along the step's path and how far toward the
next) at its best step, up to the move's last pose (``MOVES``). The step must be clean and upright:
the first foot or shin on the face (``ParkourEnv._step_face_touch``), or the torso tipping past
``UPRIGHT``, ends what counts. The best move is replayed
and every ``EVERY``-th state (``EVERY_MOVE``) up to its best step (``HANDOVER_BEFORE`` steps before
it), and that one,
recorded relative to the step's face,
centre line and top. Made at full difficulty (a 0.42 m hurdle, a 0.43 m climb) at ``SPEED``; a start
is placed on whatever step the course has, the same way. The wall run's is made on the 1.2 m pit its
poses were made on (``DIFFICULTY``), from ``START_X`` on the left wall (its moves mirror to the
right one with the poses), and scored through the last stride and the take-off to the plant.

A move named in ``TAUGHT_UNTIL`` also keeps its actions, as the policy would command them, from its
start to that step (``STEP_MOTION_ACTIONS``): the labels a policy started along it is taught
(``ParkourEnv._motion_action``, ``SymmetricPPO.motion_coef``).

Writes ``g1_parkour/step_motions.py`` (``--dry-run`` only prints), keeping the moves not made.
``--video DIR`` replays each recorded move on camera: a GIF at half speed and a filmstrip of the
recorded states, from the side and three-quarters on.

    python scripts/make_step_motions.py
    python scripts/make_step_motions.py --moves wall_run_up --seeds 8 --iterations 60 --population 64 --video results/wall_run_motions
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import ROLL_RUN_SPEED, STAGE_SETS  # noqa: E402
from g1_parkour.step_motions import STEP_MOTION_ACTIONS, STEP_MOTIONS  # noqa: E402
from g1_parkour.terrain.actors import GetUpActor, RollActor, StepActor  # noqa: E402

MOVES = {"hurdle_plant": ("hurdle", "hurdle_step_down", 1.2), "wall_run_up": ("wall_run", "wall_takeoff", 1.0),
         "wall_last_stride": ("wall_run", "wall_plant", 0.8), "roll_sit": ("recovery_roll", "roll_stand", 2.0)}
"""Each move's start stage: (its module, the last stage it is scored up to, seconds). climb_plant's
move went from 2026-11-17 (step_up_0.0.4 passed 0% of its starts): recorded from the old plant pose
to climb_drive, half its states were past the hover and step-up poses added since, the last moving
backward, and the move's reverse curriculum, drawing that one first, never got off it. Climb plant
starts are the plant pose in stride, as the lift's are. The wall run's last stride (2026-11-23, the
user): its push off the floor onto the wall, recorded to the plant, its starts along it in place of
the pose ladder toward the take-off (``climb_starts.WALL_RUN``), whose middle rungs could not jump
high enough to plant (``ParkourEnv.WALL_ROOT_OVER``); wall_run_0.0.13 passed the 0.8 rung 14/16 and
the 0.2 and 0 rungs 0/16 after 5 h on them, lifting the planted foot without pushing."""
SPEED = {"climb": 1.5, "hurdle": 2.0, "wall_run": 3.0, "recovery_roll": ROLL_RUN_SPEED}
"""m/s the module asks while searching: about the middle of its speed levels (climb 1.0-2.3, hurdle
1.5-2.7 in step_up_0.0.1); the wall run's first level, where its course starts."""
DIFFICULTY = {"wall_run": 0.0}
"""A module's level while searching, when not full (1.0): the wall run's poses were made on its
level-0 1.2 m pit."""
START_X = {"wall_run_up": -1.5}
"""Metres before the obstacle a move drawn along a stretch (``StageSet.start_x``) starts while
searching: the wall run's run-up two strides before the take-off's spot, so the move covers the
last stride too."""
TAKEOFF_UP, TAKEOFF_IN, TAKEOFF_ON = 0.9, 0.6, 2.4
"""m/s up, into the wall and along the run the body must be moving on the step it is in the
take-off pose (``taking_off``), so the move ends where wall_run_0.0.5 already passes the take-off.
From that pose (its own start 1.0 in, 1.0 up) it passed 7/8 at in 1.0 / up 1.0, 6/8 at 0.64 / 1.0,
4/8 at 0.8 / 0.8, 1/8 at 1.0 / 0.6 and 0.64 / 0.6: the rise is what counts. Asked 0.3 up and 0.6 in
(the user, 2026-11-20), the second search ended at 0.64 in, 0.60 up and the policy passed none of its
states; with no speed along the run asked, the first traded the run for the jump (3.0 down to 1.3
m/s). Along: 80% of the pose's 3.0 m/s."""


def taking_off(env) -> float:
    """How far short of the take-off the body is now, 0 once it is in the take-off pose (its climb
    points within ``TAKEOFF_CLOSE`` of the pose's) and, on the same step, moving up,
    into the wall and on at ``TAKEOFF_UP``, ``TAKEOFF_IN`` and ``TAKEOFF_ON``, with no sole under the
    floor past ``ParkourEnv.MOTION_START_DEPTH``: the distance past ``TAKEOFF_CLOSE`` in its units, plus
    each speed's shortfall as a share of it, plus the sole's depth past the limit in centimetres. A
    pass or fail alone gave the search nothing to climb: at 0.9 m/s up all eight seeds tied short of
    it. The searches are made on the wall run's left wall (``search_env``): into it is +y."""
    actor = next(a for a in env._actors if isinstance(a, StepActor))
    i = env._pose_order.index("wall_takeoff")
    vx, vy, vz = (float(v) for v in env.data.qvel[:3])
    # no sole sunk past MOTION_START_DEPTH, or training drops the very state the move hands over at
    sunk = -env.MOTION_START_DEPTH - (env._lowest_sole(env.data) - actor.top_z)
    return (max(0.0, float(env._pose_distances(actor)[i]) / TAKEOFF_CLOSE - 1.0)
            + max(0.0, 1.0 - vz / TAKEOFF_UP) + max(0.0, 1.0 - vy / TAKEOFF_IN) + max(0.0, 1.0 - vx / TAKEOFF_ON)
            + max(0.0, 100.0 * sunk))


def planting(env) -> float:
    """How far short of the plant the body is now, 0 once the wall's waypoint counts (a foot on its
    face past the take-off edge with the root high enough: ``ParkourEnv._foot_on_wall``):
    ``PLANT_UNCOUNTED``, plus, in ``PLANT_UNIT``s, the nearest foot's gap to the face, its height
    under ``ParkourEnv.WALL_FOOT_OVER`` and its distance short of the edge, and the root's under
    ``ParkourEnv.WALL_ROOT_OVER`` and ``PLANT_ROOT_MARGIN``, plus the speed along the run's
    shortfall under ``TAKEOFF_ON`` as a share of it (the third search to the plant slowed to 1.3-1.5
    m/s, see ``GATES``); once it counts, the root's and the speed's, and ``PLANT_UNCOUNTED`` with
    no foot on the face, until a foot is on it with the root that margin over the bar: the move's
    last state, its plant. Its first
    version scored the body's distance from the plant pose instead of the foot's from the face: all
    eight seeds closed in on the pose, hands and all, and none touched the wall past the edge, the
    root peaking at 1.34 m before it (2026-11-23).

    Searched out of the run-up's own touchdown (2026-11-25), the push planted 0.18 m before the pit at
    its jump's top, moving away from the face at 0.86 m/s; replayed open-loop past the plant, the body
    bounced 1.5 m out into the pit. Also asking the plant to be past the edge (or within 0.2 m of it),
    not falling, under 0.5 m/s away and over 2 m/s along, four refinements (60 iterations, 7 seeds
    each) peaked the root 4 cm under the bar and none planted; the first push is kept, taught only
    to 3 steps before its plant (``TAUGHT_UNTIL``), the plant left to the policy."""
    actor = next(a for a in env._actors if isinstance(a, StepActor))
    wall = int(np.flatnonzero(env.terrain.waypoint_on_wall)[0])
    platform = float(env._waypoints[wall - 1, 2])
    root = max(0.0, platform + env.WALL_ROOT_OVER + PLANT_ROOT_MARGIN - float(env.root_pos[2]))
    speed = max(0.0, 1.0 - float(env.data.qvel[0]) / TAKEOFF_ON)
    if env._target_index > wall:  # counted: on the face still, high enough over the bar to count once started there
        on = env._foot_on_wall()
        return 0.0 if root <= 0.0 and on else root / PLANT_UNIT + speed + (0.0 if on else PLANT_UNCOUNTED)
    foot = min(max(0.0, actor.y - float(np.max(env.data.geom_xpos[list(geoms)][:, 1])) - PLANT_FOOT_GAP)
               + max(0.0, platform + env.WALL_FOOT_OVER - float(np.min(env.data.geom_xpos[list(geoms)][:, 2])))
               + max(0.0, actor.riser_x - float(np.max(env.data.geom_xpos[list(geoms)][:, 0])))
               for geoms in env._foot_geom_ids)
    return PLANT_UNCOUNTED + (foot + root) / PLANT_UNIT + speed


PLANT_UNCOUNTED = 0.5
"""``planting``'s shortfall while the wall's waypoint has not counted, however close the rest."""
PLANT_ROOT_MARGIN = 0.03
"""Metres over ``ParkourEnv.WALL_ROOT_OVER`` the root must be, a foot on the face, for a recorded
plant to count: the first move to count (2026-11-23, seed 6 of 8) planted with it 1 cm over and
falling; started from there, the foot came off the face and wall_run_0.0.13 never counted the plant.
Refined to 5 cm over, without the foot on the face, the moves recorded their last state two steps
after a plant at 3.7 cm, the foot off the face again."""
PLANT_UNIT = 0.1
"""Metres of a shortfall that count one unit in ``planting``."""
PLANT_FOOT_GAP = 0.09
"""Metres between a foot geom's centre and the wall's face that ``planting`` counts as touching it
(the foot capsules' 0.075 m radius, with a little to spare)."""
TAKEOFF_CLOSE = 0.15
"""m (root mean square over the climb points) the body must be from the take-off pose for
``taking_off``. Within the pose's reach (0.34 m, ``ParkourEnv.POSE_REACH_SHARE``) the fourth search
(2026-11-20) handed over with the inside foot 0.5 m behind the pose's, still on the run-up's line
and low, not swung up toward the wall, the arms 60-110 deg off, and wall_run_0.0.5 passed none of its
states; from the pose, that foot already reaching for the wall, it passed 7 of 8."""


def standing_up(env) -> float:
    """How far short of standing up facing on down the course the body is now, 0 once it stands
    (``GetUpActor.standing_on``: the torso high and upright, nothing but the feet down) and faces
    within 45 deg of the course (``RollActor.facing``): the torso's height short of the stand's in
    ``STAND_UNIT``s, its tilt short of upright (the up axis's height), one for each part but the
    feet on the terrain, and one turned away. The roll's get-up from the seat (2026-12-10, the user:
    from the butt to standing without turning around); recovery_roll_0.0.10 lay on its side and got
    up over its hands and knees."""
    actor = next(a for a in env._actors if isinstance(a, RollActor))
    height = GetUpActor.STAND_HEIGHT * env.cfg.nominal_base_height - (float(env.root_pos[2]) - actor.top_z)
    upright = GetUpActor.STAND_UPRIGHT - float(env.data.xmat[env._root_body_id, 8])
    down = sum(1 for g in env._non_foot_geom_ids if env._touching_terrain((g,)))
    return max(0.0, height) / STAND_UNIT + max(0.0, upright) + down + (0.0 if actor.facing(env) else 1.0)


STAND_UNIT = 0.1
"""Metres of the torso's height short of standing that count one unit in ``standing_up``."""


def pushing_up(env) -> float:
    """``standing_up``'s shortfall, plus one for each hand (``HAND_GEOMS``) that has not yet pushed on
    the floor behind the hips since the move began: the roll's get-up from the seat by pressing both
    hands into the ground behind the body for the momentum onto the feet (the user, 2026-12-11).
    recovery_roll_0.0.11 turned face down from the seat and pushed up; the first recording (no hands,
    from the clip's 1.5 m/s seat) rocked up on the roll's momentum, which the policy's own seats,
    0.5-1.9 m/s, often lack."""
    if env._step_count <= 1:
        env._seat_hands = set()
    for name in HAND_GEOMS:
        geom = env.model.geom(name).id
        if env._touching_terrain((geom,)) and float(env.data.geom_xpos[geom][0]) < float(env.data.qpos[0]):
            env._seat_hands.add(name)
    return standing_up(env) + len(HAND_GEOMS) - len(env._seat_hands)


HAND_GEOMS = ("right_hand", "left_hand")
START_SPEED = {"roll_sit": 0.5}
"""A move's start velocity as a share of its pose's (root and joints), 1 unless named: the roll's
seat at half the clip's 1.5 m/s and 2.5 rad/s, where recovery_roll_0.0.11's own seats came at
0.5-1.9 m/s (2026-12-11)."""


GATES = {"wall_run_up": ("wall_takeoff", taking_off, False), "wall_last_stride": ("wall_plant", planting, False),
         "roll_sit": ("roll_stand", pushing_up, False)}
RETIRED = ("wall_run_up",)
"""Moves made only when named (``--moves``), not by default: the wall run's run-up, retired from
training 2026-11-21 (0/56 after wall_run_0.0.6; the take-off's speed ladder replaced it, see
``climb_starts.StageSet.speed_ladder``). Search 6's is in results/wall_run_motions/search6_takeoff/."""
"""A move's last stage that counts only on a step its check's shortfall is 0, scored below it by
that shortfall until then (``GATE_SHAPE``): the wall run's take-off once
the body is in its pose moving up and into the wall. Its pose score alone checks where the body is,
not how it moves. The third field: whether the check, once it held, stays open (it does not here,
so the move ends on that very step). Scored to the plant (2026-11-20), the first search reached it
in mid-air, no wall touched; the second (a wall foot) planted but drifted away from the wall the
whole flight, and wall_run_0.0.5 passed 0 of its states; the third (a wall foot while moving into
it) slowed to 1.3-1.5 m/s and is kept as a gap jump in results/Gap. Ending at the take-off instead,
the move hands over where the policy already succeeds, and its starts work back from there. Once
its check holds, a move has reached the gated stage, whatever its pose score: the last stride's
plant counts by the wall's waypoint, as training's does, with the body still swinging into the
plant pose."""
STAGE_SET = {"climb": "step_climb", "hurdle": "step_hurdle", "wall_run": "wall_run", "recovery_roll": "recovery_roll"}
TASK = {"climb": tasks.step_up_cfg, "hurdle": tasks.step_up_cfg, "wall_run": tasks.wall_run_cfg,
        "recovery_roll": tasks.recovery_roll_cfg}
GROUPS = ("abdomen_y", "abdomen_x", "right_hip_y", "left_hip_y", "right_hip_x", "left_hip_x",
          "right_knee", "left_knee", "right_shoulder1", "right_shoulder2", "right_elbow",
          "left_shoulder1", "left_shoulder2", "left_elbow")
UPRIGHT = 0.82
"""The torso's up axis must keep at least this vertical share (within ~35 deg of upright), or nothing
counts from there: the first hurdle search dived over the wall head first, its torso level, and the
pose score, on hands, knees, feet and hips, paid it as the step down."""
UNCHECKED_UPRIGHT = ("roll_sit",)
"""Moves the ``UPRIGHT`` rule leaves alone: the roll's get-up starts from the seat, the trunk leaning
back and turning forward (``standing_up`` checks its end)."""
PHASES = {"wall_run_up": 6, "wall_last_stride": 5, "roll_sit": 5}
MIRRORED_WALL = ("wall_run",)
"""Modules whose poses are never mirrored (the wall run's, on its left wall): any start there."""
"""Action phases a move's search sets, 4 unless named: the wall run's run-up covers two strides, the
take-off and the flight onto the wall; its last stride the push, the take-off and the flight."""
GATE_SHAPE = 0.2
"""Of a stage, how far below a gated stage a move scores whose check falls far short: ``short /
(1 + short)`` of it, so every shortfall still ranks. Clipped at one unit short, five of the fifth
search's eight seeds sat at the floor with nothing to climb."""
HANDOVER_BEFORE = {"wall_last_stride": 3}
"""Steps before its best step a move's last recorded state is, 0 unless named: the last stride's
plant (2026-11-23). Started cold from the plant itself, the foot pressed into the face was pushed
off it on the first step and the plant never counted (0/12 for wall_run_0.0.13); from 3 steps before
it, in the air, 0.0.13 planted 8/12 and reached the goal 5/12."""
SPREAD = 0.4
EVERY = 4
EVERY_MOVE = {"wall_last_stride": 2, "roll_sit": 1}
"""Steps between a move's recorded states where not ``EVERY``: the roll's get-up every step, the
reference clip's tail from the seat (``ParkourEnv._clip``), tracked step by step; the last stride's
push (2026-11-23).
Its planted foot hops at steps 8-9 and stomps, 0.7-1.8 cm into the floor through the push (steps
10-14); every 4th step left step 7, before the hop, next to step 15, lifting off at 1.4 m/s up.
Every 2nd keeps step 9, just before the stomp, and steps 11 and 13 in it, started from since
2026-11-24 (``ParkourEnv.MOTION_START_DEPTH``)."""
TAUGHT_UNTIL = {"wall_last_stride": 16}
"""Of a move, the last step whose action is kept (``STEP_MOTION_ACTIONS``) to teach a policy started
along it: the wall run's last stride to step 15, its lift-off (2026-11-25). wall_run_0.0.16 passed
0/16 from step 12 and before, 16/16 from 13 on; given the push's own actions to step 15 and its own
after, it reached the goal 8/8 from step 11 and 4-6/8 from steps 1-9. Recorded again out of the
policy's own run-up touchdown (2026-11-25, after wall_run_0.0.17), the push lifts off at step 7 and
plants at 19: taught to step 16, its last recorded state (``HANDOVER_BEFORE``), the flight
included, which the policy has never flown."""
OUT = Path(__file__).resolve().parents[1] / "g1_parkour" / "step_motions.py"


def search_env(skill: str, render: bool = False):
    """A course of one ``skill`` module (its task's, ``TASK``) at full difficulty or ``DIFFICULTY``
    and ``SPEED``, its stage starts the poses as made (no noise, turn, shift, slow module, recorded
    move, ladder, stage jitter or speed jitter), a stretch's start at ``START_X``, a wall run's wall on the
    left."""
    from g1_parkour.env import ParkourEnv
    from g1_parkour.terrain import parkour

    parkour.WALL_RUN_SIDE = 1
    level = DIFFICULTY.get(skill, 1.0)
    cfg = TASK[skill]()
    cfg.terrain.curriculum = False
    cfg.terrain.params = {**cfg.terrain.params, "skills": (skill,), "skill_weights": {skill: 1.0}}
    cfg.terrain.skill_difficulty = {skill: level}
    cfg.skill_speed_slow_share = 0.0
    cfg.speed_jitter = 0.0
    cfg.events = replace(cfg.events, reset_noise_scale=0.0, stage_yaw_range=0.0, stage_lateral_range=0.0,
                         stage_motion_share=0.0, stage_velocity_noise=0.0, randomize_mass=False, randomize_gear=False)
    cfg.termination = replace(cfg.termination, stall=False)
    env = ParkourEnv(cfg, render_mode="rgb_array" if render else None, width=640, height=480)
    env.set_difficulty({skill: level, f"speed:{skill}": SPEED[skill]})
    name = STAGE_SET[skill]
    stage_set = env._stage_sets[name]
    env._stage_sets[name] = replace(stage_set, jitter={}, speed_ladder={}, pose_ladder={}, start_x={
        stage: (START_X[stage], START_X[stage]) if stage in START_X else span for stage, span in stage_set.start_x.items()})
    env._motion_states = lambda *args: []  # the pose as made, never a move recorded out of it (a target-only stage's)
    return env


def start(env, stage: str) -> int:
    """Reset ``env`` to ``stage``'s pose as made, unmirrored (its joints the pose's own): the seed. A
    wall run's poses are never mirrored on its left wall: any start there."""
    walled = MOVES[stage][0] in MIRRORED_WALL
    for seed in range(64):
        env.reset(seed=seed, options={"climb_stage": stage})
        actor = next(a for a in env._actors if isinstance(a, StepActor))
        made = env._stage_sets[actor.stage_set].pose(stage, actor.rise).qpos[4:]
        if env._start_stage == stage and (walled or np.allclose(env.data.qpos[env._robot_qpos_adr], made, atol=1e-6)):
            return seed
    raise RuntimeError(f"no unmirrored start from {stage}")


def phases_of(stage: str) -> int:
    return PHASES.get(stage, 4)


def actions(env, theta: np.ndarray, phases: int) -> tuple[np.ndarray, np.ndarray]:
    names = [env.model.actuator(a).name for a in range(env.model.nu)]
    columns = [names.index(group) for group in GROUPS]
    times = np.cumsum(0.08 + 0.3 * (np.tanh(theta[-(phases - 1):]) + 1) / 2)
    out = np.zeros((phases, env.model.nu))
    out[:, columns] = np.tanh(theta[:-(phases - 1)]).reshape(phases, len(GROUPS))
    return times, out


def phase_at(times: np.ndarray, phases: np.ndarray, step: int, dt: float) -> np.ndarray:
    """The move's action targets at control step ``step`` (``actions``' phases)."""
    return phases[min(int(np.searchsorted(times, step * dt, side="right")), len(phases) - 1)]


def taught_actions(env, seed: int, stage: str, theta: np.ndarray) -> list[np.ndarray]:
    """The move ``theta``'s actions from ``stage``'s pose, steps 0 to ``TAUGHT_UNTIL``, as the policy
    would command them: about the env's default pose, not the start pose the search holds as 0,
    clipped to the action space."""
    default = env._init_qpos[env._act_qpos_adr].copy()
    env.reset(seed=seed, options={"climb_stage": stage})
    start = env.data.qpos[env._act_qpos_adr].copy()
    times, phases = actions(env, theta, phases_of(stage))
    return [np.clip((start + env._action_scale * phase_at(times, phases, step, env.dt) - default) / env._action_scale,
                    -1.0, 1.0) for step in range(TAUGHT_UNTIL[stage] + 1)]


def view(env) -> np.ndarray:
    """The robot from the side and three-quarters on, side by side (``--video``)."""
    from make_climb_keyframes import snapshot

    centre = env.data.qpos[0:3] - (0.1, 0.0, 0.6)
    return np.hstack([snapshot(env, centre, azimuth, distance=3.4) for azimuth in (90.0, 135.0)])


def rollout(env, seed: int, stage: str, theta: np.ndarray, record: bool = False, frames: list | None = None):
    """The move ``theta`` from ``stage``'s pose: (its best score, the step it came at, the states up
    to it if ``record``), each step's picture added to ``frames`` if given (``view``). Nothing
    counts from the first leg on the step's face."""
    _, until, seconds = MOVES[stage]
    env.reset(seed=seed, options={"climb_stage": stage})
    if stage in START_SPEED:  # a slower start than the pose's (START_SPEED)
        env.data.qvel[0:6] *= START_SPEED[stage]
        env.data.qvel[env._robot_dof_adr] *= START_SPEED[stage]
        mujoco.mj_forward(env.model, env.data)
    env._default_act_pos = env.data.qpos[env._act_qpos_adr].copy()  # action 0 holds the start pose
    step_actor = next(a for a in env._actors if isinstance(a, StepActor))
    origin = np.array([step_actor.riser_x, step_actor.y, step_actor.top_z])
    last = float(env._pose_order.index(until))
    gate = GATES.get(stage)
    gated = float(env._pose_order.index(gate[0])) if gate else np.inf
    opened = False
    times, phases = actions(env, theta, phases_of(stage))
    best, best_step, states = -np.inf, -1, []
    for step in range(int(seconds / env.dt)):
        _, _, terminated, truncated, _ = env.step(phase_at(times, phases, step, env.dt))
        if frames is not None:
            frames.append(view(env))
        if env._step_face_hits:
            break  # a stumble: the step is not clean from here
        if stage not in UNCHECKED_UPRIGHT and env.data.xmat[env._root_body_id].reshape(3, 3)[2, 2] < UPRIGHT:
            break  # pitched over: a dive, not a step
        if record:
            d = env.data
            states.append((d.qpos[0:3] - origin, np.concatenate([d.qpos[3:7], d.qpos[env._robot_qpos_adr]]),
                           np.concatenate([d.qvel[0:6], d.qvel[env._robot_dof_adr]])))
        score = env._pose_score
        short = gate[1](env) if gate is not None else 0.0
        opened = (opened and gate[2]) or (gate is not None and short <= 0.0)
        if opened:  # its check holding reaches the gated stage
            score = gated if score is None else max(float(score), gated)
        if score is not None and not opened:  # short of the gated stage, the less the closer its check
            score = min(float(score), gated - 0.001 - GATE_SHAPE * short / (1.0 + short))
        if score is not None and min(float(score), last) > best:
            best, best_step = min(float(score), last), step
        if terminated or truncated:
            break
    if not record or best_step < 0:
        return best, best_step, []
    end, every = max(0, best_step - HANDOVER_BEFORE.get(stage, 0)), EVERY_MOVE.get(stage, EVERY)
    return best, best_step, [(*states[i], i) for i in [*range(every - 1, end, every), end]]


def search(job):
    stage, seed, iterations, population = job
    began = time.time()
    env = search_env(MOVES[stage][0])
    reset_seed = start(env, stage)
    dim = phases_of(stage) * len(GROUPS) + phases_of(stage) - 1
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(dim), np.full(dim, SPREAD)
    elite = max(2, population // 6)
    top_theta, top = mean.copy(), rollout(env, reset_seed, stage, mean)[0]
    for _ in range(iterations):
        thetas = mean + std * rng.standard_normal((population, dim))
        scores = np.array([rollout(env, reset_seed, stage, theta)[0] for theta in thetas])
        order = np.argsort(-scores)[:elite]
        mean, std = thetas[order].mean(0), thetas[order].std(0) + 0.05
        if scores[order[0]] > top:
            top, top_theta = float(scores[order[0]]), thetas[order[0]]
    best, step, states = rollout(env, reset_seed, stage, top_theta, record=True)
    env.close()
    return stage, seed, best, step, states, time.time() - began, top_theta


def film(stage: str, theta: np.ndarray, step: int, out: Path) -> None:
    """``stage``'s move ``theta`` replayed on camera into ``out``: a GIF at half speed up to its best
    ``step`` and a little past it, and a filmstrip of every ``EVERY``-th step to it."""
    import imageio.v2 as imageio

    env = search_env(MOVES[stage][0], render=True)
    frames: list = []
    rollout(env, start(env, stage), stage, theta, frames=frames)
    env.close()
    out.mkdir(parents=True, exist_ok=True)
    shown = frames[: step + 1 + int(0.3 / env.dt)]
    imageio.mimsave(out / f"{stage}.gif", shown, duration=2.0 * env.dt, loop=0)
    every = EVERY_MOVE.get(stage, EVERY)
    strip = [frames[i] for i in [*range(every - 1, step, every), step]]
    imageio.imwrite(out / f"{stage}_strip.png", np.vstack([np.hstack(strip[i:i + 3]) if len(strip[i:i + 3]) == 3 else
                                                         np.hstack(strip[i:i + 3] + [np.zeros_like(strip[0])] * (3 - len(strip[i:i + 3])))
                                                         for i in range(0, len(strip), 3)]))
    print("filmed", out / f"{stage}.gif", "and", out / f"{stage}_strip.png")


def fmt(values) -> str:
    return "(" + ", ".join(f"{float(v):.4f}" for v in values) + ")"


def write(moves: dict) -> None:
    lines = [
        '"""States along StepUp\'s clean step-ups, from the last stride\'s plant over a hurdle or onto a',
        'climb, and along the wall run\'s run-up onto the wall, to start from mid-move',
        '(``EventCfg.stage_motion_share``). Written by',
        'scripts/make_step_motions.py; do not edit."""',
        "",
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        "from g1_parkour.climb_starts import ClimbState",
        "",
        "",
        "def _motion(offset, qpos, qvel, step=None) -> ClimbState:",
        '    return ClimbState(rise=None, offset=np.array(offset), qpos=np.array(qpos), qvel=np.array(qvel), event="motion",',
        "                      step=step)",
        "",
        "",
        "STEP_MOTIONS: dict[str, tuple[ClimbState, ...]] = {",
    ]
    taught = {}
    for stage in [*MOVES, *[s for s in STEP_MOTIONS if s not in MOVES]]:
        if stage in moves:
            note, states, *made = moves[stage]
            if made:
                taught[stage] = made[0]
        elif stage in STEP_MOTIONS:
            note, states = "kept from the last run", [(s.offset, s.qpos, s.qvel, s.step) for s in STEP_MOTIONS[stage]]
            if stage in STEP_MOTION_ACTIONS:
                taught[stage] = STEP_MOTION_ACTIONS[stage]
        else:
            continue
        lines += [f'    "{stage}": (', f"        # {note}"]
        for offset, qpos, qvel, step in states:
            lines += [f"        _motion({fmt(offset)},", f"            {fmt(qpos)},",
                      f"            {fmt(qvel)}{'' if step is None else f', step={step}'}),"]
        lines.append("    ),")
    lines.append("}")
    lines += ["", "", "STEP_MOTION_ACTIONS: dict[str, tuple[tuple[float, ...], ...]] = {",
              "    # each move's actions from its start, one per control step, as the policy commands them"]
    for stage, steps in taught.items():
        lines.append(f'    "{stage}": (')
        lines += [f"        {fmt(action)}," for action in steps]
        lines.append("    ),")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moves", nargs="+", default=[m for m in MOVES if m not in RETIRED], choices=list(MOVES))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--video", type=Path, default=None, help="directory for a GIF and filmstrip of each recorded move")
    args = parser.parse_args()
    jobs = [(stage, seed, args.iterations, args.population) for stage in args.moves for seed in range(args.seeds)]
    results: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for stage, seed, best, step, states, seconds, theta in pool.map(search, jobs):
            print(f"{stage} -> {MOVES[stage][1]}: seed {seed} score {best:.3f} at step {step}, {len(states)} states, "
                  f"{seconds:.0f} s", flush=True)
            results.setdefault(stage, []).append((best, seed, step, states, theta))
    moves = {}
    for stage, runs in results.items():
        # the highest score; of those tied (each at the move's last pose), the soonest there
        best, seed, step, states, theta = max(runs, key=lambda r: (r[0], -r[2]))
        path = STAGE_SETS[STAGE_SET[MOVES[stage][0]]].path(stage)
        if not states or best <= path.index(stage):
            print(f"{stage}: no clean search got past its own pose (best {best:.3f}); nothing recorded")
            continue
        if stage in GATES and best < path.index(GATES[stage][0]):
            print(f"{stage}: no search passed its {GATES[stage][0]} check (best {best:.3f}); nothing recorded")
            continue
        note = (f"clean to {MOVES[stage][1]} at {SPEED[MOVES[stage][0]]} m/s: score {best:.3f} (stage {path.index(stage)} "
                f"at the start, {path.index(MOVES[stage][1])} the last), step {step}, {len(states)} states, "
                f"seed {seed} of {len(runs)}")
        moves[stage] = (note, states)
        if stage in TAUGHT_UNTIL:
            env = search_env(MOVES[stage][0])
            moves[stage] = (note, states, taught_actions(env, start(env, stage), stage, theta))
            env.close()
        print("recorded", stage, note)
        if args.video is not None:
            film(stage, theta, step, args.video)
    if not args.dry_run and moves:
        write(moves)
        print("wrote", OUT)


if __name__ == "__main__":
    main()
