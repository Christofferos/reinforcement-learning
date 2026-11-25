"""Author the Climb task's stage starts (``climb_starts.CLIMB_STAGES``) by puppeteering the robot.

Springs pull chosen points (hands, knees, feet, pelvis, torso, head, shoulders) to targets set
relative to a ledge (its riser, centre line and top), joint springs pull toward a hint pose, and
gravity and contacts settle the rest, so each pose rests on the ledge without sinking into it.
A pose marked ``settle`` then settles on its contacts, its joints held rigid, until it is at rest
(``settle_rigid``), so it balances where it starts; kneel balanced as set (and is kept as
climb_0.0.1-0.0.5 trained from it). Each pose is printed with its drift held rigid for a second
and the joints' torque it needs (``hold_load``): the press it replaced balanced on neither.
Prints the poses as Python to paste into ``climb_starts.py``; ``--render DIR`` also saves a side
and a three-quarter view of each.

    python scripts/make_climb_keyframes.py --render /tmp/keyframes
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import ANY_LEDGE_FROM  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import LedgeActor, StepActor  # noqa: E402

D = np.radians
ARMS_DOWN = {"right_shoulder1": D(50), "right_shoulder2": D(-44), "left_shoulder1": D(-50), "left_shoulder2": D(44)}
"""Shoulder angles that point an arm straight down (with the elbow at -70 to -90 deg, straight):
the arms are built pointing forward and out, and unhinted, a hand at the edge hung from an upper
arm hanging down with the forearm level, the shoulder well behind the hand."""
POSES = {
    # The last stage first (2026-10-30, the user's frame 6 of PARC's climb): up off the knees into
    # a deep squat on the top, both feet under the hips, hands planted ahead, the torso leaning over
    # the knees, short of the 0.665 m the top waypoint takes as standing; standing up is all that
    # is left.
    "squat": dict(
        settle=True,
        lift=0.3,
        hint={"abdomen_y": D(30), "right_hip_y": D(-110), "left_hip_y": D(-110), "right_knee": D(-150),
              "left_knee": D(-150), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.38, -0.12, 0.08), "left_foot": (0.38, 0.12, 0.08),
                "right_knee": (0.62, -0.14, 0.40), "left_knee": (0.62, 0.14, 0.40),
                "right_hand": (0.86, -0.22, 0.04), "left_hand": (0.86, 0.22, 0.04),
                "pelvis": (0.30, 0.0, 0.36), "torso": (0.62, 0.0, 0.56), "head": (0.80, 0.0, 0.64)},
    ),
    # Kneeling on the top, both shins on it, sitting back, hands planted
    # ahead: the torso 0.55 m over the top, short of the 0.665 m the top waypoint takes as standing.
    "kneel": dict(
        lift=0.3,  # metres over the torso's target it starts from, the legs clear of the top
        hint={"abdomen_y": D(20), "right_hip_y": D(-80), "left_hip_y": D(-80), "right_knee": D(-150),
              "left_knee": D(-150), "right_elbow": D(-80), "left_elbow": D(-80)},
        points={"right_knee": (0.50, -0.1, 0.05), "left_knee": (0.50, 0.1, 0.05),
                "right_foot": (0.15, -0.1, 0.08), "left_foot": (0.15, 0.1, 0.08),
                "right_hand": (0.88, -0.22, 0.04), "left_hand": (0.88, 0.22, 0.04),
                "pelvis": (0.25, 0.0, 0.40), "torso": (0.66, 0.0, 0.50), "head": (0.82, 0.0, 0.56)},
    ),
    # Hands on the top, the right knee on it with the shin along it, the left leg hanging, the
    # body forward between knee and hands (2026-10-29): with the hips behind the edge (centre of
    # mass 0.08 m past it, behind the knee at 0.27 m and the hands at 0.44 m) the old pose rolled
    # off the ledge's side on its own, as climb_0.0.3-0.0.4's policies did from it.
    "knee": dict(
        settle=True,
        hint={"abdomen_y": D(10), "right_hip_y": D(-100), "right_knee": D(-150), "left_hip_y": D(-10),
              "left_knee": D(-15), "right_elbow": D(-80), "left_elbow": D(-80)},
        points={"right_hand": (0.62, -0.24, 0.0), "left_hand": (0.62, 0.24, 0.0),  # pressed onto the top
                "right_knee": (0.30, -0.12, 0.05), "right_foot": (0.04, -0.12, 0.10),
                "pelvis": (0.32, -0.05, 0.36), "torso": (0.60, -0.03, 0.52), "head": (0.76, -0.03, 0.56),
                "left_knee": (-0.05, 0.10, -0.12), "left_foot": (-0.08, 0.10, -0.52)},
    ),
    # Between leg_up and knee (2026-10-30): the arms pushed straight, the chest up over the right
    # knee, its shin along the top, the hands halfway from leg_up's (near the edge) to knee's
    # (0.62 m on), the left leg hanging. It halves leg_up to knee, at 0.43 m the longest move
    # (no push from leg_up came within reach of knee), and the half from leg_up is an arm press.
    # Set further back (the hips 0.22 m on, the hands 0.36 m), it rested square on but, turned
    # 0.05-0.1 rad as starts are, slid back off over the hanging leg's side 0.1-0.2 m.
    "push_up": dict(
        settle=True,
        hint={"abdomen_y": D(10), "right_hip_y": D(-100), "right_knee": D(-140), "left_hip_y": D(-30),
              "left_knee": D(-40), **ARMS_DOWN, "right_elbow": D(-80), "left_elbow": D(-80)},
        # From 1.45 m the hands 0.70 m apart, where jump's caught (2026-11-10)
        points={"right_hand": {1.35: (0.42, -0.24, 0.0), 1.45: (0.42, -0.372, 0.0)},
                "left_hand": {1.35: (0.42, 0.24, 0.0), 1.45: (0.42, 0.372, 0.0)},
                "torso": (0.50, -0.05, 0.48), "head": (0.56, -0.05, 0.66), "pelvis": (0.28, -0.08, 0.30),
                "right_knee": (0.32, -0.13, 0.05), "right_foot": (0.0, -0.13, 0.10), "left_knee": (-0.06, 0.08, -0.15)},
    ),
    # Target only (``climb_starts.TARGET_ONLY``, 2026-11-02): the right knee up on the top, 0.24 m
    # on (at the edge, no push from it reached push_up: its knee had to slide 0.2 m on), its shin
    # along the top, the chest low over it, the hands planted where push_up's settled (0.36 m on),
    # the left leg hanging. Climbs started still from the old leg_up (the hands at the edge, made
    # from the support pose) slid back off the wall within a second under the joints' motors, as
    # the push search's did, so it is passed through, never held; its hands went on to push_up's.
    # The hips under 0.15 m over the top, where the grip let go until 2026-11-03: at 0.153 m they
    # held by friction and the pose tipped off them in 0.1 s. On a 0.55 m ledge (2026-11-06) the
    # left foot stands on the floor behind, the knee bent toward the wall: a step up.
    "leg_up": dict(
        lift=0.4,  # from above: pulled up from below, the knee caught on the edge
        hint={"abdomen_y": D(20), "right_hip_y": D(-110), "right_knee": D(-140), "left_hip_y": D(-20),
              "left_knee": {0.55: D(-70), 0.75: D(-30)}, "right_elbow": D(-20), "left_elbow": D(-20)},
        points={"right_hand": {1.35: (0.344, -0.227, 0.0), 1.45: (0.344, -0.330, 0.0)},  # settle where push_up's are, 0.36 m on; from 1.45 m 0.70 m apart
                "left_hand": {1.35: (0.344, 0.227, 0.0), 1.45: (0.344, 0.330, 0.0)},
                "torso": (0.34, -0.02, 0.20), "head": (0.48, -0.02, 0.30), "pelvis": (0.10, -0.04, 0.04),
                "right_knee": (0.24, -0.14, 0.04), "left_knee": {0.55: (-0.06, 0.10, -0.28), 0.75: (-0.06, 0.10, -0.30)},
                "left_foot": {0.55: (-0.30, 0.10, -0.475), 0.75: (-0.12, 0.10, -0.70)}},
    ),
    # Folded forward out of the lockout (the user's pose, 2026-10-29; frame 3 of PARC's climb,
    # 2026-10-30): the hands where the lockout put them, near the edge, the elbows over them (2-5 cm
    # fore and aft, 0.29 m up, flared 10 cm out) and the forearms upright, the shoulders ahead of and
    # under the elbows, the chest forward over the top and the hips at the edge, the legs down the
    # wall: a muscle-up's transition, aligned to press the body up. The hands grip (the hips are
    # under 0.15 m over the top). For a day (2026-10-30) support lay over the top with the hands
    # 0.42 m on and the elbows bent out to the sides, which the user found misaligned for pushing up.
    # Its legs hang 0.79 m below the top, so on ledges below 0.85 m the feet stand on the floor,
    # the knees back from the wall; tucked up to clear it instead, the pose slid 0.18 m held rigid.
    "support": dict(
        settle=True,
        heights=(0.75, 0.8, 0.85),
        lift={0.75: 0.5, 0.85: 0.05},  # standing on the floor, from above it: the legs start clear of it
        hint={"abdomen_y": D(0), "right_hip_y": D(-80), "left_hip_y": D(-80), "right_elbow": D(40),
              "left_elbow": D(40), "right_knee": {0.75: D(-40), 0.85: None}, "left_knee": {0.75: D(-40), 0.85: None}},
        points={"right_hand": (0.10, -0.21, 0.0), "left_hand": (0.10, 0.21, 0.0),
                "right_elbow": (0.16, -0.26, 0.30), "left_elbow": (0.16, 0.26, 0.30),
                "torso": {0.75: (0.30, 0.0, 0.16), 0.8: (0.34, 0.0, 0.06)},
                "head": {0.75: (0.48, 0.0, 0.26), 0.8: (0.53, 0.0, 0.16)},
                "pelvis": (-0.02, 0.0, 0.06),
                "right_knee": {0.75: (-0.20, -0.1, -0.30), 0.85: (-0.06, -0.1, -0.28)},
                "left_knee": {0.75: (-0.20, 0.1, -0.30), 0.85: (-0.06, 0.1, -0.28)}},
        floor_points={"right_foot": {0.75: (-0.22, -0.1, 0.075), 0.85: None},
                      "left_foot": {0.75: (-0.22, 0.1, 0.075), 0.85: None}},
    ),
    # Hanging from the edge over a pit (2026-11-01, after frame 2 of PARC's climb): the hands
    # gripping at the edge, the elbows a little bent, the body down the wall, the thighs against it,
    # the knees bent, the spine bent 15 deg forward. The pit (``pit``: ``LedgeActor.open_pit``)
    # leaves the legs no floor, so the only way up is a pull with the arms to support. With the feet
    # pressed on the wall, as in the frame, the abdomen needed 1.1-1.6x its torque, the wall
    # keeping the body from hanging straight under the hands (87% bent so); with the arms near
    # straight the hands stopped 2-9 cm short of the top, the arms at full reach. It starts 0.9 m up,
    # the hands above the top (from the torso's height they started inside the ledge), and grips
    # once the springs let go: gripped under them, the grip broke.
    "hang": dict(
        settle=True,
        pit=True,
        lift=0.9,
        hint={"abdomen_y": D(15), "right_hip_y": D(-30), "left_hip_y": D(-30), "right_knee": D(-60),
              "left_knee": D(-60), "right_elbow": D(30), "left_elbow": D(30)},
        points={"right_hand": (0.12, -0.21, 0.0), "left_hand": (0.12, 0.21, 0.0), "torso": (-0.22, 0.0, -0.40)},
    ),
    # The press done (2026-10-29): up on straight arms, the hands at the edge, the shoulders over
    # and a little ahead of them, the hips at the edge and the legs down the wall, about to fold
    # forward onto the top. Hanging from the hands, the body's centre of mass sits at least 0.1 m
    # behind them (the wall keeps the legs back), the wall pushes the legs back as much, and the
    # abdomen (44 Nm) carries that: up to 3x its torque with the hips behind the hands, 65-73% with
    # the centre of mass over them, leaning forward as people do before they fold. Set, it tips
    # back 4 cm onto the legs on the wall and rests there.
    # Cat leap (arm jump, 2026-11-12), made over the pit against a 1.3 m wall. The hands 0.70 m
    # apart, as the tall ledges' (the user, 2026-11-13), so a knee comes up onto the top between
    # them. One-footed take-off (the user, 2026-11-13: keep the run-up's momentum), at the edge:
    # the right foot's last push, the left knee driven up to hip height, both arms swung forward and
    # up toward the wall. Made 1.2 m before this wall (x - 1.2), stored relative to the edge.
    "cat_takeoff": dict(
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(10), "right_hip_y": D(15), "right_knee": D(-10), "left_hip_y": D(-90),
              "left_knee": D(-90), "right_elbow": D(0), "left_elbow": D(0)},
        points={},
        floor_points={"right_foot": (-1.32, -0.10, 0.07), "right_knee": (-1.22, -0.10, 0.47),
                      "pelvis": (-1.14, 0.0, 0.84), "torso": (-1.04, 0.0, 1.26), "head": (-0.98, 0.0, 1.45),
                      "left_knee": (-0.80, 0.10, 0.80), "left_foot": (-0.88, 0.10, 0.46),
                      "right_hand": (-0.70, -0.30, 1.40), "left_hand": (-0.70, 0.30, 1.40)},
    ),
    # Procedural's climb (a block up to 0.43 m, about knee height), stepped up at speed (2026-11-13):
    # procedural_0.0.20 lifted its feet to the top's height and clipped the edge (a foot or shin on
    # the face 2 cm under the top, 10/30). The leading knee driven high, its foot planted 0.18 m onto
    # the top; the trailing foot pushing off the floor behind; the torso leaning into the step; the
    # arms swinging against the legs. Made against a 0.43 m ledge; relative to its riser and top.
    "climb_step_up": dict(
        module="climb",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(25), "right_hip_y": D(-70), "right_knee": D(-70), "left_hip_y": D(-80),
              "left_knee": D(-110), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.20, -0.10, 0.075), "right_knee": (0.28, -0.10, 0.38),
                "pelvis": (0.08, 0.0, 0.74), "torso": (0.28, 0.0, 1.08), "head": (0.38, 0.0, 1.22),
                "left_knee": (0.05, 0.10, 0.35), "left_foot": (-0.20, 0.10, 0.20),
                "right_hand": (0.50, -0.25, 0.95), "left_hand": (-0.10, 0.25, 0.75)},
    ),
    # From 2026-11-17 like climb_step_up (the user's): leaning forward over the foot on the top, the
    # trailing knee pulled up; 0.09 m from the new plant (its foot just over the top) until then.
    # Procedural's hurdle (a wall 0.24 m deep, up to 0.42 m), stepped over at speed (2026-11-13):
    # a foot hit its face 2 cm under the top in 13/30 of procedural_0.0.20's runs. The leading knee
    # high, its foot planted on the wall's top 0.12 m past the face (its middle), to step down the far
    # side; the trailing foot pushing off behind; the torso upright, carrying the speed over the foot.
    # Made against a 0.42 m ledge; relative to the face and top.
    "hurdle_step_up": dict(
        module="hurdle",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(25), "right_hip_y": D(-70), "right_knee": D(-70), "left_hip_y": D(-80),
              "left_knee": D(-110), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.12, -0.10, 0.075), "right_knee": (0.22, -0.10, 0.38),
                "pelvis": (0.02, 0.0, 0.74), "torso": (0.22, 0.0, 1.08), "head": (0.32, 0.0, 1.22),
                "left_knee": (-0.01, 0.10, 0.35), "left_foot": (-0.26, 0.10, 0.20),
                "right_hand": (0.44, -0.25, 0.95), "left_hand": (-0.16, 0.25, 0.75)},
    ),
    # The step-up sequences (2026-11-16, the user: hurdle and climb need poses to train toward, the
    # one step-up pose each was not enough: procedural_0.0.23 passed hurdles 8/20). Made on the
    # module itself at full difficulty (``module``: a 0.43 m climb, a 0.42 m hurdle 0.24 m deep), so
    # the hurdle's far side is open. Relative to the face and top; the floor is 0.43 / 0.42 m under it.
    # The last stride before the face: the trailing (left) foot planted on the floor, about to push;
    # the lead (right) knee driven up past hip height, its foot tucked under it ~0.13 m over the
    # top's height (from 2026-11-16, 0.01 m until then: the move on pulled the foot into the face);
    # the torso leaning into the step; the arms against the legs.
    "climb_plant": dict(
        module="climb",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(25), "right_hip_y": D(-100), "right_knee": D(-95), "left_hip_y": D(5),
              "left_knee": D(-25), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"left_foot": (-0.62, 0.10, -0.355), "left_knee": (-0.56, 0.10, 0.04),
                "pelvis": (-0.58, 0.0, 0.42), "torso": (-0.40, 0.0, 0.78), "head": (-0.30, 0.0, 0.94),
                "right_knee": (-0.20, -0.10, 0.50), "right_foot": (-0.17, -0.10, 0.15),
                "left_hand": (-0.15, 0.25, 0.60), "right_hand": (-0.80, -0.25, 0.45)},
    ),
    # Both feet down (the user, 2026-11-16): the trailing foot planted on the floor behind, the lead
    # foot planted on the top just past the face; the body between them, about to shift onto the top.
    "climb_hover": dict(
        module="climb",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(15), "right_hip_y": D(-80), "right_knee": D(-90), "left_hip_y": D(10),
              "left_knee": D(-30), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.15, -0.10, 0.075), "right_knee": (0.15, -0.10, 0.42),
                "left_foot": (-0.35, 0.10, -0.355), "left_knee": (-0.30, 0.10, 0.00),
                "pelvis": (-0.22, 0.0, 0.40), "torso": (-0.10, 0.0, 0.80), "head": (-0.02, 0.0, 0.98),
                "left_hand": (0.10, 0.25, 0.68), "right_hand": (-0.45, -0.25, 0.50)},
    ),
    # On the top: the lead foot under the hips, its leg nearly straight, carrying the body up; the
    # trailing knee driven forward high past the edge, its foot clear of it, about to land ahead.
    "climb_drive": dict(
        module="climb",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(5), "right_hip_y": D(-15), "right_knee": D(-20), "left_hip_y": D(-95),
              "left_knee": D(-100), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.35, -0.10, 0.075), "right_knee": (0.36, -0.10, 0.48),
                "pelvis": (0.30, 0.0, 0.86), "torso": (0.40, 0.0, 1.25), "head": (0.46, 0.0, 1.44),
                "left_knee": (0.55, 0.10, 0.62), "left_foot": (0.38, 0.10, 0.28),
                "right_hand": (0.65, -0.25, 1.00), "left_hand": (0.10, 0.25, 0.75)},
    ),
    # A stride before the plant (2026-11-16, the user): the lead knee halfway up, its foot just off
    # the floor; the trailing foot planted behind, pushing. The lift starts early.
    "climb_lift": dict(
        module="climb",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(8), "right_hip_y": D(-55), "right_knee": D(-90), "left_hip_y": D(15),
              "left_knee": D(-20), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"left_foot": (-0.70, 0.10, -0.355), "left_knee": (-0.67, 0.10, 0.05),
                "pelvis": (-0.56, 0.0, 0.41), "torso": (-0.47, 0.0, 0.82), "head": (-0.41, 0.0, 1.00),
                "right_knee": (-0.33, -0.10, 0.16), "right_foot": (-0.55, -0.10, -0.20),
                "left_hand": (-0.28, 0.25, 0.64), "right_hand": (-0.78, -0.25, 0.46)},
    ),
    "hurdle_lift": dict(
        module="hurdle",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(5), "right_hip_y": D(-55), "right_knee": D(-90), "left_hip_y": D(15),
              "left_knee": D(-20), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"left_foot": (-0.77, 0.10, -0.345), "left_knee": (-0.74, 0.10, 0.06),
                "pelvis": (-0.62, 0.0, 0.42), "torso": (-0.54, 0.0, 0.83), "head": (-0.48, 0.0, 1.01),
                "right_knee": (-0.37, -0.10, 0.17), "right_foot": (-0.60, -0.10, -0.19),
                "left_hand": (-0.34, 0.25, 0.65), "right_hand": (-0.84, -0.25, 0.47)},
    ),
    # Like climb_plant (the user, 2026-11-17): leaning forward, the lead knee high and its shin pointing
    # down, the foot hovering just over the wall's top; the trailing foot planted on the floor behind.
    "hurdle_plant": dict(
        module="hurdle",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(25), "right_hip_y": D(-100), "right_knee": D(-95), "left_hip_y": D(5),
              "left_knee": D(-25), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"left_foot": (-0.45, 0.10, -0.345), "left_knee": (-0.38, 0.10, 0.03),
                "pelvis": (-0.30, 0.0, 0.42), "torso": (-0.12, 0.0, 0.78), "head": (-0.02, 0.0, 0.94),
                "right_knee": (0.05, -0.10, 0.47), "right_foot": (0.08, -0.10, 0.12),
                "left_hand": (0.10, 0.25, 0.60), "right_hand": (-0.55, -0.25, 0.45)},
    ),
    # Over the wall: the body above the lead foot on its top, the trailing knee driven up and over
    # it, its foot clear above the top, to come down on the far side.
    "hurdle_over": dict(
        module="hurdle",
        held=True,
        lift=0.0,
        hint={"abdomen_y": D(5), "right_hip_y": D(-15), "right_knee": D(-20), "left_hip_y": D(-95),
              "left_knee": D(-100), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"right_foot": (0.12, -0.10, 0.075), "right_knee": (0.15, -0.10, 0.48),
                "pelvis": (0.12, 0.0, 0.86), "torso": (0.21, 0.0, 1.25), "head": (0.27, 0.0, 1.44),
                "left_knee": (0.36, 0.10, 0.60), "left_foot": (0.22, 0.10, 0.26),
                "right_hand": (0.50, -0.25, 0.98), "left_hand": (-0.15, 0.25, 0.76)},
    ),
    # Down the far side: the (now leading) left foot landing on the floor 0.35 m past the far face,
    # its knee soft; the right leg trailing back, its foot just off the top behind; the body carried on.
    # Down the far side, further on (the user, 2026-11-17): the left foot landing 0.61 m past the far
    # face, the right leg trailing over the wall, its foot 0.17 m over the top and ahead of where the
    # over pose had it, never back behind it.
    "hurdle_step_down": dict(
        module="hurdle",
        held=True,
        lift=0.6,  # the feet start above the wall, so the trailing one is not dragged into its far face
        hint={"abdomen_y": D(5), "left_hip_y": D(-35), "left_knee": D(-30), "right_hip_y": D(10),
              "right_knee": D(-90), "right_elbow": D(-30), "left_elbow": D(-30)},
        points={"left_foot": (0.85, 0.10, -0.345), "left_knee": (0.86, 0.10, 0.04),
                "pelvis": (0.72, 0.0, 0.42), "torso": (0.81, 0.0, 0.82), "head": (0.87, 0.0, 1.00),
                "right_knee": (0.45, -0.10, 0.14), "right_foot": (0.15, -0.10, 0.25),
                "right_hand": (1.05, -0.25, 0.70), "left_hand": (0.45, 0.25, 0.50)},
    ),
    # Just off the edge, rising (2026-11-14, between the take-off and the flight): the drive leg
    # trailing behind from its last push, the knee starting to bend; the lead knee still up at hip
    # height; the arms already overhead and forward as in the flight. cat_leap_0.0.3 dropped its arms
    # from the take-off and never reached the flight's. Made in the air over the pit; started from on
    # the flight path (``climb_starts.place_approach``), so only its shape counts.
    "cat_launch": dict(
        held=True,
        pit=True,
        lift=0.0,
        hint={"abdomen_y": D(0), "right_hip_y": D(20), "right_knee": D(-35), "left_hip_y": D(-85),
              "left_knee": D(-85), "right_elbow": D(-60), "left_elbow": D(-60)},
        points={"pelvis": (-1.50, 0.0, -0.10), "torso": (-1.40, 0.0, 0.32), "head": (-1.35, 0.0, 0.52),
                "right_hand": (-0.95, -0.35, 0.62), "left_hand": (-0.95, 0.35, 0.62),
                "left_knee": (-1.14, 0.12, -0.10), "left_foot": (-1.18, 0.12, -0.51),
                "right_knee": (-1.62, -0.10, -0.43), "right_foot": (-1.86, -0.10, -0.76)},
    ),
    # Mid-gap at the top of the arc (the user, 2026-11-13): arms overhead and reaching forward for
    # the top, chest up, knees tucked forward and the shins hanging so the feet meet the wall first.
    # Made in the air over the pit; started from on a flight path to the catch (``climb_starts.
    # place_approach``), so only its shape counts, not where it is made.
    "cat_flight": dict(
        held=True,
        pit=True,
        lift=0.0,
        hint={"abdomen_y": D(-5), "right_hip_y": D(-80), "left_hip_y": D(-80), "right_knee": D(-85),
              "left_knee": D(-85), "right_elbow": D(-70), "left_elbow": D(-70)},
        points={"pelvis": (-1.20, 0.0, -0.20), "torso": (-1.10, 0.0, 0.22), "head": (-1.06, 0.0, 0.42),
                "right_hand": (-0.60, -0.35, 0.55), "left_hand": (-0.60, 0.35, 0.55),
                "right_knee": (-0.84, -0.12, -0.14), "left_knee": (-0.84, 0.12, -0.14),
                "right_foot": (-0.80, -0.12, -0.50), "left_foot": (-0.80, 0.12, -0.50)},
    ),
    # In the air just before the wall: arms reaching for the top, knees drawn up in front so the
    # feet meet the face first, the body leaning back off them; the balls of the feet on the face,
    # the hands over the lip (below).
    "cat_reach": dict(
        held=True,
        pit=True,
        lift=0.0,
        hint={"abdomen_y": D(0), "right_hip_y": D(-95), "left_hip_y": D(-95), "right_knee": D(-80),
              "left_knee": D(-80), "right_elbow": D(10), "left_elbow": D(10)},
        # hands over the lip (the user, 2026-11-14): their spheres 0.04 m past the face and 0.03 m
        # clear of the top, about to land on it; until then 0.10 m short with their bottoms 2 cm
        # under the top, so a forward reach met the face and cat_leap_0.0.1-0.0.2 never caught
        points={"right_hand": (0.12, -0.35, 0.12), "left_hand": (0.12, 0.35, 0.12),
                "torso": (-0.35, 0.0, -0.15), "head": (-0.32, 0.0, 0.04), "pelvis": (-0.46, 0.0, -0.56),
                "right_knee": (-0.15, -0.12, -0.32), "left_knee": (-0.15, 0.12, -0.32),
                "right_foot": (0.0, -0.12, -0.64), "left_foot": (0.0, 0.12, -0.64)},
    ),
    # The cat hang, braced and absorbed: the hands gripping the top at the edge, the arms bent, the
    # feet on the face 0.75 m under the top, the knees folded up but 0.15 m out from the face, so
    # the shins lean 25 deg off it and the feet push into it, not along it (the user, 2026-11-13:
    # friction and push), the hips sat back, the back near upright. Parkour coaching: feet first on
    # the balls, knees, hips and ankles flex, the hands catch the edge and keep the chest off the wall.
    "cat_hang": dict(
        settle=True,
        pit=True,
        lift=0.6,  # from above, so the hands come down onto the top, not into the face below it
        hint={"abdomen_y": D(15), "right_hip_y": D(-110), "left_hip_y": D(-110), "right_knee": D(-110),
              "left_knee": D(-110), "right_elbow": D(-50), "left_elbow": D(-50)},
        points={"right_hand": (0.12, -0.35, 0.0), "left_hand": (0.12, 0.35, 0.0),
                "torso": (-0.26, 0.0, -0.32), "head": (-0.24, 0.0, -0.14), "pelvis": (-0.46, 0.0, -0.72),
                "right_knee": (-0.34, -0.12, -0.40), "left_knee": (-0.34, 0.12, -0.40),
                "right_foot": (-0.07, -0.12, -0.72), "left_foot": (-0.07, 0.12, -0.72)},
    ),
    # Out of the hang (2026-11-13, the user's sketch; coaching's pull with a kick off the wall): the
    # legs drive the body up off the face, the arms pull, and the shoulders come up over the top,
    # the head 0.4 m over it, the arms reaching forward and down to the hands at the edge, the hips
    # 0.25 m under the top and back from the wall, the thighs near level, the knees forward to it and the feet on the face, the shins
    # angled off it (friction and push).
    "cat_pull": dict(
        settle=True,
        pit=True,
        lift=0.3,  # from above, so the hands come down onto the top
        hint={"abdomen_y": D(20), "right_hip_y": D(-100), "left_hip_y": D(-100), "right_knee": D(-90),
              "left_knee": D(-90), "right_elbow": D(-60), "left_elbow": D(-60)},
        points={"right_hand": (0.12, -0.35, 0.0), "left_hand": (0.12, 0.35, 0.0),
                "torso": (-0.36, 0.0, 0.18), "head": (-0.26, 0.0, 0.38), "pelvis": (-0.52, 0.0, -0.24),
                "right_knee": (-0.32, -0.12, -0.45), "left_knee": (-0.32, 0.12, -0.45),
                "right_foot": (-0.07, -0.12, -0.79), "left_foot": (-0.07, 0.12, -0.79)},
    ),
    # Between the pull and the press-out (the user's sketch and notes, 2026-11-13): the
    # transition. The torso close to the wall and starting to bend over the edge, the head over
    # it, the elbows bent out behind the hands; the right knee coming up wide to the side, the
    # legs spread like a climber's so the hips stay against the wall, its foot on the face 0.4 m
    # under the top; the left foot lower on the face.
    "cat_transition": dict(
        settle=True,
        pit=True,
        lift=0.3,
        hint={"abdomen_y": D(45), "right_hip_y": D(-100), "right_knee": D(-130), "left_hip_y": D(-60),
              "left_knee": D(-80), "right_elbow": D(20), "left_elbow": D(20)},
        points={"right_hand": (0.12, -0.35, 0.0), "left_hand": (0.12, 0.35, 0.0),
                "right_elbow": (-0.03, -0.45, 0.14), "left_elbow": (-0.03, 0.45, 0.14),
                "torso": (-0.07, 0.0, 0.04), "head": (0.10, 0.0, 0.14), "pelvis": (-0.26, 0.0, -0.32),
                "right_knee": (-0.12, -0.42, -0.18), "right_foot": (-0.07, -0.32, -0.48),
                "left_knee": (-0.14, 0.20, -0.62), "left_foot": (-0.07, 0.16, -0.90)},
    ),
    # The press-out (2026-11-13): the elbows turned up over the hands, the chest out over the top,
    # the arms pressing the body up, the right foot stepped up the face to 0.4 m under the top so
    # its knee folds up toward the edge, driving, the left leg still down the face.
    "cat_press": dict(
        settle=True,
        pit=True,
        lift=0.3,
        hint={"abdomen_y": D(35), "right_hip_y": D(-125), "right_knee": D(-140), "left_hip_y": D(-20),
              "left_knee": D(-30), **ARMS_DOWN, "right_elbow": D(-50), "left_elbow": D(-50)},
        points={"right_hand": (0.07, -0.35, 0.0), "left_hand": (0.07, 0.35, 0.0),
                "right_elbow": (0.08, -0.40, 0.27), "left_elbow": (0.08, 0.40, 0.27),
                "torso": (0.12, 0.0, 0.16), "head": (0.30, 0.0, 0.24), "pelvis": (-0.18, 0.0, -0.16),
                "right_foot": (-0.07, -0.13, -0.42), "left_foot": (-0.07, 0.12, -0.85)},
    ),
    "lockout": dict(
        settle=True,
        hint={"abdomen_y": D(0), "right_hip_y": D(-10), "left_hip_y": D(-10), "right_knee": D(-5),
              "left_knee": D(-5), **ARMS_DOWN, "right_elbow": D(-85), "left_elbow": D(-85)},
        points={"right_hand": (0.06, -0.19, 0.0), "left_hand": (0.06, 0.19, 0.0),
                "torso": (0.17, 0.0, 0.56), "head": (0.21, 0.0, 0.74), "pelvis": (0.05, 0.0, 0.15),
                "right_knee": (-0.06, -0.1, -0.22), "left_knee": (-0.06, 0.1, -0.22),
                "right_foot": (-0.075, -0.1, -0.60), "left_foot": (-0.075, 0.1, -0.60)},
    ),
    # Target only (``climb_starts.TARGET_ONLY``, the user's, 2026-11-02): between press and leg_up,
    # still in the air: the arms straight, pushing the body up for height, the hands where press
    # put them, the chest out over the top, the hips in at the riser 0.14 m over the top (under
    # 0.15 m, where the grip let go until 2026-11-03), the right knee driven up over the edge, the
    # left leg straight below, as it pushed off the floor, the foot clear of a 0.75 m ledge's. In
    # one push from press no search reached leg_up (0.16 m short; 0.13 m in two segments). On a
    # 0.55 m ledge (2026-11-06) the left foot is on the floor, the knee bent: the knee driven up
    # from standing.
    "jump": dict(
        lift=0.3,
        hint={"abdomen_y": D(30), "right_hip_y": D(-130), "right_knee": D(-140), "left_hip_y": D(0),
              "left_knee": {0.55: D(-60), 0.75: D(0)}, "right_elbow": D(-80), "left_elbow": D(-80)},  # -80: straight
        # The hands settle where push_up's are, 0.36 m on; from 1.45 m (2026-11-09, the user's) 0.70 m
        # apart (2026-11-10; 0.72 m, then 0.65 m, for a day), as leg_up's and push_up's from 1.45 m:
        # climb_0.0.19 caught 1.55 m tops 0-0.14 m from the edge, the hands in the driven knee's way.
        points={"right_hand": {1.35: (0.305, -0.211, 0.0), 1.45: (0.30, -0.292, 0.0)},
                "left_hand": {1.35: (0.305, 0.211, 0.0), 1.45: (0.30, 0.292, 0.0)},
                "torso": (0.26, 0.0, 0.34), "head": (0.40, 0.0, 0.44), "pelvis": (-0.04, 0.0, 0.07),
                "right_knee": (0.02, -0.12, 0.10), "right_foot": (-0.18, -0.12, 0.02),
                "left_knee": {0.55: (-0.04, 0.10, -0.30), 0.75: (-0.10, 0.10, -0.32)},
                "left_foot": {0.55: (-0.32, 0.10, -0.475), 0.75: (-0.24, 0.10, -0.68)}},
    ),
    # Target only (``climb_starts.TARGET_ONLY``, 2026-11-02): the reach out of the crouch in the
    # air, reaching onto the top, the hands landing where push_up's settled, the chest over the edge,
    # the hips a little under the top and the legs trailing, the feet off the floor of any ledge
    # from 0.75 m. A climb's pose score pays for getting there, so for leaving the floor: on a
    # taller ledge the arms alone cannot lift the body. Until then it stood on the toes at the
    # wall's foot, the hands at the edge, one per 5 cm of ledge height to 1.1 m. On a 0.55 m ledge
    # (2026-11-06) the hips are 0.08 m higher, near the top's height, and the trailing feet rest on
    # the floor, about to leave it.
    "press": dict(
        lift={0.55: 0.3, 0.75: 0.05},  # on 0.55 m from above, the legs clear of the floor while they fold
        hint={"abdomen_y": D(10), "right_hip_y": {0.55: D(-70), 0.75: D(-40)}, "left_hip_y": {0.55: D(-70), 0.75: D(-40)},
              "right_knee": {0.55: D(-110), 0.75: D(-60)}, "left_knee": {0.55: D(-110), 0.75: D(-60)},
              "right_elbow": D(30), "left_elbow": D(30)},
        points={"right_hand": (0.385, -0.252, 0.0), "left_hand": (0.385, 0.252, 0.0),  # settle where push_up's are, 0.36 m on
                "torso": {0.55: (0.14, 0.0, 0.30), 0.75: (0.12, 0.0, 0.24)},
                "head": {0.55: (0.26, 0.0, 0.46), 0.75: (0.24, 0.0, 0.40)},
                "pelvis": {0.55: (-0.16, 0.0, -0.04), 0.75: (-0.16, 0.0, -0.12)},
                "right_knee": {0.55: (-0.10, -0.1, -0.28), 0.75: (-0.12, -0.1, -0.42)},
                "left_knee": {0.55: (-0.10, 0.1, -0.28), 0.75: (-0.12, 0.1, -0.42)},
                "right_foot": {0.55: (-0.36, -0.1, -0.475), 0.75: (-0.36, -0.1, -0.62)},
                "left_foot": {0.55: (-0.36, 0.1, -0.475), 0.75: (-0.36, 0.1, -0.62)}},
    ),
    # Squatting deep at the wall's foot, hands at the edge, elbows bent: the dip before the jump
    # (the user's pose, 2026-10-29; deeper from 10-30, the pelvis 0.52 m over the floor, not
    # 0.72, the knees bent 105-115 deg, for a higher jump). The feet are spheres, so the centre of
    # mass sits between them and the hands and leans on the hands: over the feet, held rigid, it
    # fell back. The knees are held 0.13-0.18 m off the wall: a squat this deep swings them ahead
    # of the feet, and left to themselves they sank 8 cm into the riser. It starts 0.4 m up, the
    # legs clear of the floor and the riser while they fold.
    "crouch": dict(
        settle=True,
        lift=0.4,
        hint={"abdomen_y": D(20), "right_hip_y": D(-95), "left_hip_y": D(-95), "right_knee": D(-110),
              "left_knee": D(-110), "right_elbow": D(0), "left_elbow": D(0)},
        points={"right_hand": (0.06, -0.21, 0.0), "left_hand": (0.06, 0.21, 0.0)},
        floor_points={"right_foot": (-0.50, -0.1, 0.075), "left_foot": (-0.50, 0.1, 0.075),
                      "right_knee": (-0.18, -0.1, 0.45), "left_knee": (-0.18, 0.1, 0.45),
                      "pelvis": (-0.46, 0.0, 0.55), "torso": (-0.14, 0.0, 0.98)},
    ),
    # Off the line, between the run-up and jump (the user's, 2026-11-04): the run gathered into a
    # two-footed take-off 0.55 m before the riser, both feet planted side by side, the knees bent,
    # the hips back and the torso leaning in, the arms swung back to swing up through the jump.
    # The hands are off the ledge: the jump lands them on the top, where jump's are. Let go on its
    # feet, it fell forward onto the top, so it is taken as the points hold it (``held``).
    "takeoff": dict(
        held=True,  # a moment of a jump, passed through: it stands only mid-move
        lift=0.3,
        hint={"abdomen_y": D(35), "right_hip_y": D(-80), "left_hip_y": D(-80), "right_knee": D(-85),
              "left_knee": D(-85), "right_elbow": D(-60), "left_elbow": D(-60)},
        points={},
        floor_points={"right_foot": (-0.55, -0.1, 0.075), "left_foot": (-0.55, 0.1, 0.075),
                      "right_knee": (-0.38, -0.1, 0.40), "left_knee": (-0.38, 0.1, 0.40),
                      "pelvis": (-0.68, 0.0, 0.64), "torso": (-0.38, 0.0, 1.00),
                      "right_hand": (-0.66, -0.26, 0.78), "left_hand": (-0.66, 0.26, 0.78)},
    ),
    # Only aimed for by takeoff's push search (``climb_starts.RECORDING_POSES``), never started
    # from or scored: the top of the jump (the user, 2026-11-05), the hips 0.13 m over standing,
    # the left leg straight below, the right thigh driven up, its knee bent tight at the top's
    # height over the corner, the torso upright and the arms reaching for the top 0.36 m on. Made
    # first 0.3 m airborne, the hips 0.42 m over a 0.75 m top: the robot's jump leaves at ~1.5 m/s
    # and lifts the hips ~0.12 m, and the search's push for it tucked both legs up and dived.
    "knee_drive": dict(
        held=True,
        heights=(0.55, 0.75),
        lift=0.0,
        hint={"abdomen_y": D(10), "right_hip_y": D(-80), "left_hip_y": D(0), "right_knee": D(-125),
              "left_knee": D(-3), "right_elbow": D(0), "left_elbow": D(0)},
        points={},
        floor_points={"pelvis": (-0.36, 0.0, 0.97), "torso": (-0.30, 0.0, 1.39),
                      "right_knee": (-0.02, -0.1, 0.78), "right_foot": (-0.30, -0.1, 0.62),
                      "left_knee": (-0.40, 0.1, 0.55), "left_foot": (-0.42, 0.1, 0.16),
                      "right_hand": (0.0, -0.25, 1.15), "left_hand": (0.0, 0.25, 1.15)},
    ),
    # The wall run (2026-11-18, the user): five stages from the concept sketches in
    # results/wall_run_poses/ (sketch_wall_run_poses.py), themselves from parkour coaching: take off
    # the outside foot at a shallow angle, airborne before the wall; the inside foot plants ball-first
    # a little below the hip and the inside hand on the wall takes the impact; the body leans away
    # from the wall over the pit so the feet push into it; short, quick steps, knees up; the last
    # foot pushes forward and out with the arms thrown at the landing; land on the ball of the lead
    # foot under the knee and run on. Relative to the pit's start (x), the wall's face (y, the
    # course to its right) and the platforms' top (z), on a 1.2 m pit (``WALL_RUN_POSE_D``),
    # scaled from the sketch to the robot (pelvis 0.85 m, chest 1.27 m standing). Held where the
    # points put them: each is a moment of a run, passed through in the air.
    "wall_land": dict(
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_y": D(10), "right_hip_y": D(-45), "right_knee": D(-50), "left_hip_y": D(10),
              "left_knee": D(-100)},
        points={"pelvis": (1.80, -0.72, 0.75), "torso": (1.90, -0.74, 1.16), "head": (1.95, -0.75, 1.34),
                "right_knee": (2.00, -0.80, 0.42), "right_foot": (1.95, -0.80, 0.075),
                "left_knee": (1.72, -0.63, 0.33), "left_foot": (1.42, -0.63, 0.45),
                "right_hand": (2.18, -1.00, 0.98), "left_hand": (2.20, -0.52, 1.00)},
    ),
    "wall_push": dict(
        # 12 cm further on than first made (2026-11-19), off the foot ``wall_cross`` plants.
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_y": D(5), "right_hip_y": D(-80), "right_knee": D(-90), "left_hip_y": D(-20),
              "left_knee": D(-20)},
        points={"pelvis": (1.52, -0.65, 1.10), "torso": (1.62, -0.70, 1.51), "head": (1.66, -0.72, 1.70),
                "left_knee": (1.39, -0.32, 0.87), "left_foot": (1.22, -0.06, 0.62),
                "right_knee": (1.90, -0.82, 0.95), "right_foot": (1.74, -0.85, 0.66),
                "left_upper_arm": (1.62, -0.53, 1.57), "right_upper_arm": (1.62, -0.87, 1.57),
                "left_hand": (2.07, -0.58, 1.45), "right_hand": (2.04, -0.98, 1.40)},
    ),
    # The second wall step (the user, 2026-11-19): the left foot swung forward past the right leg
    # onto the face 0.27 m past the right's plant, where the push then pushes off it; the right
    # foot trails just off the face behind, the left hand still on the wall, the right arm forward.
    "wall_cross": dict(
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_x": D(-18), "left_hip_y": D(-70), "left_knee": D(-80), "right_hip_y": D(10),
              "right_knee": D(-70)},
        points={"pelvis": (1.02, -0.42, 1.08), "torso": (1.07, -0.60, 1.44), "head": (1.10, -0.68, 1.61),
                "left_knee": (1.30, -0.22, 0.82), "left_foot": (1.22, -0.07, 0.60),
                "right_knee": (0.95, -0.32, 0.80), "right_foot": (0.85, -0.18, 0.56),
                "left_upper_arm": (1.03, -0.45, 1.56), "right_upper_arm": (1.08, -0.77, 1.46),
                "left_elbow": (1.05, -0.22, 1.40), "left_hand": (1.22, 0.01, 1.46),
                "right_elbow": (1.25, -0.92, 1.30), "right_hand": (1.40, -1.00, 1.22)},
    ),
    "wall_stride": dict(
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_x": D(-20), "right_hip_x": D(5), "right_hip_y": D(-70), "right_knee": D(-70),
              "left_hip_y": D(-10), "left_knee": D(-60)},
        # Turned 35 deg toward the wall, as a wall runner opens the hips to it: the right leg's
        # swing then reaches the face, where crossing over square it stopped 7 cm short (the
        # hips barely adduct) with the thighs locked against each other.
        points={"pelvis": (0.80, -0.32, 1.10), "torso": (0.85, -0.56, 1.46), "head": (0.88, -0.66, 1.63),
                "right_knee": (1.02, -0.22, 0.88), "right_foot": (0.95, -0.06, 0.60),
                # The left foot just off the face behind, where it planted: swung forward it
                # locked the right thigh's crossing.
                "left_knee": (0.66, -0.22, 0.78), "left_foot": (0.50, -0.14, 0.58),
                "left_upper_arm": (0.75, -0.42, 1.56), "right_upper_arm": (0.95, -0.70, 1.44),
                "left_elbow": (0.95, -0.25, 1.45), "left_hand": (1.05, -0.02, 1.50),
                "right_elbow": (0.70, -0.95, 1.35), "right_hand": (0.58, -1.12, 1.22)},
    ),
    "wall_plant": dict(
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_x": D(-18), "left_hip_y": D(-50), "left_knee": D(-70), "right_hip_y": D(-70),
              "right_knee": D(-90)},
        points={"pelvis": (0.25, -0.45, 1.05), "torso": (0.30, -0.62, 1.44), "head": (0.31, -0.70, 1.61),
                "left_knee": (0.45, -0.22, 0.72), "left_foot": (0.30, -0.07, 0.48),
                # The right thigh driven forward close beside the left (the user, 2026-11-19), so
                # the next step reaches the wall sooner: 0.16 m between the knees, the right hip at
                # its 5 deg inward stop (0.36 m apart, out over the pit, until then).
                "right_knee": (0.62, -0.36, 0.85), "right_foot": (0.40, -0.40, 0.58),
                "left_upper_arm": (0.29, -0.46, 1.56), "right_upper_arm": (0.29, -0.78, 1.44),
                # The hand's centre pulled 1 cm into the face: at 1.5 cm out it settled 3 mm short.
                "left_elbow": (0.22, -0.22, 1.30), "left_hand": (0.45, 0.01, 1.40),
                "right_elbow": (0.27, -0.98, 1.34), "right_hand": (0.25, -1.20, 1.40)},
    ),
    "wall_takeoff": dict(
        module="wall_run", held=True, lift=0.0,
        hint={"abdomen_y": D(10), "right_hip_y": D(10), "right_knee": D(-20), "left_hip_y": D(-90),
              "left_knee": D(-100)},
        # The hips 4 cm lower than the sketch's and the drive foot pulled 2 cm into the platform:
        # 0.82 m from the hip, past the 0.78 m leg, the foot hung 1-2 cm over it. Turned 15 deg
        # toward the wall about the hips and 12 cm closer to it (the user, 2026-11-19): square to
        # the course 0.6 m out, it aimed past the wall instead of at it.
        points={"pelvis": (-0.30, -0.48, 0.80), "torso": (-0.23, -0.42, 1.21), "head": (-0.20, -0.39, 1.40),
                "right_knee": (-0.38, -0.56, 0.42), "right_foot": (-0.47, -0.61, 0.055),
                "left_knee": (0.04, -0.20, 0.75), "left_foot": (0.0, -0.15, 0.42),
                "left_upper_arm": (-0.27, -0.26, 1.27), "right_upper_arm": (-0.19, -0.58, 1.27),
                # The wall-side elbow tucked under the shoulder: left free it swung out onto the face.
                "left_elbow": (-0.05, -0.24, 1.10), "left_hand": (0.06, -0.18, 1.38),
                "right_hand": (0.05, -0.64, 1.28)},
    ),
    # The last stride (the user, 2026-11-20): the outside foot touching down for the take-off, where
    # the take-off pushes off it (0.47 m before the pit), the hips lowered 6 cm under the take-off's
    # and behind the foot, the body turned ~10 deg toward the wall and 0.5 m off it, the inside leg
    # trailing from its push, the inside arm swinging forward with the elbow tucked, the outside one
    # back. wall_run_0.0.3's run-up reached the take-off's spot 0.1-0.2 m too close to the wall,
    # 10-18 cm too low and falling, bent forward, mostly on the wrong foot: this is the stride
    # between. Tilted 10 deg back (2026-11-22, the user: more upright): pelvis pitch 19.5 -> 9.7 deg,
    # trunk 13 -> 3 deg off vertical, the legs and the planted foot kept. wall_run_0.0.9-0.0.10 kept
    # its 20-25 deg lean through the stance and sank into the pit; the take-off is at 4 deg.
    "wall_last_stride": dict(
        module="wall_run", held=True, lift=0.0, tilt=D(10),
        hint={"abdomen_y": D(5), "right_hip_y": D(-30), "right_knee": D(-30), "left_hip_y": D(15),
              "left_knee": D(-80)},
        points={"pelvis": (-0.74, -0.52, 0.74), "torso": (-0.68, -0.49, 1.15), "head": (-0.65, -0.47, 1.34),
                "right_knee": (-0.56, -0.60, 0.40), "right_foot": (-0.47, -0.62, 0.055),
                "left_knee": (-0.86, -0.43, 0.42), "left_foot": (-1.10, -0.40, 0.30),
                "left_upper_arm": (-0.71, -0.32, 1.21), "right_upper_arm": (-0.65, -0.66, 1.21),
                "left_elbow": (-0.62, -0.30, 1.00), "left_hand": (-0.46, -0.33, 1.10),
                "right_elbow": (-0.82, -0.70, 1.02), "right_hand": (-0.92, -0.72, 0.92)},
    ),
}
WALL_RUN_POSE_D = 0.4667
"""The wall run's level its poses are made at: a 1.2 m pit, mid-curriculum (``WALL_RUN_GAP``)."""
WALL_RUN_ORDER = ("wall_last_stride", "wall_takeoff", "wall_plant", "wall_stride", "wall_cross", "wall_push", "wall_land")
"""The wall run's poses in the order a run passes them: their renders are numbered by it
(``1_wall_takeoff.png``...), as the concept sketches are."""
FLOOR_HEIGHTS = tuple(round(h, 2) for h in np.arange(0.55, 1.551, 0.05))
"""Ledge heights a pose with ``floor_points`` is made for, every 5 cm over the ledge's 0.55-1.55 m
(from 0.75 m until 2026-11-06, to 1.35 m until 2026-11-09), unless its ``heights`` names others."""
BODY_POINTS = ("torso", "pelvis", "right_upper_arm", "left_upper_arm")


def ledge_env(height: float, render: bool = False, render_mode: str | None = None) -> ParkourEnv:
    """A Climb course (one ledge) at ``height`` metres, reset without noise; rendered off screen
    with ``render``, or as ``render_mode`` says (``"human"``: the viewer)."""
    from g1_parkour.terrain import parkour

    parkour.LEDGE_HEIGHT = (height, height)
    cfg = tasks.climb_cfg()
    cfg.events = type(cfg.events)(reset_noise_scale=0.0)
    env = ParkourEnv(cfg, render_mode=render_mode or ("rgb_array" if render else None), width=640, height=480)
    env.reset(seed=0)
    return env


def module_env(skill: str, render: bool = False, difficulty: float = 1.0) -> ParkourEnv:
    """A Procedural course of one ``skill`` module (a hurdle, a climb or a wall run) at
    ``difficulty`` (full by default), reset without noise: for the step-up sequences, whose later
    poses stand on the top or step down the hurdle's far side, where a ledge's top would be in the
    way, and the wall run's, its wall on the left, where its poses are made."""
    from g1_parkour.terrain import parkour

    parkour.WALL_RUN_SIDE = 1
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": (skill,), "skill_weights": {skill: 1.0},
                          "num_modules": 1, "num_modules_growth": 0, "trailing_skills": {}}
    cfg.terrain.curriculum = False
    cfg.terrain.skill_difficulty = {skill: difficulty}
    cfg.events = type(cfg.events)(reset_noise_scale=0.0)
    env = ParkourEnv(cfg, render_mode="rgb_array" if render else None, width=640, height=480)
    env.reset(seed=0)
    return env


def point(env: ParkourEnv, name: str) -> tuple[int, np.ndarray]:
    """(body id, world position) of a puppet point: a body's origin, a knee (its shin's
    origin) or a geom's centre."""
    m, d = env.model, env.data
    if name in BODY_POINTS:
        body = m.body(name).id
        return body, d.xpos[body].copy()
    if name.endswith("_knee"):
        body = m.body(name.replace("knee", "shin")).id
        return body, d.xpos[body].copy()
    if name.endswith("_elbow"):
        body = m.body(name.replace("elbow", "lower_arm")).id
        return body, d.xpos[body].copy()
    geom = m.geom(name).id
    return int(m.geom_bodyid[geom]), d.geom_xpos[geom].copy()


def wall_run_origin(env: ParkourEnv) -> np.ndarray:
    """A wall run's pose origin: the pit's start (x), the wall's face (y) and the platforms' top (z)."""
    boxes = {box.name.rsplit("_", 1)[0]: box for box in env.terrain.boxes if box.name.startswith("wall_run_")}
    run, wall = boxes["wall_run_run"], boxes["wall_run_wall"]
    return np.array([run.pos[0] + run.size[0], wall.pos[1] - wall.size[1], run.pos[2] + run.size[2]])


def puppet(env: ParkourEnv, name: str, seconds: float = 2.0, settle: float = 0.3) -> dict:
    """Settle the robot into pose ``name`` against the course's ledge; returns its state and checks."""
    m, d = env.model, env.data
    spec = POSES[name]
    if spec.get("module") == "wall_run":
        origin, ledge = wall_run_origin(env), None
    else:
        ledge = next(a for a in env._actors if isinstance(a, (LedgeActor, StepActor)))  # a ledge, or a hurdle's or climb's step
        origin = np.array([ledge.riser_x, ledge.y, ledge.top_z])
    rise = ledge.rise if ledge is not None else 0.0
    if isinstance(ledge, LedgeActor):
        ledge.open_pit(env, spec.get("pit", False))  # a pose over the pit settles over it

    def step(table: dict):
        """Of {ledge height: value}, the value for the highest height no higher than this ledge."""
        return table[max([h for h in table if h <= rise + 1e-6] or [min(table)])]

    def at(p) -> np.ndarray | None:
        """A point, or one of {ledge height: point} interpolated to this ledge's height (held
        beyond the first and last); a table with a None in it is stepped instead (``step``),
        None meaning no target there."""
        if not isinstance(p, dict):
            return np.array(p)
        if any(v is None for v in p.values()):
            return None if step(p) is None else np.array(step(p))
        heights = sorted(p)
        return np.array([np.interp(rise, heights, [p[h][i] for h in heights]) for i in range(3)])

    def angle(a) -> float | None:
        """A number (a hint angle, the start's lift), or of {ledge height: number or None} the stepped
        one (None: no hint)."""
        return step(a) if isinstance(a, dict) else a

    targets = {key: origin + at(p) for key, p in spec["points"].items() if at(p) is not None}
    floor = origin - (0.0, 0.0, rise)
    targets.update({key: floor + at(p) for key, p in spec.get("floor_points", {}).items() if at(p) is not None})
    for side, sign in (("right", -1), ("left", 1)):  # square to the course: shoulders level across it,
        targets.setdefault(f"{side}_upper_arm", targets["torso"] + (0.0, sign * 0.17, 0.06))  # unless set (a lean)
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in env._robot_joint_ids]
    hints = {joint: a for joint, a in ((joint, angle(a)) for joint, a in spec["hint"].items()) if a is not None}
    hint = env._init_qpos[env._robot_qpos_adr].copy()
    for i, joint in enumerate(joints):
        hint[i] = hints.get(joint, hint[i])
    gains = np.array([150.0 if joint in hints else 30.0 for joint in joints])
    d.qpos[:] = env._init_qpos
    d.qpos[0:3] = targets["torso"] + (0.0, 0.0, angle(spec.get("lift", 0.05)))
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[:] = 0.0
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)
    steps = int(seconds / m.opt.timestep)
    jacp = np.zeros((3, m.nv))
    for step in range(steps):
        ramp = min(1.0, step / (0.5 * steps))
        d.qfrc_applied[:] = 0.0
        q, qd = d.qpos[env._robot_qpos_adr], d.qvel[env._robot_dof_adr]
        d.qfrc_applied[env._robot_dof_adr] = gains * (hint - q) - 5.0 * qd
        for key, target in targets.items():
            body, p = point(env, key)
            mujoco.mj_jac(m, d, jacp, None, p, body)
            force = 4000.0 * ramp * (target - p) - 150.0 * (jacp @ d.qvel)
            mujoco.mj_applyFT(m, d, force, np.zeros(3), p, body, d.qfrc_applied)
        mujoco.mj_step(m, d)
    if "floor_points" in spec and not spec.get("held"):
        # Standing on the floor: the points let go and the joints hold their shape, so gravity
        # lowers the robot onto its feet and hands. Held up by the points it rested on its
        # forearms on the edge, the feet and hands a centimetre off.
        shape = d.qpos[env._robot_qpos_adr].copy()
        for _ in range(int(settle / m.opt.timestep)):
            q, qd = d.qpos[env._robot_qpos_adr], d.qvel[env._robot_dof_adr]
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[env._robot_dof_adr] = 300.0 * (shape - q) - 10.0 * qd
            mujoco.mj_step(m, d)
    d.qfrc_applied[:] = 0.0
    if spec.get("tilt"):
        tilt_back(env, spec["tilt"])
    rested = settle_rigid(env) if spec.get("settle") else None
    touching = sorted({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for c in d.contact[:d.ncon]
                       for g in (c.geom1, c.geom2) if m.body_rootid[m.geom_bodyid[g]] == env._root_body_id})
    return {
        "offset": d.qpos[0:3] - origin,
        "qpos": np.concatenate([d.qpos[3:7], d.qpos[env._robot_qpos_adr]]),
        "error": max(float(np.linalg.norm(point(env, key)[1] - t)) for key, t in targets.items()),
        "deepest": min([c.dist for c in d.contact[:d.ncon]] or [0.0]),
        "touching": touching,
        "rested": rested,
        "drift": hold_drift(env)["drift"],
        "load": hold_load(env),
        "origin": origin,
    }


def tilt_back(env: ParkourEnv, angle: float) -> None:
    """Pitch the pelvis and trunk back by ``angle`` (rad) about the world's lateral axis, the hips
    turned by as much so the legs keep their place, then shift the robot so its lowest foot stays
    where it was: a pose's spec ``tilt``. The point springs could not do it: the head's target
    fought the legs' and the trunk settled leaning as before (2026-11-22)."""
    m, d = env.model, env.data
    feet = ("right_foot", "left_foot")
    foot = min(feet, key=lambda name: point(env, name)[1][2])
    before = point(env, foot)[1]
    half = -angle / 2.0
    w1, x1, y1, z1 = np.cos(half), 0.0, np.sin(half), 0.0
    w2, x2, y2, z2 = d.qpos[3:7]
    d.qpos[3:7] = (w1 * w2 - y1 * y2, w1 * x2 + y1 * z2, w1 * y2 + y1 * w2, w1 * z2 - y1 * x2)
    for side in ("right", "left"):
        d.qpos[m.joint(f"{side}_hip_y").qposadr[0]] += angle
    mujoco.mj_forward(m, d)
    d.qpos[0:3] += before - point(env, foot)[1]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def grip(env: ParkourEnv) -> None:
    """The ledge's grip (``ParkourEnvCfg.ledge_grip``) before a physics step, as a climb's steps
    run it, while a pose settles (``settle_rigid``): a hand on the top grips while the hips are
    low enough. Not while the points let go: a hand pulled into the top by its spring sprang back
    up against its pin, which let go as if lifted when a lift let go (until 2026-11-01)."""
    if env.cfg.ledge_grip:
        next(a for a in env._actors if isinstance(a, LedgeActor)).before_step(env)


@contextmanager
def rigid(env: ParkourEnv):
    """The robot as one rigid body: every joint held within 1 mrad of its angle by its limits,
    put back after. A joint spring at 300 Nm/rad sagged under the body's weight, 1000 was
    unstable at the 3 ms step, and putting the joints back after each step pumped energy in."""
    m, joints = env.model, env._robot_joint_ids
    limits = (m.jnt_range[joints].copy(), m.jnt_limited[joints].copy())
    shape = env.data.qpos[env._robot_qpos_adr]
    m.jnt_range[joints] = np.stack([shape - 1e-3, shape + 1e-3], axis=1)
    m.jnt_limited[joints] = 1
    try:
        yield
    finally:
        m.jnt_range[joints], m.jnt_limited[joints] = limits


def settle_rigid(env: ParkourEnv, seconds: float = 2.0, rest_speed: float = 0.02) -> bool:
    """Let the pose settle as a rigid body on its contacts until its root has stayed slower than
    ``rest_speed`` (m/s and rad/s) for 0.2 s, at most ``seconds``; whether it came to rest. A
    pose set by springs is where its points were pulled, not where it balances: the hanging
    poses tipped back on their hands until their feet met the wall."""
    m, d = env.model, env.data
    d.qvel[:] = 0.0
    d.qfrc_applied[:] = 0.0
    still = 0
    with rigid(env):
        for _ in range(int(seconds / m.opt.timestep)):
            grip(env)
            mujoco.mj_step(m, d)
            still = still + 1 if np.abs(d.qvel[0:6]).max() < rest_speed else 0
            if still * m.opt.timestep >= 0.2:
                break
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    return still * m.opt.timestep >= 0.2


def hold_drift(env: ParkourEnv, seconds: float = 1.0) -> dict:
    """How far the pose moves from rest in ``seconds`` as a rigid body (``rigid``): whether it
    balances on its contacts, not whether the robot is strong enough. State put back after.
    climb_0.0.2-0.0.4's knee pose, its centre of mass behind the knee and hands, rolled off the
    ledge's side on its own, and the hanging poses slid back off the wall."""
    m, d = env.model, env.data
    saved = (d.qpos.copy(), d.qvel.copy())
    start = d.qpos[0:3].copy()
    d.qvel[:] = 0.0
    d.qfrc_applied[:] = 0.0
    d.ctrl[:] = 0.0
    with rigid(env):
        for _ in range(int(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d)
    moved = d.qpos[0:3] - start
    d.qpos[:], d.qvel[:] = saved
    mujoco.mj_forward(m, d)
    return {"drift": float(np.linalg.norm(moved)), "moved": moved}


def hold_load(env: ParkourEnv, seconds: float = 0.6) -> dict[str, float]:
    """The torque each actuated joint needs to hold the pose, as a share of its actuator's
    ceiling: held rigid (``rigid``) for ``seconds``, the force of each joint's lock averaged over
    the second half, after the contacts have taken the weight. State put back after. The press
    climb_0.0.2-0.0.5 started from, hanging behind its hands, needed 3.2x the abdomen's ceiling and
    1.3x the shoulders'; no policy held it or moved through it."""
    m, d = env.model, env.data
    saved = (d.qpos.copy(), d.qvel.copy())
    d.qvel[:] = 0.0
    d.qfrc_applied[:] = 0.0
    d.ctrl[:] = 0.0
    torque: dict[str, float] = {}
    steps = int(seconds / m.opt.timestep)
    with rigid(env):
        for step in range(steps):
            mujoco.mj_step(m, d)
            if step < steps // 2:
                continue
            for row in range(d.nefc):
                if d.efc_type[row] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
                    joint = m.joint(d.efc_id[row]).name
                    torque[joint] = torque.get(joint, 0.0) + d.efc_force[row] / (steps - steps // 2)
    d.qpos[:], d.qvel[:] = saved
    mujoco.mj_forward(m, d)
    ceiling = {m.joint(m.actuator_trnid[a, 0]).name: abs(m.actuator_gear[a, 0]) * np.abs(m.actuator_ctrlrange[a]).max()
               for a in range(m.nu)}
    return {joint: abs(torque.get(joint, 0.0)) / limit for joint, limit in ceiling.items()}


def snapshot(env: ParkourEnv, origin: np.ndarray, azimuth: float = 90.0, distance: float = 2.6) -> np.ndarray:
    """A 640x480 picture of the robot at the ledge whose riser, centre line and top are ``origin``:
    from the side (90 deg) or, at 135, three-quarters on."""
    renderer = mujoco.Renderer(env.model, 480, 640)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = origin + (0.1, 0.0, 0.1)
    camera.distance, camera.elevation, camera.azimuth = distance, -10.0, azimuth
    renderer.update_scene(env.data, camera)
    image = renderer.render()
    renderer.close()
    return image


def render(env: ParkourEnv, origin: np.ndarray, path: Path, azimuths=(90.0, 135.0), distance: float = 2.6) -> None:
    import imageio.v2 as imageio

    imageio.imwrite(path, np.hstack([snapshot(env, origin, azimuth, distance) for azimuth in azimuths]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--height", type=float, default=1.0, help="ledge height to settle against, m")
    parser.add_argument("--render", type=Path, default=None, help="directory for a picture of each pose")
    parser.add_argument("--poses", nargs="+", choices=list(POSES), default=list(POSES), help="poses to make")
    args = parser.parse_args()
    fmt = lambda values: "(" + ", ".join(f"{v:.4f}" for v in values) + ")"
    for name in args.poses:
        spec = POSES[name]
        for height in spec.get("heights", FLOOR_HEIGHTS) if "floor_points" in spec else (args.height,):
            env = (module_env(spec["module"], render=args.render is not None,
                              difficulty=WALL_RUN_POSE_D if spec["module"] == "wall_run" else 1.0)
                   if "module" in spec else ledge_env(height, render=args.render is not None))
            pose = puppet(env, name)
            # made for this height: a floor pose, or a hanging one under the ledges it hangs clear on
            rise = f", rise={height}" if "floor_points" in spec or height < ANY_LEDGE_FROM - 1e-6 else ""
            hardest = sorted(pose["load"].items(), key=lambda kv: -kv[1])[:3]
            print(f"# {name} at {height} m: worst point {pose['error']:.3f} m off its target, deepest contact "
                  f"{pose['deepest']:+.4f} m, touching {pose['touching']}, came to rest {pose['rested']}, "
                  f"drifts {pose['drift']:.3f} m in 1 s held rigid, needs "
                  + ", ".join(f"{joint} {share:.0%}" for joint, share in hardest) + " of the joints' torque")
            print(f'    _stage({fmt(pose["offset"])},\n        {fmt(pose["qpos"])}{rise}),')
            if args.render is not None:
                args.render.mkdir(parents=True, exist_ok=True)
                if spec.get("module") == "wall_run":  # around the robot: from the pit's side, behind, and 3/4
                    number = WALL_RUN_ORDER.index(name) + 1
                    render(env, env.data.qpos[0:3] - (0.1, 0.0, 0.5), args.render / f"{number}_{name}.png",
                           azimuths=(90.0, 0.0, 135.0), distance=3.4)
                else:
                    render(env, pose["origin"], args.render / f"{name}_{height}.png")
            env.close()


if __name__ == "__main__":
    main()
