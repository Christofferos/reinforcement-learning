"""Procedural parkour terrain: a randomly sequenced chain of skill modules.

Each module appends geometry along +x and returns the route waypoints that cross
it, so a course is a random *skill sequence* (gap -> stairs -> beam -> vault ...)
rather than one hand-authored track.  ``difficulty`` in [0, 1] scales gap widths,
step heights, beam narrowness and overhead clearance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..climb_starts import WALL_RUN_LINE, WALL_RUN_POSE_PIT, roll_drop_draw, roll_gap
from ..mdp.events import ICE_MATERIAL, ICE_RGBA
from .actors import (
    AirLiftActor, CrumbleActor, ElevatorActor, GetUpActor, GrilleActor, LedgeActor, RollActor, RunClockActor,
    StepActor, TrampolineActor, WindActor,
)
from .core import Box, TerrainBody, TerrainSpec, WaterVolume, segment

PLATFORM_THICKNESS = 0.4
DEFAULT_WIDTH = 2.4


@dataclass
class Cursor:
    """End of the course so far: x reach, lateral centre and surface height."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    index: int = 0
    height_scale: float = 1.0
    """Module-local scale on obstacle heights."""


@dataclass
class ModuleOutput:
    boxes: list[Box] = field(default_factory=list)
    waypoints: list[tuple[float, float, float]] = field(default_factory=list)
    water: list[WaterVolume] = field(default_factory=list)
    bodies: list[TerrainBody] = field(default_factory=list)
    actors: list = field(default_factory=list)
    speed_boost: float = 0.0
    """m/s added to the speed command of every waypoint of the module, as a sprint."""
    exit_flat: float = 0.0
    """Flat metres before the module's last waypoint, past its last hazard (its run-out), where
    the speed profile may speed up for a faster module ahead; 0 for none."""
    on_top: tuple[int, ...] = ()
    """Indices into ``waypoints`` reached only standing on them (``TerrainSpec.waypoint_on_top``)."""
    on_wall: tuple[int, ...] = ()
    """Indices into ``waypoints`` reached only with a foot on a wall's face (``TerrainSpec.
    waypoint_on_wall``)."""
    wall_rules: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    """Per ``on_wall`` index, (its wall's face y, metres its height rule is lowered by, x of the pit's
    end): only a foot on that face and over the pit counts, and ``ParkourEnv.WALL_FOOT_OVER`` and
    ``WALL_ROOT_OVER`` are measured from that much under the take-off platform (``TerrainSpec.
    waypoint_wall_face``, ``waypoint_wall_drop``, ``waypoint_wall_end``). Unlisted: any face, anywhere
    past the pit's start, from the platform itself (the wall run's single wall)."""
    starts: list[tuple[int, tuple[float, float, float]]] = field(default_factory=list)
    """Practice starts (``TerrainSpec.practice_starts``): (index into ``waypoints`` of the first
    target, terrain-surface spawn point)."""


def _lerp(low: float, high: float, t: float) -> float:
    return low + (high - low) * t


EXIT_RUNOUT = 1.8
"""Flat run-out after a module's last hazard, with the module's last waypoint at its end. The
0.7 m waypoint radius then counts the module passed 1.1 m past the hazard, so a fall while
recovering from it (standing up after a tunnel, landing a gap) is charged to that module, not
the next one, by the per-skill curriculum."""


def _platform(name: str, x0: float, x1: float, y: float, z: float, width: float,
              thickness: float = PLATFORM_THICKNESS, **kw) -> Box:
    kw.setdefault("material", "Concrete")
    return Box(
        name=name,
        pos=((x0 + x1) / 2.0, y, z - thickness / 2.0),
        size=((x1 - x0) / 2.0, width / 2.0, thickness / 2.0),
        **kw,
    )


def _slope(name: str, x0: float, z0: float, length: float, angle: float, y: float, width: float,
           **kw) -> Box:
    """A slab whose top face runs from (x0, z0) over ``length`` m of x, rising ``angle`` degrees."""
    rad = np.deg2rad(angle)
    cx = x0 + length / 2.0
    cz = z0 + length * np.tan(rad) / 2.0
    return Box(
        name,
        # Centre the slab half its thickness below its top face along the face normal,
        # (-sin, cos) in x-z. Offsetting z alone slid the face 0.2 * sin(angle) m along the
        # slope, leaving a 14 cm deep notch where a 22-degree ramp met the platform before it.
        pos=(cx + PLATFORM_THICKNESS / 2.0 * np.sin(rad), y, cz - PLATFORM_THICKNESS / 2.0 * np.cos(rad)),
        size=(length / 2.0 / np.cos(rad), width / 2.0, PLATFORM_THICKNESS / 2.0),
        euler=(0.0, -angle, 0.0),
        **kw,
    )


# --------------------------------------------------------------------------------------
# Modules.  Signature: (rng, difficulty, cursor) -> ModuleOutput, mutating the cursor.
# --------------------------------------------------------------------------------------

RUN_CLOCK_SHARE: tuple[float, float] | None = None
"""Off (the user's choice, 2026-10-20): no run ends an episode for being slow; the speed rewards
and the pace push its speed instead. As (0.45, 0.6), on for procedural_0.0.9-0.0.12: the share
of the run's commanded speed the robot must average across it at ``d`` = 0 and 1, or the
episode ends ``"too_slow"`` (``RunClockActor``)."""


TEXT_RGBA = (1.0, 1.0, 1.0, 1.0)
TEXT_EDGE_INSET = 0.12
"""Metres in from a platform's right-hand edge (-y) to the bottom of painted text."""

# Stroke font: each glyph a tuple of ((v0, h0), (v1, h1)) line segments in a unit box, v up and h
# to the right, both in [-0.5, 0.5]. Capitals for the module labels, digits (seven-segment) and a
# lowercase m for the run's distance marks, u and n for its "Run".
_SEVEN = {
    "a": ((0.5, -0.5), (0.5, 0.5)), "b": ((0.5, 0.5), (0.0, 0.5)), "c": ((0.0, 0.5), (-0.5, 0.5)),
    "d": ((-0.5, 0.5), (-0.5, -0.5)), "e": ((-0.5, -0.5), (0.0, -0.5)), "f": ((0.0, -0.5), (0.5, -0.5)),
    "g": ((0.0, -0.5), (0.0, 0.5)),
}
_STEM_L, _STEM_R = ((-0.5, -0.5), (0.5, -0.5)), ((-0.5, 0.5), (0.5, 0.5))
_TOP, _MID, _BOTTOM = ((0.5, -0.5), (0.5, 0.5)), ((0.0, -0.5), (0.0, 0.5)), ((-0.5, -0.5), (-0.5, 0.5))
STROKE_FONT: dict[str, tuple] = {
    **{digit: tuple(_SEVEN[n] for n in names) for digit, names in {
        "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
        "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abfgcd"}.items()},
    "A": (((-0.5, -0.5), (0.5, 0.0)), ((0.5, 0.0), (-0.5, 0.5)), ((-0.1, -0.3), (-0.1, 0.3))),
    "B": (_STEM_L, ((0.5, -0.5), (0.5, 0.3)), ((0.5, 0.3), (0.25, 0.5)), ((0.25, 0.5), (0.0, 0.3)),
          ((0.0, -0.5), (0.0, 0.3)), ((0.0, 0.3), (-0.25, 0.5)), ((-0.25, 0.5), (-0.5, 0.3)),
          ((-0.5, 0.3), (-0.5, -0.5))),
    "C": (_TOP, _STEM_L, _BOTTOM),
    "D": (_STEM_L, ((0.5, -0.5), (0.5, 0.2)), ((0.5, 0.2), (0.2, 0.5)), ((0.2, 0.5), (-0.2, 0.5)),
          ((-0.2, 0.5), (-0.5, 0.2)), ((-0.5, 0.2), (-0.5, -0.5))),
    "E": (_STEM_L, _TOP, ((0.0, -0.5), (0.0, 0.3)), _BOTTOM),
    "G": (_TOP, _STEM_L, _BOTTOM, ((-0.5, 0.5), (0.0, 0.5)), ((0.0, 0.5), (0.0, 0.1))),
    "H": (_STEM_L, _STEM_R, _MID),
    "I": (((-0.5, 0.0), (0.5, 0.0)), ((0.5, -0.3), (0.5, 0.3)), ((-0.5, -0.3), (-0.5, 0.3))),
    "K": (_STEM_L, ((0.0, -0.5), (0.5, 0.5)), ((0.0, -0.5), (-0.5, 0.5))),
    "L": (_STEM_L, _BOTTOM),
    "M": (_STEM_L, _STEM_R, ((0.5, -0.5), (-0.1, 0.0)), ((-0.1, 0.0), (0.5, 0.5))),
    "N": (_STEM_L, _STEM_R, ((0.5, -0.5), (-0.5, 0.5))),
    "O": (_TOP, _STEM_R, _BOTTOM, _STEM_L),
    "P": (_STEM_L, _TOP, ((0.5, 0.5), (0.0, 0.5)), _MID),
    "R": (_STEM_L, _TOP, ((0.5, 0.5), (0.0, 0.5)), _MID, ((0.0, 0.0), (-0.5, 0.5))),
    "S": (_TOP, ((0.5, -0.5), (0.0, -0.5)), _MID, ((0.0, 0.5), (-0.5, 0.5)), _BOTTOM),
    "T": (_TOP, ((0.5, 0.0), (-0.5, 0.0))),
    "U": (_STEM_L, _BOTTOM, _STEM_R),
    "V": (((0.5, -0.5), (-0.5, 0.0)), ((-0.5, 0.0), (0.5, 0.5))),
    "W": (((0.5, -0.5), (-0.5, -0.25)), ((-0.5, -0.25), (0.1, 0.0)), ((0.1, 0.0), (-0.5, 0.25)),
          ((-0.5, 0.25), (0.5, 0.5))),
    "Y": (((0.5, -0.5), (0.0, 0.0)), ((0.5, 0.5), (0.0, 0.0)), ((0.0, 0.0), (-0.5, 0.0))),
    "m": (((-0.5, -0.5), (0.35, -0.5)), ((0.15, -0.5), (0.4, -0.25)), ((0.4, -0.25), (0.15, 0.0)),
          ((0.15, 0.0), (-0.5, 0.0)), ((0.15, 0.0), (0.4, 0.25)), ((0.4, 0.25), (0.15, 0.5)),
          ((0.15, 0.5), (-0.5, 0.5))),
    "u": (((0.35, -0.5), (-0.5, -0.5)), _BOTTOM, ((-0.5, 0.5), (0.35, 0.5))),
    "n": (((-0.5, -0.5), (0.35, -0.5)), ((0.15, -0.5), (0.4, -0.15)), ((0.4, -0.15), (0.15, 0.5)),
          ((0.15, 0.5), (-0.5, 0.5))),
}


def paint_text(name: str, text: str, x: float, c: Cursor, align: str = "end", width: float = 0.16,
               height: float = 0.28, gap: float = 0.045, stroke: float = 0.012, row: int = 0) -> list[Box]:
    """White decoration-only strokes (``STROKE_FONT``) spelling ``text`` on the platform top at
    the cursor's height, along its right-hand edge (-y, ``TEXT_EDGE_INSET`` in), glyph "up"
    pointing +y and the text running along +x: upright and left to right from the robot's
    right-hand side, where side_view looks from (the user, 2026-11-17). ``x`` is where the text
    starts (``align`` "start") or ends ("end"); ``row`` 1 is a second line beyond the first. A
    space is an empty glyph."""
    pitch = width + gap
    span = len(text) * pitch - gap
    x0 = x if align == "start" else x - span
    y0 = c.y - DEFAULT_WIDTH / 2.0 + TEXT_EDGE_INSET + row * (height + 0.08)
    z = c.z + 0.008
    marks = []
    for char_index, char in enumerate(text):
        char_x = x0 + width / 2.0 + char_index * pitch
        for segment_index, (a, b) in enumerate(STROKE_FONT.get(char, ())):
            start = (char_x + a[1] * width / 2.0, y0 + (a[0] + 0.5) * height, z)
            end = (char_x + b[1] * width / 2.0, y0 + (b[0] + 0.5) * height, z)
            marks.append(segment(f"{name}_{char_index}_{segment_index}", start, end, stroke / 2.0,
                                 material=None, rgba=TEXT_RGBA, visual=True))
    return marks


MODULE_LABELS: dict[str, str] = {
    "air_vent": "AIR VENT", "ball_balance": "BALLS", "beam": "BEAM", "cat_leap": "CAT LEAP",
    "climb": "CLIMB", "fall_pad": "GET UP", "recovery_roll": "ROLL", "crumbling_bridge": "INDY BRIDGE", "gap": "GAP", "hurdle": "HURDLE",
    "icy_slide": "ICE SLIDE", "lateral_shift": "LATERAL", "ledge": "LEDGE", "ramp": "RAMP",
    "rubble": "RUBBLE", "seesaw": "SEESAW", "sliding_elevator": "ELEVATOR",
    "spinning_barrel": "BARRELS", "stairs_up": "STAIRS", "stairs_down": "STAIRS",
    "stepping_stones": "STEPPING STONES", "tilt_passage": "NARROW PASSAGE", "tunnel": "TUNNEL",
    "trampoline": "TRAMPOLINE", "vertical_ramp": "VERTICAL RAMP", "wall_run": "WALL RUN", "wall_run_double": "DOUBLE WALL", "water_tank": "WATER TANK",
    "wind_turbine": "WIND TURBINE",
}
"""What is painted on the flat run-in just before each module (the user, 2026-11-17), one word a
line: every module ends on at least ``EXIT_RUNOUT`` of flat platform (the run and the lateral
shift on their own), so the text, ending ``MODULE_LABEL_GAP`` before the module, fits. The run
has its own "Run" at its start and no label."""
MODULE_LABEL_GAP = 0.1


def module_label(name: str, c: Cursor, index: int) -> list[Box]:
    """``MODULE_LABELS[name]`` painted before the module about to be built at cursor ``c``, its
    first word on the far line (seen from the right, the upper one), the longest word at most
    EXIT_RUNOUT - MODULE_LABEL_GAP long. Nothing for a module without a label."""
    words = MODULE_LABELS.get(name, "").split()
    marks = []
    for row, word in enumerate(reversed(words)):
        marks.extend(paint_text(f"module_label_{index}_{row}", word, c.x - MODULE_LABEL_GAP, c, align="end",
                                width=0.085, height=0.2, gap=0.03, stroke=0.012, row=row))
    return marks


def mod_run(rng, d, c: Cursor) -> ModuleOutput:
    """A 6-20 m flat sprint with white distance marks every 5 m and room to reach top speed. Its
    waypoints ask for the course's sampled speed plus 0.5 m/s at d = 0 to 1.0 m/s at d = 1, or
    the pace with the speed curriculum. With ``RUN_CLOCK_SHARE`` set it also runs against a clock."""
    length = float(rng.integers(60, 201) / 10.0)
    box = _platform(f"run_{c.index}", c.x, c.x + length, c.y, c.z, DEFAULT_WIDTH)
    marks = []
    for distance in range(5, int(length // 5) * 5 + 1, 5):
        x = c.x + distance
        marks.append(Box(f"run_marker_{c.index}_{distance}_line", (x, c.y, c.z + 0.006),
                         (0.025, DEFAULT_WIDTH / 2.0, 0.003), material=None, rgba=TEXT_RGBA, visual=True))
        # Its label ends 0.2 m before the line, along the right-hand edge like every other text.
        marks.extend(paint_text(f"run_marker_{c.index}_{distance}", f"{distance}m", x - 0.2, c, align="end"))
    marks.extend(paint_text(f"run_title_{c.index}", "Run", c.x + 0.4, c, align="start",
                            width=0.3, height=0.45, gap=0.1, stroke=0.018))
    actors = []
    if RUN_CLOCK_SHARE is not None:
        actors.append(RunClockActor((c.x, c.x + length), c.y, c.z, _lerp(*RUN_CLOCK_SHARE, d)))
    out = ModuleOutput([box, *marks], [(c.x + length * 0.5, c.y, c.z), (c.x + length, c.y, c.z)],
                       speed_boost=_lerp(0.5, 1.0, d), actors=actors)
    c.x += length
    return out


GAP_EASE = 0.5
"""Scale on the gap's length and its landing's height offset (the user, 2026-12-14: half as hard for
now, until a Gap specialist teaches Procedural the running jump): 0.6 m +-10% and at most 0.175 m
down. 1 restores the 1.2 m gap and 0.35 m drop."""


def mod_gap(rng, d, c: Cursor) -> ModuleOutput:
    # Up to about the longest stride the humanoid has: legs ~0.8 m, spread ~35 degrees each way
    # from the hip, is ~0.9 m foot to foot, a 0.8 m gap with each foot 5 cm off the edges
    # (``feet_edge``). It reached 1.73 m, a running long jump for a walker stepping 0.3-0.45 m.
    # To 1.2 m at d = 1 (the user's call, 2026-11-12, from 0.8 m): procedural_0.0.19 passed 95% of
    # 0.8 m gaps at 4.7 m/s, a stride; 1.2 m asks for a real running jump. 1.2 m at d = 0 too
    # (the user's call, 2026-11-15, from 0.3 m), so the width no longer scales with d.
    gap = _lerp(1.2, 1.2, d) * GAP_EASE * rng.uniform(0.9, 1.1)
    landing = rng.uniform(1.6, 2.6)
    # Landing height against the take-off. Up to d = 0.5 it may sit up to 0.15 d higher (tapering
    # to level at 0.5) or 0.15 d lower. Beyond, the longer the gap the lower the landing, 0.20 to
    # 0.35 m down at d = 1: stepping off with no upward speed, 0.3 m of drop is 0.25 s more in the
    # air, about 0.3 m more reach at the robot's 1.3 m/s take-off. Never deeper than 0.35 m, where
    # the ground scan (clipped at -0.5 m, 0.4 m below the floor it stands on) would read the
    # landing the same as falling off the course. It was ±0.15 d at every level: at d = 1 an
    # 0.8 m gap could land 15 cm up, which a robot that jumps 7 cm cannot reach.
    if d <= 0.5:
        lowest, highest = -0.15 * d, 0.15 * d * (1.0 - 2.0 * d)
    else:
        t = (d - 0.5) / 0.5
        lowest, highest = -_lerp(0.075, 0.35, t), -_lerp(0.0, 0.2, t)
    offset = rng.uniform(lowest, highest) * GAP_EASE
    x0 = c.x + gap
    box = _platform(
        f"gap_land_{c.index}", x0, x0 + landing, c.y, c.z + offset, DEFAULT_WIDTH,
        rgba=(0.7, 0.1, 0.2, 1.0), material=None,
    )
    c.x = x0 + landing
    c.z += offset
    return ModuleOutput([box], [(x0 + 0.4, c.y, c.z), (c.x, c.y, c.z)], exit_flat=landing - 0.4)


def mod_stepping_stones(rng, d, c: Cursor) -> ModuleOutput:
    """Stones a step apart: the same edge-to-edge gap before the first stone, between stones
    and after the last, from a 0.1 m crack to 0.3 m. With 5 cm kept off each edge
    (``feet_edge``) the longest step needed is 0.4 m, a long step rather than a jump. Stones
    used to sit at even centre spacing from the previous section with the landing reaching
    0.6 m back, so at d=1 the first gap was 1.07 m and at d=0 the last stone overlapped it.
    """
    count = int(_lerp(3, 6, d))
    half = _lerp(0.4, 0.25, d)
    gap = _lerp(0.1, 0.3, d)
    # Neighbours are at most 0.4 m apart sideways, so 0.5 m stones still overlap by 0.1 m.
    lateral = 0.2 * d
    boxes, waypoints = [], []
    near_edge = c.x + gap
    for i in range(count):
        x = near_edge + half
        y = c.y + rng.uniform(-lateral, lateral)
        z = c.z + rng.uniform(-0.1, 0.1) * d
        boxes.append(
            Box(
                f"stone_{c.index}_{i}",
                pos=(x, y, z - PLATFORM_THICKNESS / 2.0),
                size=(half, half, PLATFORM_THICKNESS / 2.0),
                rgba=(1.0, 0.647, 0.0, 1.0),
                material=None,
            )
        )
        waypoints.append((x, y, z))
        near_edge = x + half + gap
    boxes.append(_platform(f"stone_land_{c.index}", near_edge, near_edge + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x = near_edge + EXIT_RUNOUT
    waypoints.append((c.x, c.y, c.z))
    return ModuleOutput(boxes, waypoints, exit_flat=EXIT_RUNOUT)


HURDLE_HEIGHT = (0.2, 0.42)
"""Hurdle height at ``d`` = 0 and 1, metres, growing with d². Since 2026-10-21 the top is the
height procedural_0.0.13 had reached (level 0.85, 0.42 m): no higher is needed. Until then
0.2-0.5 m."""
CLIMB_RISE = (0.15, 0.43)
"""Climb rise at ``d`` = 0 and 1, metres, growing with d². Since 2026-10-21 the top is the rise
procedural_0.0.13 had reached (level 0.97, 0.43 m). Until then 0.15-0.45 m."""


def mod_hurdle(rng, d, c: Cursor) -> ModuleOutput:
    length = 4.0
    # Up to 0.5 m, 63% of the humanoid's 0.79 m hip height; 0.65 m was 82%. Grows with d², so
    # the low curriculum levels stay near what the walker can step over: procedural_0.0.2
    # passed 15/15 at 0.20 m and 3/15 at 0.24 m, and with linear growth every hurdle along a
    # d=0.38 course was already 0.24-0.31 m.
    height = _lerp(HURDLE_HEIGHT[0], HURDLE_HEIGHT[1], d**2) * c.height_scale
    boxes = [_platform(f"hurdle_run_{c.index}", c.x, c.x + length, c.y, c.z, DEFAULT_WIDTH)]
    wall_x = c.x + length / 2.0
    boxes.append(
        Box(
            f"hurdle_{c.index}",
            pos=(wall_x, c.y, c.z + height / 2.0),
            size=(0.12, DEFAULT_WIDTH / 2.0, height / 2.0),
            rgba=(0.2, 0.8, 0.2, 1.0),
            material=None,
        )
    )
    # Stepped onto and over (``climb_starts.STEP_HURDLE``): its pose placed at the face.
    actors = [StepActor(wall_x - 0.12, c.y, c.z + height, height, waypoint_xs=(wall_x + 0.8, c.x + length),
                        stage_set="step_hurdle", reach=1.1, past=1.1)]  # the lift's body 0.56 m before, the step-down's 0.79 m past
    c.x += length
    return ModuleOutput(boxes, [(wall_x + 0.8, c.y, c.z), (c.x, c.y, c.z)], exit_flat=length / 2.0 - 0.12,
                        actors=actors)


def mod_stairs(rng, d, c: Cursor, direction: int = 1) -> ModuleOutput:
    steps = int(_lerp(3, 6, d))
    rise = _lerp(0.10, 0.22, d) * direction
    run = _lerp(0.45, 0.32, d)
    boxes, waypoints = [], []
    for i in range(steps):
        z = c.z + rise * (i + 1)
        x0 = c.x + run * i
        length = run * (steps - i) + 0.4 if direction > 0 else run
        if direction < 0 and i == steps - 1:
            length += 0.4
        boxes.append(
            _platform(
                f"stair_{c.index}_{i}", x0, x0 + length, c.y, z, DEFAULT_WIDTH,
                rgba=(0.7, 0.1, 0.2, 1.0), material=None,
            )
        )
        waypoints.append((x0 + run * 0.5, c.y, z))
    c.x += run * steps + 0.4
    c.z += rise * steps
    boxes.append(_platform(f"stair_top_{c.index}", c.x, c.x + 1.5, c.y, c.z, DEFAULT_WIDTH))
    c.x += 1.5
    waypoints.append((c.x, c.y, c.z))
    return ModuleOutput(boxes, waypoints, exit_flat=1.5 + 0.4)


def mod_stairs_down(rng, d, c: Cursor) -> ModuleOutput:
    return mod_stairs(rng, d, c, direction=-1)


def mod_ramp(rng, d, c: Cursor) -> ModuleOutput:
    # To 30 degrees at d = 1 (the user's call, 2026-11-12, from 22): procedural_0.0.19 passed 94%.
    # The metal ramps' 0.6 friction just holds a foot at 30 degrees (tan 30 = 0.58).
    angle = _lerp(8.0, 30.0, d) * (1 if rng.random() < 0.6 else -1)
    length = rng.uniform(2.5, 3.5)
    rise = length * np.tan(np.deg2rad(angle))
    cx = c.x + length / 2.0
    cz = c.z + rise / 2.0
    boxes = [
        _slope(
            f"ramp_{c.index}", c.x, c.z, length, angle, c.y, DEFAULT_WIDTH,
            material="Metal" if rng.random() < 0.3 else "Concrete",
            friction=(0.6 if rng.random() < 0.3 else 1.0, 0.1, 0.1),
        )
    ]
    c.x += length
    c.z += rise
    boxes.append(_platform(f"ramp_top_{c.index}", c.x, c.x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x += EXIT_RUNOUT
    return ModuleOutput(boxes, [(cx, c.y, cz), (c.x, c.y, c.z)], exit_flat=EXIT_RUNOUT)


def mod_beam(rng, d, c: Cursor) -> ModuleOutput:
    length = _lerp(2.5, 4.0, d)
    # 1.0 m at d=0, so Procedural's ±0.4 m ground scan stays on the beam and it reads like a
    # walkway; the outer rays first hang over the pit near d=0.3 (0.8 m). It started at 0.6 m,
    # where 18 of 45 rays were over the pit from the start and procedural_0.0.1 failed 17/17.
    width = _lerp(1.0, 0.28, d)
    boxes = [
        _platform(f"beam_{c.index}", c.x, c.x + length, c.y, c.z, width, material="Wood"),
    ]
    mid = c.x + length / 2.0
    c.x += length
    boxes.append(_platform(f"beam_land_{c.index}", c.x, c.x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x += EXIT_RUNOUT
    return ModuleOutput(boxes, [(mid, c.y, c.z), (c.x, c.y, c.z)], exit_flat=EXIT_RUNOUT)


TUNNEL_POST_LENGTH = 0.175
TUNNEL_POST_WIDTH = 0.12
"""The roof's pillars, along and across the course: half the 0.35 x 0.24 m they were."""


def mod_tunnel(rng, d, c: Cursor) -> ModuleOutput:
    # 1.25 m at d=1, 0.28 m below the standing humanoid's head top (1.53 m). It went to 1.05 m,
    # then 1.2 m, where procedural_0.0.3 cleared 0 of 16 d = 0.9 bars (stuck or fell crouching).
    clearance = _lerp(1.45, 1.25, d)
    # The covered stretch grows with d, from a 0.24 m bar to a 1 m roof along the course, which
    # has to be crouch-walked (the height termination relaxes under it).
    half_depth = _lerp(0.12, 0.5, d)
    # 1.75 m to the roof's middle, then EXIT_RUNOUT plus 0.4 m past its end: procedural_0.0.5 fell
    # 0.3-1.5 m past d = 0.9 roofs standing up out of the crouch, which then counted against the
    # next module (the run-out was 1.25 m at d = 1, the module passed 0.55 m past the roof).
    length = 1.75 + half_depth + EXIT_RUNOUT + 0.4
    boxes = [_platform(f"tunnel_run_{c.index}", c.x, c.x + length, c.y, c.z, DEFAULT_WIDTH)]
    bar_x = c.x + 1.75
    boxes.append(
        Box(
            f"tunnel_bar_{c.index}",
            pos=(bar_x, c.y, c.z + clearance + 0.1),
            size=(half_depth, DEFAULT_WIDTH / 2.0, 0.1),
            material="Wood",
            ceiling=True,
        )
    )
    # Pillars at most TUNNEL_POST_LENGTH along the course under the middle of the roof, not side
    # walls as long as a 1 m roof.
    post_half = min(half_depth, TUNNEL_POST_LENGTH / 2.0)
    for side, sign in (("l", 1), ("r", -1)):
        boxes.append(
            Box(
                f"tunnel_post_{c.index}_{side}",
                # Standing on the floor's edge, outer face flush with it, 1.08 m out from the route.
                pos=(bar_x, c.y + sign * (DEFAULT_WIDTH - TUNNEL_POST_WIDTH) / 2.0,
                     c.z + (clearance + 0.1) / 2.0),
                size=(post_half, TUNNEL_POST_WIDTH / 2.0, (clearance + 0.1) / 2.0),
                material="Wood",
            )
        )
    c.x += length
    return ModuleOutput(boxes, [(bar_x, c.y, c.z), (c.x, c.y, c.z)], exit_flat=EXIT_RUNOUT)


def mod_climb(rng, d, c: Cursor) -> ModuleOutput:
    # The humanoid's knee is 0.43 m and its hip 0.79 m above the floor, and it has no hands:
    # the old 0.75 m top was 95% of hip height. Now from Rough's tallest rubble step at d=0
    # to about knee height. The riser starts where the floor ends, with no gap, so the robot
    # can stand against it before stepping up; the block reaches down to the floor's
    # underside, so above a 0.4 m rise no slot opens under the riser for a foot to slip into.
    # Grows with d², like the hurdle: procedural_0.0.2 climbed 0.20 m every time, 0.24 m 10/15
    # and 0.30 m 1/15.
    rise = _lerp(CLIMB_RISE[0], CLIMB_RISE[1], d**2) * c.height_scale
    x0 = c.x
    length = rng.uniform(2.0, 3.0)
    boxes = [
        _platform(
            f"climb_{c.index}", x0, x0 + length, c.y, c.z + rise, DEFAULT_WIDTH,
            thickness=rise + PLATFORM_THICKNESS, rgba=(0.4, 0.7, 0.9, 1.0), material=None,
        )
    ]
    # Stepped up onto (``climb_starts.STEP_CLIMB``): its pose placed at the riser, scored on the way.
    actors = [StepActor(x0, c.y, c.z + rise, rise, waypoint_xs=(x0 + 0.5, x0 + length), stage_set="step_climb",
                        reach=1.1, past=0.7)]  # from the lift, 0.73 m before it, to the drive's body 0.38 m on
    c.x = x0 + length
    c.z += rise
    return ModuleOutput(boxes, [(x0 + 0.5, c.y, c.z), (c.x, c.y, c.z)], exit_flat=length - 0.5, actors=actors)


LEDGE_HEIGHT = (0.55, 1.55)
"""Ledge height at ``d`` = 0 and 1, metres, linear in d: 0.05 m a level. To 1.55 m from 2026-11-09
(the user's call; climb_0.0.18 climbed 39/40 at 1.35 m, then level 1.0), with Climb's height-scan
rays started 0.5 m higher to read the taller tops (``ObservationCfg.scan_ray_lift``); until then
0.04 m a level to 1.35 m, now d = 0.8. From 0.55 m since
2026-11-06 (0.75 m is now d = 0.25): in climb_0.0.11-0.0.14 no climb from the run-up got a foot or
knee onto a 0.75 m top (takeoff 0%, even from a recorded push's end with the knee 0.10 m over
it), where on 0.55 m the hips stand 0.24 m over the top and a knee steps on with no lift. Before,
from 0.75 m, 1.7x the 0.43 m the legs climb alone, where the hands reach the top from standing with the arms near straight and the
shoulders already over a press, to 1.35 m (the user's cap, 2026-10-26), where it takes a jump and
press. 1.0 m (the start from 2026-10-26 to 10-29) was d = 0.42, now 0.56. 1.35 m is also the highest top the
height scan reads from a standing robot (its rays start 0.1 m above the 1.27 m torso); a taller one
reads as a wall. Lowered back to 0.75 m (2026-10-29): in five runs from 1.0 m no whole climb passed,
so the level never moved. procedural_0.0.15 at 0.75 m only leaned its forearms on the top and
stalled (36M steps, level 0 most of the run), under Procedural's speed-tracking rewards, which
stall at the edge in APEX (2026) too, and with no stage starts; APEX trains 0.55-0.85 m on a G1
whose legs are 0.7 m (ours 0.8 m)."""
LEDGE_TOP_WAYPOINT = 1.0
"""Metres past the edge of the ledge's top waypoint, an on-top one: reached only with a foot on
the top and the torso at standing height over it, and from the wall's foot (the torso at least
0.1 m short of the riser) 1.1 m away, beyond the 0.7 m radius even leaning over. At 0.6 m a robot
on the floor leaning over a 0.75 m top reached it (2026-10-27), with the climb's relaxed height
floor then counting as standing."""
LEDGE_ASSIST_SHARE = 0.6
"""The ledge's lift on ledges up to ``LEDGE_ASSIST_FULL`` high, as a share of the robot's weight,
while a forearm or hand is on the top (``AirLiftActor`` with ``arms_on_top``): falling linearly
to nothing at ``LEDGE_ASSIST_UNTIL``, so from a 1.05 m ledge up the arms and legs do it all (by
height since the ledges start at 0.55 m, 2026-11-06, as it was by level from 0.75 m). HoST (2025)
started a G1's stand-up at 200 N, about 0.6 of its weight, and stepped it down on success;
here the per-skill level does the stepping. Never enough to float the robot."""
LEDGE_ASSIST_FULL = 0.75
LEDGE_ASSIST_UNTIL = 1.05
LEDGE_START_GAP = 0.45
"""Metres between the riser and the torso at a practice start: the arms' default pose reaches
0.40 m ahead, so the hands start just short of the wall (APEX started 0.15-0.35 m from the edge
of a G1's platform)."""
LEDGE_PIT_LENGTH = 1.0
"""Metres of floor before the riser, a block of its own (``ledge_run_pit_<i>``), that drop away to
a pit for a climb started over one (``climb_starts.OVER_PIT``, ``LedgeActor.open_pit``); level with
the rest of the run-in otherwise."""


def mod_ledge(rng, d, c: Cursor) -> ModuleOutput:
    """A full-width wall from just under the hip to 1.55 m high, to climb with the arms: hands on
    top, press or pull up, a knee on, stand. There is no way round it and no way to step up it (climbs stop at
    0.43 m). In training from 2026-10-27 (Procedural: weight 3, last in the course below level 0.5).

    Its waypoints: one on the floor 1 m before the wall, the run-in, then the top waypoint
    ``LEDGE_TOP_WAYPOINT`` past the edge, reached only standing on the top, so the planar
    radius never counts it from the foot of the wall. With it active, ``vertical_progress`` pays
    the torso's rise to standing height on the top, and ``ledge_ratchet`` charges every step
    that neither lifts the torso nor brings it closer than ever. Its ``LedgeActor`` relaxes the
    height and tilt terminations near it and holds the speed command at 0 at the wall; a lift
    helps while the arms are on the top at low levels (``LEDGE_ASSIST_SHARE``); training may
    start an episode at its foot (``EventCfg.module_start_share``)."""
    rise = _lerp(LEDGE_HEIGHT[0], LEDGE_HEIGHT[1], d)
    run_in = rng.uniform(2.0, 2.5)
    x0 = c.x + run_in
    length = rng.uniform(2.0, 3.0)
    boxes = [
        _platform(f"ledge_run_{c.index}", c.x, x0 - LEDGE_PIT_LENGTH, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"ledge_{c.index}", x0, x0 + length, c.y, c.z + rise, DEFAULT_WIDTH,
                  thickness=rise + PLATFORM_THICKNESS, rgba=(0.85, 0.55, 0.2, 1.0), material=None, wall=True),
        _platform(f"ledge_run_pit_{c.index}", x0 - LEDGE_PIT_LENGTH, x0, c.y, c.z, DEFAULT_WIDTH),
    ]
    waypoints = [(x0 - 1.0, c.y, c.z), (x0 + LEDGE_TOP_WAYPOINT, c.y, c.z + rise), (x0 + length, c.y, c.z + rise)]
    actors = [LedgeActor(x0, c.y, c.z + rise, rise, waypoint_x=x0 + LEDGE_TOP_WAYPOINT,
                         past=LEDGE_TOP_WAYPOINT + 0.6, pit=f"ledge_run_pit_{c.index}")]
    share = LEDGE_ASSIST_SHARE * float(np.clip((LEDGE_ASSIST_UNTIL - rise) / (LEDGE_ASSIST_UNTIL - LEDGE_ASSIST_FULL), 0.0, 1.0))
    if share > 0.0:  # from the torso at the wall to past the top waypoint
        actors.append(AirLiftActor((x0 - 0.6, x0 + LEDGE_TOP_WAYPOINT + 0.4), c.z + rise, share=share,
                                   below=rise, arms_on_top=True))
    starts = [(1, (x0 - LEDGE_START_GAP, c.y, c.z))]  # at the wall's foot, heading for the top
    c.x = x0 + length
    c.z += rise
    return ModuleOutput(boxes, waypoints, actors=actors, exit_flat=length - LEDGE_TOP_WAYPOINT, on_top=(1,),
                        starts=starts)


CAT_LEAP_GAP = (1.125, 2.4)
"""Cat leap: metres of open pit from the take-off edge to the wall at ``d`` = 0 and 1 (linear):
the level grows the leap. 1.125 m at d = 0 (the user, 2026-11-15: 25% shorter than 1.5 m). 1.5 m
at d = 0 (the user, 2026-11-15; 0.8 m until then): over 0.8 m
cat_leap_0.0.5 met the wall with its hands 0.34 m over the top, its feet pushed it off, and it
gripped 0.16-0.3 m back with its hips against the face; falling further, its hands came down on
the lip (0.02 m at 1.0 m, 0.00 m at 1.4 m) and its hips 0.5-0.8 m under the top, near the hang's
0.69 m, though the same policy caught 7/10 at 1.4 m, against the wall at -3.3 m/s. 2.4 m at
d = 1 (the user, 2026-11-15; 2.2 m until then, which cat_leap_0.0.6 caught 18/20 at d = 0.5). 2.2 m
is a long jump at the 2.6 m/s run-up (``tasks.cat_leap_cfg``) off a take-off 0.4 m higher
(``CAT_LEAP_RISE``): thrown ~2.1 m/s up, the body peaks ~0.24 m over running height and falls
under the top so it arrives hanging with its feet on the face."""
CAT_LEAP_RISE = (1.2, 0.8)
"""Cat leap: the wall's top above the take-off floor at ``d`` = 0 and 1 (linear): chest height
at first, then the take-off rises towards the top as the gap grows (the user, 2026-11-13), so the
longer leap falls into the catch. It was 0.9-1.5 m until 2026-11-13 (at 1.5 m a climb, not a
leap), then 1.0-1.2 m."""
CAT_LEAP_FACE = 1.6
"""Metres the wall's face reaches below the take-off floor, so the braced feet always find it
(they land 0.6-0.9 m under the top)."""


def mod_cat_leap(rng, d, c: Cursor) -> ModuleOutput:
    """A cat leap (arm jump, 2026-11-12): a run-up to an edge, an open pit, and a wall across it to
    jump at, catch the top with the hands and brace the feet on its face, then climb out as from a
    ledge. Built like a ledge (its ``LedgeActor``: grip, climbing rules, top waypoint reached only
    standing on the top), but with a pit before the riser that never closes and the wall's face
    running ``CAT_LEAP_FACE`` below the take-off floor. A fall into the pit ends the episode as a
    fall off the course. In the default mix from 2026-11-15, taught by the CatLeap specialist."""
    gap = _lerp(*CAT_LEAP_GAP, d)
    rise = _lerp(*CAT_LEAP_RISE, d)
    run_in = rng.uniform(3.0, 4.0)
    edge = c.x + run_in
    x0 = edge + gap
    length = rng.uniform(2.0, 3.0)
    boxes = [
        _platform(f"cat_leap_run_{c.index}", c.x, edge, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"cat_leap_wall_{c.index}", x0, x0 + length, c.y, c.z + rise, DEFAULT_WIDTH,
                  thickness=rise + CAT_LEAP_FACE, rgba=(0.55, 0.35, 0.75, 1.0), material=None, wall=True),
    ]
    waypoints = [(edge - 0.3, c.y, c.z), (x0 + LEDGE_TOP_WAYPOINT, c.y, c.z + rise), (x0 + length, c.y, c.z + rise)]
    actors = [LedgeActor(x0, c.y, c.z + rise, rise, waypoint_x=x0 + LEDGE_TOP_WAYPOINT,
                         past=LEDGE_TOP_WAYPOINT + 0.6, takeoff_x=edge, stage_set="cat_leap",
                         edge_catch=True)]
    # 2 m before the edge, heading for the top: where stage starts find the wall (``EventCfg.
    # climb_stage_share``), and a module start would run in from (CatLeap does not use those).
    starts = [(1, (edge - 2.0, c.y, c.z))]
    c.x = x0 + length
    c.z += rise
    return ModuleOutput(boxes, waypoints, actors=actors, exit_flat=length - LEDGE_TOP_WAYPOINT, on_top=(1,),
                        starts=starts)


VERTICAL_RAMP_TOP = (2.2, 3.2)
"""Vertical ramp (a warped wall, 2026-11-30): the lip's height over the run-up at ``d`` = 0 and 1
(the user). 2.2 m is just over the robot's ~2.0 m standing reach; 3.2 m is about its limit: at
5-5.5 m/s the run's speed is worth 1.3-1.5 m of rise at best, the hips peak ~1 m over running
height, and the hands reach ~0.75 m above the hips."""
VERTICAL_RAMP_RADIUS = (1.6, 2.0)
"""The curve's radius, metres, at ``d`` = 0 and 1 (the user): flat at its foot, vertical at its
top, which is also how far its foot lies before the face, so the lip is never in reach from the
floor. The face rises straight from the curve's top to the lip: 0.6 m at d = 0, 1.2 m at d = 1."""
VERTICAL_RAMP_SEGMENTS = 12
"""Flat slabs making the curve, each a chord of 7.5 degrees: its top faces meet at the chords'
ends, and since the curve is concave a slab run on past its ends stays under its neighbour."""
VERTICAL_RAMP_SEGMENT_OVERLAP = 0.02
"""Metres each slab runs on past both ends of its chord, under its neighbours, so no seam opens."""
VERTICAL_RAMP_RUN_IN = (4.0, 5.0)
"""Metres of flat run-up before the curve's foot: the 4.5-5.5 m/s run needs room to reach speed."""
VERTICAL_RAMP_RGBA = (0.2, 0.45, 0.8, 1.0)
VERTICAL_RAMP_CURVE = "vertical_ramp_curve_"
"""The curve's slabs' name prefix: a foot first touching one is the run's plant (``ParkourEnv._curve_plant``)."""


def mod_vertical_ramp(rng, d, c: Cursor) -> ModuleOutput:
    """A vertical ramp (a warped wall, the user, 2026-11-30): a flat run-up into a curve that turns
    from flat to vertical, a straight face above it up to the lip, and a top to climb onto. The
    robot runs up the curve, jumps the last part, catches the lip and climbs out. The lip is a
    cat leap's (its ``LedgeActor``, ``edge_catch``: the same grip, climbing rules and top waypoint
    reached only standing on the top), with the curve's foot as its take-off (``takeoff_x``), where
    the approach rules of a leap begin (``ledge_reach``, ``stage_pose`` on the approach). A miss
    slides back down the curve onto the run-up."""
    top = _lerp(*VERTICAL_RAMP_TOP, d)
    radius = _lerp(*VERTICAL_RAMP_RADIUS, d)
    run_in = rng.uniform(*VERTICAL_RAMP_RUN_IN)
    foot = c.x + run_in
    x0 = foot + radius  # the face
    length = rng.uniform(2.0, 3.0)
    boxes = [
        _platform(f"vertical_ramp_run_{c.index}", c.x, foot, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"vertical_ramp_wall_{c.index}", x0, x0 + length, c.y, c.z + top, DEFAULT_WIDTH,
                  thickness=top + PLATFORM_THICKNESS, rgba=VERTICAL_RAMP_RGBA, material=None, wall=True),
    ]
    angles = np.linspace(0.0, np.pi / 2.0, VERTICAL_RAMP_SEGMENTS + 1)
    points = np.stack([foot + radius * np.sin(angles), c.z + radius * (1.0 - np.cos(angles))], axis=1)
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        along = (b - a) / np.linalg.norm(b - a)
        a, b = a - VERTICAL_RAMP_SEGMENT_OVERLAP * along, b + VERTICAL_RAMP_SEGMENT_OVERLAP * along
        boxes.append(_slope(f"{VERTICAL_RAMP_CURVE}{c.index}_{i}", a[0], a[1], b[0] - a[0],
                            float(np.degrees(np.arctan2(along[1], along[0]))), c.y, DEFAULT_WIDTH,
                            rgba=VERTICAL_RAMP_RGBA, material=None))
    waypoints = [(foot - 0.3, c.y, c.z), (x0 + LEDGE_TOP_WAYPOINT, c.y, c.z + top), (x0 + length, c.y, c.z + top)]
    actors = [LedgeActor(x0, c.y, c.z + top, top, waypoint_x=x0 + LEDGE_TOP_WAYPOINT,
                         past=LEDGE_TOP_WAYPOINT + 0.6, takeoff_x=foot, stage_set="vertical_ramp",
                         edge_catch=True)]
    starts = [(1, (foot - 2.0, c.y, c.z))]
    c.x = x0 + length
    c.z += top
    return ModuleOutput(boxes, waypoints, actors=actors, exit_flat=length - LEDGE_TOP_WAYPOINT, on_top=(1,),
                        starts=starts)


WALL_RUN_GAP = (1.2, 2.0)
"""The wall run's pit, metres along the run at d = 0 and 1 (the user, 2026-11-18). From 1.2 m at
d = 0 since 2026-11-19 (the user), the pit the poses were made on: 0.5 m until then, and
wall_run_0.0.2 learned to dive across it from the run-up, its torso landing on the far platform
and a flailing foot brushing the wall, which paid the waypoints a wall run would."""
WALL_RUN_FACE = 0.8
"""The wall's face, metres to the left of the course's centre line: inside the 2.4 m platforms,
so the run-up and the landing reach it."""
WALL_RUN_HEIGHT = 2.0
"""The wall's top over the platforms."""
WALL_RUN_DEPTH = PLATFORM_THICKNESS
"""How far the wall runs down below the platforms' tops: to their undersides (the user, 2026-11-19;
1.5 m, hanging 1.1 m below them, until then)."""
WALL_RUN_ON_WALL_RISE = 0.9
"""The on-the-wall waypoint's height over the platforms (the user, 2026-11-19): high, so its
command (waypoint minus pelvis, ~0.35 m under the pelvis on the run-up) reads up the wall, not as
one more floor waypoint across a gap (~1.25 m under it). At 0.2 m it read 1.05 m under, and
wall_run_0.0.1 never left the run-up for the wall. The foot rule counts from the platform, not
from it (``ParkourEnv.WALL_FOOT_OVER``). ``vertical_progress`` pays rising toward its standing
height, 0.7 m over the wall poses' pelvis: at most ~0.7 a run."""
WALL_RUN_APPROACH_OFF = WALL_RUN_LINE
"""Metres off the face of the run-up's last waypoint, before the pit: on the run-up's line, the
take-off's (``climb_starts.WALL_RUN_LINE``, 0.45 m; the user, 2026-11-20). 0.3 m from 2026-11-19 so
the height scan (0.4 m to either side) saw the wall from it, but that was closer than any pose and
wall_run_0.0.3 ran along the wall with its arm on it; the scan's forward rays reach the face again
once the take-off turns the body toward it. 0.45 m before 2026-11-19."""
WALL_RUN_ON_WALL_OFF = 0.1
"""Metres off the face of the on-the-wall waypoint: nearly on it, so the run-up's progress, heading
and speed terms all point into the wall (~12 deg off the line where the run-up's waypoint is reached,
~16 at the last stride, ~20 at the take-off). It is reached by a foot on the wall alone, at any
distance (``ParkourEnv._advance_waypoint``, 2026-11-20), so its place only steers. 0.55 m (the wall poses' line) for wall_run_0.0.4, 0.1 m farther out than the
run-up's line: it read "run straight on", and 0.0.4 jumped the pit beside the wall without touching
it (the user, 2026-11-20). 0.3 m until that day."""
WALL_RUN_THICKNESS = 0.4
"""The wall's thickness back from its face (the user, 2026-11-19: 60% thinner than the 1.0 m
wall_run_0.0.2 and 0.0.3 trained on; 0.2 m before that). The scan reaches 0.1 m into it from the
run-up's last waypoint, so it still reads one wall there; turned toward it on the wall, its
forward rays can pass the back and read the drop behind."""
WALL_RUN_LAND_WAYPOINT = 0.8
"""Metres onto the landing platform of the wall run's last waypoint: past the landing pose's foot."""
WALL_RUN_SIDE: int | None = None
"""The wall's side, 1 left and -1 right; None (training) either at random. Its poses are made on the
left (scripts/make_climb_keyframes.py sets 1)."""


def _upright_quat(normal_xy) -> tuple[float, float, float, float]:
    """A (w, x, y, z) quaternion standing a plane upright (euler 90, 0, 0: facing -y) and turning
    it about z to face the horizontal ``normal_xy``: its texture's x runs along the face and its y
    up, so brick courses lie level and the graffiti reads upright on every side."""
    half = np.arctan2(normal_xy[0], -normal_xy[1]) / 2.0
    return tuple(float(q) for q in np.sqrt(0.5) * np.array([np.cos(half), np.cos(half), np.sin(half), np.sin(half)]))


def _brick_skin(name: str, x0: float, x1: float, face: float, side: int, z0: float, z1: float) -> list[Box]:
    """Brick planes (``scene.VISUAL_ASSETS``) 2 mm off every face of the wall from ``x0`` to ``x1``,
    ``z0`` to ``z1``, its face at ``face`` and ``WALL_RUN_THICKNESS`` back from it on ``side``:
    the face, the back, both ends and the top (the user, 2026-11-19: the face's until then)."""
    off, t = 0.002, WALL_RUN_THICKNESS
    mid_x, mid_y, mid_z = (x0 + x1) / 2.0, face + side * t / 2.0, (z0 + z1) / 2.0
    half_x, half_y, half_z = (x1 - x0) / 2.0, t / 2.0, (z1 - z0) / 2.0
    planes = [  # (part, centre, half extents along the plane's x and y, outward normal in xy or None)
        ("", (mid_x, face - side * off, mid_z), (half_x, half_z), (0.0, -side)),
        ("_back", (mid_x, face + side * (t + off), mid_z), (half_x, half_z), (0.0, side)),
        ("_near", (x0 - off, mid_y, mid_z), (half_y, half_z), (-1.0, 0.0)),
        ("_far", (x1 + off, mid_y, mid_z), (half_y, half_z), (1.0, 0.0)),
        ("_top", (mid_x, mid_y, z1 + off), (half_x, half_y), None),
    ]
    return [Box(f"wall_run_brick{part}_{name}", pos=pos, size=(*half, 0.1), shape="plane", material="WallBrick",
                visual=True, quat=None if normal is None else _upright_quat(normal))
            for part, pos, half, normal in planes]


WALL_RUN_BEFORE, WALL_RUN_AFTER = 1.5, 1.0
"""Metres the wall runs on before the pit and past it (the user, 2026-11-19: longer along the
course; 1.0 and 0.4 until then): with ``WALL_RUN_GAP`` 3.0 m long at d = 0 and 4.5 m at d = 1."""
WALL_ART_SIZE = (1.8, 0.9)
"""The graffiti piece on the wall's face, metres long and high (``scene.VISUAL_ASSETS``,
scripts/make_wall_art.py): centred on the wall, which is at least 3.0 m long, its top 0.1 m
under the wall's."""
WALL_RUN_BRICK_RGBA = (0.52, 0.24, 0.17, 1.0)
"""The wall's own colour, a brick red: its top and ends, and its face where nothing renders the
brick (``WALL_ART_SIZE``'s decoration)."""


def _run_wall(name: str, x0: float, x1: float, face: float, side: int, z: float) -> list[Box]:
    """A wall to run on from ``x0`` to ``x1``, its face at ``face`` and ``WALL_RUN_THICKNESS``
    back from it on ``side`` (1 left of its face, -1 right), from ``WALL_RUN_DEPTH`` under the
    platform top ``z`` to ``WALL_RUN_HEIGHT`` over it: the box, its brick skin and its graffiti piece,
    each named ending in ``name`` (``camera.WallFade`` groups a wall's parts by it)."""
    return [
        Box(f"wall_run_wall_{name}",
            pos=((x0 + x1) / 2.0, face + side * WALL_RUN_THICKNESS / 2.0, z + (WALL_RUN_HEIGHT - WALL_RUN_DEPTH) / 2.0),
            size=((x1 - x0) / 2.0, WALL_RUN_THICKNESS / 2.0, (WALL_RUN_HEIGHT + WALL_RUN_DEPTH) / 2.0),
            rgba=WALL_RUN_BRICK_RGBA, material=None, wall=True),
        # The wall's decoration (2026-11-19, the user): brick on every side, and a graffiti piece
        # on the face, drawn just off the wall when rendering, never in training. The piece's
        # runner and chevrons point the way along the run on either side.
        *_brick_skin(name, x0, x1, face, side, z - WALL_RUN_DEPTH, z + WALL_RUN_HEIGHT),
        Box(f"wall_run_art_{name}", pos=((x0 + x1) / 2.0, face - side * 0.004, z + WALL_RUN_HEIGHT - 0.1 - WALL_ART_SIZE[1] / 2.0),
            size=(WALL_ART_SIZE[0] / 2.0, WALL_ART_SIZE[1] / 2.0, 0.1), shape="plane",
            material="WallGraffiti" if side > 0 else "WallGraffitiRight", visual=True, quat=_upright_quat((0.0, -side))),
    ]


def mod_wall_run(rng, d, c: Cursor) -> ModuleOutput:
    """A horizontal wall run (2026-11-18, the user; not in any task yet): a run-up, an open pit
    ``WALL_RUN_GAP`` long, and a wall along its left side from ``WALL_RUN_BEFORE`` before the pit to ``WALL_RUN_AFTER`` past it,
    to run across on (``climb_starts.WALL_RUN_STAGES``: take off from the outside foot, plant the
    inside foot and hand on the wall, stride along it leaning out over the pit, push off to the
    landing). Waypoints (the user, 2026-11-19): on the run-up close to the wall before the pit, on
    the wall over the pit's middle (reached only with a foot on the face over the pit, so the pit
    is not simply jumped), ``WALL_RUN_LAND_WAYPOINT`` onto the landing platform, and the module's end,
    the landing platform's, as every module's last waypoint is. A fall into the
    pit ends the episode as a fall off the course. Its stage poses are placed by a ``StepActor``
    at the pit's start and the wall's face, stretched to the pit's length (``pit``).

    The wall is on the left or the right at random (the user, 2026-11-19; ``WALL_RUN_SIDE`` pins
    it), its poses, made on the left, mirrored to a right wall's (``StepActor.mirror``), so both are
    run for real, not only in SymmetricPPO's mirrored samples, and Procedural's student sees both."""
    gap = _lerp(*WALL_RUN_GAP, d)
    run_in = rng.uniform(4.0, 5.0)  # room to reach 5 m/s (3-4 m until 2026-11-19)
    edge = c.x + run_in
    x0 = edge + gap
    # Long enough that the module's end, its last waypoint, lies a metre and a waypoint radius past
    # the wall's end, as every module's lies past its last hazard (2.4-3.0 m until 2026-11-19).
    landing = rng.uniform(2.8, 3.2)
    side = 1 if rng.random() < 0.5 else -1  # drawn always, so pinning it leaves the rest as drawn
    side = WALL_RUN_SIDE or side
    face = c.y + side * WALL_RUN_FACE
    wall_x0, wall_x1 = edge - WALL_RUN_BEFORE, x0 + WALL_RUN_AFTER
    boxes = [
        _platform(f"wall_run_run_{c.index}", c.x, edge, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"wall_run_land_{c.index}", x0, x0 + landing, c.y, c.z, DEFAULT_WIDTH),
        *_run_wall(str(c.index), wall_x0, wall_x1, face, side, c.z),
    ]
    waypoints = [(edge - 0.4, face - side * WALL_RUN_APPROACH_OFF, c.z),
                 (edge + gap / 2.0, face - side * WALL_RUN_ON_WALL_OFF, c.z + WALL_RUN_ON_WALL_RISE),
                 (x0 + WALL_RUN_LAND_WAYPOINT, c.y, c.z), (x0 + landing, c.y, c.z)]
    # Its poses placed at the pit's start and the wall's face, from the take-off's body 0.23 m
    # before the edge (and the run-up's last metre) to the landing's 0.69 m past the pit.
    actors = [StepActor(edge, face, c.z, 0.0, waypoint_xs=tuple(w[0] for w in waypoints), stage_set="wall_run",
                        reach=1.0, past=gap + 1.2, pit=gap, mirror=side < 0)]
    starts = [(0, (edge - 2.0, c.y, c.z))]
    c.x = x0 + landing
    return ModuleOutput(boxes, waypoints, actors=actors, exit_flat=landing - WALL_RUN_LAND_WAYPOINT, on_wall=(1,),
                        starts=starts)



WALL_RUN_DOUBLE_CORRIDOR = 1.2
"""The double wall run's corridor, metres between its two walls' faces at every level, give or take
``WALL_RUN_DOUBLE_CORRIDOR_JITTER`` (the user, 2026-11-29; 1.3 m at d = 0 to 1.6 m at d = 1 that
morning, which looked almost too wide), centred on the course's line. Leaving the first wall as
wall_run_0.0.22 does (root 0.53 m off the face, 1.6 m/s away from it, 0.5 m/s up, 1.51 m over the
platform), the root needs ~0.14-0.34 m sideways across 1.1-1.3 m to reach the second wall's line
(0.43 m): ~0.1-0.2 s, 0.4-0.9 m along the run."""
WALL_RUN_DOUBLE_CORRIDOR_JITTER = 0.1
"""Metres the corridor varies by either way, drawn per module (the user, 2026-11-29), so the policy
reads the walls from its scan rather than learning one distance (``mod_gap``'s width varies so too)."""
WALL_RUN_DOUBLE_PIT = (2.4, 3.4)
"""Its pit, metres along the run at d = 0 and 1 (the user, 2026-11-29): the first wall's plant and
kick (~0.5 m past the pit's start), the flight across (~0.8-1.4 m), the second wall's, and its
push-off onto the landing (~1.3 m of flight, as the single wall's)."""
WALL_RUN_DOUBLE_OVERLAP = (1.5, 1.0)
"""Metres along the run where the two walls overlap, at d = 0 and 1 (the user, 2026-11-29: staggered,
overlapping about 1-1.5 m): the first ends that far past the second's start, so the flight between
them has both walls beside it, and neither runs the whole pit."""
WALL_RUN_DOUBLE_DROP = 0.2
"""Metres the landing platform (and the second wall) sits under the run-up (the user, 2026-11-29:
descending ever so slightly), within the 0.35 m the ground scan reads as a floor (``mod_gap``)."""
WALL_RUN_DOUBLE_B_DROP = (0.3, 0.2)
"""Metres the second wall's height rule is lowered by at d = 0 and 1 (the user, 2026-11-29): a foot
on it counts from ``WALL_FOOT_OVER`` and the root from ``WALL_ROOT_OVER`` this much under the run-up
(``ModuleOutput.wall_rules``). Falling from the first wall's kick, the root passes under 1.35 m
after ~0.24 s, 0.38 m across; down to 1.05 m it has ~0.36 s, 0.58 m."""
WALL_RUN_DOUBLE_B_RISER = 0.7
"""Metres past the pit's start where the second wall's poses are placed from (its ``StepActor``'s
riser), and the earliest a foot on it counts (``ParkourEnv._foot_on_wall``): the first wall's kick
leaves ~0.5 m past the pit's start and crosses the corridor in ~0.4-0.9 m, so its plant pose lands at
~1.1 m at d = 0 and ~1.4 m at d = 1, stretched over the longer pit. 0.9 m at d = 0 to 1.3 m at
d = 1 while the corridor widened to 1.6 m (2026-11-29)."""
WALL_RUN_DOUBLE_B_LEAD = 0.4
"""Metres the second wall starts before its riser, so its plant has wall before it too."""


def mod_wall_run_double(rng, d, c: Cursor) -> ModuleOutput:
    """A wall run across two walls (the user, 2026-11-29; a separate module from ``mod_wall_run``,
    which stays as it is, so the two can be compared and both taught to Procedural): a run-up, an
    open pit ``WALL_RUN_DOUBLE_PIT`` long, a corridor ``WALL_RUN_DOUBLE_CORRIDOR`` wide, wall A along one side of it from
    ``WALL_RUN_BEFORE`` before the pit, wall B along the other, staggered by
    ``WALL_RUN_DOUBLE_OVERLAP``, and a landing ``WALL_RUN_DOUBLE_DROP`` lower. Take off, plant on A,
    kick across to B, plant on it, push off to the landing. Waypoints: on the run-up close to A
    before the pit, on A (a foot on A's face only), on B (a foot on B's face only, its height rule
    ``WALL_RUN_DOUBLE_B_DROP`` lower), onto the landing, and the module's end. A fall into the pit
    ends the episode as a fall off the course. A foot counts on either wall only over the pit
    (the user, 2026-11-29): B runs on 1 m over the landing, where at d = 0 its lowered rule (the root
    1.25 m over the landing, standing height ~1.24) let a hop off the landing kick it, and 5 of 16
    untrained runs already jumped from A to the landing.

    Wall A is on the left or the right at random (``WALL_RUN_SIDE`` pins it), B on the other. Each
    wall's stage poses are the single wall run's, placed by its own ``StepActor``
    (``climb_starts.WALL_RUN_DOUBLE_A``: the run-up to the plant, at A as made; ``WALL_RUN_DOUBLE_B``:
    the plant to the landing, at B, mirrored, stretched over what is left of the pit)."""
    pit = _lerp(*WALL_RUN_DOUBLE_PIT, d)
    corridor = WALL_RUN_DOUBLE_CORRIDOR + rng.uniform(-WALL_RUN_DOUBLE_CORRIDOR_JITTER, WALL_RUN_DOUBLE_CORRIDOR_JITTER)
    run_in = rng.uniform(4.0, 5.0)  # the single wall run's
    edge = c.x + run_in
    x0 = edge + pit
    landing = rng.uniform(2.8, 3.2)  # the single wall run's: its end a metre and a radius past B
    side = 1 if rng.random() < 0.5 else -1  # A's; drawn always, so pinning it leaves the rest as drawn
    side = WALL_RUN_SIDE or side
    face_a, face_b = c.y + side * corridor / 2.0, c.y - side * corridor / 2.0
    z_land = c.z - WALL_RUN_DOUBLE_DROP
    riser_b = edge + WALL_RUN_DOUBLE_B_RISER
    b_x0 = riser_b - WALL_RUN_DOUBLE_B_LEAD
    a_x0, a_x1 = edge - WALL_RUN_BEFORE, b_x0 + _lerp(*WALL_RUN_DOUBLE_OVERLAP, d)
    b_x1 = x0 + WALL_RUN_AFTER
    boxes = [
        _platform(f"wall_run_double_run_{c.index}", c.x, edge, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"wall_run_double_land_{c.index}", x0, x0 + landing, c.y, z_land, DEFAULT_WIDTH),
        *_run_wall(f"{c.index}a", a_x0, a_x1, face_a, side, c.z),
        *_run_wall(f"{c.index}b", b_x0, b_x1, face_b, -side, z_land),
    ]
    # The walls' waypoints over the middle of the pit each one's poses stretch over, as the single
    # wall's (A's made on 1.2 m): ahead of its plant pose, so a start there still has it to reach.
    waypoints = [(edge - 0.4, face_a - side * WALL_RUN_APPROACH_OFF, c.z),
                 (edge + WALL_RUN_POSE_PIT / 2.0, face_a - side * WALL_RUN_ON_WALL_OFF, c.z + WALL_RUN_ON_WALL_RISE),
                 ((riser_b + x0) / 2.0, face_b + side * WALL_RUN_ON_WALL_OFF, z_land + WALL_RUN_ON_WALL_RISE),
                 (x0 + WALL_RUN_LAND_WAYPOINT, c.y, z_land), (x0 + landing, c.y, z_land)]
    xs = tuple(w[0] for w in waypoints)
    actors = [StepActor(edge, face_a, c.z, 0.0, waypoint_xs=xs[:2], stage_set="wall_run_double_a",
                        reach=1.0, past=riser_b - edge, pit=WALL_RUN_POSE_PIT, mirror=side < 0),
              StepActor(riser_b, face_b, z_land, 0.0, waypoint_xs=xs[2:], stage_set="wall_run_double_b",
                        reach=0.6, past=x0 - riser_b + 1.2, pit=x0 - riser_b, mirror=side > 0)]
    starts = [(0, (edge - 2.0, c.y, c.z))]
    c.x = x0 + landing
    c.z = z_land
    return ModuleOutput(boxes, waypoints, actors=actors, exit_flat=landing - WALL_RUN_LAND_WAYPOINT, on_wall=(1, 2),
                        wall_rules={1: (face_a, 0.0, x0), 2: (face_b, _lerp(*WALL_RUN_DOUBLE_B_DROP, d), x0)}, starts=starts)

def mod_lateral_shift(rng, d, c: Cursor) -> ModuleOutput:
    shift = _lerp(0.8, 2.0, d) * (1 if rng.random() < 0.5 else -1)
    length = rng.uniform(2.0, 3.0)
    boxes = [
        _platform(f"shift_pad_{c.index}", c.x, c.x + 1.6, c.y, c.z, DEFAULT_WIDTH + abs(shift)),
    ]
    mid_y = c.y + shift / 2.0
    c.x += 1.6
    c.y += shift
    boxes.append(_platform(f"shift_run_{c.index}", c.x, c.x + length, c.y, c.z, DEFAULT_WIDTH))
    waypoints = [(c.x - 0.8, mid_y, c.z), (c.x + length, c.y, c.z)]
    c.x += length
    return ModuleOutput(boxes, waypoints)


def mod_rubble(rng, d, c: Cursor) -> ModuleOutput:
    field = 4.0  # blocks centred 0.5-3.5 m in, each at most 0.43 m from its centre
    length = field + EXIT_RUNOUT
    boxes = [_platform(f"rubble_run_{c.index}", c.x, c.x + length, c.y, c.z, DEFAULT_WIDTH)]
    # 8 blocks at d = 0 to 24 at 1 over the 3 m x 2 m field (it was 4 to 12, which
    # procedural_0.0.4 crossed 16/16 at d = 0.6): about 4 per square metre at d = 1, so a
    # straight line through the field meets several.
    # From 2026-11-12 (the user's call; procedural_0.0.19 passed 87% at d = 1): blocks up to
    # 0.30 m (0.20 before) and tilted up to 20 degrees about both level axes, so a top is a slope
    # to land a foot on, not a flat step. Tilted blocks dip a corner into the floor.
    for i in range(int(_lerp(8, 24, d))):
        h = rng.uniform(0.04, 0.04 + 0.26 * d)
        tilt = 20.0 * d
        boxes.append(
            Box(
                f"rubble_{c.index}_{i}",
                pos=(rng.uniform(c.x + 0.5, c.x + field - 0.5), c.y + rng.uniform(-1.0, 1.0), c.z + h / 2),
                size=(rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.3), h / 2),
                euler=(rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, 90)),
                rgba=(0.45, 0.42, 0.4, 1.0),
                material=None,
            )
        )
    mid = c.x + field / 2.0
    c.x += length
    return ModuleOutput(boxes, [(mid, c.y, c.z), (c.x, c.y, c.z)], exit_flat=EXIT_RUNOUT)


SAND_SOLREF = (0.05, 1.5)
SAND_SOLIMP = (0.3, 0.95, 0.05)
"""Soft, heavily damped contact: a standing foot sinks about 3.5 cm and nothing bounces."""
SAND = dict(material="MatSand", friction=(0.9, 0.1, 0.1), solref=SAND_SOLREF, solimp=SAND_SOLIMP)
WATER_SURFACE_BELOW_RIM = 0.1
"""The water stands this far below the rim the robot drops in from."""
SAND_BANK_MAX_SLOPE = 35.0
"""Steepest flank of a sand bank, in degrees, where it meets the floor."""


def _sand_banks(rng, d, c: Cursor, x0: float, length: float, floor_z: float, height: float) -> list[Box]:
    """Sand banks across the tank floor: wide cylinders lying across the course, buried so only
    a ``height``-high crest shows, slanted up to 15 degrees off square to the course.

    A cylinder rather than a heightfield: one contact per foot instead of a dozen, and the
    upward rays can tell when they start inside one. Its radius keeps the flanks at
    ``SAND_BANK_MAX_SLOPE``, gentle enough that ``feet_edge`` does not count them as a drop.
    """
    radius = height / (1.0 - np.cos(np.deg2rad(SAND_BANK_MAX_SLOPE)))
    crest_half_width = np.sqrt(2.0 * radius * height - height**2)
    banks = []
    for i in range(int(_lerp(2, 4, d))):
        slant = rng.uniform(-15.0, 15.0)
        tan = np.tan(np.deg2rad(abs(slant)))
        # Ends 5 cm into the 10 cm side walls, so no end face lies flush with a wall's face.
        half_length = DEFAULT_WIDTH / 2.0 / np.cos(np.deg2rad(slant)) - crest_half_width * tan + 0.05
        banks.append(Box(
            f"water_tank_bank_{c.index}_{i}",
            pos=(rng.uniform(x0 + 0.8, x0 + length - 0.6), c.y, floor_z + height - radius),
            # A cylinder's axis is its local z: 90 degrees about x lays it along y, then the
            # second angle turns it about the world z axis.
            size=(radius, half_length, 0.0),
            euler=(90.0, slant, 0.0),
            shape="cylinder",
            rgba=(0.82, 0.72, 0.5, 1.0),
            **SAND,
        ))
    return banks


WATER_TANK_EASE = 0.3 / 0.9
"""Scale on the water tank's difficulty: d = 0.9 builds what d = 0.3 did before 2026-10-17."""


def mod_water_tank(rng, d, c: Cursor) -> ModuleOutput:
    """A deck, a drop into a water tank with sand banks on the floor, and a sand ramp out.

    The deck is the tank's own: one block from the rim down to the tank's base, so its end is
    the riser and no wall overlaps the previous module. The robot steps or jumps 0.3-0.45 m down into water 0.2-0.35 m deep, which drags on the
    shins and feet and buoys them up, wades across sand banks 0.05-0.25 m high, and climbs a
    20-degree sand ramp back to the rim height. Floor, banks and ramp are soft contacts; the
    water has no geom, so the ground scan reads the floor under it.
    """
    # Eased 2026-10-17: d = 0.9 builds what d = 0.3 did, every value a third as far along (so
    # d = 1 is the old 0.33). procedural_0.0.7-0.0.8 reached only levels 0.22-0.3 here and
    # passed 5 of 16 at d = 0.3, failing on height in the water.
    d *= WATER_TANK_EASE
    # At most 0.45 m: Procedural's ground scan clips at -0.5 m, where a deeper floor would read
    # the same as falling off the course.
    drop = _lerp(0.3, 0.45, d)
    bank = _lerp(0.05, 0.25, d)
    length = _lerp(3.0, 5.0, d) + rng.uniform(0.0, 1.0)
    ramp_angle = 20.0
    ramp_length = drop / np.tan(np.deg2rad(ramp_angle))
    floor_z = c.z - drop
    deck = 0.8
    x0 = c.x + deck
    x1 = x0 + length
    span = length + ramp_length
    wall = 0.1
    depth = drop + PLATFORM_THICKNESS

    boxes = [
        _platform(f"water_tank_deck_{c.index}", c.x, x0, c.y, c.z, DEFAULT_WIDTH, thickness=depth),
        _platform(f"water_tank_floor_{c.index}", x0, x1, c.y, floor_z, DEFAULT_WIDTH, rgba=None, **SAND),
        _slope(f"water_tank_ramp_{c.index}", x1, floor_z, ramp_length, ramp_angle, c.y, DEFAULT_WIDTH, **SAND),
        *_sand_banks(rng, d, c, x0, length, floor_z, bank),
    ]
    # Side walls up to the rim, between the deck and the exit platform.
    for side, sign in (("l", 1), ("r", -1)):
        boxes.append(Box(
            f"water_tank_wall_{side}_{c.index}",
            pos=(x0 + span / 2.0, c.y + sign * (DEFAULT_WIDTH + wall) / 2.0, c.z - depth / 2.0),
            size=(span / 2.0, wall / 2.0, depth / 2.0),
        ))
    water = [
        WaterVolume(
            name=f"water_tank_{c.index}_water",
            center=(x0 + span / 2.0, c.y),
            half_size=(span / 2.0, DEFAULT_WIDTH / 2.0),
            surface_z=c.z - WATER_SURFACE_BELOW_RIM,
            floor_z=floor_z,
        )
    ]
    c.x = x1 + ramp_length
    boxes.append(_platform(f"water_tank_exit_{c.index}", c.x, c.x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    waypoints = [(x0 + 0.8, c.y, floor_z), ((x0 + x1) / 2.0, c.y, floor_z), (c.x, c.y, c.z)]
    c.x += EXIT_RUNOUT
    waypoints.append((c.x, c.y, c.z))
    return ModuleOutput(boxes, waypoints, water, exit_flat=EXIT_RUNOUT)


# --------------------------------------------------------------------------------------
# Experimental obstacle modules (not in Procedural): moving parts, special contacts, wind.
# --------------------------------------------------------------------------------------

WOOD_RGBA = (0.55, 0.38, 0.2, 1.0)
ROPE_RGBA = (0.72, 0.6, 0.4, 1.0)


def mod_spinning_barrel(rng, d, c: Cursor) -> ModuleOutput:
    """One to eight barrels lying across a pit, free to spin on fixed axles: seven from d = 0.85,
    eight at d = 1 (the user's call, 2026-11-12, up from three, so the top level is a long roll).

    A foot pushing on a barrel's side turns it, so the robot has to step onto the crest and
    off again before it rolls away underfoot. Narrower, lighter-damped barrels at higher ``d``.
    """
    radius = 0.35
    count = int(np.floor(_lerp(1, 7.5, d) + 0.5))  # halves up: round() would make 2.5 barrels 2
    width = _lerp(2.0, 1.2, d)
    damping = _lerp(25.0, 4.0, d)
    gap = 0.04
    deck = 1.5
    boxes = [_platform(f"barrel_deck_{c.index}", c.x, c.x + deck, c.y, c.z, DEFAULT_WIDTH)]
    bodies, waypoints = [], []
    x = c.x + deck + gap + radius
    for i in range(count):
        geoms = [Box(
            f"barrel_{c.index}_{i}", (0.0, 0.0, 0.0), (radius, width / 2.0, 0.0),
            euler=(90.0, 0.0, 0.0), shape="cylinder", material="Wood", rgba=WOOD_RGBA, density=80.0,
        )]
        # Pale staves around the barrel, so its spin shows when rendering.
        for k in range(6):
            angle = 60.0 * k
            geoms.append(Box(
                f"barrel_{c.index}_{i}_stave_{k}",
                (radius * np.cos(np.deg2rad(angle)), 0.0, radius * np.sin(np.deg2rad(angle))),
                (0.025, width / 2.0 + 0.002, 0.004), euler=(0.0, 90.0 - angle, 0.0),
                rgba=(0.9, 0.8, 0.55, 1.0), material=None, visual=True,
            ))
        bodies.append(TerrainBody(
            f"barrel_body_{c.index}_{i}", (x, c.y, c.z - radius), geoms,
            joint="hinge", axis=(0.0, 1.0, 0.0), damping=damping,
        ))
        waypoints.append((x, c.y, c.z))
        x += 2.0 * radius + gap
    landing_x = x - radius
    boxes.append(_platform(f"barrel_land_{c.index}", landing_x, landing_x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x = landing_x + EXIT_RUNOUT
    waypoints.append((c.x, c.y, c.z))
    return ModuleOutput(boxes, waypoints, bodies=bodies, exit_flat=EXIT_RUNOUT)


SNOW_RGBA = (0.97, 0.97, 1.0, 1.0)
ICE_SLIDE_FRICTION = (0.30, 0.22)
"""Slide friction at d = 0 and d = 1, never below 0.22."""
ICE_SLIDE_REFLECTANCE = (0.1, 0.2, 0.3, 0.4, 0.5)
"""Reflectance of the slide's ice materials ``MatIceSlide0``..``4`` (scene.py makes them), from
the grippiest ice to the most slippery: the less friction, the glassier it looks."""


def ice_slide_material(friction: float) -> str:
    """Name of the slide ice material for ``friction``: more reflective the more slippery."""
    grip, slick = ICE_SLIDE_FRICTION
    t = float(np.clip((grip - friction) / (grip - slick), 0.0, 1.0))
    return f"MatIceSlide{int(np.floor(t * (len(ICE_SLIDE_REFLECTANCE) - 1) + 0.5))}"


def _snowman(name: str, base: tuple[float, float, float], facing: float) -> list[Box]:
    """A 0.6 m snowman standing on ``base``, its carrot nose pointing ``facing`` (radians from
    +x): three snowballs, coal eyes and buttons, twig arms and a top hat. Decoration only."""
    x, y, z = base
    ahead = np.array([np.cos(facing), np.sin(facing), 0.0])
    side = np.array([-ahead[1], ahead[0], 0.0])
    deco = dict(material=None, visual=True)
    parts = []
    centre = np.array([x, y, z])
    for k, (radius, height) in enumerate(((0.16, 0.15), (0.115, 0.37), (0.085, 0.53))):
        parts.append(Box(f"{name}_snow_{k}", tuple(centre + (0, 0, height)), (radius, 0.0, 0.0),
                         shape="sphere", rgba=SNOW_RGBA, **deco))
    head = centre + np.array([0.0, 0.0, 0.53])
    for k, sign in enumerate((-1, 1)):
        eye = head + 0.075 * ahead + 0.03 * sign * side + np.array([0.0, 0.0, 0.025])
        parts.append(Box(f"{name}_eye_{k}", tuple(eye), (0.012, 0.0, 0.0), shape="sphere",
                         rgba=(0.05, 0.05, 0.05, 1.0), **deco))
    nose = head + 0.08 * ahead
    parts.append(segment(f"{name}_carrot", nose, nose + 0.1 * ahead + np.array([0.0, 0.0, -0.01]), 0.016,
                         shape="ellipsoid", rgba=(1.0, 0.5, 0.08, 1.0), **deco))
    for k, height in enumerate((0.31, 0.37, 0.43)):
        button = centre + np.array([0.0, 0.0, height]) + 0.11 * ahead
        parts.append(Box(f"{name}_button_{k}", tuple(button), (0.012, 0.0, 0.0), shape="sphere",
                         rgba=(0.05, 0.05, 0.05, 1.0), **deco))
    for k, sign in enumerate((-1, 1)):
        shoulder = centre + np.array([0.0, 0.0, 0.4]) + 0.1 * sign * side
        parts.append(segment(f"{name}_arm_{k}", shoulder, shoulder + 0.2 * sign * side + np.array([0.0, 0.0, 0.1]),
                             0.008, rgba=(0.35, 0.22, 0.1, 1.0), **deco))
    parts.append(Box(f"{name}_hat_brim", tuple(head + (0, 0, 0.07)), (0.08, 0.005, 0.0), shape="cylinder",
                     rgba=(0.08, 0.08, 0.1, 1.0), **deco))
    parts.append(Box(f"{name}_hat", tuple(head + (0, 0, 0.12)), (0.055, 0.05, 0.0), shape="cylinder",
                     rgba=(0.08, 0.08, 0.1, 1.0), **deco))
    return parts


def mod_icy_slide(rng, d, c: Cursor) -> ModuleOutput:
    """An icy slope down onto a run-out, with a snowman in one of the run-out's corners.

    Friction is the main lever: it limits every step's grip, not just standing still, and
    at 0.12 the robot could not push off or brake even on the flat. The slope stays gentle,
    6° to 9° (it went to 15°, then 12°), and friction never drops below 0.22 (it went to 0.12,
    then 0.18): at d = 1 the decline's tangent, 0.16, is well under the friction, so the ice is
    slippery underfoot but holds still. The ice gets glassier as friction drops.
    """
    angle = _lerp(6.0, 9.0, d)
    mu = _lerp(*ICE_SLIDE_FRICTION, d)
    length = _lerp(2.5, 3.5, d)
    drop = length * np.tan(np.deg2rad(angle))
    # 1 cm narrower each side than the platforms: the slab's upper end tucks under the previous
    # platform, and side faces lying in one plane there flickered between ice and concrete.
    boxes = [_slope(
        f"icy_slide_{c.index}", c.x, c.z, length, -angle, c.y, DEFAULT_WIDTH - 0.02,
        material=ice_slide_material(mu), rgba=tuple(ICE_RGBA), friction=(mu, 0.005, 0.0005),
    )]
    mid = (c.x + length / 2.0, c.y, c.z - drop / 2.0)
    c.x += length
    c.z -= drop
    # The slab's lower end is square to the slope and leans back from the run-out, leaving a
    # wedge-shaped crack under the junction; starting the run-out under the slab fills it.
    tuck = PLATFORM_THICKNESS * np.sin(np.deg2rad(angle))
    runout = 2.5
    boxes.append(_platform(f"icy_slide_runout_{c.index}", c.x - tuck, c.x + runout, c.y, c.z, DEFAULT_WIDTH))
    # The snowman stands in a random corner of the run-out, off the robot's line, facing the slide.
    corner_x = c.x + (0.35 if rng.random() < 0.5 else runout - 0.35)
    corner_y = c.y + (DEFAULT_WIDTH / 2.0 - 0.3) * (1 if rng.random() < 0.5 else -1)
    boxes += _snowman(f"icy_slide_snowman_{c.index}", (corner_x, corner_y, c.z), np.arctan2(c.y - corner_y, -1.0))
    c.x += runout
    return ModuleOutput(boxes, [mid, (c.x, c.y, c.z)], exit_flat=runout)


def mod_seesaw(rng, d, c: Cursor) -> ModuleOutput:
    """A plank on a damped hinge, resting with its near end down at the deck. Its pivot sits
    ``offset`` past the plank's middle, so it stays down until the robot walks past the pivot
    (0.5 m at d = 0, 0.15 m at d = 1), then tips (in about 0.9 s down to 0.5 s) and sets its far
    end down at the exit."""
    length = _lerp(3.0, 4.0, d)
    width = _lerp(1.2, 0.6, d)
    tilt = _lerp(8.0, 14.0, d)
    # A lighter plank, a smaller pivot offset and less damping at higher d: with a 42 kg load it
    # tips from 0.52 m past the pivot in 0.94 s at d = 0, and from 0.16 m in 0.49 s at d = 1.
    damping = _lerp(800.0, 190.0, d)
    density = _lerp(400.0, 250.0, d)
    offset = _lerp(0.12, 0.07, d)
    thickness, gap, deck = 0.1, 0.08, 1.0
    rad = np.deg2rad(tilt)
    boxes = [_platform(f"seesaw_deck_{c.index}", c.x, c.x + deck, c.y, c.z, DEFAULT_WIDTH)]
    near_end = c.x + deck + gap
    # In the body frame the plank's top runs from -(L/2 + offset) to (L/2 - offset) along x.
    pivot_x = near_end + (length / 2.0 + offset) * np.cos(rad)
    pivot_z = c.z + (length / 2.0 + offset) * np.sin(rad)
    plank = Box(
        f"seesaw_plank_{c.index}", (-offset, 0.0, -thickness / 2.0), (length / 2.0, width / 2.0, thickness / 2.0),
        material="Wood", rgba=WOOD_RGBA, density=density,
    )
    hub = Box(
        f"seesaw_hub_{c.index}", (0.0, 0.0, -thickness), (0.08, width / 2.0 + 0.05, 0.0),
        euler=(90.0, 0.0, 0.0), shape="cylinder", material=None, rgba=(0.3, 0.3, 0.35, 1.0), visual=True,
    )
    bodies = [TerrainBody(
        f"seesaw_body_{c.index}", (pivot_x, c.y, pivot_z), [plank, hub],
        joint="hinge", axis=(0.0, 1.0, 0.0), joint_range=(0.0, 2.0 * tilt), damping=damping,
        euler=(0.0, -tilt, 0.0),
    )]
    # The A-frame the axle rests on, down to the pit floor.
    for side in (-1, 1):
        for lean in (-1, 1):
            boxes.append(segment(
                f"seesaw_leg_{c.index}_{side}_{lean}",
                (pivot_x, c.y + side * (width / 2.0 + 0.1), pivot_z - thickness),
                (pivot_x + lean * 0.8, c.y + side * (width / 2.0 + 0.1), pivot_z - 3.0),
                0.05, material=None, rgba=(0.35, 0.35, 0.4, 1.0), visual=True,
            ))
    far_end = pivot_x + (length / 2.0 - offset) * np.cos(rad)
    exit_z = pivot_z - (length / 2.0 - offset) * np.sin(rad)
    c.x = far_end + gap
    c.z = exit_z
    boxes.append(_platform(f"seesaw_exit_{c.index}", c.x, c.x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    waypoints = [(pivot_x - 0.5, c.y, pivot_z - 0.5 * np.sin(rad)), (pivot_x + 0.8, c.y, pivot_z),
                 (c.x + EXIT_RUNOUT, c.y, c.z)]
    c.x += EXIT_RUNOUT
    return ModuleOutput(boxes, waypoints, bodies=bodies, exit_flat=EXIT_RUNOUT)


TRAMPOLINE_STIFFNESS = 5000.0
"""Spring under the bed in N/m: the standing robot sinks it about 10 cm, and a 0.4 m drop
compresses it about 0.27 m."""
TRAMPOLINE_BED_MASS = 10.0
TRAMPOLINE_LAUNCH = 3.5
"""Speed in m/s, along the bed's normal, the bed's rebound gives a robot that dropped onto it
(``TrampolineActor``)."""
TRAMPOLINE_TILT = 5.0
"""Degrees the bed slopes down towards the slot."""
TRAMPOLINE_RAMP_ANGLE = 10.0
"""Degrees the landing ramp beyond the slot rises, over 0.8 m (0.14 m)."""
TRAMPOLINE_SLOT = (0.2, 0.25)
"""Width in m of the open slot between the bed and the landing, at ``d`` = 0 and 1: at least
one 0.2 m scan row, so the scan always sees it, and narrower than the 1.08 m shortest gap."""


def mod_trampoline(rng, d, c: Cursor) -> ModuleOutput:
    """Drop onto a tilted trampoline bed below the deck and bounce over a slot onto a landing.

    The bed is a light body on a spring (a slide joint with stiffness and little damping),
    not a soft contact: soft contacts either barely gave or, underdamped, became unstable. A
    landing launches the robot at up to ``TRAMPOLINE_LAUNCH`` (``TrampolineActor``).

    The shape is the trampoline's signature in the height scan, found in no other module: the
    bed slopes down ``TRAMPOLINE_TILT`` degrees to a full-width slot that reads as a pit, and
    the landing beyond it ramps back up at ``TRAMPOLINE_RAMP_ANGLE``. Mid-bed a flat trampoline looked like a climb. The
    bed's spring and launch run along its normal, so the bounce also throws the robot forward
    over the slot. The landing's near edge is 0.1 m above the bed's low end at ``d`` = 0 and
    0.4 m at 1, then rises another 0.14 m over 0.8 m.
    """
    drop = _lerp(0.25, 0.35, d)
    slot = _lerp(*TRAMPOLINE_SLOT, d)
    tilt = np.deg2rad(TRAMPOLINE_TILT)
    bed_length, bed_width, pad, bed_thickness = 1.0, 2.0, 0.2, 0.1
    deck = 1.2
    back_gap = 0.04  # the squashed bed slides back along its normal (up to 0.04 m) clear of the deck
    bed_x, bed_z = c.x + deck + back_gap, c.z - drop

    def on_bed(u: float, w: float) -> tuple[float, float]:
        """World (x, z) of a point ``u`` m along the bed's top from its high end, ``w`` m above it."""
        return bed_x + u * np.cos(tilt) + w * np.sin(tilt), bed_z - u * np.sin(tilt) + w * np.cos(tilt)

    front_x, front_z = on_bed(bed_length, 0.0)
    normal = (float(np.sin(tilt)), 0.0, float(np.cos(tilt)))
    boxes = [
        _platform(f"trampoline_deck_{c.index}", c.x, bed_x, c.y, c.z, DEFAULT_WIDTH, thickness=drop + PLATFORM_THICKNESS),
    ]
    bed = [Box(
        f"trampoline_bed_{c.index}", (bed_length / 2.0, 0.0, -bed_thickness / 2.0),
        (bed_length / 2.0, bed_width / 2.0, bed_thickness / 2.0), material=None, rgba=(0.08, 0.08, 0.1, 1.0),
        density=TRAMPOLINE_BED_MASS / (bed_length * bed_width * bed_thickness),
    )]
    # The net: a grid of thin strands on the bed, moving with it.
    for k, x in enumerate(np.arange(0.05, bed_length, 0.1)):
        bed.append(Box(f"trampoline_net_x_{c.index}_{k}", (x, 0.0, 0.002), (0.004, bed_width / 2.0, 0.002),
                       material=None, rgba=(0.85, 0.85, 0.85, 1.0), visual=True))
    for k, y in enumerate(np.arange(-bed_width / 2.0 + 0.05, bed_width / 2.0, 0.1)):
        bed.append(Box(f"trampoline_net_y_{c.index}_{k}", (bed_length / 2.0, y, 0.002), (bed_length / 2.0, 0.004, 0.002),
                       material=None, rgba=(0.85, 0.85, 0.85, 1.0), visual=True))
    sag = TRAMPOLINE_BED_MASS * 9.81 * np.cos(tilt) / TRAMPOLINE_STIFFNESS
    bodies = [TerrainBody(
        f"trampoline_body_{c.index}", (bed_x, c.y, bed_z), bed,
        joint="slide", axis=(0.0, 0.0, 1.0), joint_range=(-0.45, 0.05),  # the bed's own normal
        stiffness=TRAMPOLINE_STIFFNESS, springref=sag, damping=30.0, euler=(0.0, TRAMPOLINE_TILT, 0.0),
    )]
    for side in (-1, 1):  # padded frame rails along both sides of the bed, back to the slot
        rail_x, rail_z = on_bed((bed_length - pad) / 2.0, -0.02)
        boxes.append(Box(
            f"trampoline_pad_{c.index}_{side}", (rail_x, c.y + side * (bed_width + pad) / 2.0, rail_z),
            ((bed_length + pad) / 2.0, pad / 2.0, 0.07), material=None, rgba=(0.1, 0.35, 0.85, 1.0),
            euler=(0.0, TRAMPOLINE_TILT, 0.0),
        ))
    landing_x, landing_z = front_x + slot, front_z + _lerp(0.1, 0.4, d)
    ramp, ramp_slope = 0.8, np.tan(np.deg2rad(TRAMPOLINE_RAMP_ANGLE))
    boxes.append(_slope(f"trampoline_ramp_{c.index}", landing_x, landing_z, ramp, TRAMPOLINE_RAMP_ANGLE, c.y, DEFAULT_WIDTH))
    # Fills in under the sloped slab down to the landing's depth; its top stays inside the slab.
    boxes.append(_platform(
        f"trampoline_ramp_base_{c.index}", landing_x + 0.01, landing_x + ramp, c.y, landing_z - 0.01, DEFAULT_WIDTH,
        thickness=landing_z - 0.01 - bed_z + PLATFORM_THICKNESS,
    ))
    c.z = landing_z + ramp * ramp_slope
    boxes.append(_platform(
        f"trampoline_land_{c.index}", landing_x + ramp, landing_x + ramp + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH,
        thickness=c.z - bed_z + PLATFORM_THICKNESS,
    ))
    mid_x, mid_z = on_bed(bed_length / 2.0, 0.0)
    waypoints = [
        (mid_x, c.y, mid_z), (landing_x + 0.6, c.y, landing_z + 0.6 * ramp_slope), (landing_x + ramp + EXIT_RUNOUT, c.y, c.z),
    ]
    c.x = landing_x + ramp + EXIT_RUNOUT
    actor = TrampolineActor(
        (bed_x, front_x), bodies[0].joint_name, f"trampoline_bed_{c.index}", TRAMPOLINE_LAUNCH, normal=normal,
    )
    return ModuleOutput(boxes, waypoints, bodies=bodies, actors=[actor], exit_flat=EXIT_RUNOUT)


def mod_wind_turbine(rng, d, c: Cursor) -> ModuleOutput:
    """A walkway past a wind cannon on its left or right that, while the robot is on the
    walkway, fires balls that kick its base sideways (the random pushes, from one side and
    only here) and, at higher ``d``, blows a steady crosswind. Painted arrows show the wind's
    direction."""
    length = _lerp(4.0, 6.0, d)
    side = 1.0 if rng.random() < 0.5 else -1.0
    x0, x1 = c.x, c.x + length
    mid = (x0 + x1) / 2.0
    boxes = [_platform(f"wind_run_{c.index}", x0, x1, c.y, c.z, DEFAULT_WIDTH)]
    housing_y = c.y + side * (DEFAULT_WIDTH / 2.0 + 0.7)
    mouth_y = housing_y - side * 0.45
    mouth = (mid, mouth_y, c.z + 1.0)
    boxes += [
        Box(f"wind_tower_{c.index}", (mid, housing_y, c.z - 1.5), (0.25, 0.25, 2.1),
            material="Metal", rgba=(0.75, 0.75, 0.8, 1.0)),
        Box(f"wind_housing_{c.index}", (mid, housing_y, c.z + 1.0), (0.42, 0.45, 0.0),
            euler=(90.0, 0.0, 0.0), shape="cylinder", material="Metal", rgba=(0.9, 0.9, 0.95, 1.0)),
        Box(f"wind_hole_{c.index}", (mid, mouth_y - side * 0.004, c.z + 1.0), (0.34, 0.006, 0.0),
            euler=(90.0, 0.0, 0.0), shape="cylinder", material=None, rgba=(0.05, 0.05, 0.07, 1.0), visual=True),
    ]
    # Arrows painted across the walkway, pointing away from the cannon.
    def paint(name, start, end):
        (xa, ya), (xb, yb) = start, end
        boxes.append(Box(
            name, ((xa + xb) / 2.0, (ya + yb) / 2.0, c.z + 0.003), (np.hypot(xb - xa, yb - ya) / 2.0, 0.04, 0.002),
            euler=(0.0, 0.0, float(np.degrees(np.arctan2(yb - ya, xb - xa)))),
            material=None, rgba=(0.95, 0.85, 0.1, 1.0), visual=True,
        ))

    head = np.deg2rad(35.0)
    for k, x in enumerate(np.linspace(x0 + 0.8, x1 - 0.8, 3)):
        tip = (x, c.y - side * 0.7)
        paint(f"wind_arrow_{c.index}_{k}", (x, c.y + side * 0.7), tip)
        for wing, sign in (("a", 1), ("b", -1)):
            paint(f"wind_arrow_{c.index}_{k}_{wing}", tip,
                  (tip[0] + sign * 0.35 * np.sin(head), tip[1] + side * 0.35 * np.cos(head)))
    # Shots every 1.6 s down to 0.8 s, kicks up to 0.3 m/s up to 0.8 m/s (Rough's strongest
    # random push is 0.75), and a steady crosswind of up to 10 N (2.4% of the humanoid's weight)
    # to lean into between shots. Sideways velocity it is dealt per second at d = 1: about 1.0
    # m/s, against 0.66 with no crosswind and 0.7 m/s kicks; 2.0 (0.6 s, 1.0 m/s, 30 N) was too much.
    actor = WindActor(
        (x0, x1), mouth, side, interval=_lerp(1.6, 0.8, d), strength=_lerp(0.3, 0.8, d),
        steady=_lerp(0.0, 10.0, d),
    )
    boxes.append(_platform(f"wind_exit_{c.index}", x1, x1 + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x = x1 + EXIT_RUNOUT
    return ModuleOutput(boxes, [(mid, c.y, c.z), (c.x, c.y, c.z)], actors=[actor], exit_flat=EXIT_RUNOUT)


SLIDING_ELEVATOR_EASE = 0.5 / 0.9
"""Scale on the sliding elevator's difficulty: d = 0.9 builds what d = 0.5 did before 2026-10-17."""


def mod_sliding_elevator(rng, d, c: Cursor) -> ModuleOutput:
    """A platform shuttling across a pit between the boarding deck and the exit. The robot
    has to wait at the edge for it, step on, ride across and step off; it moves only while
    the robot is near (``ElevatorActor``)."""
    # Capped at what used to be d = 0.5, which is reached only at d = 1 now: above 0.6 the old
    # range (up to 1.25 m of travel at 0.5 m/s with 1.2 s stops) was far too hard. Every value
    # changes half as fast along the curriculum. Eased again 2026-10-17: d = 0.9 builds what
    # d = 0.5 did (d = 1 the old 0.56); procedural_0.0.8 had reached only 0.34 here.
    d *= SLIDING_ELEVATOR_EASE
    travel = _lerp(0.5, 0.875, d)
    platform = _lerp(1.4, 1.3, d)
    width = _lerp(1.6, 1.45, d)
    speed = _lerp(0.375, 0.4375, d)
    dwell = _lerp(1.5, 1.35, d)
    clear, deck, thickness, mass = 0.03, 1.5, 0.2, 2000.0
    deck_end = c.x + deck
    exit_x = deck_end + clear + platform + travel + clear
    boxes = [
        _platform(f"elevator_deck_{c.index}", c.x, deck_end, c.y, c.z, DEFAULT_WIDTH),
        _platform(f"elevator_exit_{c.index}", exit_x, exit_x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH),
    ]
    for side in (-1, 1):  # rails under the platform's path
        boxes.append(segment(
            f"elevator_rail_{c.index}_{side}", (deck_end, c.y + side * width / 3.0, c.z - thickness - 0.05),
            (exit_x, c.y + side * width / 3.0, c.z - thickness - 0.05), 0.03,
            material=None, rgba=(0.4, 0.4, 0.45, 1.0), visual=True,
        ))
    volume = platform * width * thickness
    geoms = [Box(
        f"elevator_platform_{c.index}", (platform / 2.0, 0.0, -thickness / 2.0),
        (platform / 2.0, width / 2.0, thickness / 2.0), material=None,
        rgba=(0.95, 0.75, 0.1, 1.0), density=mass / volume,
    )]
    for k, x in enumerate((0.03, platform - 0.03)):  # hazard edges
        geoms.append(Box(
            f"elevator_edge_{c.index}_{k}", (x, 0.0, 0.002), (0.03, width / 2.0, 0.002),
            material=None, rgba=(0.1, 0.1, 0.1, 1.0), visual=True,
        ))
    joint = f"elevator_body_{c.index}_joint"
    bodies = [TerrainBody(
        f"elevator_body_{c.index}", (deck_end + clear, c.y, c.z), geoms,
        joint="slide", axis=(1.0, 0.0, 0.0), joint_range=(0.0, travel),
    )]
    actor = ElevatorActor(
        (c.x, exit_x + EXIT_RUNOUT), joint, travel, speed, dwell, boarding=(deck_end - 1.2, deck_end + 0.05),
    )
    waypoints = [(deck_end - 0.4, c.y, c.z), (exit_x + 0.5, c.y, c.z), (exit_x + EXIT_RUNOUT, c.y, c.z)]
    c.x = exit_x + EXIT_RUNOUT
    return ModuleOutput(boxes, waypoints, bodies=bodies, actors=[actor], exit_flat=EXIT_RUNOUT)


def mod_crumbling_bridge(rng, d, c: Cursor) -> ModuleOutput:
    """A sagging rope bridge of wooden planks over a pit; each plank drops 1 s (d = 0) to 0.5 s
    (d = 1) after the robot first touches it (``CrumbleActor``), so stopping on it is a fall."""
    span = _lerp(3.0, 5.0, d)
    plank_length = 0.3
    gap = _lerp(0.04, 0.15, d)
    width = _lerp(1.0, 0.7, d)
    sag = _lerp(0.05, 0.2, d)
    deck = 1.0
    x0 = c.x + deck
    boxes = [_platform(f"bridge_deck_{c.index}", c.x, x0, c.y, c.z, DEFAULT_WIDTH)]
    count = max(2, int((span + gap) / (plank_length + gap)))
    pitch = (span - plank_length) / (count - 1)

    def surface(x: float) -> float:
        s = (x - x0) / span
        return c.z - 4.0 * sag * s * (1.0 - s)

    rail_height = 0.95
    bodies, names = [], []
    for i in range(count):
        x = x0 + plank_length / 2.0 + i * pitch
        z = surface(x)
        slope = np.degrees(np.arctan((surface(x + 0.01) - surface(x - 0.01)) / 0.02))
        geoms = [Box(
            f"bridge_plank_{c.index}_{i}", (0.0, 0.0, -0.025), (plank_length / 2.0, width / 2.0, 0.025),
            material="Wood", rgba=WOOD_RGBA,
        )]
        # Hangers up to the hand ropes on every other plank, falling with it. Decoration is
        # drawn twice a frame (scene and shadow), so the bridge keeps it sparse: ~60 thin
        # capsules cost 4 ms of a 21 ms full-HD frame. Cylinders, as their ends never show.
        for side in (-1, 1) if i % 2 == 0 or i == count - 1 else ():
            geoms.append(segment(
                f"bridge_hanger_{c.index}_{i}_{side}", (0.0, side * width / 2.0, 0.0),
                (0.0, side * width / 2.0, rail_height), 0.008,
                shape="cylinder", material=None, rgba=ROPE_RGBA, visual=True,
            ))
        name = f"bridge_body_{c.index}_{i}"
        bodies.append(TerrainBody(name, (x, c.y, z), geoms, mocap=True, euler=(0.0, -slope, 0.0)))
        names.append(name)
    # Hand ropes and the ropes under the planks' ends, between the posts.
    for side in (-1, 1):
        for level, height in (("hand", rail_height), ("foot", -0.03)):
            points = [(x, c.y + side * width / 2.0, surface(x) + height) for x in np.linspace(x0, x0 + span, 5)]
            for k, (a, b) in enumerate(zip(points, points[1:])):
                boxes.append(segment(f"bridge_rope_{level}_{c.index}_{side}_{k}", a, b, 0.012,
                                     shape="cylinder", material=None, rgba=ROPE_RGBA, visual=True))
        for k, x in enumerate((x0, x0 + span)):
            boxes.append(segment(
                f"bridge_post_{c.index}_{side}_{k}", (x, c.y + side * (width / 2.0 + 0.05), c.z - 0.3),
                (x, c.y + side * (width / 2.0 + 0.05), c.z + rail_height + 0.15), 0.06,
                shape="cylinder", material=None, rgba=(0.4, 0.27, 0.13, 1.0), visual=True,
            ))
    c.x = x0 + span
    boxes.append(_platform(f"bridge_land_{c.index}", c.x, c.x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    waypoints = [(x0 + span / 2.0, c.y, surface(x0 + span / 2.0)), (c.x + EXIT_RUNOUT, c.y, c.z)]
    c.x += EXIT_RUNOUT
    actor = CrumbleActor((x0, x0 + span), names, delay=_lerp(1.0, 0.5, d))
    return ModuleOutput(boxes, waypoints, bodies=bodies, actors=[actor], exit_flat=EXIT_RUNOUT)


TILT_PASSAGE_WIDTH = (0.8, 0.35)
"""Gap between the walls at ``d`` = 0 and 1, metres. 0.8 m leaves three free scan columns; 0.35 m
just fits the humanoid facing forward (it touches a wall below 0.34 m standing), with its
forearms on the 1 m wall tops like parallel bars: the skill procedural_0.0.13 learnt, shoulders
half turned (~30 degrees), legs straight down the corridor. It narrowed to 0.28 m until
2026-10-21, to make it turn sideways (0.24 m with straight legs), but never learnt that: it
passed 10/12 at 0.33 m and 0/12 at 0.28 m, wedged in (9 stalls), and walking sideways would
fight the heading, lateral-velocity and stride terms every module shares."""
TILT_PASSAGE_WALL_HEIGHT = (0.3, 1.0)
"""Wall height at ``d`` = 0 and 1, metres. At most below the shoulders (1.2-1.3 m, where the arms
stick out to 0.7 m), so only the legs and hips have to fit, and below a standing robot's
ground-ray start (~1.4 m). They start low because the height scan had never seen anything over
the 0.45 m climbs: procedural_0.0.9 passed none of 33M steps' d = 0 passages between 1 m walls,
which read 4.6-7.4 std on its settled normaliser, and lurched into them. Noise-free at d = 0 it
passed 10/10 between 0.3 m walls, 9/10 at 0.45 m, 3/10 at 0.6 m and 1/10 at 0.8 m, so the walls
grow with the level a few centimetres at a time, as the hurdles and climbs did. (Until
2026-10-18: 1 m at every level.)"""


def mod_tilt_passage(rng, d, c: Cursor) -> ModuleOutput:
    """A corridor between two walls, narrowing and rising with ``d`` until the robot just fits, its arms on the walls.

    The walls fill the floor out to its edges, so there is no way round. The width narrows
    smoothly: turned by an angle the body presents its width times cos plus its depth times sin,
    so every few degrees of turn help a little. The walls are ``Box.wall``: a ground ray that
    starts inside one (a crouching robot's) reads it as a wall, not the floor beside it. The
    corridor is flat and empty, since turned sideways the scan sees only 0.4 m along it.
    """
    width = _lerp(*TILT_PASSAGE_WIDTH, d)
    height = _lerp(*TILT_PASSAGE_WALL_HEIGHT, d)
    length = _lerp(1.5, 3.0, d)
    run_in = 1.2
    x0 = c.x + run_in
    x1 = x0 + length
    boxes = [_platform(f"tilt_run_{c.index}", c.x, x1 + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH)]
    half = (DEFAULT_WIDTH - width) / 4.0  # each wall's half-width, from the corridor to the edge
    for side, sign in (("l", 1), ("r", -1)):
        boxes.append(Box(
            f"tilt_wall_{c.index}_{side}",
            pos=((x0 + x1) / 2.0, c.y + sign * (width / 2.0 + half), c.z + height / 2.0),
            size=(length / 2.0, half, height / 2.0),
            material=None, rgba=(0.62, 0.36, 0.3, 1.0), wall=True,
        ))
    waypoints = [(x0 - 0.4, c.y, c.z), ((x0 + x1) / 2.0, c.y, c.z), (x1 + EXIT_RUNOUT, c.y, c.z)]
    c.x = x1 + EXIT_RUNOUT
    return ModuleOutput(boxes, waypoints, exit_flat=EXIT_RUNOUT)


BALL_RGBA = ((0.85, 0.2, 0.2, 1.0), (0.95, 0.75, 0.15, 1.0), (0.2, 0.45, 0.85, 1.0))


def mod_ball_balance(rng, d, c: Cursor) -> ModuleOutput:
    """A row of fixed balls over a pit, their tops level with the deck: step from crest to crest.

    Only a ball's top is level, so each step is a balance on a curved patch. At ``d`` = 0, two
    big balls (0.675 m radius) 0.6 m apart, crest to crest, overlap into a bumpy walkway with
    0.07 m dips; at ``d`` = 1, four smaller ones (0.4 m) 0.8 m apart just touch, with a sideways
    jitter up to 0.12 m. The crests stay a stride apart however big the balls: touching 0.675 m
    balls would be 1.35 m apart. The 0.2 m scan puts two to four rays on every ball. (Until
    2026-10-17: 2-6 balls of 0.6-0.35 m.)
    """
    radius = _lerp(0.675, 0.4, d)
    count = int(np.floor(_lerp(2, 4, d) + 0.5))
    spacing = _lerp(0.6, 0.8, d)  # crest to crest, also from the deck's edge and to the landing's
    lateral = _lerp(0.0, 0.12, d)
    deck = 1.2
    boxes = [_platform(f"ball_deck_{c.index}", c.x, c.x + deck, c.y, c.z, DEFAULT_WIDTH)]
    waypoints = []
    x = c.x + deck + spacing / 2.0
    for i in range(count):
        y = c.y + rng.uniform(-lateral, lateral)
        boxes.append(Box(
            f"ball_{c.index}_{i}", (x, y, c.z - radius), (radius, radius, radius), shape="sphere",
            material=None, rgba=BALL_RGBA[i % len(BALL_RGBA)],
        ))
        waypoints.append((x, y, c.z))
        x += spacing
    landing_x = x - spacing / 2.0
    boxes.append(_platform(f"ball_land_{c.index}", landing_x, landing_x + EXIT_RUNOUT, c.y, c.z, DEFAULT_WIDTH))
    c.x = landing_x + EXIT_RUNOUT
    waypoints.append((c.x, c.y, c.z))
    return ModuleOutput(boxes, waypoints, exit_flat=EXIT_RUNOUT)


def _ceiling_slab(name: str, x0: float, z0: float, x1: float, z1: float, y: float, width: float,
                  thickness: float, **kw) -> Box:
    """A slab whose underside runs from (x0, z0) to (x1, z1): by default a roof (``ceiling``), like
    a vent's funnel or sloped duct roof, or with ``ceiling=False`` a wall standing on a ramp."""
    rad = np.arctan2(z1 - z0, x1 - x0)
    mid_x, mid_z = (x0 + x1) / 2.0, (z0 + z1) / 2.0
    kw.setdefault("ceiling", True)
    return Box(
        name,
        pos=(mid_x - thickness / 2.0 * np.sin(rad), y, mid_z + thickness / 2.0 * np.cos(rad)),
        size=(np.hypot(x1 - x0, z1 - z0) / 2.0, width / 2.0, thickness / 2.0),
        euler=(0.0, -np.degrees(rad), 0.0), **kw,
    )


AIR_VENT_CLEARANCE = 1.32
"""Height of the vent's roof above its floor, the same along the whole duct and at every level: a
duck-walk (the standing head top is 1.53 m). The level lengthens the duct instead. (Until
2026-10-18 it fell from 1.32 m, 1.2 m before, at ``d`` = 0 to 0.95 m at ``d`` = 1, a crawl.)
It is above ``TerminationCfg.crawl_ceiling_clearance`` (1.22 m), so the tunnel's rules apply
under it, not the crawl's."""
def _rounded_ceiling(names: tuple[str, str, str], a, k, b, y: float, width: float, thickness: float,
                     radius: float, segments: int = 6, **kw) -> tuple[list[Box], float]:
    """A roof whose underside runs from ``a`` to the corner ``k`` and on to ``b`` (x-z points),
    the corner rounded off by an arc of ``radius`` tangent to both, as ``segments`` slabs along
    its chords. ``names`` are the first stretch's, the arc's and the last stretch's. Returns the
    slabs and the x where the arc meets the last stretch."""
    a, k, b = (np.asarray(p, dtype=float) for p in (a, k, b))
    u1, u2 = (k - a) / np.linalg.norm(k - a), (b - k) / np.linalg.norm(b - k)
    turn = np.arccos(np.clip(u1 @ u2, -1.0, 1.0))
    reach = radius * np.tan(turn / 2.0)  # from the corner to each tangent point
    t1, t2 = k - reach * u1, k + reach * u2
    centre = t1 + radius * np.array([-u1[1], u1[0]])  # above the underside, into the roof
    start, stop = (np.arctan2(*(t - centre)[::-1]) for t in (t1, t2))
    arc = [centre + radius * np.array([np.cos(th), np.sin(th)]) for th in np.linspace(start, stop, segments + 1)]
    slabs = [_ceiling_slab(names[0], a[0], a[1], t1[0], t1[1], y, width, thickness, **kw)]
    slabs += [_ceiling_slab(f"{names[1]}_{i}", p[0], p[1], q[0], q[1], y, width, thickness, **kw)
              for i, (p, q) in enumerate(zip(arc[:-1], arc[1:]))]
    slabs.append(_ceiling_slab(names[2], t2[0], t2[1], b[0], b[1], y, width, thickness, **kw))
    return slabs, float(t2[0])


AIR_VENT_BEND_RADIUS = 1.2
"""Radius of the arc rounding the vent's roof where the inlet funnel meets the ramp's roof: a
smooth bend over the floor's change from flat to ramp, 0.3-0.45 m to either side of it, where
the two slabs met in a sharp edge pointing down at the robot."""
AIR_VENT_RAMP_ANGLE = 15.0
"""Degrees the duct's floor climbs at, from its inlet to its outlet: 0.67 m up over 2.5 m at
``d`` = 0 to 1.07 m over 4 m at ``d`` = 1, then dropped back down at the ledge. (Until
2026-10-18: 0.15-0.25 m over 1.5-3 m, 5-6 degrees.)"""
AIR_VENT_LENGTH = (2.5, 4.0)
"""The ramped duct's length at ``d`` = 0 and 1, metres."""
AIR_VENT_GLASS_RGBA = (0.75, 0.9, 1.0, 0.12)
"""The right-hand wall: see-through, so a side camera watches the crawl. It still collides."""


AIR_VENT_GRILLE_TRIGGER = 1.0
"""How near the outlet (metres, in the plane) the robot comes before its grille swings open."""
AIR_VENT_LEDGE = 2.5
"""Flat metres at the outlet's height before the drop back to the inlet's level: room to get up
off hands and knees (on all fours the robot is ~1 m from hands to knees, so 1 m, until
2026-10-18, put its hands at the drop with its knees still at the outlet), over the
``AirLiftActor``'s updraft."""
AIR_VENT_WIDTH = 0.88
"""The duct's width inside, from its inlet to its outlet and at every level: barely the robot's.
Standing with its arms out it is 0.78 m across (shoulders at +-0.17 m), running 0.56 m. (Until
2026-10-18 the duct filled the 2.4 m floor, then narrowed from 0.88 m to 0.8 m with ``d``.)"""
AIR_VENT_TOP = (0.0, 2.0)
"""Metres of flat duct at the top of the ramp, before the outlet, at ``d`` = 0 and 1: the level
lengthens the crawl without raising the drop at the ledge (a longer 15-degree ramp would)."""
AIR_VENT_LIFT_SHARE = (0.8, 0.5)
"""The updraft's strongest push as a share of the robot's weight at ``d`` = 0 and 1: most help at
the start, fading as the level rises, as the ledge's climbing assist does (the user, 2026-11-02;
0.5 to 0.8 until then), never enough to float it."""


def _frame_quat(across, out) -> tuple[float, float, float, float]:
    """(w, x, y, z) of the frame whose local x is ``across``, local z ``out`` (both unit and
    perpendicular) and local y their completion."""
    across, out = np.asarray(across, dtype=float), np.asarray(out, dtype=float)
    m = np.column_stack([across, np.cross(out, across), out])
    w = np.sqrt(max(0.0, 1.0 + np.trace(m))) / 2.0
    if w > 1e-6:
        return (w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w))
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(max(0.0, 1.0 + m[i, i] - m[j, j] - m[k, k]))
    q = np.zeros(4)
    q[1 + i] = r / 2.0
    q[0] = (m[k, j] - m[j, k]) / (2 * r)
    q[1 + j] = (m[j, i] + m[i, j]) / (2 * r)
    q[1 + k] = (m[k, i] + m[i, k]) / (2 * r)
    return tuple(q)


def _vent_cover(name: str, hinge, across, out, width: float, height: float) -> list[Box]:
    """A louvred grille cover swung open on its hinge: ``hinge`` is the hinge line's middle,
    ``across`` its direction and ``out`` the direction from it to the cover's free edge (unit,
    perpendicular). Decoration only."""
    deco = dict(material="DuctMetal", visual=True)
    hinge, across, out = (np.asarray(v, dtype=float) for v in (hinge, across, out))
    frame = _frame_quat(across, out)
    tilt = np.deg2rad(40.0)  # the louvres, turned about their length
    slat = _frame_quat(across, np.cos(tilt) * out - np.sin(tilt) * np.cross(out, across))
    bar = 0.04

    def at(u, v):
        return tuple(hinge + u * across + v * out)

    boxes = [
        Box(f"{name}_rail_{i}", at(0.0, v), (width / 2.0, bar / 2.0, bar), quat=frame, **deco)
        for i, v in enumerate((bar, height - bar))
    ] + [
        Box(f"{name}_stile_{i}", at(u, height / 2.0), (bar, bar / 2.0, height / 2.0), quat=frame, **deco)
        for i, u in enumerate((bar - width / 2.0, width / 2.0 - bar))
    ]
    slats = max(int(round(height / 0.13)), 3)
    for i in range(slats):
        v = 2.0 * bar + (i + 0.5) * (height - 4.0 * bar) / slats
        boxes.append(Box(f"{name}_slat_{i}", at(0.0, v), (width / 2.0 - 2.0 * bar, 0.005, 0.045),
                         quat=slat, **deco))
    for i, u in enumerate((-0.3 * width, 0.3 * width)):  # hinge knuckles
        boxes.append(segment(f"{name}_knuckle_{i}", at(u - 0.07, 0.0), at(u + 0.07, 0.0), 0.025,
                             shape="cylinder", material=None, rgba=(0.35, 0.36, 0.38, 1.0), visual=True))
    return boxes


def mod_air_vent(rng, d, c: Cursor) -> ModuleOutput:
    """A narrow duct to crawl up through on hands and knees, then stand up, step off and walk on.

    The duct is ``AIR_VENT_WIDTH`` inside, barely the robot's width, and opens in a wall across
    the floor, so the only way on is through it. A sloped roof funnels down from 1.45 m (a
    tunnel's height) to the vent's clearance over 1 m, rounding off (``AIR_VENT_BEND_RADIUS``)
    into the ramp's roof over the floor's change from flat to ramp. From there the floor ramps up
    ``AIR_VENT_RAMP_ANGLE`` over the duct's ``AIR_VENT_LENGTH``, then runs flat for ``AIR_VENT_TOP``
    (longer with the level) to the outlet, the roof following it at the
    same height above the floor, and the outlet opens in a plate across the duct's end. Outside,
    a ``AIR_VENT_LEDGE`` flat ledge at the outlet's height is room to stand up from the crawl
    (procedural_0.0.5 fell 0.3-1.5 m past tunnel roofs standing up from a crouch), then it drops
    the ramp's rise back to the inlet's level onto an ``EXIT_RUNOUT`` landing, so the module
    ends where it began. Its walls and the walls across the floor are not ``Box.scanned``: the
    scans read through them to the floor, so the narrow duct reads like open floor under a roof
    and the robot feels its way by contact (they read 1-1.7 m tall otherwise, far past anything
    the scan was trained on).

    It looks like a film's air duct: galvanised panels (``DuctMetal``) with a seam flange every
    ~0.6 m, door frames round the inlet and the outlet, the outlet's louvred grille cover, which
    swings up on its top hinge as the robot comes within ``AIR_VENT_GRILLE_TRIGGER`` of it
    (``GrilleActor``), a grate in the ledge for the updraft that lifts the robot off its knees
    (``AirLiftActor``), and glass right-hand walls in a metal frame for watching the
    crawl from the side. The cover, flanges, rims and frames are decoration; the glass collides
    like the metal does.
    """
    clearance = AIR_VENT_CLEARANCE
    length = _lerp(*AIR_VENT_LENGTH, d)
    rise = length * np.tan(np.deg2rad(AIR_VENT_RAMP_ANGLE))
    run_in, funnel_in, roof, mouth = 1.2, 1.0, 0.15, 1.45
    xa = c.x + run_in  # the inlet funnel starts
    xb = xa + funnel_in  # the inlet ends, the ramp and its roof start
    xc = xb + length  # the ramp ends
    xd = xc + _lerp(*AIR_VENT_TOP, d)  # the flat duct at the ramp's top ends, the duct opens
    # That flat duct is there (not near d = 0): sizes are written to 0.1 mm, so a few-micron duct
    # (a review draw near 0) wrote a zero-size box and MuJoCo refused the course mid-run (0.0.15).
    upper = xd - xc > 0.01
    ledge = xd + AIR_VENT_LEDGE  # the ledge's edge, where the floor drops back to the inlet's level
    end = ledge + EXIT_RUNOUT
    wall_t, plate_t = 0.12, 0.06
    metal = dict(material="DuctMetal")
    glass = dict(material=None, rgba=AIR_VENT_GLASS_RGBA)
    top = c.z + rise  # the outlet's floor
    angle = np.degrees(np.arctan2(rise, length))
    half = DEFAULT_WIDTH / 2.0
    width = AIR_VENT_WIDTH
    inner = width / 2.0
    outer = inner + wall_t  # the duct's outside, half across
    boxes = [
        _platform(f"vent_run_{c.index}", c.x, xb, c.y, c.z, DEFAULT_WIDTH),
        _slope(f"vent_ramp_{c.index}", xb, c.z, length, angle, c.y, DEFAULT_WIDTH),
        _platform(f"vent_exit_{c.index}", xd, ledge, c.y, top, DEFAULT_WIDTH, thickness=rise + PLATFORM_THICKNESS),
        _platform(f"vent_land_{c.index}", ledge, end, c.y, c.z, DEFAULT_WIDTH),
        # Over the inlet, between its walls, up to the wall across the floor's top.
        Box(f"vent_lintel_{c.index}", (xa - plate_t / 2.0, c.y, c.z + (mouth + 1.7) / 2.0),
            (plate_t / 2.0, outer, (1.7 - mouth) / 2.0), scanned=False, **metal),
    ]
    roofs, bend_end = _rounded_ceiling(
        (f"vent_in_{c.index}", f"vent_bend_{c.index}", f"vent_roof_{c.index}"),
        (xa, c.z + mouth), (xb, c.z + clearance), (xc, top + clearance), c.y, 2 * inner, roof,
        AIR_VENT_BEND_RADIUS, **metal,
    )
    boxes += roofs
    if upper:
        boxes += [
            _platform(f"vent_upper_{c.index}", xc, xd, c.y, top, DEFAULT_WIDTH, thickness=rise + PLATFORM_THICKNESS),
            _ceiling_slab(f"vent_upper_roof_{c.index}", xc, top + clearance, xd, top + clearance, c.y,
                          2 * inner, roof, **metal),
        ]
    for side, sign in (("l", 1), ("r", -1)):
        y = c.y + sign * (inner + wall_t / 2.0)
        look = metal if side == "l" else glass
        boxes.append(Box(  # along the funnel and the bend, as tall as its mouth and roof
            f"vent_cheek_{c.index}_{side}", ((xa + bend_end) / 2.0, y, c.z + (mouth + roof) / 2.0),
            ((bend_end - xa) / 2.0, wall_t / 2.0, (mouth + roof) / 2.0), scanned=False, **look,
        ))
        boxes.append(_ceiling_slab(  # along the ramp, flush with its roof's top
            f"vent_wall_{c.index}_{side}", xb, c.z, xc, top, y, wall_t, clearance + roof, ceiling=False,
            scanned=False, **look,
        ))
        if upper:
            boxes.append(Box(  # along the flat duct at the top
                f"vent_upper_wall_{c.index}_{side}", ((xc + xd) / 2.0, y, top + (clearance + roof) / 2.0),
                ((xd - xc) / 2.0, wall_t / 2.0, (clearance + roof) / 2.0), scanned=False, **look,
            ))
        across = c.y + sign * (outer + half) / 2.0  # from the duct's side out to the floor's edge
        boxes.append(Box(  # the wall the inlet opens in
            f"vent_face_{c.index}_{side}", (xa - plate_t / 2.0, across, c.z + 0.85),
            (plate_t / 2.0, (half - outer) / 2.0, 0.85), scanned=False, **metal,
        ))
        boxes.append(Box(  # the plate the outlet opens in
            f"vent_end_{c.index}_{side}", (xd - plate_t / 2.0, across, top + (clearance + roof) / 2.0 - 0.05),
            (plate_t / 2.0, (half - outer) / 2.0, (clearance + roof) / 2.0 + 0.05), scanned=False, **metal,
        ))

    deco = dict(material="DuctMetal", visual=True)
    glass_y = c.y - outer - 0.02
    for i, z in enumerate((0.0, clearance + roof)):  # the glass's frame, along its foot and its top
        boxes.append(segment(f"vent_glass_frame_{c.index}_{i}", (xa, glass_y, c.z + (z if i == 0 else mouth + roof)),
                             (bend_end, glass_y, c.z + (z if i == 0 else mouth + roof)), 0.04, shape="box", **deco))
        boxes.append(segment(f"vent_glass_frame_{c.index}_{i}_ramp", (xb, glass_y, c.z + z), (xc, glass_y, top + z),
                             0.04, shape="box", **deco))
        if upper:
            boxes.append(segment(f"vent_glass_frame_{c.index}_{i}_upper", (xc, glass_y, top + z),
                                 (xd, glass_y, top + z), 0.04, shape="box", **deco))
    seams = max(int(round((xd - bend_end) / 0.6)), 1)
    for i in range(seams + 1):  # a flange round the duct at every panel seam, past the bend
        x = bend_end + (xd - bend_end) * i / seams
        on_ramp = x < xc - 1e-9
        floor = c.z + rise * min(1.0, (x - xb) / length)  # the ramp's surface there, or the top's
        boxes.append(Box(f"vent_flange_{c.index}_{i}_top", (x, c.y, floor + clearance + roof + 0.02),
                         (0.03, outer + 0.04, 0.03), euler=(0.0, -angle if on_ramp else 0.0, 0.0), **deco))
        for side, sign in (("l", 1), ("r", -1)):
            boxes.append(Box(f"vent_flange_{c.index}_{i}_{side}",
                             (x, c.y + sign * (outer + 0.02), floor + (clearance + roof) / 2.0),
                             (0.03, 0.03, (clearance + roof) / 2.0 + 0.03), **deco))
    rim, depth = 0.07, 0.05  # half the frame's face width and depth
    for name, x, floor, height in (("in", xa - plate_t - depth, c.z, mouth), ("out", xd + depth, top, clearance)):
        for side, sign in (("l", 1), ("r", -1)):  # a door frame round each opening, flush with its edges
            boxes.append(Box(f"vent_rim_{c.index}_{name}_{side}", (x, c.y + sign * (inner + rim), floor + (height + 2 * rim) / 2.0),
                             (depth, rim, (height + 2 * rim) / 2.0), **deco))
        boxes.append(Box(f"vent_rim_{c.index}_{name}_top", (x, c.y, floor + height + rim),
                         (depth, inner + 2 * rim, rim), **deco))
    # The outlet's grille, closed at the start, swings up on its top hinge as the robot comes
    # within 1 m, to 10 degrees past upright: headroom to stand up right outside. The upward scan
    # sees it (an invisible ray-only panel, a ceiling to the ground scan, which reads through it),
    # so its foot, at the duct's height, reads as the vent's roof going on a little further.
    cover_width = width + 0.12
    hinge = (xd + 2 * depth + 0.03, c.y, top + clearance)
    grille = f"vent_grille_{c.index}"
    panel = Box(f"{grille}_ray", (0.0, 0.0, -clearance / 2.0), (0.01, cover_width / 2.0, clearance / 2.0),
                material=None, rgba=(0.0, 0.0, 0.0, 0.0), ceiling=True, contype=0, conaffinity=0)
    bodies = [TerrainBody(grille, hinge, [panel] + _vent_cover(
        f"vent_cover_{c.index}", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), cover_width, clearance,
    ), mocap=True)]
    # An updraft over the ledge, through a grate in its floor, helps the robot up off its knees.
    grate_x0, grate_x1, grate_half = xd + 0.15, ledge - 0.3, inner + 0.1
    actors = [GrilleActor((xa, end), grille, (xd, c.y), open_angle=170.0, trigger=AIR_VENT_GRILLE_TRIGGER),
              AirLiftActor((xd, ledge), top, share=_lerp(*AIR_VENT_LIFT_SHARE, d),
                           grate=(grate_x0, grate_x1, c.y, grate_half))]
    boxes.append(Box(f"vent_grate_{c.index}", ((grate_x0 + grate_x1) / 2.0, c.y, top + 0.005),
                     ((grate_x1 - grate_x0) / 2.0, grate_half, 0.005), material=None,
                     rgba=(0.12, 0.13, 0.15, 1.0), visual=True))
    for i, x in enumerate(np.arange(grate_x0 + 0.06, grate_x1 - 0.03, 0.09)):  # its bars, across the route
        boxes.append(Box(f"vent_grate_{c.index}_bar_{i}", (x, c.y, top + 0.012), (0.015, grate_half, 0.006),
                         **deco))
    waypoints = [(xa - 0.2, c.y, c.z), ((xb + xc) / 2.0, c.y, c.z + rise / 2.0), (xc, c.y, top)]
    if xd - xc > 0.3:
        waypoints.append((xd, c.y, top))  # the outlet, past the flat duct at the top
    waypoints.append((end, c.y, c.z))
    c.x = end
    return ModuleOutput(boxes, waypoints, bodies=bodies, actors=actors, exit_flat=EXIT_RUNOUT)


FALL_PAD_LENGTH = 2.5
"""Metres of the fall pad along the course (``mod_fall_pad``)."""
FALL_PAD_WIDTH = 6.0
"""Metres across: twice the start and finish pads', so a robot rolling about on it while getting
up does not roll off its side into the pit, which would end the episode sooner than getting up."""
FALL_PAD_SPOT = 1.0
"""Metres onto the pad where the robot lies (its ``GetUpActor``'s spot): its waypoint, the pad's end,
lies 1.5 m on, and the finish's 2 m further, onto the finish pad."""


def mod_fall_pad(rng, d, c: Cursor) -> ModuleOutput:
    """A flat pad the catastrophic-fall specialist starts on fallen (2026-12-02, the user): face
    down, on its side or back, sitting or kneeling, in a fall recorded from Procedural or the wall
    runs, or dropped limp (``climb_starts.GET_UP``), on its spot. Its one waypoint, at its end as
    every module's last is, counts only once the robot has stood up and stayed on its feet 1 s
    anywhere on it (``GetUpActor``), however far from the waypoint; then the course's finish, 3.5 m
    from the spot, as a walk-off back into running. ``d`` changes nothing yet (flat ground at every
    level)."""
    spot, end = c.x + FALL_PAD_SPOT, c.x + FALL_PAD_LENGTH
    box = _platform(f"fall_pad_{c.index}", c.x, end, c.y, c.z, FALL_PAD_WIDTH)
    actors = [GetUpActor(spot, c.y, c.z, waypoint_xs=(end,))]
    out = ModuleOutput([box], [(end, c.y, c.z)], actors=actors, exit_flat=end - spot)
    c.x = end
    return out


ROLL_RUN = 9.0
"""Metres of tower top before the recovery roll's edge (``mod_recovery_roll``): with the start pad's
3 m, 12 m to reach the take-off's 4.5 m/s (``climb_starts.ROLL_RUN_SPEED``). 2.5 m until 2026-12-10,
a walk-off at 2.5 m/s."""
ROLL_LANDING = 13.0
"""Metres past the edge the landing ends: the feet land ~6.0-7.4 m out (``climb_starts.
roll_landing_x``, more on a faster run) and the roll takes ~1.8 m more to standing, then a stride
or two."""
ROLL_WIDTH = 4.0
"""Metres across, the fall pad's idea: a roll that veers must not go off the side into the pit."""
ROLL_STOOD_LEAD = 2.0
"""Metres short of the landing's end of the roll's stood-up waypoint (``mod_recovery_roll``), the end
itself the next: aiming at the stood-up waypoint the robot sees the next one 2 m on, as
recovery_roll_0.0.17 saw RecoveryRoll's finish. With the end alone (until 2026-12-15) Procedural
showed the next module's end there, 20 m or more on and lower: the roll teacher overran the
run-up (up to 7.2 m/s) and sat after rolling, 0/10 through on roll-only courses at level 0; with
these two waypoints 10/10 (8/10 at level 1), and 10/10 on its own task."""
ROLL_TOWER_STEP = 3.0
"""Metres between the waypoints along the tower's top (``mod_recovery_roll``), the last at its edge,
at the tower's height (2026-12-16, the user): with the landing's waypoints the first, ~20 m ahead and
3-11 m down, the Procedural student's waypoint command read ~10 standard deviations out (its own
spread, all modules: 1.8 +- 1.1 m ahead, 1.0 +- 0.7 m down) and it fell over on the ROLL marking,
16/20 on roll-only courses (procedural_0.0.37). With these, noise-free, 0/20 fell there, 20/20 jumped
and 13/20 rolled; the roll teacher passed 10/10 and 9/10 (levels 0 and 1, 10/10 and 8/10 before).
A further waypoint on the landing at the touchdown made the student jump short into the pit (9/10)."""


def mod_recovery_roll(rng, d, c: Cursor) -> ModuleOutput:
    """A tower ``ROLL_DROP_RANGE`` m over its landing, drawn at random up to the level's highest (3 m
    at level 0, up to 3-11 m at level 1, ``climb_starts.roll_drop_draw``; 7-11 m by level alone until
    2026-12-12) and a pit ``ROLL_GAP_RANGE`` m long (3-5 m, ``roll_gap``) before the landing:
    the recovery-roll specialist runs off the tower's top, jumps the pit, lands on its feet and rolls
    (2026-12-10, the user; a 0.6-1.6 m drop straight onto the landing until then). Its
    ``RollActor`` at the edge places the roll's poses (``climb_starts.RECOVERY_ROLL``) from the
    take-off to standing on the landing. Its first waypoints run along the tower's top every
    ``ROLL_TOWER_STEP`` m to the edge, at its height; then ``ROLL_STOOD_LEAD`` short of the
    landing's end one counts only once the robot has rolled and stood up again (``RollActor.stood``),
    the last is the landing's end; short of the landing it falls into the pit
    (``fell_off_course``). Then the course goes on at the landing's height."""
    drop = roll_drop_draw(rng, d)  # the poses are laid out for these drops alone
    edge, landing_z = c.x + ROLL_RUN, c.z - drop
    near, end = edge + roll_gap(drop), edge + ROLL_LANDING
    # Slabs as thin as the start pad (PLATFORM_THICKNESS), the tower's top and the landing alike (the
    # user, 2026-12-13): until then the tower was solid down to 3 m under the landing, and the landing
    # a block 3 m deep.
    boxes = [_platform(f"roll_top_{c.index}", c.x, edge, c.y, c.z, DEFAULT_WIDTH),
             _platform(f"roll_landing_{c.index}", near, end, c.y, landing_z, ROLL_WIDTH)]
    stood_x = end - ROLL_STOOD_LEAD
    # The tower's waypoints are reached by distance; the actor's own (its stood rule) are the landing's.
    actors = [RollActor(edge, c.y, landing_z, drop, waypoint_xs=(stood_x, end), past=ROLL_LANDING)]
    tower = [(x, c.y, c.z) for x in np.arange(edge, c.x + 1e-6, -ROLL_TOWER_STEP)[::-1]]
    c.x, c.z = end, landing_z
    return ModuleOutput(boxes, [*tower, (stood_x, c.y, landing_z), (end, c.y, landing_z)], actors=actors,
                        exit_flat=end - near)


MODULES: dict[str, Callable[..., ModuleOutput]] = {
    "run": mod_run,
    "gap": mod_gap,
    "stepping_stones": mod_stepping_stones,
    "hurdle": mod_hurdle,
    "stairs_up": mod_stairs,
    "stairs_down": mod_stairs_down,
    "ramp": mod_ramp,
    "beam": mod_beam,
    "tunnel": mod_tunnel,
    "climb": mod_climb,
    "ledge": mod_ledge,
    "lateral_shift": mod_lateral_shift,
    "rubble": mod_rubble,
    "water_tank": mod_water_tank,
    "spinning_barrel": mod_spinning_barrel,
    "icy_slide": mod_icy_slide,
    "seesaw": mod_seesaw,
    "trampoline": mod_trampoline,
    "wind_turbine": mod_wind_turbine,
    "sliding_elevator": mod_sliding_elevator,
    "crumbling_bridge": mod_crumbling_bridge,
    "tilt_passage": mod_tilt_passage,
    "ball_balance": mod_ball_balance,
    "air_vent": mod_air_vent,
    "cat_leap": mod_cat_leap,
    "wall_run": mod_wall_run,
    "wall_run_double": mod_wall_run_double,
    "vertical_ramp": mod_vertical_ramp,
    "fall_pad": mod_fall_pad,
    "recovery_roll": mod_recovery_roll,
}

EXPERIMENTAL_SKILLS = ("trampoline", "wall_run", "wall_run_double", "vertical_ramp", "fall_pad", "recovery_roll")
"""Modules courses only get when asked for by name in ``skills``, not by default. The ledge was
one from 2026-10-28 (in Procedural's mix 2026-10-27 only, procedural_0.0.15) to 2026-11-10, while
the Climb task trained it alone; it is back in the default mix by distillation (tasks.parkour_cfg).
The cat leap likewise from 2026-11-12, while CatLeap trained it alone, to 2026-11-15. The wall run
from 2026-11-18, its poses made, its task not yet built. The vertical ramp from 2026-11-30. The fall
pad (2026-12-02) is the catastrophic-fall specialist's alone, no obstacle to run. The recovery roll
from 2026-12-04, while RecoveryRoll trains it alone."""
INTRODUCED_SKILLS = (
    "water_tank", "icy_slide", "spinning_barrel", "wind_turbine", "crumbling_bridge",
    "sliding_elevator", "seesaw", "tilt_passage", "ball_balance", "air_vent",
)
"""Experimental until 2026-10-17, now in the default mix (Procedural trains them at weight 0.3)."""
DEFAULT_SKILLS = tuple(name for name in MODULES if name not in EXPERIMENTAL_SKILLS)


def _review_level(rng: np.random.Generator, level: float, weights: np.ndarray | None = None) -> float:
    """An easier level than ``level`` to review: uniform below it, or with ``weights``, one per
    equal band of [0, 1] (``ParkourEnv._review_weights``), a band below it drawn by weight and
    then uniform inside it, short of the level."""
    if weights is None:
        return float(rng.uniform(0.0, level))
    width = 1.0 / len(weights)
    below = int(np.ceil(level / width - 1e-9))  # the bands that start under the level
    w = np.asarray(weights[:below], dtype=float)
    band = int(rng.choice(below, p=w / w.sum()))
    return float(rng.uniform(band * width, min((band + 1) * width, level)))


START_PAD = "start_pad"
"""The start pad's name in ``TerrainOutput.modules`` (index 0): not a module a course can draw."""


def make_parkour(
    rng: np.random.Generator,
    difficulty: float = 0.5,
    num_modules: int = 8,
    num_modules_growth: int = 0,
    skills: tuple[str, ...] = DEFAULT_SKILLS,
    skill_weights: dict[str, float] | None = None,
    start_pad_length: float = 3.0,
    pit_depth: float = 4.0,
    skill_difficulty: dict[str, float] | None = None,
    review_share: float = 0.0,
    review_shares: dict[str, float] | None = None,
    preview_share: float = 0.0,
    preview_range: float = 0.1,
    review_weights: dict[str, np.ndarray] | None = None,
    trailing_skills: dict[str, float] | None = None,
    skill_height_scale: dict[str, float] | None = None,
) -> TerrainSpec:
    """Sample a parkour course by chaining random skill modules: ``num_modules`` at difficulty 0,
    ``num_modules_growth`` more at difficulty 1, rounded to the nearest whole module.

    Every module is built at its skill's level in ``skill_difficulty`` (the per-skill
    curriculum), or at ``difficulty`` for a skill it leaves out, the same along the whole
    course. Courses used to ramp from 0.35 x ``difficulty`` at the start to ``difficulty`` at
    the end, so only the last module was at the stated level and hurdles above the curriculum's
    top height (0.35 m at d = 0.7) almost never appeared.

    For practice around the levels, ``review_share`` of the modules are built at a random easier
    level (uniform below the skill's), or a skill's own share in ``review_shares``, and
    ``preview_share`` up to ``preview_range`` above it;
    ``TerrainSpec.module_kinds`` records which, since only modules at the level count toward
    the skill's promotion, and ``module_levels`` each one's level. A skill in ``review_weights``
    draws its easier level by band instead (``_review_level``).

    ``skill_height_scale`` multiplies a skill's obstacle heights; by default every skill is 1.
    ``trailing_skills`` maps a skill to a level below which its modules go to the end of the
    course, after the rest, in the order drawn: a skill the robot cannot pass yet ends every
    course it is in, so drawn in place it cut the practice of every module after it (a ledge at
    a third of the modules left ~1.9 of a course's other ~5.3 modules tried). Courses without
    one are drawn and built exactly as before.
    """
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    skill_difficulty = skill_difficulty or {}
    num_modules += int(np.floor(num_modules_growth * difficulty + 0.5))
    unknown = set(skills) - set(MODULES)
    if unknown:
        raise KeyError(f"unknown parkour skills {sorted(unknown)}; available: {sorted(MODULES)}")
    skill_height_scale = skill_height_scale or {}
    invalid_scales = {
        skill: scale for skill, scale in skill_height_scale.items()
        if skill not in ("hurdle", "climb") or not np.isfinite(scale) or scale <= 0.0
    }
    if invalid_scales:
        raise ValueError(f"invalid skill height scales {invalid_scales}; only positive hurdle/climb scales are supported")

    probs = None
    if skill_weights:
        weights = np.array([max(skill_weights.get(s, 0.0), 0.0) for s in skills], dtype=float)
        if weights.sum() > 0:
            probs = weights / weights.sum()

    cursor = Cursor()
    boxes = [
        _platform("start_pad", -1.5, start_pad_length, 0.0, 0.0, 3.0, rgba=(0.4, 0.5, 0.6, 1.0)),
    ]
    cursor.x = start_pad_length
    waypoints: list[tuple[float, float, float]] = [(start_pad_length, 0.0, 0.0)]
    boosts: list[float] = [0.0]
    exit_flats: list[float] = [start_pad_length]  # the start pad, flat from the spawn point
    on_top: list[bool] = [False]
    on_wall: list[bool] = [False]
    wall_faces: list[float] = [np.nan]
    wall_drops: list[float] = [0.0]
    wall_ends: list[float] = [np.inf]
    starts: list[tuple[int, tuple[float, float, float]]] = []
    owners: list[int] = [0]  # the start pad's
    kinds: list[str] = ["pad"]
    levels: list[float] = [0.0]
    water: list[WaterVolume] = []
    bodies: list[TerrainBody] = []
    actors: list = []
    module_names: list[str] = [START_PAD]

    trailing_skills = trailing_skills or {}
    deferred: list[tuple[str, float, str]] = []

    def place(name: str, local_d: float, kind: str) -> None:
        cursor.index = len(module_names) - 1
        cursor.height_scale = skill_height_scale.get(name, 1.0)
        kinds.append(kind)
        levels.append(local_d)
        boxes.extend(module_label(name, cursor, len(module_names)))
        out = MODULES[name](rng, local_d, cursor)
        boxes.extend(out.boxes)
        waypoints.extend(out.waypoints)
        boosts.extend([out.speed_boost] * len(out.waypoints))
        exit_flats.extend([0.0] * (len(out.waypoints) - 1) + [out.exit_flat])
        starts.extend((len(waypoints) - len(out.waypoints) + i, xyz) for i, xyz in out.starts)
        on_top.extend(i in out.on_top for i in range(len(out.waypoints)))
        on_wall.extend(i in out.on_wall for i in range(len(out.waypoints)))
        rules = [out.wall_rules.get(i, (np.nan, 0.0, np.inf)) for i in range(len(out.waypoints))]
        wall_faces.extend(rule[0] for rule in rules)
        wall_drops.extend(rule[1] for rule in rules)
        wall_ends.extend(rule[2] for rule in rules)
        owners.extend([len(module_names)] * len(out.waypoints))
        water.extend(out.water)
        bodies.extend(out.bodies)
        actors.extend(out.actors)
        module_names.append(name)

    for _ in range(num_modules):
        name = str(rng.choice(skills, p=probs))
        local_d = float(np.clip(skill_difficulty.get(name, difficulty), 0.0, 1.0))
        kind = "level"
        share = (review_shares or {}).get(name, review_share)
        if share or preview_share:  # no draw otherwise, so such courses stay as they were
            draw = rng.random()
            if draw < share and local_d > 0.0:
                local_d, kind = _review_level(rng, local_d, (review_weights or {}).get(name)), "review"
            elif share <= draw < share + preview_share and local_d < 1.0:
                local_d, kind = float(min(1.0, local_d + rng.uniform(0.0, preview_range))), "preview"
        if skill_difficulty.get(name, difficulty) < trailing_skills.get(name, -1.0):
            deferred.append((name, local_d, kind))  # built last, after the modules it would end
        else:
            place(name, local_d, kind)
    for name, local_d, kind in deferred:
        place(name, local_d, kind)

    boxes.append(
        _platform("finish_pad", cursor.x, cursor.x + 2.5, cursor.y, cursor.z, 3.0, material="grid")
    )
    waypoints.append((cursor.x + 2.0, cursor.y, cursor.z))
    boosts.append(0.0)
    exit_flats.append(0.0)
    on_top.append(False)  # the finish has its own standing check
    on_wall.append(False)
    wall_faces.append(np.nan)
    wall_drops.append(0.0)
    wall_ends.append(np.inf)
    owners.append(-1)  # the finish pad's

    return TerrainSpec(
        name="parkour",
        boxes=boxes,
        water=water,
        bodies=bodies,
        actors=actors,
        waypoints=np.asarray(waypoints, dtype=np.float64),
        waypoint_speed_boost=np.asarray(boosts, dtype=np.float64),
        waypoint_exit_flat=np.asarray(exit_flats, dtype=np.float64),
        waypoint_modules=np.asarray(owners, dtype=np.int64),
        waypoint_on_top=np.asarray(on_top, dtype=bool),
        waypoint_on_wall=np.asarray(on_wall, dtype=bool),
        waypoint_wall_face=np.asarray(wall_faces, dtype=np.float64),
        waypoint_wall_drop=np.asarray(wall_drops, dtype=np.float64),
        waypoint_wall_end=np.asarray(wall_ends, dtype=np.float64),
        practice_starts=starts,
        spawn_pos=(0.0, 0.0, 0.0),
        add_ground_plane=True,
        # pit_depth below the course's lowest point, not its start: stairs down, gap drops and
        # slides add up, and with the ground fixed at -pit_depth 12% of full-difficulty courses
        # went below -2 m and 0.8% into the ground (to -5.7 m), where a robot falling short could
        # land and walk on, too shallow for fell_off_course (1 m under the lowest waypoint).
        ground_plane_z=float(np.min(np.asarray(waypoints, dtype=np.float64)[:, 2])) - pit_depth,
        resolve_waypoint_z=False,
        difficulty=difficulty,
        modules=module_names,
        module_kinds=kinds,
        module_levels=levels,
        course_length=cursor.x + 2.5,
    )
