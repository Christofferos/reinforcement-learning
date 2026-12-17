"""The wall run (2026-11-18): its module (``terrain.parkour.mod_wall_run``), its stage poses
(``climb_starts.WALL_RUN_STAGES``), made on the G1 from the concept sketches in
results/wall_run_poses/, and the WallRun task that trains it (2026-11-19)."""

from __future__ import annotations

import sys
from pathlib import Path

from dataclasses import replace

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.climb_starts import WALL_RUN, WALL_RUN_LINE, WALL_RUN_POSE_PIT, WALL_RUN_STAGES  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain import parkour  # noqa: E402
from g1_parkour.terrain.parkour import (DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, WALL_RUN_FACE,  # noqa: E402
                                        WALL_RUN_GAP, WALL_RUN_HEIGHT, Cursor, mod_wall_run)

POSE_D = 0.4667  # make_climb_keyframes.WALL_RUN_POSE_D: a 1.2 m pit


@pytest.fixture
def wall_side(monkeypatch):
    """Pins the wall's side (``parkour.WALL_RUN_SIDE``) for one test: 1 left, -1 right."""
    def pin(side: int) -> int:
        monkeypatch.setattr(parkour, "WALL_RUN_SIDE", side)
        return side
    return pin


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("d, gap", [(0.0, 1.2), (1.0, 2.0)])
def test_the_wall_runs_beside_a_pit_from_1_2_metres_to_two(d, gap, side, wall_side):
    assert WALL_RUN_GAP == (1.2, 2.0)
    wall_side(side)
    out = mod_wall_run(np.random.default_rng(0), d, Cursor())
    boxes = {box.name.rsplit("_", 1)[0]: box for box in out.boxes}
    run, land, wall = boxes["wall_run_run"], boxes["wall_run_land"], boxes["wall_run_wall"]
    edge, far = run.pos[0] + run.size[0], land.pos[0] - land.size[0]
    assert far - edge == pytest.approx(gap)
    # along the whole pit, 1.5 m on before it and 1 m past it
    assert wall.pos[0] - wall.size[0] == pytest.approx(edge - 1.5) and wall.pos[0] + wall.size[0] == pytest.approx(far + 1.0)
    assert wall.pos[1] - side * wall.size[1] == pytest.approx(side * WALL_RUN_FACE)  # its face, beside the centre line
    assert 2.0 * wall.size[1] == pytest.approx(0.4)  # 0.4 m thick: the scan from the run-up's waypoint still reads wall
    assert wall.pos[2] + wall.size[2] == pytest.approx(WALL_RUN_HEIGHT)
    near, on_wall, landing, end = out.waypoints
    assert near[0] < edge and edge < on_wall[0] < far and landing[0] == pytest.approx(far + 0.8)
    assert end[0] == pytest.approx(land.pos[0] + land.size[0])  # the module's end
    assert side * near[1] > 0.0 and side * on_wall[1] > 0.0 and landing[1] == 0.0  # on the wall's side
    # on the run-up's line, then nearly on the face: it points the run-up into the wall
    assert side * (side * WALL_RUN_FACE - near[1]) == pytest.approx(WALL_RUN_LINE)
    assert side * (side * WALL_RUN_FACE - on_wall[1]) == pytest.approx(0.1)
    assert out.on_wall == (1,) and on_wall[2] == pytest.approx(0.9)  # high, up the wall; a foot on the face
    assert out.actors[0].mirror == (side < 0)  # its poses, made on the left, mirrored on the right


def test_the_wall_is_on_either_side_at_random():
    sides = {np.sign(mod_wall_run(np.random.default_rng(seed), 0.5, Cursor()).waypoints[0][1]) for seed in range(20)}
    assert sides == {1.0, -1.0}


def test_the_wall_run_trains_in_its_own_task_not_in_procedurals_mix():
    assert "wall_run" in EXPERIMENTAL_SKILLS and "wall_run" not in DEFAULT_SKILLS
    cfg = tasks.TASKS["WallRun"]()
    assert cfg.terrain.params["skills"] == ("wall_run",) and cfg.terrain.params["num_modules"] == 1
    assert cfg.events.stage_sets == ("wall_run",) and cfg.skill_speed_factor["wall_run"] * cfg.base_speed == 3.0


def _pose_env() -> ParkourEnv:
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("wall_run",), "skill_weights": {"wall_run": 1.0},
                          "num_modules": 1, "num_modules_growth": 0, "trailing_skills": {}}
    cfg.terrain.curriculum = False
    cfg.terrain.skill_difficulty = {"wall_run": POSE_D}
    cfg.events = type(cfg.events)(reset_noise_scale=0.0)
    env = ParkourEnv(cfg)
    env.reset(seed=0)
    return env


def _touching(env: ParkourEnv) -> set[tuple[str, str]]:
    """(robot geom, terrain geom) pairs in contact."""
    m, d = env.model, env.data
    pairs = set()
    for c in d.contact[:d.ncon]:
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in (c.geom1, c.geom2)]
        robot = [m.body_rootid[m.geom_bodyid[g]] == env._root_body_id for g in (c.geom1, c.geom2)]
        if robot[0] != robot[1]:
            pairs.add((names[0], names[1]) if robot[0] else (names[1], names[0]))
    return pairs


@pytest.mark.parametrize("stage, contacts", [
    ("wall_last_stride", {("right_foot", "wall_run_run")}),
    ("wall_takeoff", {("right_foot", "wall_run_run")}),
    ("wall_plant", {("left_foot", "wall_run_wall"), ("left_hand", "wall_run_wall")}),
    ("wall_stride", {("right_foot", "wall_run_wall"), ("left_hand", "wall_run_wall")}),
    ("wall_cross", {("left_foot", "wall_run_wall"), ("left_hand", "wall_run_wall")}),
    ("wall_push", set()),
    ("wall_land", {("right_foot", "wall_run_land")}),
])
def test_each_wall_run_pose_meets_the_wall_and_floor_where_its_sketch_does(stage, contacts, wall_side):
    """Placed on its 1.2 m pit, its wall on the left as made, each pose touches what it was made to
    (the plant's and the stride's foot and hand on the face, the take-off's and landing's foot on
    a platform), sunk into nothing, and moves at the run-up's ~3 m/s: the last stride, the policy's
    own touchdown (``StageSet.own_speed``), at the 2.6 m/s of a 3 m/s run's touchdown."""
    wall_side(1)
    env = _pose_env()
    try:
        boxes = {box.name.rsplit("_", 1)[0]: box for box in env.terrain.boxes if box.name.startswith("wall_run_")}
        run, wall = boxes["wall_run_run"], boxes["wall_run_wall"]
        origin = np.array([run.pos[0] + run.size[0], wall.pos[1] - wall.size[1], run.pos[2] + run.size[2]])
        state = WALL_RUN_STAGES[stage][0]
        d = env.data
        d.qpos[0:3] = origin + state.offset
        d.qpos[3:7] = state.qpos[:4]
        d.qpos[env._robot_qpos_adr] = state.qpos[4:]
        mujoco.mj_forward(env.model, d)
        touching = {(geom, terrain.rsplit("_", 1)[0]) for geom, terrain in _touching(env)}
        assert contacts <= touching, touching
        assert min([c.dist for c in d.contact[:d.ncon]] or [0.0]) > -0.005  # nothing sunk in
        assert (2.5 if stage == "wall_last_stride" else 2.7) <= state.qvel[0] <= 3.1
    finally:
        env.close()


def test_the_walls_art_is_drawn_only_when_rendering():
    """The brick and graffiti (scripts/make_wall_art.py) are decoration: a training scene leaves
    out their geoms and never loads their textures; a rendered one has both."""
    def scene(render_mode):
        cfg = tasks.parkour_cfg()
        cfg.terrain.params = {**cfg.terrain.params, "skills": ("wall_run",), "skill_weights": {"wall_run": 1.0},
                              "num_modules": 1, "num_modules_growth": 0, "trailing_skills": {}}
        env = ParkourEnv(cfg, render_mode=render_mode, width=64, height=48)
        env.reset(seed=0)
        names = {env.model.geom(i).name.rsplit("_", 1)[0] for i in range(env.model.ngeom)}
        textures = {env.model.texture(i).name for i in range(env.model.ntex)}
        env.close()
        return names, textures

    art = {"WallBrickTex", "WallGraffitiTex", "WallGraffitiRightTex"}
    names, textures = scene(None)
    assert "wall_run_wall" in names and not {"wall_run_brick", "wall_run_art"} & names
    assert not art & textures
    names, textures = scene("rgb_array")
    assert {"wall_run_brick", "wall_run_art"} <= names and art <= textures


@pytest.mark.parametrize("side", [1, -1])
def test_brick_covers_every_side_of_the_wall(side, wall_side):
    """Brick on the face, the back, both ends and the top, each plane 2 mm off the wall, facing out
    with its texture upright (x along the face, y up) so the courses lie level."""
    import mujoco
    wall_side(side)
    out = mod_wall_run(np.random.default_rng(0), 0.5, Cursor())
    wall = next(box for box in out.boxes if box.name.startswith("wall_run_wall"))
    bricks = {box.name.rsplit("_", 1)[0]: box for box in out.boxes if box.name.startswith("wall_run_brick")}
    assert set(bricks) == {"wall_run_brick", "wall_run_brick_back", "wall_run_brick_near", "wall_run_brick_far",
                           "wall_run_brick_top"}
    centre, half = np.array(wall.pos), np.array(wall.size)
    for name, normal in [("wall_run_brick", (0, -side, 0)), ("wall_run_brick_back", (0, side, 0)),
                         ("wall_run_brick_near", (-1, 0, 0)), ("wall_run_brick_far", (1, 0, 0)),
                         ("wall_run_brick_top", (0, 0, 1))]:
        plane, normal = bricks[name], np.array(normal, dtype=float)
        mat = np.eye(3)
        if plane.quat is not None:
            flat = np.zeros(9)
            mujoco.mju_quat2Mat(flat, np.array(plane.quat))
            mat = flat.reshape(3, 3)
        assert mat[:, 2] == pytest.approx(normal, abs=1e-6), name  # faces out
        if normal[2] == 0.0:
            assert mat[:, 1] == pytest.approx((0, 0, 1), abs=1e-6), name  # texture upright
        # on the wall's side, 2 mm out, covering it
        assert np.dot(np.array(plane.pos) - centre, normal) == pytest.approx(np.dot(half, np.abs(normal)) + 0.002)
        # its x and y spans the wall's extents along the world axes they lie on
        for k in range(2):
            axis = int(np.argmax(abs(mat[:, k])))
            assert plane.size[k] == pytest.approx(half[axis]), name


def _wall_run_env(d: float) -> ParkourEnv:
    cfg = tasks.TASKS["WallRun"]()
    cfg.terrain.curriculum = False
    cfg.terrain.skill_difficulty = {"wall_run": d}
    cfg.events = type(cfg.events)(**{**cfg.events.__dict__, "reset_noise_scale": 0.0})
    return ParkourEnv(cfg)


def _pit(env: ParkourEnv) -> tuple[float, float, float, int]:
    """The run-up's edge, the landing's near edge, the wall's face and its side (1 left, -1 right)."""
    boxes = {box.name.rsplit("_", 1)[0]: box for box in env.terrain.boxes if box.name.startswith("wall_run_")}
    run, land, wall = boxes["wall_run_run"], boxes["wall_run_land"], boxes["wall_run_wall"]
    side = 1 if wall.pos[1] > run.pos[1] else -1
    return run.pos[0] + run.size[0], land.pos[0] - land.size[0], wall.pos[1] - side * wall.size[1], side


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("d", [0.0, 1.0])
def test_wall_run_starts_spread_over_the_pit_and_aim_at_the_next_waypoint(d, side, wall_side):
    """Made on a 1.2 m pit, each pose is placed on this one (``StageSet.fit_to_pit``): the take-off
    as made, the wall steps spread with the pit, the push and landing as far past it as made. Each
    starts on the wall's own side (made on the left, mirrored on the right), the wall steps' foot on
    the face, aimed at the first of the module's waypoints ahead of it. A stage started along a
    recorded move (the last stride) at its drawn state's place, as recorded."""
    wall_side(side)
    env = _wall_run_env(d)
    try:
        for stage in WALL_RUN.order:
            env.reset(seed=0, options={"climb_stage": stage})
            edge, far, face, placed = _pit(env)
            assert placed == side
            made = WALL_RUN_STAGES[stage][0].offset
            if env._start_motion is not None:  # a recorded move's state, placed as recorded
                key, index = env._start_motion
                made = env._motion_states(*key)[index].offset
            x = env.data.qpos[0] - edge
            if stage in WALL_RUN.stretched:
                assert x == pytest.approx(made[0] * (far - edge) / WALL_RUN_POSE_PIT, abs=1e-6)
            elif stage in WALL_RUN.beyond:
                assert x - (far - edge) == pytest.approx(made[0] - WALL_RUN_POSE_PIT, abs=1e-6)
            else:
                assert x == pytest.approx(made[0], abs=1e-6)
            assert env.data.qpos[1] - face == pytest.approx(side * made[1], abs=1e-6)  # on the course's side
            assert env._waypoints[env._target_index][0] > env.data.qpos[0]  # the next one ahead
            assert env._waypoints[env._target_index - 1][0] < env.data.qpos[0]
            if stage in ("wall_plant", "wall_stride", "wall_cross"):
                assert env._foot_on_wall()
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_the_wall_run_pose_score_counts_the_distance_from_the_wall(side, wall_side):
    """``stage_pose`` scores the wall run's poses from the wall's face (``StageSet.lateral``): the
    plant, started on it, is 0 m from its pose; moved 0.3 m away from the wall, 0.3 m (every point
    moved alike); toward the wall instead, as far. Other stage sets score from the robot's own line,
    where a sideways move changes nothing."""
    wall_side(side)
    env = _wall_run_env(0.5)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_plant"})
        actor = env._staged_for(env._target_index)
        plant = env._pose_order.index("wall_plant")
        assert env._pose_distances(actor)[plant] == pytest.approx(0.0, abs=1e-6)
        for away in (0.3, -0.3):
            env.data.qpos[1] -= side * away
            mujoco.mj_forward(env.model, env.data)
            assert env._pose_distances(actor)[plant] == pytest.approx(0.3, abs=1e-6)
            env.data.qpos[1] += side * away
    finally:
        env.close()


def test_the_wall_waypoint_counts_only_with_a_foot_on_the_wall(wall_side):
    """Within the waypoint's radius but clear of the wall, the on-the-wall waypoint is not reached;
    from the plant, a foot on the face, it is, however far from it (the user, 2026-11-20: its place
    only steers the run-up)."""
    wall_side(1)
    env = _wall_run_env(0.0)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_takeoff"})
        assert env._on_wall_target()
        index = env._target_index
        target = env._waypoints[index]
        env.data.qpos[0:3] = (target[0], target[1] - 0.4, env._waypoints[index - 1][2] + 1.5)  # beside it, nothing touching
        mujoco.mj_forward(env.model, env.data)
        assert env._distance_to_target() < env.cfg.waypoint_radius and not env._foot_on_wall()
        assert not env._advance_waypoint() and env._target_index == index
        env.reset(seed=0, options={"climb_stage": "wall_plant"})
        env._waypoints[env._target_index, 0] += 1.5  # far past the plant
        assert env._distance_to_target() > env.cfg.waypoint_radius
        assert env._on_wall_target() and env._foot_on_wall() and env._advance_waypoint()
    finally:
        env.close()


def test_the_foot_rule_counts_from_the_take_off_platform(wall_side):
    """A foot on the face counts 0.40 m over the take-off platform (the waypoint before the wall's),
    not over the wall waypoint, 0.9 m up: the plant's foot, 0.46 m up, counts."""
    wall_side(1)
    env = _wall_run_env(0.5)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_plant"})
        index = env._target_index
        assert env._on_wall_target() and env._waypoints[index][2] - env._waypoints[index - 1][2] == pytest.approx(0.9)
        assert env.WALL_FOOT_OVER == 0.40 and env._foot_on_wall()
    finally:
        env.close()


def test_the_wall_poses_run_into_the_wall_then_out():
    """The user (2026-11-19): a wall run needs momentum into the wall, up and forward. Into the
    wall (+y on the left wall the poses are made on) falls from the take-off to the cross, and the
    push turns it outward; every wall pose but the landing rises. The last stride heads in, slower
    than the take-off, sinking onto the take-off foot."""
    into = [WALL_RUN_STAGES[stage][0].qvel[1] for stage in ("wall_takeoff", "wall_plant", "wall_stride", "wall_cross")]
    assert into[0] >= 1.0 and all(a > b > 0.0 for a, b in zip(into, into[1:]))
    stride = WALL_RUN_STAGES["wall_last_stride"][0].qvel
    assert 0.0 < stride[1] < into[0] and stride[2] < 0.0
    assert WALL_RUN_STAGES["wall_push"][0].qvel[1] < 0.0 and WALL_RUN_STAGES["wall_land"][0].qvel[1] < 0.0
    assert all(WALL_RUN_STAGES[stage][0].qvel[2] > 0.0 for stage in WALL_RUN.order
               if stage not in ("wall_last_stride", "wall_land"))


@pytest.mark.parametrize("side", [1, -1])
def test_wall_starts_move_into_the_wall_at_the_runs_speed(side, wall_side):
    """Each wall stage starts forward at the run's speed and into the wall on its side (mirrored on
    a right wall), within the start's velocity noise; one started along a recorded move (the last
    stride) at its drawn state's own speeds, unnoised."""
    wall_side(side)
    env = _wall_run_env(0.5)
    try:
        noise = env.cfg.events.stage_velocity_noise
        for stage in ("wall_last_stride", "wall_takeoff", "wall_plant", "wall_stride", "wall_push"):
            env.reset(seed=0, options={"climb_stage": stage})
            made = WALL_RUN_STAGES[stage][0].qvel
            if env._start_motion is not None:  # a recorded state's own speeds
                key, index = env._start_motion
                own = env._motion_states(*key)[index].qvel
                assert env.data.qvel[0] == pytest.approx(own[0], abs=1e-6)
                assert side * env.data.qvel[1] == pytest.approx(own[1], abs=1e-6)
                continue
            rung = WALL_RUN.speed_ladder[stage][env._start_motion[1]] if stage in WALL_RUN.speed_ladder else 1.0
            assert env.data.qvel[0] == pytest.approx(env._module_speed("wall_run"), abs=noise + 1e-6)
            assert side * env.data.qvel[1] == pytest.approx(made[1] * rung, abs=noise + 1e-6)
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_the_run_up_starts_before_the_last_stride_on_its_line(side, wall_side):
    """The run-up start (``wall_run_up``, the bridge from running to the take-off) on its stretch:
    mid-stride, a foot on the floor, 1.1-3 m before the pit, before the last stride's place, on the
    run-up's line off the face on the run's side (``WALL_RUN_LINE``), at the run's speed, aimed at
    the take-off's waypoint, and scored from the last stride on."""
    wall_side(side)
    env = _wall_run_env(0.5)
    env.cfg.events = replace(env.cfg.events, stage_motion_share=0.0)  # on its stretch, not its recorded move
    try:
        assert WALL_RUN.path("wall_run_up")[:3] == ("wall_run_up", "wall_last_stride", "wall_takeoff")
        assert "wall_run_up" in WALL_RUN.start_stages({}) and "wall_run_up" not in WALL_RUN.target_only
        xs = []
        for seed in range(6):
            env.reset(seed=seed, options={"climb_stage": "wall_run_up"})
            edge, far, face, placed = _pit(env)
            x = env.data.qpos[0] - edge
            xs.append(x)
            assert -3.0 <= x <= -1.1 < WALL_RUN_STAGES["wall_last_stride"][0].offset[0] - 0.3
            assert side * (face - env.data.qpos[1]) == pytest.approx(WALL_RUN_LINE, abs=1e-6)
            feet = [env.data.geom_xpos[g, 2] - env.model.geom_rbound[g] for gs in env._foot_geom_ids for g in gs]
            assert min(feet) == pytest.approx(env._waypoints[env._target_index][2] + env.PLANT_CLEARANCE, abs=0.01)
            assert env.data.qvel[0] == pytest.approx(env._module_speed("wall_run"), abs=0.2 + 1e-6)
            assert env._waypoints[env._target_index][0] < edge and not env._on_wall_target()  # the take-off's
        assert max(xs) - min(xs) > 0.2  # drawn, not one place
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_the_scan_sees_the_wall_once_the_take_off_turns_to_it(side, wall_side):
    """On the run-up's line (0.45 m off from 2026-11-20) the height scan's outer column (0.4 m to the
    side) misses the face, but turned toward the wall as the take-off is, its forward rays on the
    wall's side read the wall (as made: not turned back by its start's jitter)."""
    wall_side(side)
    env = _wall_run_env(0.0)
    env._stage_sets["wall_run"] = replace(WALL_RUN, jitter={})
    try:
        env.reset(seed=0, options={"climb_stage": "wall_takeoff"})
        scan = env._height_scan_obs().reshape(env.cfg.observation.scan_shape)  # (x, y), y right to left
        wall_side_column = scan[:, -1] if side > 0 else scan[:, 0]
        assert wall_side_column[-1] > 1.0  # the furthest ray on the wall's side: the wall
        assert scan[0, scan.shape[1] // 2] < 1.0  # under the body: the platform
    finally:
        env.close()


def test_a_kick_at_the_wall_before_the_pit_does_not_count(wall_side):
    """A foot on the face before the pit's start (a kick from the run-up) does not reach the wall
    waypoint: wall_run_0.0.2 dove off the edge, brushing the wall 0.25 m before it, and was paid.
    The plant's foot, over the pit, counts."""
    wall_side(1)
    env = _wall_run_env(0.0)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_plant"})
        edge, far, face, side = _pit(env)
        assert env._foot_on_wall()
        front = max(env.data.geom_xpos[g, 0] for gs in env._foot_geom_ids for g in gs)
        env.data.qpos[0] -= front - (edge - 0.25)  # the same pose, its front foot 0.25 m before the edge
        mujoco.mj_forward(env.model, env.data)
        feet = [env.data.geom_xpos[g, 0] for gs in env._foot_geom_ids for g in gs]
        assert max(feet) < edge
        touching = [c for c in env.data.contact[: env.data.ncon] if abs(float(c.frame[2])) <= env.FACE_NORMAL_Z]
        assert touching and not env._foot_on_wall()  # still on the face, but before the pit
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_the_take_off_starts_given_its_full_push(side, wall_side):
    """The take-off starts given its pose's own speed into the wall and up, its forward speed the
    run's (2026-11-23): its speed ladder, lowering that push, was retired once the plant needed a
    jump (``ParkourEnv.WALL_ROOT_OVER``), its straight stance leg left none to make. The last
    stride's ladder ends at it instead."""
    wall_side(side)
    env = _wall_run_env(0.5)
    env.cfg.events = replace(env.cfg.events, stage_velocity_noise=0.0)
    own = WALL_RUN_STAGES["wall_takeoff"][0].qvel
    try:
        assert "wall_takeoff" not in WALL_RUN.laddered
        for seed in range(4):
            env.reset(seed=seed, options={"climb_stage": "wall_takeoff"})
            _, _, _, placed = _pit(env)
            assert env.data.qvel[0] == pytest.approx(env._module_speed("wall_run"), abs=1e-6)
            assert placed * env.data.qvel[1] == pytest.approx(own[1], abs=1e-6)  # into the wall
            assert env.data.qvel[2] == pytest.approx(own[2], abs=1e-6)
    finally:
        env.close()


def test_the_wall_run_focuses_on_the_take_off_and_the_run_into_it():
    """The wall run's starts focus (``WALL_RUN.focus``, 2026-11-21) on the stages not yet learnt:
    the plant (since 2026-11-26, for the policy's own plants), the take-off, the last stride and
    the run-up get ``focus_share`` of them (0.9 since 2026-11-26), the frontier walking the plant,
    the take-off and the last stride (the run-up is an entry, never the frontier); the wall stages,
    passing, keep the rest."""
    from g1_parkour.climb_starts import ClimbStages
    assert WALL_RUN.focus_share == 0.9
    draws = ClimbStages(WALL_RUN.start_stages({}), entries=WALL_RUN.entries, focus=WALL_RUN.focus,
                        focus_share=WALL_RUN.focus_share)
    rng = np.random.default_rng(0)
    counts = {}
    for _ in range(4000):
        stage = draws.sample(rng)
        counts[stage] = counts.get(stage, 0) + 1
    focused = sum(counts.get(stage, 0) for stage in WALL_RUN.focus) / 4000
    assert focused == pytest.approx(0.9, abs=0.03)
    assert draws.frontier == "wall_plant"
    assert counts["wall_last_stride"] / 4000 == pytest.approx(0.9 / 6, abs=0.03)
    for stage in ("wall_plant", "wall_takeoff"):
        for _ in range(20):
            draws.record(stage, True)
    assert draws.frontier == "wall_last_stride"


def _kept(env: ParkourEnv) -> int:
    return sum(len(starts) for starts in env._arrival_starts.values())


def _arrival_env(stage: str) -> ParkourEnv:
    """A WallRun env started from ``stage``'s pose itself (no recorded move), training (so arrivals
    are kept), its kept arrivals drawn for every start of a stage that has them."""
    env = _wall_run_env(0.0)
    env._motion_states = lambda *args: []
    env.cfg.terrain.curriculum = True
    env._stage_sets["wall_run"] = replace(WALL_RUN, arrival_share=1.0)
    env.reset(seed=0, options={"climb_stage": stage})
    return env


@pytest.mark.parametrize("side", [1, -1])
def test_the_run_ups_own_touchdown_is_kept_as_a_last_stride_start(side, wall_side):
    """A touchdown of the last stride's planted foot (the outside one, mirrored on a right wall)
    within ``ARRIVAL_WINDOW`` of where its pose has it, the other foot in the air, on an episode
    started before the last stride, is kept (``StageSet.arrivals``, 2026-11-26) as made, on the
    left; not the other foot's, nor one started at the last stride itself. Drawn as a last-stride
    start, the robot starts there at its own speed, mirrored to the wall's side, and is taught the
    recorded push from its first action. Marked passed once the module passes."""
    from g1_parkour.step_motions import STEP_MOTION_ACTIONS
    wall_side(side)
    env = _arrival_env("wall_last_stride")
    try:
        assert WALL_RUN.arrivals == {"wall_last_stride": "touchdown", "wall_plant": "plant"}
        outside = 1 if side == 1 else 0  # right_foot, left_foot
        live = env._mirror_pose if side == -1 else (lambda state: state)
        actor = env._staged_for(env._start_target_index)
        offset = env.root_pos - (actor.riser_x, actor.y, actor.top_z)
        contacts = np.zeros(2, dtype=bool)
        contacts[outside] = True
        env._feet_in_contact = contacts
        env._touchdowns = np.array([outside])
        env._save_arrival("touchdown")  # started at the last stride: not an arrival
        assert not _kept(env)
        env._start_stage = "wall_run_up"
        env._touchdowns = np.array([1 - outside])  # the other foot
        env._save_arrival("touchdown")
        assert not _kept(env)
        env._touchdowns = np.array([outside])
        env._save_arrival("touchdown")
        kept = env._arrivals("wall_last_stride").states
        assert len(kept) == 1 and kept[0].failed and kept[0].event == "touchdown"
        assert np.allclose(live(kept[0]).offset, offset)  # stored as made: on the left
        assert np.allclose(live(kept[0]).qvel, np.concatenate([env.data.qvel[0:6], env.data.qvel[env._robot_dof_adr]]))
        env._save_arrival("touchdown")  # once an episode
        assert len(kept) == 1
        env._record_module(env._waypoint_module(env._target_index), True)
        assert not kept[0].failed

        kept[0].failed = True
        _, info = env.reset(seed=1, options={"climb_stage": "wall_last_stride"})
        assert env._start_arrival == "wall_last_stride" and env._start_motion is None
        actor = env._staged_for(env._start_target_index)
        assert env.root_pos[0] - actor.riser_x == pytest.approx(offset[0], abs=0.02)
        assert side * (env.root_pos[1] - actor.y) == pytest.approx(side * offset[1], abs=0.05)
        assert env.data.qvel[0] == pytest.approx(live(kept[0]).qvel[0], abs=env.cfg.events.stage_velocity_noise + 1e-6)
        taught = np.array(STEP_MOTION_ACTIONS["wall_last_stride"][0])
        assert np.allclose(info["motion_action"], taught if side == 1 else env._taught_mirror(taught))
    finally:
        env.close()


def test_the_policys_own_plant_is_kept_as_a_plant_start(wall_side):
    """The wall waypoint counting on an episode started before the plant keeps the robot's state
    as an arrival at the plant (2026-11-26); started at the plant, it does not."""
    wall_side(1)
    env = _arrival_env("wall_plant")
    try:
        actor = env._staged_for(env._start_target_index)
        index = env._target_index
        assert env._on_wall_target() and env._advance_waypoint()
        assert not _kept(env)
        env._target_index, env._start_stage, env._climb_saved = index, "wall_takeoff", {}
        assert env._advance_waypoint()
        kept = env._arrivals("wall_plant").states
        assert len(kept) == 1 and kept[0].event == "plant" and kept[0].failed
        env.reset(seed=2, options={"climb_stage": "wall_plant"})
        assert env._start_arrival == "wall_plant" and env._foot_on_wall()
    finally:
        env.close()


@pytest.mark.parametrize("speed, share", [(2.4, 0.0), (2.8, 0.0), (3.3, 0.5), (3.8, 1.0), (4.2, 1.0)])
def test_a_plant_pays_by_its_forward_speed_once(speed, share, wall_side):
    """The wall waypoint counting pays ``wall_plant_speed`` (40 in WallRun) by the root's forward
    speed then: nothing at 2.8 m/s or slower, all of it at 3.8 or faster, linear between, once
    (2026-11-28)."""
    wall_side(1)
    env = _wall_run_env(0.0)
    try:
        assert env.cfg.reward.wall_plant_speed == 40.0
        env.reset(seed=2, options={"climb_stage": "wall_plant"})
        assert env._on_wall_target() and env._foot_on_wall()
        env.data.qvel[0] = speed
        assert env._advance_waypoint()
        assert env._plant_speed == pytest.approx(share)
        _, terms, _, _ = env._evaluate(np.zeros(env.action_space.shape), 0.0, True)
        assert terms.get("wall_plant_speed", 0.0) == pytest.approx(40.0 * share)
        _, terms, _, _ = env._evaluate(np.zeros(env.action_space.shape), 0.0, False)
        assert "wall_plant_speed" not in terms
    finally:
        env.close()


def test_the_last_stride_starts_along_its_recorded_push_onto_the_wall(wall_side):
    """The last stride starts along its push recorded onto the wall (``STEP_MOTIONS``,
    scripts/make_step_motions.py, 2026-11-23), every start one of its states, the latest first: no
    pose ladder. The move stands on the take-off platform, pushes up past 1 m/s and ends in the air
    by the wall, rising toward the plant's height (``ParkourEnv.WALL_ROOT_OVER``): over the pit until
    2026-11-25, 0.3 m before it since it starts from the run-up's own touchdown. Every state is
    started from, the stomp's too, its foot pressed up to 1.8 cm into the floor, within
    ``MOTION_START_DEPTH`` (2026-11-24): wall_run_0.0.14, without them, passed 0/16 from before the
    stomp. wall_run_0.0.13 passed 0/16 from the ladder's 0.2 rung and the pose itself."""
    from g1_parkour.step_motions import STEP_MOTIONS
    wall_side(1)
    env = _wall_run_env(0.5)
    recorded = STEP_MOTIONS["wall_last_stride"]
    try:
        assert "wall_last_stride" not in WALL_RUN.laddered
        assert max(state.qvel[2] for state in recorded) > 1.0  # a push up off the floor
        assert recorded[0].offset[0] < -0.5 and recorded[-1].offset[0] > recorded[0].offset[0] + 0.4  # on toward the pit
        assert recorded[-1].offset[2] >= env.WALL_ROOT_OVER - 0.01 and recorded[-1].qvel[2] > 0.0
        env.reset(seed=0, options={"climb_stage": "wall_last_stride"})
        key, _ = env._start_motion
        states, draws = env._motion_states(*key), env._motion_draws[key]
        index = len(states) - 1
        assert len(states) == len(recorded) and draws.frontier == index  # all of them, the latest first
        d = env._pose_data
        for state in states:
            d.qpos[0:3] = state.offset
            d.qpos[3:7] = state.qpos[:4]
            d.qpos[env._robot_qpos_adr] = state.qpos[4:]
            mujoco.mj_kinematics(env.model, d)
            assert env._lowest_sole(d) >= -env.MOTION_START_DEPTH
        for _ in range(env.MOTION_WINDOW):
            draws.record(index, True)
        assert draws.frontier == index - 1
    finally:
        env.close()


def test_the_last_stride_pays_for_following_its_recorded_push_until_its_last_state(wall_side):
    """After a start along the last stride's recorded push, ``motion_tracking`` compares the joints
    with the push's own the same number of steps on (``ClimbState.step``), mirrored with the start:
    the start itself scores nearly all of it (only the start's jitter apart), and nothing is paid
    past the push's last state (2026-11-24, wall_run_0.0.16)."""
    from g1_parkour.step_motions import STEP_MOTIONS
    wall_side(1)
    env = _wall_run_env(0.5)
    recorded = STEP_MOTIONS["wall_last_stride"]
    try:
        assert env.cfg.reward.motion_tracking > 0.0
        steps = [state.step for state in recorded]
        assert None not in steps and steps == sorted(steps)
        for mirrored in (False, True):
            reference_steps, joints, _ = env._reference_after(list(recorded), 5, mirrored)
            assert reference_steps.tolist() == [step - steps[5] for step in steps[5:]]
            start = env._mirror_pose(recorded[5]) if mirrored else recorded[5]
            assert np.allclose(joints[0], start.qpos[4:])
        env.reset(seed=0, options={"climb_stage": "wall_last_stride"})
        assert env._motion_reference is not None and env._motion_tracking() > 0.9  # jittered 0.05 rad at most
        paid = [env.step(np.zeros(env.action_space.shape))[4].get("reward/motion_tracking", 0.0)
                for _ in range(int(env._motion_reference[0][-1]) + 1)]
        assert all(value > 0.0 for value in paid[:-1]) and paid[-1] == 0.0  # a zero term is left out of info
    finally:
        env.close()


@pytest.mark.parametrize("side", [1, -1])
def test_the_last_stride_is_taught_its_recorded_actions_to_its_last_state(side, wall_side, monkeypatch):
    """After a start along the last stride's recorded push, each step's info carries the push's own
    action for the coming step (``motion_action``, mirrored with the start on the right wall), to
    ``make_step_motions.TAUGHT_UNTIL`` (its lift-off for wall_run_0.0.17; its last recorded state,
    flight and all, since it was recorded out of the run-up's own touchdown), then none."""
    from g1_parkour.climb_starts import ClimbStages
    from g1_parkour.step_motions import STEP_MOTION_ACTIONS, STEP_MOTIONS
    wall_side(side)
    real = ClimbStages.sample  # the push's state at step 9 (the frontier draws vary)
    monkeypatch.setattr(ClimbStages, "sample", lambda self, rng: 4 if isinstance(self.stages[0], int) else real(self, rng))
    env = _wall_run_env(0.5)
    taught = np.array(STEP_MOTION_ACTIONS["wall_last_stride"])
    try:
        assert len(taught) == 17  # steps 0-16
        _, info = env.reset(seed=0, options={"climb_stage": "wall_last_stride"})
        step = STEP_MOTIONS["wall_last_stride"][env._start_motion[1]].step
        assert step == 9
        expected = taught if side == 1 else np.array([env._taught_mirror(a) for a in taught])
        labels = [info.get("motion_action")]
        for _ in range(len(taught) - step):
            labels.append(env.step(np.zeros(env.action_space.shape))[4].get("motion_action"))
        given = [label for label in labels if label is not None]
        assert len(given) == len(taught) - step - 1 and labels[-1] is None
        assert np.allclose(given, expected[step + 1:])
    finally:
        env.close()


@pytest.mark.parametrize("stage", ["wall_run_up", "wall_takeoff", "wall_plant", "wall_stride"])
def test_no_other_stage_start_pays_for_tracking(stage, wall_side):
    """Only a recorded move with its steps recorded is tracked (``ClimbState.step``): the other
    stages' starts, posed or recorded, pay no ``motion_tracking``."""
    wall_side(1)
    env = _wall_run_env(0.5)
    try:
        for seed in range(6):
            env.reset(seed=seed, options={"climb_stage": stage})
            assert env._motion_reference is None and env._motion_tracking() == 0.0
            assert env._motion_action() is None  # nor is taught a recorded move's actions
    finally:
        env.close()


def test_the_stages_before_the_wall_start_turned_the_wall_stages_do_not(wall_side):
    """The run-up, last stride and take-off start jittered by their own (joint noise, yaw range)
    (``WALL_RUN.jitter``, 2026-11-22), turned up to 0.1 rad; the wall's stages, against its face,
    keep the task's none."""
    wall_side(1)
    env = _wall_run_env(0.5)
    env.cfg.events = replace(env.cfg.events, stage_velocity_noise=0.0)
    assert set(WALL_RUN.jitter) == {"wall_run_up", "wall_last_stride", "wall_takeoff"}
    assert env.cfg.events.stage_yaw_range == 0.0

    def yaws(stage):
        out = []
        for seed in range(8):
            env.reset(seed=seed, options={"climb_stage": stage})
            w, x, y, z = env.data.qpos[3:7]
            out.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return np.array(out)
    try:
        turned = yaws("wall_takeoff")
        assert np.ptp(turned) > 0.05 and np.ptp(turned) <= 0.2 + 1e-6
        assert np.ptp(yaws("wall_plant")) < 1e-6
    finally:
        env.close()


def _pitch(quat) -> float:
    w, x, y, z = quat
    return float(np.degrees(np.arcsin(2 * (w * y - z * x))))


@pytest.mark.parametrize("side", [1, -1])
def test_the_last_stride_is_the_run_ups_own_touchdown_at_its_own_speed(side, wall_side):
    """The last stride's pose (2026-11-25) is wall_run_0.0.17's run-up touching down on the outside
    foot 0.49 m before the pit, still running square to the wall (not the keyframe's 14 deg turn
    toward it), its joints moving. Started from the pose itself (as the push's search does), it
    keeps its own 2.6 m/s (``StageSet.own_speed``), while the take-off starts at the module's."""
    wall_side(side)
    own = WALL_RUN_STAGES["wall_last_stride"][0]
    assert abs(_pitch(own.qpos[:4])) < 12.0 and np.any(own.qvel[6:])
    w, x, y, z = own.qpos[:4]
    assert abs(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))) < 8.0
    assert WALL_RUN.own_speed == ("wall_last_stride",)
    env = _wall_run_env(0.0)
    env._motion_states = lambda *args: []  # the pose itself, never a move recorded out of it
    try:
        noise = env.cfg.events.stage_velocity_noise
        env.reset(seed=0, options={"climb_stage": "wall_last_stride"})
        edge, _, _, _ = _pit(env)
        right = env.data.xpos[env.model.body("right_foot" if side == 1 else "left_foot").id]
        assert right[0] - edge == pytest.approx(-0.49, abs=0.12)
        assert env.data.qvel[0] == pytest.approx(own.qvel[0], abs=noise + 1e-6)
        assert env.data.qvel[0] < env._module_speed("wall_run") - 0.2
        env.reset(seed=0, options={"climb_stage": "wall_takeoff"})
        assert env.data.qvel[0] == pytest.approx(env._module_speed("wall_run"), abs=noise + 1e-6)
    finally:
        env.close()


def test_ladder_rungs_besides_the_frontier_are_drawn_by_progress():
    """A ladder's rungs (``ClimbStages.by_progress``, 2026-11-22): a rung passing half its starts
    is drawn more than one passing none or all; every rung keeps some starts."""
    from g1_parkour.climb_starts import ClimbStages, failure_rate

    draws = ClimbStages((3, 2, 1, 0), window=10, promote_rate=0.5, by_progress=True)
    draws.results[3].extend([True] * 10)                # passes
    draws.results[2].extend([True] * 4 + [False] * 6)   # the frontier: short of 0.5
    draws.results[1].extend([True, False] * 5)          # passing half
    draws.results[0].extend([False] * 10)               # passing none
    assert failure_rate([]) == 0.5 and failure_rate([False] * 10) == pytest.approx(11 / 12)
    assert draws.progress_weight(1) > 2.5 * draws.progress_weight(0)
    assert draws.progress_weight(0) == pytest.approx(draws.progress_weight(3))
    rng = np.random.default_rng(0)
    counts = {stage: 0 for stage in draws.stages}
    for _ in range(4000):
        counts[draws.sample(rng)] += 1
    assert draws.frontier == 2
    assert counts[2] / 4000 == pytest.approx(0.5, abs=0.03)
    assert min(counts.values()) > 0
    assert counts[1] > 2 * counts[0] and counts[1] > 2 * counts[3]
    even = ClimbStages((3, 2, 1, 0), window=10, promote_rate=0.5)
    assert not even.by_progress


def test_the_wall_between_the_camera_and_the_robot_is_drawn_see_through(wall_side):
    """``camera.WallFade`` (2026-11-22, the user): rendering only, a wall between the camera and
    the robot drawn at its ``ALPHA``, as built from the open side."""
    from g1_parkour.camera import WallFade, segment_hits_box

    assert segment_hits_box((0, -2, 0), (0, 2, 0), (0, 0, 0), np.array([1.0, 0.1, 1.0]))
    assert not segment_hits_box((0, -2, 0), (0, -1, 0), (0, 0, 0), np.array([1.0, 0.1, 1.0]))
    assert not segment_hits_box((2, -2, 0), (2, 2, 0), (0, 0, 0), np.array([1.0, 0.1, 1.0]))
    wall_side(1)
    env = _wall_run_env(0.5)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_stride"})
        fade = WallFade(env.model)
        assert len(fade.walls) == 1
        box, geoms, opaque = fade.walls[0]
        centre, half = env.data.geom_xpos[box], env.model.geom_size[box]
        robot = (env.root_pos, env.root_pos + (0.0, 0.0, 0.5))
        behind = env.root_pos + (0.0, 4.0, 0.0)    # the wall on the left (+y): past it
        in_front = env.root_pos - (0.0, 4.0, 0.0)  # over the pit's side
        assert fade.update(env.data, behind, robot) == [True]
        assert np.allclose(env.model.geom_rgba[geoms, 3], WallFade.ALPHA)
        assert fade.update(env.data, in_front, robot) == [False]
        np.testing.assert_allclose(env.model.geom_rgba[geoms], np.array(opaque))
        assert centre[1] - half[1] > env.root_pos[1] - 1.0  # the wall is on the +y side as assumed
    finally:
        env.close()


def test_a_foot_on_the_wall_counts_only_after_a_jump(wall_side):
    """``WALL_ROOT_OVER`` (2026-11-23, the user): the plant's foot on the face counts with its root
    1.435 m over the take-off platform, the same pose lowered to the take-off's 1.25 m does not.
    wall_run_0.0.11 tapped the take-off pose's raised foot on the face, never rising."""
    wall_side(1)
    env = _wall_run_env(0.5)
    try:
        env.reset(seed=0, options={"climb_stage": "wall_plant"})
        platform = env._waypoints[env._target_index - 1][2]
        assert env.WALL_ROOT_OVER == 1.35
        assert env.root_pos[2] - platform > env.WALL_ROOT_OVER and env._foot_on_wall()
        lower = env.root_pos[2] - (platform + 1.25)
        env.data.qpos[2] -= lower
        env.data.qpos[1] += 0.01  # still pressed to the face
        mujoco.mj_forward(env.model, env.data)
        touching = [c for c in env.data.contact[: env.data.ncon] if abs(float(c.frame[2])) <= env.FACE_NORMAL_Z]
        env.WALL_FOOT_OVER = 0.0  # the foot's height aside: the root alone
        assert touching and not env._foot_on_wall()
        env.WALL_ROOT_OVER = 1.2
        assert env._foot_on_wall()
    finally:
        env.close()
