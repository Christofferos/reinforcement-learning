"""Experimental obstacle modules: moving parts, special contacts, wind, and the robot-only joint view."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import mdp, tasks  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.step_motions import STEP_MOTIONS  # noqa: E402
from g1_parkour.terrain.actors import SEVEN_SEGMENTS  # noqa: E402
from g1_parkour.mdp.observations import TERRAIN_RAY_MASK  # noqa: E402
from g1_parkour.scene import SHARED_ASSETS, VISUAL_ASSETS  # noqa: E402
from g1_parkour.terrain.parkour import (  # noqa: E402
    DEFAULT_SKILLS, EXPERIMENTAL_SKILLS, INTRODUCED_SKILLS, MODULES, TRAMPOLINE_RAMP_ANGLE, TRAMPOLINE_SLOT, TRAMPOLINE_TILT, Cursor,
    make_parkour,
)

NEW_MODULES = (
    "spinning_barrel", "icy_slide", "seesaw", "trampoline", "wind_turbine", "sliding_elevator",
    "crumbling_bridge", "tilt_passage", "ball_balance", "air_vent",
)


def module_env(skill, difficulty=0.5, render_mode=None) -> ParkourEnv:
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {"num_modules": 1, "skills": (skill,)}
    cfg.terrain.curriculum = False
    cfg.terrain.difficulty = difficulty
    cfg.events.reset_yaw_range = 0.0
    return ParkourEnv(cfg, render_mode=render_mode, width=320, height=240)


def crate_world(skill, difficulty, crate_at, seed=0):
    """The module's terrain alone with a free 40 kg crate in place of the robot."""
    out = MODULES[skill](np.random.default_rng(seed), difficulty, Cursor())
    jointed = [b for b in out.bodies if b.joint]
    xml = f"""<mujoco><option timestep="0.003" integrator="RK4"/><asset>{SHARED_ASSETS}{VISUAL_ASSETS}</asset><worldbody>
      {''.join(b.to_xml() for b in out.boxes)}
      <body name="crate" pos="{crate_at[0]} {crate_at[1]} {crate_at[2]}"><freejoint/>
        <geom type="box" size="0.15 0.15 0.15" mass="40" friction="1 0.1 0.1"/></body>
      {''.join(b.to_xml(False) for b in out.bodies)}
      </worldbody><contact>{''.join(f'<exclude body1="world" body2="{b.name}"/>' for b in jointed)}</contact>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return out, model, data


def joint_state(model, data, body):
    joint = model.joint(body.joint_name).id
    return model.jnt_qposadr[joint], model.jnt_dofadr[joint]


def test_the_newest_modules_stay_experimental_and_the_rest_were_introduced():
    for skill in NEW_MODULES:
        assert skill in MODULES
        assert (skill in EXPERIMENTAL_SKILLS) != (skill in DEFAULT_SKILLS)
    assert set(EXPERIMENTAL_SKILLS) == {"trampoline", "wall_run", "wall_run_double", "vertical_ramp", "fall_pad",
                                        "recovery_roll"} and "air_vent" in INTRODUCED_SKILLS  # in training from 2026-10-18
    # (the wall run from 2026-11-18, trained alone in WallRun; the double wall run from 2026-11-29, in WallRunDouble;
    # the fall pad from 2026-12-02, CatastrophicFall's alone; the recovery roll from 2026-12-04, RecoveryRoll's)
    assert "cat_leap" in DEFAULT_SKILLS  # alone in CatLeap 2026-11-12 to 11-15, in the mix by distillation
    assert "ledge" not in INTRODUCED_SKILLS and "ledge" in DEFAULT_SKILLS  # alone in Climb 2026-10-28 to 11-10, back by distillation
    assert set(INTRODUCED_SKILLS) <= set(DEFAULT_SKILLS)
    weights = tasks.parkour_cfg().terrain.params["skill_weights"]
    assert weights["ledge"] == 1.3  # 2.0 until procedural_0.0.25, 1.1 in it
    assert {"tilt_passage", "ball_balance"} <= set(INTRODUCED_SKILLS)  # in training since 2026-10-17
    assert all(weights[skill] > 0 for skill in INTRODUCED_SKILLS)
    assert not set(weights) & set(EXPERIMENTAL_SKILLS)
    for seed in range(20):
        course = make_parkour(np.random.default_rng(seed), difficulty=1.0, num_modules=8)
        assert not set(course.modules) & set(EXPERIMENTAL_SKILLS)


@pytest.mark.parametrize("difficulty", [1e-5, 3e-5, 0.99999])
def test_every_module_compiles_at_levels_just_off_its_ends(difficulty):
    # Review draws are uniform below a skill's level, so they land a few microns off 0; the air
    # vent's flat duct then wrote a box rounded to zero size and crashed procedural_0.0.15.
    for skill in MODULES:
        crate_world(skill, difficulty, (0.0, 0.0, 5.0))


@pytest.mark.parametrize("skill", NEW_MODULES)
@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_modules_keep_the_procedural_sizes_and_draw_decoration_only_when_rendering(skill, difficulty):
    procedural = ParkourEnv(tasks.parkour_cfg())
    sizes = procedural.observation_space.shape, procedural.action_space.shape
    procedural.close()
    decoration = None
    for render_mode in (None, "rgb_array"):
        env = module_env(skill, difficulty, render_mode)
        try:
            obs, _ = env.reset(seed=0)
            assert (obs.shape, env.action_space.shape) == sizes
            for _ in range(5):
                obs, reward, *_ = env.step(np.zeros(env.action_space.shape))
                assert np.all(np.isfinite(obs)) and np.isfinite(reward)
            names = {env.model.geom(g).name for g in range(env.model.ngeom)}
            decoration = {
                geom.name for body in env.terrain.bodies for geom in body.geoms if geom.visual
            } | {box.name for box in env.terrain.boxes if box.visual}
            assert (decoration <= names) == (render_mode is not None) or not decoration
            assert env.model.jnt_qposadr[env._robot_joint_ids[0]] == 7  # robot first
        finally:
            env.close()


def test_observation_ignores_terrain_joints():
    env = module_env("spinning_barrel", 1.0)
    try:
        env.observation_mirror()  # the barrels' hinges have no mirror partner, and need none
        env.reset(seed=0)
        assert env.model.nq > 7 + len(env._robot_joint_ids)  # the barrels' hinges
        barrel_adr = [env.model.jnt_qposadr[env.model.joint(b.joint_name).id] for b in env.terrain.bodies]
        assert not set(barrel_adr) & set(env._robot_qpos_adr.tolist())
        before = env._compute_observation()
        env.data.qpos[barrel_adr] += 1.0
        env.data.qvel[[env.model.jnt_dofadr[env.model.joint(b.joint_name).id] for b in env.terrain.bodies]] = 3.0
        np.testing.assert_array_equal(env._compute_observation()[:60], before[:60])  # proprioception unchanged
    finally:
        env.close()


def test_joint_limit_penalty_ignores_a_seesaw_at_its_stop():
    env = module_env("seesaw", 1.0)
    try:
        env.reset(seed=0)
        seesaw = env.model.joint(env.terrain.bodies[0].joint_name).id
        assert seesaw not in set(env._hinge_jnt_ids.tolist())
    finally:
        env.close()


def test_moving_parts_never_touch_static_terrain():
    env = module_env("trampoline", 0.5)
    try:
        xml = next(Path(env.build_dir).glob("*.xml")).read_text()
        assert f'<exclude body1="world" body2="{env.terrain.bodies[0].name}"/>' in xml
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_icy_slide_is_slippery_but_never_steep_enough_to_slide_on_its_own(difficulty):
    out = MODULES["icy_slide"](np.random.default_rng(0), difficulty, Cursor())
    angle = np.radians(abs(out.boxes[0].euler[1]))
    assert np.degrees(angle) <= 9.0 + 1e-9
    assert out.boxes[0].friction[0] > np.tan(angle)
    x = 0.8
    _, model, data = crate_world("icy_slide", difficulty, (x, 0.0, -x * np.tan(angle) + 0.16 / np.cos(angle)))
    for _ in range(int(2.0 / 0.003)):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[0] - x) < 0.1  # at most a creep: MuJoCo's soft contacts, at d = 1


def test_slide_ice_is_glassier_the_less_friction_it_has():
    from g1_parkour.terrain.parkour import ICE_SLIDE_REFLECTANCE

    env = module_env("icy_slide", 0.0, render_mode=None)
    try:
        model = env.model
        reflectance = []
        for difficulty in np.linspace(0.0, 1.0, 9):
            slab = MODULES["icy_slide"](np.random.default_rng(0), difficulty, Cursor()).boxes[0]
            reflectance.append(model.mat_reflectance[model.material(slab.material).id])
        assert reflectance[0] == pytest.approx(ICE_SLIDE_REFLECTANCE[0])
        assert reflectance[-1] == pytest.approx(ICE_SLIDE_REFLECTANCE[-1])
        assert all(a <= b for a, b in zip(reflectance, reflectance[1:]))
    finally:
        env.close()


def test_barrel_spins_under_an_off_centre_load():
    out, model, data = crate_world("spinning_barrel", 1.0, (0.0, 0.0, 0.0))
    barrel = out.bodies[0]
    qadr, dadr = joint_state(model, data, barrel)
    data.qpos[0:3] = (barrel.pos[0] + 0.15, 0.0, barrel.pos[2] + 0.35 + 0.2)
    turned = 0.0
    for _ in range(150):  # the crate rolls it, then wedges between two barrels
        mujoco.mj_step(model, data)
        turned = max(turned, abs(data.qpos[qadr]))
    assert turned > np.radians(5)


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_seesaw_tips_only_once_the_load_is_past_the_pivot(difficulty):
    for offset, tips in ((-0.8, False), (1.0, True)):
        out, model, data = crate_world("seesaw", difficulty, (0.0, 0.0, 0.0))
        seesaw = out.bodies[0]
        qadr, _ = joint_state(model, data, seesaw)
        # A 40 kg crate only tips it far past the pivot: put it 1 m out, or 0.8 m short.
        data.qpos[0:3] = (seesaw.pos[0] + offset, 0.0, seesaw.pos[2] + 0.3)
        for _ in range(800):
            mujoco.mj_step(model, data)
        full = model.jnt_range[model.joint(seesaw.joint_name).id][1]
        assert (data.qpos[qadr] > 0.9 * full) == tips, (offset, data.qpos[qadr], full)


def test_trampoline_throws_a_dropped_load_back_up():
    out, model, data = crate_world("trampoline", 0.5, (0.0, 0.0, 0.0))
    bed = out.bodies[0]
    qadr, _ = joint_state(model, data, bed)
    data.qpos[0:3] = (bed.pos[0] + 0.6, 0.0, bed.pos[2] + 0.15 + 0.5)
    lowest, rebound_speed = 0.0, 0.0
    for _ in range(400):
        mujoco.mj_step(model, data)
        lowest = min(lowest, data.qpos[qadr])
        rebound_speed = max(rebound_speed, data.qvel[2])
    assert lowest < -0.15  # the bed gives
    assert rebound_speed > 1.5  # and throws the crate back up (it landed at ~3.1 m/s)


def test_elevator_carries_a_rider_across_and_follows_its_schedule():
    out, model, data = crate_world("sliding_elevator", 1.0, (0.0, 0.0, 0.0))
    platform, actor = out.bodies[0], out.actors[0]
    qadr, dadr = joint_state(model, data, platform)
    data.qpos[0:3] = (platform.pos[0] + 0.5, 0.0, platform.pos[2] + 0.16)
    x0 = data.qpos[0]
    for step in range(int(actor.period / 2.0 / 0.015)):  # one crossing, out to the far side
        data.qpos[qadr], data.qvel[dadr] = actor.state(step * 0.015)
        for _ in range(5):
            mujoco.mj_step(model, data)
    assert actor.state(0.0) == (0.0, 0.0)
    assert actor.state(actor.period / 2.0)[0] == pytest.approx(actor.travel)
    assert data.qpos[qadr] > 0.95 * actor.travel
    assert data.qpos[0] - x0 == pytest.approx(data.qpos[qadr], abs=0.05)


def test_elevator_runs_only_near_and_pauses_the_stall_clock_at_the_boarding_edge():
    env = module_env("sliding_elevator", 1.0)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        env.data.qpos[0] = actor.x_range[0] - actor.NEAR_MARGIN - 0.5
        frozen = env.data.qpos[actor.qpos_adr]
        actor.before_step(env)
        assert actor.time == pytest.approx(actor.time) and env.data.qpos[actor.qpos_adr] == frozen
        env.data.qpos[0] = actor.boarding[1] - 0.3
        actor.time = actor.period / 2.0  # platform at the far side
        actor.before_step(env)
        assert env.data.qpos[actor.qpos_adr] > 0.05 and actor.holds_stall(env)
        env._stall_counter = 7
        env._best_distance = 0.0  # no progress possible
        env._evaluate(np.zeros(env.action_space.shape), 0.0, False)
        assert env._stall_counter == 7
    finally:
        env.close()


def test_bridge_planks_fall_a_crumble_delay_after_first_contact():
    env = module_env("crumbling_bridge", 0.5)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        plank = 2
        body = env.terrain.bodies[plank]
        home_z = actor.home_pos[plank][2]
        env.data.qpos[0] = body.pos[0]
        env.data.qpos[2] += 1.0
        mujoco.mj_forward(env.model, env.data)
        env._settle_feet_on_ground()
        heights, times = [], []
        for _ in range(int(3.0 / env.dt)):
            env.step(np.zeros(env.action_space.shape))
            heights.append(env.data.mocap_pos[actor.mocap_ids[plank]][2])
            times.append(env.data.time)
        touched = actor.touched[plank]
        assert np.isfinite(touched)
        heights, times = np.array(heights), np.array(times)
        assert np.all(heights[times < touched + actor.delay - 0.02] == home_z)
        assert heights[-1] < home_z - 1.0
        env.reset(seed=1)  # and a reset puts every plank back
        np.testing.assert_allclose(env.data.mocap_pos[actor.mocap_ids], actor.home_pos)
    finally:
        env.close()


def test_wind_pushes_only_on_its_module_and_away_from_the_cannon():
    env = module_env("wind_turbine", 1.0)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        for _ in range(100):  # on the start pad
            actor.before_step(env)
            env._step_count += 1
        assert actor.last_push is None
        env.data.qpos[0] = (actor.x_range[0] + actor.x_range[1]) / 2.0
        kicks = []
        for _ in range(int(6.0 / env.dt)):
            env.data.qvel[:] = 0.0
            actor.before_step(env)
            if actor.last_push is not None and (not kicks or kicks[-1][0] != actor.last_push[0]):
                kicks.append(actor.last_push)
                assert np.sign(env.data.qvel[1]) == -actor.side  # pushed away from the cannon
            env._step_count += 1
        assert 3 <= len(kicks) <= 12
        assert all(np.linalg.norm(kick) <= actor.strength + 1e-9 for _, kick in kicks)
    finally:
        env.close()


def test_bridge_planks_fall_their_own_random_ways():
    env = module_env("crumbling_bridge", 1.0)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        first = (actor.drift.copy(), actor.tumble_axis.copy(), actor.tumble_rate.copy())
        assert len(np.unique(np.sign(actor.drift[:, 1]))) == 2  # off both edges
        assert len(np.unique(np.sign(actor.tumble_rate))) == 2  # tumbling both ways
        assert np.ptp(np.arctan2(actor.tumble_axis[:, 1], actor.tumble_axis[:, 0])) > 1.0
        env.reset(seed=1)
        actor = env._actors[0]  # each reset builds a new course, with its own actors
        assert not np.allclose(actor.drift[:2], first[0][:2]) and not np.allclose(actor.tumble_rate[:2], first[2][:2])
        # A falling plank follows its drift and drops under gravity.
        actor.touched[0] = env.data.time - actor.delay - 0.5
        env.data.qpos[0] = actor.x_range[0]
        actor.before_step(env)
        moved = env.data.mocap_pos[actor.mocap_ids[0]] - actor.home_pos[0]
        np.testing.assert_allclose(moved[:2], actor.drift[0, :2] * 0.5)
        assert moved[2] == pytest.approx(-0.5 * 9.81 * 0.25)
    finally:
        env.close()


@pytest.mark.parametrize("difficulty, barrels", [(0.0, 1), (0.07, 1), (0.08, 2), (0.5, 4), (0.84, 6), (0.85, 7), (0.99, 7), (1.0, 8)])
def test_barrel_count_rounds_halves_up(difficulty, barrels):
    assert len(MODULES["spinning_barrel"](np.random.default_rng(0), difficulty, Cursor()).bodies) == barrels


def test_courses_build_every_module_at_the_requested_difficulty():
    # Eight d=1 barrel modules along the whole course, not 0.43 rising to 1 as courses once ramped.
    cfg = tasks.parkour_cfg()
    params = {**cfg.terrain.params, "skills": ("spinning_barrel",)}
    course = make_parkour(np.random.default_rng(0), difficulty=1.0, **params)
    counts = {}
    for body in course.bodies:
        module = body.name.split("_")[2]
        counts[module] = counts.get(module, 0) + 1
    assert len(counts) == 8 and set(counts.values()) == {8}


def test_icy_slide_has_a_snowman_in_a_run_out_corner_drawn_only_when_rendering():
    corners = set()
    for seed in range(12):
        out = MODULES["icy_slide"](np.random.default_rng(seed), 0.5, Cursor())
        runout = next(b for b in out.boxes if "runout" in b.name)
        snowman = [b for b in out.boxes if "snowman" in b.name]
        assert snowman and all(b.visual for b in snowman)
        carrot = next(b for b in snowman if b.name.endswith("carrot"))
        base = next(b for b in snowman if b.name.endswith("snow_0"))
        assert abs(base.pos[1]) > 0.6  # off the robot's line
        assert base.pos[2] == pytest.approx(runout.top_z + 0.15)
        corners.add((base.pos[0] > runout.pos[0], base.pos[1] > 0))
        assert carrot.shape == "ellipsoid" and carrot.rgba[:3] == (1.0, 0.5, 0.08)
    assert len(corners) == 4


def _seesaw_tip(difficulty, past_pivot, seconds=3.0):
    """Seconds from a 42 kg load landing ``past_pivot`` m beyond the pivot until the plank is
    down at the exit, or None if it never tips."""
    out = MODULES["seesaw"](np.random.default_rng(0), difficulty, Cursor())
    seesaw = out.bodies[0]
    xml = f"""<mujoco><option timestep="0.003" integrator="RK4"/><asset>{SHARED_ASSETS}{VISUAL_ASSETS}</asset><worldbody>
      {''.join(b.to_xml() for b in out.boxes)}
      <body name="load" pos="{seesaw.pos[0] + past_pivot} 0 {seesaw.pos[2] + 0.6}"><freejoint/>
        <geom type="box" size="0.12 0.12 0.12" mass="42" friction="1 0.1 0.1"/></body>
      {seesaw.to_xml(False)}</worldbody><contact><exclude body1="world" body2="{seesaw.name}"/></contact></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    joint = model.joint(seesaw.joint_name).id
    plank = model.body(seesaw.name).id
    landed = None
    for _ in range(int(seconds / 0.003)):
        mujoco.mj_step(model, data)
        if landed is None and any(plank in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]) for c in data.contact[: data.ncon]):
            landed = data.time
        if landed is not None and data.qpos[model.jnt_qposadr[joint]] > 0.95 * model.jnt_range[joint][1]:
            return data.time - landed
    return None


def test_seesaw_tips_earlier_and_faster_at_higher_difficulty():
    assert _seesaw_tip(1.0, 0.1) is None and _seesaw_tip(1.0, 0.2) is not None  # tips from ~0.15 m
    assert _seesaw_tip(0.0, 0.45) is None and _seesaw_tip(0.0, 0.6) is not None  # from ~0.5 m
    assert _seesaw_tip(1.0, 0.8) == pytest.approx(0.5, abs=0.05)
    assert _seesaw_tip(0.0, 0.8) > 0.85


def test_trampoline_launches_a_robot_that_drops_onto_it():
    env = module_env("trampoline", 0.5)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        bed = env.terrain.bodies[0]
        env.data.qpos[0] = bed.pos[0] + 0.6
        env.data.qpos[2] += 2.0
        mujoco.mj_forward(env.model, env.data)
        env._settle_feet_on_ground()
        env.data.qpos[2] += 0.4  # dropped from 0.4 m
        mujoco.mj_forward(env.model, env.data)
        rising = 0.0
        for _ in range(60):
            env.step(np.zeros(env.action_space.shape))
            rising = max(rising, env.data.qvel[2])
        assert actor.launches == 1 and rising >= actor.launch - 0.3
        # Along the tilted bed's normal, so it also throws forward (it dropped straight down).
        assert env.data.qvel[0] > 0.6 * actor.launch * actor.normal[0]
        # Standing on it does not launch (a fall onto it would, as any fast landing does).
        env.reset(seed=0)
        actor = env._actors[0]
        env.data.qpos[0] = bed.pos[0] + 0.6
        env.data.qpos[2] += 2.0
        mujoco.mj_forward(env.model, env.data)
        env._settle_feet_on_ground()
        for _ in range(10):
            env.step(np.zeros(env.action_space.shape))
        assert actor.launches == 0 and env.data.qvel[2] > -actor.ARM_SPEED
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_trampoline_reads_as_a_v_with_a_pit_at_the_bottom(difficulty):
    """Its scan signature: bed sloping down, a full-row pit, then the landing sloping up."""
    out, model, data = crate_world("trampoline", difficulty, (-5.0, 0.0, 5.0))
    actor = out.actors[0]
    gid = np.array([-1], dtype=np.int32)

    def ground(x, y=0.0):
        dist = mujoco.mj_ray(model, data, np.array([x, y, 3.0]), np.array([0.0, 0.0, -1.0]), TERRAIN_RAY_MASK, 1, -1, gid)
        return None if dist < 0 else 3.0 - dist

    bed_x, front_x = actor.x_range
    slope = np.tan(np.radians(TRAMPOLINE_TILT))
    assert ground(bed_x + 0.2) - ground(bed_x + 0.8) == pytest.approx(0.6 * slope, abs=0.005)
    slot = [x for x in np.arange(front_x - 0.1, front_x + 0.4, 0.002) if ground(x) is None]
    assert slot[-1] - slot[0] >= 0.2 - 0.005  # any 0.2 m scan grid puts a ray in it
    for y in (-0.4, 0.4):  # across the whole scan width
        assert ground(front_x + 0.1, y) is None
    land_x = slot[-1] + 0.05
    assert ground(land_x + 0.6) - ground(land_x) == pytest.approx(0.6 * np.tan(np.radians(TRAMPOLINE_RAMP_ANGLE)), abs=0.005)


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_trampoline_bounces_a_robot_holding_its_pose_over_the_slot(difficulty):
    env = module_env("trampoline", difficulty)
    try:
        env.reset(seed=0)
        actor = env._actors[0]
        bed = env.terrain.bodies[0]
        deck = env.terrain.boxes[0]
        env.data.qpos[0] = bed.pos[0] + 0.3
        env.data.qpos[2] += 2.0
        mujoco.mj_forward(env.model, env.data)
        env._settle_feet_on_ground()
        env.data.qpos[2] += deck.pos[2] + deck.size[2] - bed.pos[2]  # as if dropped from the deck
        mujoco.mj_forward(env.model, env.data)
        for _ in range(120):
            _, _, terminated, _, _ = env.step(np.zeros(env.action_space.shape))
            assert not terminated
        assert actor.launches >= 1 and env.data.qpos[0] > actor.x_range[1] + TRAMPOLINE_SLOT[1]
    finally:
        env.close()


def test_wind_blows_steadily_only_on_its_module_at_higher_difficulty():
    for difficulty, steady in ((0.0, 0.0), (1.0, 10.0)):
        env = module_env("wind_turbine", difficulty)
        try:
            env.reset(seed=0)
            actor = env._actors[0]
            env.data.qpos[0] = (actor.x_range[0] + actor.x_range[1]) / 2.0
            actor.before_step(env)
            assert env.data.qfrc_applied[1] == pytest.approx(-actor.side * steady)
            env.data.qpos[0] = actor.x_range[1] + 1.0
            actor.before_step(env)
            assert env.data.qfrc_applied[1] == 0.0
        finally:
            env.close()


@pytest.mark.parametrize("difficulty, delay", [(0.0, 1.0), (0.5, 0.75), (1.0, 0.5)])
def test_bridge_planks_hold_for_less_time_at_higher_difficulty(difficulty, delay):
    actor = MODULES["crumbling_bridge"](np.random.default_rng(0), difficulty, Cursor()).actors[0]
    assert actor.delay == pytest.approx(delay)


def _wall_contact(env, yaw_deg, straight_legs=False):
    """Whether the robot, centred in a tilt passage turned ``yaw_deg``, penetrates a wall."""
    m, d = env.model, env.data
    if straight_legs:
        for side in ("left", "right"):
            for joint, value in (("hip_x", 0.0), ("hip_y", 0.0), ("hip_z", 0.0), ("knee", -2.0)):
                d.qpos[m.jnt_qposadr[m.joint(f"{side}_{joint}").id]] = np.radians(value)
    walls = {m.geom(b.name).id for b in env.terrain.boxes if b.wall}
    wall = next(b for b in env.terrain.boxes if b.wall)
    yaw = np.radians(yaw_deg)
    d.qpos[0], d.qpos[1] = wall.pos[0], 0.0
    d.qpos[3:7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    mujoco.mj_forward(m, d)
    env._settle_feet_on_ground()
    mujoco.mj_forward(m, d)
    return any((c.geom1 in walls) != (c.geom2 in walls) and c.dist < 0 for c in d.contact[: d.ncon])


def test_the_narrowest_tilt_passage_just_fits_the_robot_facing_forward(monkeypatch):
    import g1_parkour.terrain.parkour as parkour

    env = module_env("tilt_passage", 1.0)
    try:
        for straight in (False, True):
            env.reset(seed=0)
            assert not _wall_contact(env, 0, straight)  # facing forward, it fits
    finally:
        env.close()
    monkeypatch.setattr(parkour, "TILT_PASSAGE_WIDTH", (0.8, 0.33))  # 2 cm narrower, it does not
    tight = module_env("tilt_passage", 1.0)
    try:
        tight.reset(seed=0)
        assert _wall_contact(tight, 0)
    finally:
        tight.close()
    wide = module_env("tilt_passage", 0.0)
    try:
        wide.reset(seed=0)
        assert not _wall_contact(wide, 0)  # at d = 0 it walks through facing forward
    finally:
        wide.close()


def test_tilt_passage_walls_start_low_and_rise_with_the_level():
    for difficulty, height in ((0.0, 0.3), (0.5, 0.65), (1.0, 1.0)):
        out = MODULES["tilt_passage"](np.random.default_rng(0), difficulty, Cursor())
        walls = [b for b in out.boxes if b.wall]
        assert len(walls) == 2 and all(b.size[2] * 2.0 == pytest.approx(height) for b in walls)
        assert all(b.pos[2] - b.size[2] == pytest.approx(0.0) for b in walls)  # standing on the floor


def test_tilt_passage_walls_read_as_walls_even_from_a_ray_started_inside():
    env = module_env("tilt_passage", 1.0)
    try:
        env.reset(seed=0)
        wall = next(b for b in env.terrain.boxes if b.wall)
        inside = (wall.pos[0], wall.pos[1], wall.pos[2] + 0.4)  # under the wall top, as a crouching robot's ray
        assert mdp.ground_ray(env.model, env.data, inside, env._ceiling_geom_ids, env._wall_geom_ids) == 0.0
        assert mdp.ground_ray(env.model, env.data, inside, env._ceiling_geom_ids) > 0.4  # the floor, unmarked
    finally:
        env.close()


@pytest.mark.parametrize("difficulty, count, radius", [(0.0, 2, 0.675), (0.5, 3, 0.5375), (1.0, 4, 0.4)])
def test_balls_float_over_the_pit_with_their_tops_level_with_the_deck(difficulty, count, radius):
    out = MODULES["ball_balance"](np.random.default_rng(0), difficulty, Cursor())
    balls = [b for b in out.boxes if b.shape == "sphere"]
    assert len(balls) == count and all(b.size[0] == pytest.approx(radius) for b in balls)
    assert all(b.pos[2] + b.size[0] == pytest.approx(0.0) for b in balls)  # crests at deck height
    assert not [b for b in out.boxes if b.shape == "box" and any(
        abs(b.pos[0] - ball.pos[0]) < b.size[0] and b.pos[2] + b.size[2] <= ball.pos[2] for ball in balls)]
    strides = np.diff([b.pos[0] for b in balls])
    assert np.all(strides <= 0.8 + 1e-9)  # crest to crest stays a stride however big the balls
    gaps = strides - 2 * radius
    if difficulty == 0.0:
        assert np.all(gaps < 0)  # big balls overlap into a bumpy walkway
    if difficulty == 1.0:
        assert np.allclose(gaps, 0.0)  # the smallest just touch


# The vent's 1.32 m roof is a low tunnel's at every level (a duck-walk); one at most 1.22 m, a crawl's.
@pytest.mark.parametrize("difficulty, clearance, crawls", [(0.0, 1.32, False), (1.0, 1.32, False),
                                                            (0.0, 0.95, True), (1.0, 0.95, True)])
def test_air_vent_allows_a_crawl_under_its_roof_but_tunnels_do_not(difficulty, clearance, crawls, monkeypatch):
    import g1_parkour.terrain.parkour as parkour

    assert parkour.AIR_VENT_CLEARANCE == 1.32
    monkeypatch.setattr(parkour, "AIR_VENT_CLEARANCE", clearance)
    for skill, crawl in (("air_vent", crawls), ("tunnel", False)):
        env = module_env(skill, difficulty)
        try:
            env.reset(seed=0)
            roof = next(b for b in env.terrain.boxes if b.ceiling and b.name.split("_")[1] in ("roof", "bar"))
            env.data.qpos[0] = roof.pos[0]
            mujoco.mj_forward(env.model, env.data)
            surface = env._terrain_height_below(env.root_pos[:2], env.root_pos[2] + 0.1)
            floor = env._update_height_floor(surface)
            term = env.cfg.termination
            if skill == "air_vent":
                assert env._ceiling_z(surface) - surface == pytest.approx(clearance, abs=0.005)
            if crawl:
                assert floor == pytest.approx(env.robot.healthy_height_range[0] * term.crawl_bad_height_scale)
                assert env._orientation_limit == term.crawl_orientation_limit
            else:
                assert floor == pytest.approx(env.robot.healthy_height_range[0] * term.ceiling_bad_height_scale)
                assert env._orientation_limit == term.orientation_limit
        finally:
            env.close()


@pytest.fixture
def _run_clock_on(monkeypatch):
    import g1_parkour.terrain.parkour as parkour

    assert parkour.RUN_CLOCK_SHARE is None  # off from 2026-10-20: no run ends an episode too_slow
    monkeypatch.setattr(parkour, "RUN_CLOCK_SHARE", (0.5, 0.65))  # the values these tests were written for


def _run_env(difficulty=0.5):
    env = module_env("run", difficulty, render_mode=None)
    env.reset(seed=0)
    clock = env._actors[0]
    return env, clock


def test_the_run_clock_allows_the_commanded_time_over_the_required_share(_run_clock_on):
    env, clock = _run_env(1.0)
    try:
        x0, x1 = clock.x_range
        idx = [i for i, x in enumerate(env._waypoints[:, 0]) if x0 < x <= x1 + 1e-6]
        assert len(idx) == 2 and np.all(env._waypoint_speeds[idx] > 1.5)  # sprint boost included
        mid = env._waypoints[idx[0], 0]
        constant = (mid - x0) / env._waypoint_speeds[idx[0]] + (x1 - mid) / env._waypoint_speeds[idx[1]]
        assert clock.required_share == pytest.approx(0.65)
        assert clock.allowed_time(env) == pytest.approx(env._command_time(idx) / 0.65 + clock.GRACE)
        env.cfg.speed_accel = None  # without the speed profile: each stretch at its waypoint's speed
        assert clock.allowed_time(env) == pytest.approx(constant / 0.65 + clock.GRACE)
        env._waypoint_speeds[:] = 0.0  # a zero-command episode has no clock
        assert clock.allowed_time(env) is None
    finally:
        env.close()


def test_braking_for_a_slow_module_after_a_run_never_runs_its_clock_out(_run_clock_on):
    """procedural_0.0.12 ended 7 of 12 run-and-tilt-passage courses too_slow: the clock timed each
    run at its full sprint while the speed profile asked it to brake for the passage ahead."""
    from g1_parkour.terrain.actors import RunClockActor

    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "num_modules": 6, "num_modules_growth": 0,
                          "skills": ("run", "tilt_passage"), "skill_weights": {"run": 1.0, "tilt_passage": 1.0}}
    cfg.terrain.curriculum = False
    cfg.base_speed, cfg.speed_jitter = 6.0, 0.0
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=0)
        modules = env.terrain.modules
        assert any(a == "run" and b == "tilt_passage" for a, b in zip(modules, modules[1:]))
        braking = 0
        for clock in (a for a in env._actors if isinstance(a, RunClockActor)):
            x0, x1 = clock.x_range
            idx = [i for i, x in enumerate(env._waypoints[:, 0]) if x0 < x <= x1 + 1e-6]
            full_sprint = sum(np.linalg.norm(np.subtract(*env._segment(i))) / env._waypoint_speeds[i] for i in idx)
            following = env._command_time(idx)  # at exactly the commanded speed, braking included
            assert clock.allowed_time(env) >= following / clock.required_share  # never out of time
            braking += following > full_sprint + 0.5
        assert braking  # some run braked for a passage, which the old clock did not allow for
    finally:
        env.close()


def test_the_run_clock_ends_a_slow_crossing_but_not_a_fast_one(_run_clock_on):
    env, clock = _run_env(0.5)
    try:
        x0, x1 = clock.x_range
        env.data.qpos[0] = x0 + 0.01
        clock.before_step(env)
        limit = clock.limit
        assert clock.start_step == env._step_count and limit > clock.GRACE
        env._step_count += int(limit / env.dt) - 1
        assert clock.terminates(env) == ""  # still inside the limit
        env._step_count += 3
        assert clock.terminates(env) == "too_slow"
        # A crossing finished in time stops the clock for good.
        clock.reset(env)
        env.data.qpos[0] = x0 + 0.01
        clock.before_step(env)
        env.data.qpos[0] = x1 + 0.01
        clock.before_step(env)
        env._step_count += 10_000
        assert clock.finished and clock.terminates(env) == ""
    finally:
        env.close()


def test_a_too_slow_ending_terminates_the_episode_without_a_fall_penalty(monkeypatch, _run_clock_on):
    env, clock = _run_env(0.5)
    try:
        monkeypatch.setattr(clock, "terminates", lambda env: "too_slow")
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert terminated and info["termination"] == "too_slow"
        assert info.get("reward/fall_penalty", 0.0) == 0.0
    finally:
        env.close()


def test_the_run_clock_shows_the_remaining_seconds_in_red_seven_segments(_run_clock_on):
    env, clock = _run_env(0.5)
    try:
        clock.limit, clock.start_step = 1.5, env._step_count
        env.data.qpos[0] = (clock.x_range[0] + clock.x_range[1]) / 2.0
        markers = clock.markers(env)
        panel, lit = markers[0], markers[1:]
        assert panel["rgba"][:3] == (0.02, 0.02, 0.02)
        assert all(m["rgba"][0] == 1.0 and m["rgba"][1] < 0.1 for m in lit)
        per_side = len(SEVEN_SEGMENTS["1"]) + len(SEVEN_SEGMENTS["5"]) + 1  # "1.5" with its point
        assert len(lit) == 4 * per_side  # on all four sides
        env.data.qpos[0] = clock.x_range[1] + 20.0
        assert clock.markers(env) == []  # far away, nothing drawn
    finally:
        env.close()


def test_air_vent_is_a_narrow_duct_through_a_wall_out_onto_a_ledge():
    from g1_parkour.terrain.parkour import AIR_VENT_LEDGE, AIR_VENT_WIDTH, DEFAULT_WIDTH

    assert AIR_VENT_LEDGE == 2.5  # room to get up off hands and knees (~1 m long) before the drop

    out = MODULES["air_vent"](np.random.default_rng(0), 0.5, Cursor())
    sides = [b for b in out.boxes if b.name.startswith(("vent_cheek_", "vent_wall_", "vent_upper_wall_"))]
    assert len(sides) == 6 and all(not b.scanned and not b.visual for b in sides)  # funnel, ramp, flat top
    width = AIR_VENT_WIDTH
    assert width == 0.88  # at every level
    assert sorted({round(abs(b.pos[1]) - b.size[1], 6) for b in sides}) == [pytest.approx(width / 2.0)]
    for prefix in ("vent_face_", "vent_end_"):  # walls across the floor either side of each opening
        plates = [b for b in out.boxes if b.name.startswith(prefix)]
        assert len(plates) == 2 and all(not b.scanned and not b.visual for b in plates)
        assert all(abs(b.pos[1]) + b.size[1] == pytest.approx(DEFAULT_WIDTH / 2.0) for b in plates)  # to the edge
        assert all(abs(b.pos[1]) - b.size[1] < width / 2.0 + 0.13 for b in plates)  # meeting the duct
    outlet_x = out.waypoints[-2][0]  # past the flat duct at the ramp's top
    assert outlet_x > out.waypoints[2][0] + 0.9  # 1 m of it at d = 0.5
    assert all(b.pos[0] + b.size[0] == pytest.approx(outlet_x) for b in out.boxes if b.name.startswith("vent_end_"))
    (grille,) = out.bodies
    panel, *cover = grille.geoms
    assert grille.mocap and cover and all(b.visual for b in cover)  # decoration, but for a panel the rays see
    assert panel.ceiling and not panel.visual and panel.contype == panel.conaffinity == 0
    ledge = next(b for b in out.boxes if b.name.startswith("vent_exit_"))
    land = next(b for b in out.boxes if b.name.startswith("vent_land_"))
    assert 2 * ledge.size[0] == pytest.approx(AIR_VENT_LEDGE) and ledge.top_z > 0.1  # at the outlet's height
    assert land.top_z == pytest.approx(0.0) and land.pos[0] > ledge.pos[0]  # then down to the inlet's level
    assert out.waypoints[-1][2] == pytest.approx(0.0)
    for glass in (b for b in sides if b.name.endswith("_r")):
        assert glass.rgba[3] < 0.5  # see-through, and it still collides


def test_air_vent_walls_collide_but_the_scans_read_through_them():
    env = module_env("air_vent", 0.5)
    try:
        env.reset(seed=0)
        names = {b.name: b for b in env.terrain.boxes}
        unscanned = [b for b in env.terrain.boxes if not b.scanned]
        assert unscanned and all(b.name.startswith("vent_") for b in unscanned)
        for box in unscanned:
            geom = env.model.geom(box.name).id
            assert env.model.geom_group[geom] == 2 and env.model.geom_contype[geom] == 1  # still collides
        assert all(b.visual or b.ceiling for body in env.terrain.bodies for b in body.geoms)  # the grille
        wall = names[next(n for n in names if n.startswith("vent_face_"))]
        above = (wall.pos[0], wall.pos[1], wall.pos[2] + wall.size[2] + 0.5)
        inside = (wall.pos[0], wall.pos[1], wall.pos[2])
        floor_z = 0.0  # the run-in platform the wall stands on
        for start in (above, inside):  # from above it and from within it, rays reach the floor
            depth = mdp.ground_ray(env.model, env.data, start, env._ceiling_geom_ids, env._wall_geom_ids)
            assert start[2] - depth == pytest.approx(floor_z, abs=1e-6)
    finally:
        env.close()


def test_the_open_grille_is_seen_by_the_upward_scan_but_not_the_ground_scan():
    from g1_parkour.mdp.observations import TERRAIN_RAY_MASK
    from g1_parkour.terrain.actors import GrilleActor

    env = module_env("air_vent", 0.5)  # training: no decoration drawn, the ray panel still there
    try:
        env.reset(seed=0)
        actor = next(a for a in env._actors if isinstance(a, GrilleActor))
        panel = env.model.geom(f"{actor.body}_ray").id
        assert panel in env._ceiling_geom_ids
        assert env.model.geom_contype[panel] == env.model.geom_conaffinity[panel] == 0  # nothing touches it
        env.data.qpos[0:2] = actor.opening - (0.5, 0.0)
        mujoco.mj_forward(env.model, env.data)
        actor.before_step(env)
        env.data.time += 1.0
        actor.before_step(env)  # fully open, 10 degrees past upright
        mujoco.mj_forward(env.model, env.data)
        hinge = env.model.body_pos[env.model.body(actor.body).id]
        out = np.sin(np.radians(actor.open_angle))  # its free edge's lean out over the ledge, per metre up
        assert 0.0 < out < 0.2  # nearly upright: headroom to stand up right outside
        under = np.array([hinge[0] + 0.08, hinge[1], hinge[2] + 0.2])  # below its leaning face
        hit = np.zeros(1, np.int32)
        up = mujoco.mj_ray(env.model, env.data, under, np.array([0.0, 0.0, 1.0]), TERRAIN_RAY_MASK, 1, -1, hit)
        assert hit[0] == panel and up > 0  # the upward scan sees it
        above = under + (0.0, 0.0, 3.0)
        depth = mdp.ground_ray(env.model, env.data, above, env._ceiling_geom_ids, env._wall_geom_ids)
        ledge = next(b for b in env.terrain.boxes if b.name.startswith("vent_exit_"))
        assert above[2] - depth == pytest.approx(ledge.top_z, abs=1e-3)  # the ground scan reads through it
    finally:
        env.close()


def test_the_updraft_lifts_a_robot_off_its_knees_over_the_ledge_and_never_floats_it():
    from g1_parkour.terrain.actors import AirLiftActor

    env = module_env("air_vent", 0.5)
    try:
        env.reset(seed=0)
        lift = next(a for a in env._actors if isinstance(a, AirLiftActor))
        x0, x1 = lift.x_range
        weight = float(env.model.body_subtreemass[env.model.body(env.robot.root_body).id]) * 9.81
        assert lift.weight == pytest.approx(weight)

        def at(x, height):
            env.data.qpos[0], env.data.qpos[2] = x, lift.floor_z + height
            lift.before_step(env)
            return float(env.data.qfrc_applied[2])

        mid = (x0 + x1) / 2.0
        assert at(mid, 0.3) == pytest.approx(lift.share * weight)  # on hands and knees: the full updraft
        half_way = at(mid, (0.3 + env.cfg.nominal_base_height) / 2.0)
        assert 0.0 < half_way < lift.share * weight  # fading as it rises
        assert at(mid, env.cfg.nominal_base_height) == 0.0  # standing: nothing, so it never floats
        assert lift.share < 1.0
        from g1_parkour.terrain.parkour import AIR_VENT_LIFT_SHARE, MODULES as modules, Cursor as cursor

        shares = [next(a for a in modules["air_vent"](np.random.default_rng(0), d, cursor()).actors
                       if isinstance(a, AirLiftActor)).share for d in (0.0, 0.5, 1.0)]
        assert shares == pytest.approx([AIR_VENT_LIFT_SHARE[0], 0.65, AIR_VENT_LIFT_SHARE[1]])  # weaker, harder
        assert shares[0] > shares[-1]
        assert at(mid, 0.3) > 0.0 and at(x1 + 0.3, 0.3) == 0.0  # past the drop: off, and cleared
        assert at(mid, 0.3) > 0.0 and at(x0 - 0.3, 0.3) == 0.0  # still in the duct: off
        assert at(mid, -0.5) == 0.0  # fallen below the ledge

        lift.before_step(env)  # idle again: faint streaks rising from the grate
        idle = lift.markers(env)
        x0, x1, y, half = lift.grate
        assert len(idle) == lift.STREAKS
        assert all(x0 <= m["pos"][0] <= x1 and abs(m["pos"][1] - y) <= half for m in idle)
        for _ in range(40):  # lifting for 0.6 s: the drawn air speeds up smoothly, never in a jump
            before = lift.speed()
            at(mid, 0.3)
            assert 0.0 <= lift.speed() - before < 1.0
        lifting = lift.markers(env)
        assert lift.speed() > 5.0 * lift.IDLE_SPEED  # rushing up
        assert max(m["rgba"][3] for m in lifting) > max(m["rgba"][3] for m in idle)
        assert lifting[0]["size"][1] > idle[0]["size"][1]  # stretched with its speed
        at(mid, 0.3)
        moved = [b["pos"][2] - a["pos"][2] for a, b in zip(lifting, lift.markers(env))]
        step = lift.speed() * env.dt
        assert all(d == pytest.approx(step, abs=1e-9) or d < 0 for d in moved)  # up a step, or round again
    finally:
        env.close()


def test_air_vent_grille_swings_open_once_the_robot_is_within_a_metre():
    from g1_parkour.terrain.actors import GrilleActor
    from g1_parkour.terrain.parkour import AIR_VENT_GRILLE_TRIGGER

    env = module_env("air_vent", 0.5, render_mode="rgb_array")  # rendering, so the grille has geoms
    try:
        env.reset(seed=0)
        actor = next(a for a in env._actors if isinstance(a, GrilleActor))
        cover = [g for g in range(env.model.ngeom)
                 if env.model.body(env.model.geom_bodyid[g]).name == actor.body]
        assert cover and all(env.model.geom_contype[g] == 0 for g in cover)
        outlet = actor.opening
        quat = lambda: env.data.mocap_quat[actor.mocap_id].copy()  # noqa: E731
        assert np.allclose(quat(), (1.0, 0.0, 0.0, 0.0))  # closed at the start
        env.data.qpos[0:2] = outlet - (AIR_VENT_GRILLE_TRIGGER + 0.3, 0.0)
        for _ in range(5):
            actor.before_step(env)
        assert actor.opened_at is None and np.allclose(quat(), (1.0, 0.0, 0.0, 0.0))  # still too far
        env.data.qpos[0:2] = outlet - (AIR_VENT_GRILLE_TRIGGER - 0.2, 0.0)
        mujoco.mj_forward(env.model, env.data)
        actor.before_step(env)
        assert actor.opened_at is not None
        env.data.time += actor.duration / 2.0
        actor.before_step(env)
        assert 0.0 < actor.angle(env) < actor.open_angle  # on its way up
        env.data.time += actor.duration
        actor.before_step(env)
        open_quat = quat()
        assert actor.done and 2.0 * np.degrees(np.arccos(open_quat[0])) == pytest.approx(actor.open_angle)
        assert open_quat[2] < 0.0  # about y, the free edge swinging out over the ledge
        env.reset(seed=0)
        actor = next(a for a in env._actors if isinstance(a, GrilleActor))  # a new course, a new actor
        assert np.allclose(quat(), (1.0, 0.0, 0.0, 0.0)) and not actor.done  # closed again
    finally:
        env.close()


@pytest.mark.parametrize("difficulty, rise, clearance", [(0.0, 2.5 * np.tan(np.radians(15.0)), 1.32),
                                                         (1.0, 4.0 * np.tan(np.radians(15.0)), 1.32)])
def test_air_vent_ramps_up_from_its_inlet_under_a_roof_that_follows_the_floor(difficulty, rise, clearance):
    import mujoco

    env = module_env("air_vent", difficulty)
    try:
        env.reset(seed=0)
        boxes = {b.name.rsplit("_", 1)[0] if b.name.count("_") > 2 else b.name: b for b in env.terrain.boxes}
        ramp = next(b for b in env.terrain.boxes if b.name.startswith("vent_ramp"))
        exit_floor = next(b for b in env.terrain.boxes if b.name.startswith("vent_exit"))

        def underside(slab):  # a roof slab's underside, start and end (x, z)
            slant = np.radians(-slab.euler[1])
            mid = np.array([slab.pos[0] + slab.size[2] * np.sin(slant), slab.pos[2] - slab.size[2] * np.cos(slant)])
            along = slab.size[0] * np.array([np.cos(slant), np.sin(slant)])
            return mid - along, mid + along

        roofs = [b for b in env.terrain.boxes if b.name.startswith(("vent_in_", "vent_bend_", "vent_roof_"))]
        assert len(roofs) == 8  # the funnel, six chords round the bend and the ramp's roof
        ends = [underside(b) for b in roofs]
        for (_, end), (start, _) in zip(ends[:-1], ends[1:]):
            assert start == pytest.approx(end, abs=1e-9)  # one continuous underside
        slopes = [np.degrees(np.arctan2(*(e - s)[::-1])) for s, e in ends]
        assert all(b > a for a, b in zip(slopes[:-1], slopes[1:]))  # turning steadily, no sharp edge
        tilt = np.radians(-ramp.euler[1])  # its top face, half its thickness above its centre along the normal
        face_x = ramp.pos[0] - ramp.size[2] * np.sin(tilt)
        ramp_start = face_x - ramp.size[0] * np.cos(tilt)
        assert ramp_start == pytest.approx(ends[0][0][0] + 1.0, abs=1e-6)  # the ramp starts 1 m into the inlet
        env.data.qpos[0] = ramp_start  # over the floor's change from flat to ramp the roof is rounded up
        mujoco.mj_forward(env.model, env.data)
        corner = env._ceiling_z(0.0)
        assert clearance < corner < clearance + 0.12
        assert ramp.euler[1] < 0 and exit_floor.pos[2] + exit_floor.size[2] == pytest.approx(rise)
        assert not [b for b in env.terrain.boxes if b.name.startswith("vent_out")]  # no opening funnel
        # Along the ramp the roof stays the same height above the floor.
        ramp_end = face_x + ramp.size[0] * np.cos(tilt)
        for t in (0.2, 0.5, 0.85):  # past the bend
            env.data.qpos[0] = ramp_start + t * (ramp_end - ramp_start)
            mujoco.mj_forward(env.model, env.data)
            surface = env._terrain_height_below(env.root_pos[:2], env.root_pos[2] + 0.1)
            assert env._ceiling_z(surface) - surface == pytest.approx(clearance, abs=0.01)
            assert surface == pytest.approx(rise * t, abs=0.01)
    finally:
        env.close()


def test_the_eased_elevator_at_d09_is_the_old_elevator_at_d05():
    import g1_parkour.terrain.parkour as parkour

    at_09 = MODULES["sliding_elevator"](np.random.default_rng(0), 0.9, Cursor())
    original = parkour.SLIDING_ELEVATOR_EASE
    try:
        parkour.SLIDING_ELEVATOR_EASE = 1.0
        reference = parkour.MODULES["sliding_elevator"](np.random.default_rng(0), 0.5, Cursor())
    finally:
        parkour.SLIDING_ELEVATOR_EASE = original
    a, b = at_09.actors[0], reference.actors[0]
    assert (a.travel, a.move_time, a.dwell) == pytest.approx((b.travel, b.move_time, b.dwell))
    assert [box.size for box in at_09.boxes] == [box.size for box in reference.boxes]


def test_the_ground_lies_a_full_pit_below_the_lowest_point_of_every_course():
    import g1_parkour.terrain.parkour as parkour

    lowest = 0.0
    for seed in range(300):
        course = parkour.make_parkour(np.random.default_rng(seed), difficulty=1.0, num_modules=8,
                                      skills=("stairs_down", "gap", "run"))
        low = float(course.waypoints[:, 2].min())
        assert course.ground_plane_z == pytest.approx(low - 4.0)  # the default pit depth, wherever it goes
        lowest = min(lowest, low)
    assert lowest < -4.0  # deep enough courses to have gone into a ground fixed at -4 m
    flat = parkour.make_parkour(np.random.default_rng(0), difficulty=0.5, num_modules=4, skills=("run",))
    assert flat.ground_plane_z == pytest.approx(-4.0)  # a course that stays level: as before


def test_runs_have_no_clock_by_default():
    from g1_parkour.terrain.actors import RunClockActor
    from g1_parkour.terrain.parkour import MODULES, Cursor

    for d in (0.0, 1.0):
        out = MODULES["run"](np.random.default_rng(0), d, Cursor())
        assert not [a for a in out.actors if isinstance(a, RunClockActor)]


@pytest.mark.parametrize("difficulty, height", [(0.0, 0.55), (0.25, 0.8), (0.5, 1.05), (0.8, 1.35), (1.0, 1.55)])
def test_ledge_is_a_full_width_wall_from_under_the_hip_to_1_55_m(difficulty, height):
    from g1_parkour.terrain.parkour import DEFAULT_WIDTH, LEDGE_TOP_WAYPOINT

    out = MODULES["ledge"](np.random.default_rng(0), difficulty, Cursor())
    wall = out.boxes[1]
    top = wall.pos[2] + wall.size[2]
    edge = wall.pos[0] - wall.size[0]
    assert top == pytest.approx(height) and wall.wall
    assert 2 * wall.size[1] == pytest.approx(DEFAULT_WIDTH)  # no way round
    assert wall.pos[2] - wall.size[2] < 0.0  # down to the floor's underside, no slot under it
    run, pit = out.boxes[0], out.boxes[2]  # the run-in, and the block before the riser that opens
    assert pit.name.startswith("ledge_run_pit_") and pit.pos[2] + pit.size[2] == pytest.approx(0.0)
    assert pit.pos[0] + pit.size[0] == pytest.approx(edge) and 2 * pit.size[0] == pytest.approx(1.0)
    assert run.pos[0] + run.size[0] == pytest.approx(pit.pos[0] - pit.size[0])
    approach, on_top, end = out.waypoints
    assert approach[2] == 0.0 and approach[0] < edge
    assert on_top[0] == pytest.approx(edge + LEDGE_TOP_WAYPOINT) and on_top[2] == pytest.approx(height)
    assert out.on_top == (1,) and end[2] == pytest.approx(height)


def test_ledge_top_waypoint_is_reached_only_standing_on_it():
    """Leaning over the top from the floor (the torso within the radius and above the climb's
    relaxed height floor) does not reach the top waypoint, nor does a torso high over it with no
    foot on it; standing on the top does."""
    from g1_parkour.terrain.parkour import LEDGE_TOP_WAYPOINT

    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        flags = env.terrain.waypoint_on_top
        assert len(flags) == len(env._waypoints) and flags.sum() == 1
        index = int(np.flatnonzero(flags)[0])
        top = env._waypoints[index]
        riser = top[0] - LEDGE_TOP_WAYPOINT
        env._target_index = index
        env._height_floor = env.robot.healthy_height_range[0] * env.cfg.termination.crawl_bad_height_scale
        # Feet on the floor, torso leaned 0.35 m over the 0.75 m top: 0.52 m above it.
        env.data.qpos[0:3] = (riser + 0.35, top[1], 1.27)
        mujoco.mj_forward(env.model, env.data)
        assert env._distance_to_target() < env.cfg.waypoint_radius
        assert env.root_pos[2] - top[2] > env._height_floor  # the relaxed floor alone would pass it
        assert not env._advance_waypoint() and env._target_index == index
        env.data.qpos[0:3] = (top[0], top[1], top[2] + 1.6)  # high over it, no foot on it
        mujoco.mj_forward(env.model, env.data)
        assert not env._advance_waypoint()
        env.data.qpos[0:3] = (top[0] - 0.3, top[1], top[2] + 1.27)  # standing on the top
        mujoco.mj_forward(env.model, env.data)
        env._settle_feet_on_ground()
        for _ in range(20):  # down onto the feet
            mujoco.mj_step(env.model, env.data)
        assert env._foot_on_surface(top[2])
        assert env._advance_waypoint() and env._target_index == index + 1
    finally:
        env.close()


def test_ledge_ratchets_charge_the_lower_body_height_and_the_centre_of_mass_apart():
    """Two ratchets, as APEX's: each step one does not beat its best costs, until its goal; a
    torso stretching up while the legs stay put does not move the lower body's one."""
    from g1_parkour.mdp.rewards import RewardCfg, terms

    env = module_env("ledge", difficulty=0.0)
    env.cfg.reward = replace(env.cfg.reward, ledge_knee=False)  # APEX's two alone; the knee's has its own tests
    try:
        env.reset(seed=0)
        _at_ledge(env, 0.3)

        def step(dx=0.0, dz=0.0, joints=None):
            env.data.qpos[0] += dx
            env.data.qpos[2] += dz
            if joints is not None:
                env.data.qpos[joints[0]] = joints[1]
            mujoco.mj_forward(env.model, env.data)
            return env._ratchet_step()

        assert step() == (0, 0.0, True)  # the first step sets the bests
        assert step() == (2, 0.0, False)  # standing at the wall: both stuck
        assert step(dz=0.001) == (2, 0.0, False)  # within the margin, a wobble is not progress
        stuck, gain, progressed = step(dz=0.02)  # the lower body higher than ever; not closer
        assert (stuck, progressed) == (1, True) and gain == pytest.approx(0.021, abs=1e-6)
        assert step(dz=-0.2) == (2, 0.0, False)  # dropping back does not reset the best
        assert step(dz=0.2) == (2, 0.0, False)  # nor does climbing back to it pay twice
        stuck, gain, progressed = step(dx=0.05)  # closer than ever, not higher
        assert (stuck, progressed) == (1, True) and gain == pytest.approx(0.05, abs=1e-3)
        # An arm raised high moves the whole body's centre of mass, not the lower body's.
        elbow = env.model.jnt_qposadr[env.model.joint("right_shoulder1").id]
        stuck, _, _ = step(joints=(elbow, 1.0))
        assert stuck >= 1
        env._target_index += 1  # past the top: no ratchet
        assert env._ratchet_step() == (0, 0.0, False) and env._ratchet_best is None
    finally:
        env.close()
    common = dict(dt=0.015, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0, lateral_speed=0.0,
                  ang_vel=np.zeros(3), action=np.zeros(2), prev_action=np.zeros(2), torque_power=0.0,
                  joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False)
    cfg = tasks.parkour_cfg().reward
    assert terms(cfg, ledge_stuck=2, **common)["ledge_ratchet"] == pytest.approx(-0.5)
    assert terms(cfg, ledge_stuck=1, **common)["ledge_ratchet"] == pytest.approx(-0.25)
    assert "ledge_ratchet" not in terms(cfg, ledge_stuck=0, **common)
    assert "ledge_ratchet" not in terms(RewardCfg(), ledge_stuck=2, **common)  # off by default


def test_ledge_ratchets_stop_at_their_goals():
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        index = int(np.flatnonzero(env.terrain.waypoint_on_top)[0])
        env._target_index = index
        top = env._waypoints[index]
        env.data.qpos[0:3] = (top[0] - 0.2, top[1], top[2] + 1.27)  # standing on the top, near its waypoint
        mujoco.mj_forward(env.model, env.data)
        env._ratchet_step()
        assert env._ratchet_step() == (0, 0.0, False)  # neither improved, both past their goals
    finally:
        env.close()


def test_ledge_best_pays_new_bests_once_and_never_charges_sinking():
    """``ledge_best``: a sink costs nothing and climbing back to the best pays nothing, a new best
    pays its metres, the height only up to its goal and the distance only from the wall's foot."""
    env = module_env("ledge", difficulty=0.0)
    env.cfg.reward = replace(env.cfg.reward, ledge_knee=False)  # the two APEX ratchets alone
    try:
        env.reset(seed=0)
        riser, top = _at_ledge(env, 1.0)  # the run-up: over 1.3 m from the top waypoint

        def step(dx=0.0, dz=0.0):
            env.data.qpos[0] += dx
            env.data.qpos[2] += dz
            mujoco.mj_forward(env.model, env.data)
            return env._ratchet_step()

        step()
        assert step(dx=0.4)[1] == 0.0  # closing in on the wall is progress's, not the ratchet's
        _, gain, _ = step(dx=0.3)  # 0.3 m nearer, from beyond 1.3 m to inside it
        distance = np.linalg.norm(top[:2] - env.data.subtree_com[env._root_body_id][:2])
        assert gain == pytest.approx(env.RATCHET_DISTANCE_FROM - distance, abs=1e-3)
        assert step(dz=-0.3)[1] == 0.0  # sinking costs nothing
        assert step(dz=0.3)[1] == 0.0  # and climbing back to the best pays nothing
        assert step(dz=0.1)[1] == pytest.approx(0.1, abs=1e-6)  # a new best pays its metres
        height = env._lower_body_com()[2]
        _, gain, _ = step(dz=top[2] + env.RATCHET_HEIGHT_GOAL - height + 0.5)  # far past the goal
        assert gain == pytest.approx(top[2] + env.RATCHET_HEIGHT_GOAL - height, abs=1e-6)
        assert step(dz=0.2)[1] == 0.0  # nothing above it
    finally:
        env.close()


def test_the_knee_ratchet_pays_a_knee_driven_up_and_onto_the_top_at_the_wall_only():
    """``ledge_knee`` (2026-11-05): a third ratchet pays a knee's rise to the top near the wall,
    then how far past the edge it gets, and charges standing at the wall; a knee lifted on the
    run-up counts for nothing, so a running stride is not paid. On a ledge under 0.75 m it counts
    from 0.40 m over the floor (2026-11-06): standing up out of the crouch is no knee drive."""
    from types import SimpleNamespace

    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env(ledge_level(0.75))
    try:
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))

        def knee_at(gap, dz=0.0, dx=0.0):  # the knees 0.3 m under the top, before dz
            _at_ledge(env, gap)  # its knees 0.12 m behind the base, level with the top
            env.data.qpos[0] += dx
            env.data.qpos[2] += dz - 0.3
            mujoco.mj_forward(env.model, env.data)
            return env._knee_up(ledge)

        assert env._knee_from(ledge) == env.KNEE_FROM
        assert env._knee_from(SimpleNamespace(rise=0.55)) == pytest.approx(-0.15)
        assert env._knee_from(SimpleNamespace(rise=1.35)) == env.KNEE_FROM
        assert knee_at(1.2, dz=0.2) == env.KNEE_FROM  # far from the wall
        assert env.KNEE_FROM < knee_at(0.1) < knee_at(0.1, dz=0.15) < 0.0  # driven up at the wall
        assert knee_at(0.1, dz=0.4) == 0.0  # over the top's height, short of the edge
        assert knee_at(0.1, dz=0.4, dx=0.6) == pytest.approx(env.KNEE_ON_GOAL)  # onto the top, to its goal

        def step(dz=0.0):
            env.data.qpos[2] += dz
            mujoco.mj_forward(env.model, env.data)
            return env._ratchet_step()

        for gap, at_wall in ((0.1, True), (1.2, False)):
            knee_at(gap)
            env._ratchet_best = None
            step()
            assert step()[0] == (3 if at_wall else 2)  # standing: the knee is charged only at the wall
            hips, knee = env._lower_body_com()[2], env._knee_up(ledge)
            stuck, gain, progressed = step(dz=0.1)  # a hop
            rise = env._lower_body_com()[2] - hips
            assert progressed and gain == pytest.approx(rise + env._knee_up(ledge) - knee, abs=1e-6)
            assert (env._knee_up(ledge) > knee) == at_wall
        env.cfg.reward = replace(env.cfg.reward, ledge_knee=False)  # off: the two ratchets as before
        knee_at(0.1)
        env._ratchet_best = None
        step()
        assert step()[0] == 2
    finally:
        env.close()


def test_climbs_ledge_terms_pay_only_the_climb_at_the_wall():
    """On a ledge (Climb's and, since the ledge rules are shared, Procedural's): at the wall below
    the edge (mantling) only the climb's progress and the costs of falling and hitting count, and
    anywhere on the ledge module living, upright and facing the waypoint pay nothing; the plain
    locomotion rewards, without the rules, keep every term."""
    from g1_parkour.mdp.rewards import MANTLE_TERMS, RewardCfg, terms

    common = dict(dt=0.015, progress=0.01, heading_alignment=1.0, upright=1.0, height_error=0.1, lateral_speed=0.3,
                  ang_vel=np.array([2.0, 1.0, 0.0]), action=np.ones(2), prev_action=np.zeros(2), torque_power=0.0,
                  joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False,
                  ledge_gain=0.05, pose_gain=0.5, vertical_rate=0.2, impact_excess=0.5)
    climb, plain = tasks.climb_cfg().reward, RewardCfg(**tasks.LOCOMOTION_REWARDS, velocity_tracking=1.5)
    # Procedural's reward is Climb's but for the cat leap's own terms, which act on leaps alone.
    assert replace(tasks.parkour_cfg().reward, **dict.fromkeys(tasks.CAT_LEAP_REWARDS, 0.0)) == climb
    out = terms(climb, **common)
    assert out["ledge_best"] == pytest.approx(5.0) and out["stage_pose"] == pytest.approx(5.0)
    assert "ledge_best" not in terms(plain, **common) and "stage_pose" not in terms(plain, **common)
    style = ("alive", "upright", "heading", "angular_velocity", "lateral_velocity", "action_rate", "ctrl_cost",
             "base_height")
    assert all(out.get(k, 0.0) != 0.0 for k in style)  # off the ledge: every term
    on_ledge = terms(climb, climbing=True, **common)
    assert all(on_ledge.get(k, 0.0) == 0.0 for k in ("alive", "upright", "heading"))
    assert on_ledge["action_rate"] == out["action_rate"]  # the costs still count there
    mantling = terms(climb, climbing=True, mantling=True, fell=True, **{k: v for k, v in common.items() if k != "fell"})
    assert set(k for k, v in mantling.items() if v != 0.0) <= MANTLE_TERMS
    for kept in ("progress", "vertical_progress", "ledge_best", "stage_pose", "body_impact", "fall_penalty"):
        assert mantling[kept] != 0.0
    plain_mantling = terms(plain, climbing=True, mantling=True, **common)
    assert all(plain_mantling.get(k, 0.0) == out[k] for k in style)


def test_ledge_mantles_at_its_wall_until_the_lower_body_is_over_the_edge():
    from g1_parkour.terrain.actors import LedgeActor

    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        _at_ledge(env, 1.0)
        assert ledge.relaxes_posture(env) and not ledge.mantling(env)  # the run-up
        _at_ledge(env, 0.3)
        assert ledge.mantling(env)
        ledge.passed_edge = True
        assert not ledge.mantling(env)
    finally:
        env.close()


def _place_pose(env, pose):
    """Put the robot in stage ``pose`` (a ``ClimbState``) on the course's ledge, at rest."""
    from g1_parkour.terrain.actors import LedgeActor

    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    env.data.qpos[0:3] = pose.offset + (ledge.riser_x, ledge.y, ledge.top_z)
    env.data.qpos[3:7] = pose.qpos[:4]
    env.data.qpos[env._robot_qpos_adr] = pose.qpos[4:]
    mujoco.mj_forward(env.model, env.data)


def test_pose_score_pays_each_stage_reached_once_on_either_side():
    """The ratchet: only a new best pays (``stage_pose_two_sided`` off, as through climb_0.0.6)."""
    from types import SimpleNamespace

    from g1_parkour.climb_starts import CLIMB_ORDER, stage_pose

    env = climb_env()
    env.cfg.reward = replace(env.cfg.reward, stage_pose_two_sided=False)
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        rise = next(a for a in env._actors if hasattr(a, "riser_x")).rise
        assert env._pose_stage == CLIMB_ORDER.index("crouch")
        assert env._pose_step() == 0.0  # the first step only sets the best
        _place_pose(env, stage_pose("press", rise))
        gain = env._pose_step()
        assert gain > 0.5 and env._pose_stage == CLIMB_ORDER.index("press")  # the next stage reached
        assert env._pose_step() == 0.0  # holding it earns nothing more
        _place_pose(env, stage_pose("crouch", rise))
        assert env._pose_step() == 0.0  # slipping back costs nothing
        _place_pose(env, stage_pose("press", rise))
        assert env._pose_step() == 0.0  # and reaching it again pays nothing
        # The other side's knee counts as well, and a stage skipped to pays for both.
        env.reset(seed=0, options={"climb_stage": "crouch"})
        env._pose_step()
        _place_pose(env, env._stage_pose("push_up", rise, SimpleNamespace(random=lambda: 0.9)))  # mirrored
        assert env._pose_step() > 1.5 and env._pose_stage == CLIMB_ORDER.index("push_up")
        # Nothing past the last stage, nor away from the wall.
        env.reset(seed=0, options={"climb_stage": "kneel"})
        assert env._pose_step() == 0.0 and env._pose_step() == 0.0
        env.reset(seed=0, options={"climb_stage": "crouch"})
        env.data.qpos[0] -= 2.0
        mujoco.mj_forward(env.model, env.data)
        assert env._pose_step() == 0.0 and env._pose_best is None
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_an_open_pit_drops_the_floor_and_the_next_start_closes_it(difficulty):
    """A pit (``LedgeActor.open_pit``, kept for the shelved hang, ``OVER_PIT``) drops the floor
    before the riser to 2 m under the top on any ledge (0.75 or 1.35 m), as the height scans see
    it; the next start has the floor back, level with the run-in."""
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env(difficulty)
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        pit = ledge.pit_geom
        ledge.open_pit(env, True)
        mujoco.mj_forward(env.model, env.data)
        assert ledge.pit_open
        assert env.model.geom_pos[pit, 2] + env.model.geom_size[pit, 2] == pytest.approx(ledge.top_z - ledge.PIT_FLOOR)
        assert env._terrain_height_below((ledge.riser_x - 0.3, ledge.y), ledge.top_z) == pytest.approx(
            ledge.top_z - ledge.PIT_FLOOR, abs=1e-6)
        for stage in ("crouch", "push_up", "kneel"):
            env.reset(seed=1, options={"climb_stage": stage})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            assert not ledge.pit_open
            floor = ledge.top_z - ledge.rise
            assert env.model.geom_pos[ledge.pit_geom, 2] + env.model.geom_size[ledge.pit_geom, 2] == pytest.approx(floor)
    finally:
        env.close()


def test_a_state_saved_over_the_pit_starts_over_it_again():
    """A climb state saved over an open pit (the shelved hang's) replays with the pit open, any
    other with the floor in place. climb_0.0.7 replayed hang states with the floor back: the hips
    started up to 15 cm inside it, -70k to -250k body_impact an episode."""
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env()
    try:
        env.cfg.terrain.curriculum = True
        env.reset(seed=0, options={"climb_stage": "push_up"})
        next(a for a in env._actors if isinstance(a, LedgeActor)).open_pit(env, True)
        env.step(np.zeros(env.action_space.shape))  # an arm and a knee on the top
        env._save_climb_states()
        state = env._climb_starts.states[0]
        assert state.over_pit
        env._climb_starts.states.clear()
        env._climb_starts.add(state)
        env.cfg.events = replace(env.cfg.events, climb_stage_share=0.0, module_start_share=1.0, climb_start_share=1.0)
        for over_pit in (True, False):
            state.over_pit = over_pit
            env.reset(seed=0)
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            np.testing.assert_allclose(env.root_pos, state.offset + (ledge.riser_x, ledge.y, ledge.top_z), atol=1e-9)
            assert ledge.pit_open == over_pit
    finally:
        env.close()


def test_two_sided_pose_score_pays_each_step_closer_and_charges_each_step_back():
    """Climb's pose score is a potential (climb_0.0.7): closing on the next pose pays, drawing back
    costs as much, so rocking between two poses nets zero; an ending repays the falls from the
    best not made good, so an episode earns its best less its start, however it moved."""
    from g1_parkour.climb_starts import CLIMB_ORDER, stage_pose

    env = climb_env()
    assert env.cfg.reward.stage_pose_two_sided
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        rise = next(a for a in env._actors if hasattr(a, "riser_x")).rise
        assert env._pose_step() == 0.0  # the first step only sets the score
        _place_pose(env, stage_pose("press", rise))
        up = env._pose_step()
        assert up > 0.5 and env._pose_stage == CLIMB_ORDER.index("press")
        assert env._pose_step() == 0.0  # holding earns nothing
        _place_pose(env, stage_pose("crouch", rise))
        back = env._pose_step()
        assert back < 0.0  # drawing back is charged
        _place_pose(env, stage_pose("press", rise))
        assert env._pose_step() == pytest.approx(-back)  # and coming back again repays just that
        _place_pose(env, stage_pose("crouch", rise))
        env._pose_step()
        debt = env._pose_best - env._pose_score
        assert debt == pytest.approx(-back)
        # The ending repays it: falling back from press costs none of what reaching it paid.
        env._evaluate = lambda *a, **k: (0.0, {}, True, "bad_orientation")
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert terminated and info["reward/stage_pose"] == pytest.approx(env.cfg.reward.stage_pose * debt)
    finally:
        env.close()


def test_a_held_stage_start_reaches_no_further_stage():
    """Each stage's reach is half the distance to its nearest neighbour, so a start (jittered,
    either side) never counts the next stage reached for free."""
    from g1_parkour.climb_starts import CLIMB_ORDER, TARGET_ONLY

    env = climb_env()
    try:
        for stage in [stage for stage in CLIMB_ORDER[:-1] if stage not in TARGET_ONLY]:
            for seed in range(4):
                env.reset(seed=seed, options={"climb_stage": stage})
                env._pose_step()
                assert env._pose_stage == CLIMB_ORDER.index(stage)
    finally:
        env.close()


def test_climb_stalls_after_1_5_s_at_the_wall_without_an_arm_on_the_top(monkeypatch):
    from g1_parkour.terrain.actors import LedgeActor

    assert tasks.parkour_cfg().termination.ledge_touch_steps == 100  # Procedural's ledges too (ledge_rules)
    env = climb_env()
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        limit = env.cfg.termination.ledge_touch_steps
        assert limit == 100 and ledge.mantling(env)
        assert ledge.terminates(env) == ""  # the hands on the top
        monkeypatch.setattr(env, "_touching_terrain", lambda *a, **k: False)
        assert [ledge.terminates(env) for _ in range(limit)][-2:] == ["", "stall"]
        ledge.untouched = 0
        ledge.passed_edge = True  # over the edge: the arms may leave the top
        assert all(ledge.terminates(env) == "" for _ in range(limit + 1))
    finally:
        env.close()


def test_stage_starts_turn_and_shift_along_the_ledge_within_their_ranges():
    from g1_parkour import mdp as parkour_mdp
    from g1_parkour.climb_starts import stage_pose
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env()
    try:
        events = env.cfg.events
        assert (events.stage_yaw_range, events.stage_lateral_range) == (0.1, 0.1)
        yaws, shifts = [], []
        for seed in range(20):
            env.reset(seed=seed, options={"climb_stage": "crouch"})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            pose = stage_pose("crouch", ledge.rise)
            yaw = parkour_mdp.yaw_from_quat(env.root_quat)
            base = parkour_mdp.yaw_from_quat(pose.qpos[:4])
            turn = min(abs(yaw - base), abs(yaw + base))  # either side
            shift = min(abs(env.root_pos[1] - ledge.y - side * pose.offset[1]) for side in (1, -1))
            assert turn <= 0.1 + 1e-6 and shift <= 0.1 + 1e-6
            yaws.append(turn)
            shifts.append(shift)
        assert max(yaws) > 0.05 and max(shifts) > 0.05  # not the same start every time
    finally:
        env.close()


@pytest.mark.parametrize("reason", ["stall", "bad_orientation"])
def test_climb_repays_drops_on_a_stall_as_on_a_fall(monkeypatch, reason):
    """Both cost the same under ``ledge_forfeit`` (climb_0.0.7); climb_0.0.5-0.0.6 charged a
    stall the height let go."""
    env = climb_env()
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        monkeypatch.setattr(env, "_evaluate", lambda *a, **k: (0.0, {}, True, reason))
        env._vertical_debt = 0.2
        _, reward, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert terminated
        refund = env.cfg.reward.vertical_progress * env._vertical_debt / env.dt
        assert reward == pytest.approx(refund)
        assert refund > 10.0
    finally:
        env.close()

@pytest.mark.parametrize("fall_at", [1, 120, None])
def test_climb_charges_any_ending_at_the_ledge_what_waiting_out_the_stall_would(monkeypatch, fall_at):
    """Under ``ledge_forfeit`` toppling off at once, after a while, or waiting for the stall all
    cost the same: a fall's penalty and the stuck charges up to the stall clock's end. Only
    progress, which the ratchets do not charge, costs less (climb_0.0.7)."""
    env = climb_env()
    env.cfg.termination = replace(env.cfg.termination, ledge_touch_steps=None)
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})

        def stuck_step():
            env._ratchets_open = 2
            return 2, 0.0, False

        monkeypatch.setattr(env, "_ratchet_step", stuck_step)
        steps = []

        def check(cfg, **kwargs):  # no real ending but a fall at fall_at and the stall
            steps.append(1)
            if fall_at is not None and len(steps) == fall_at:
                return True, "bad_orientation"
            return kwargs["stall_counter"] >= cfg.stall_steps, "stall" if kwargs["stall_counter"] >= cfg.stall_steps else ""

        monkeypatch.setattr(mdp, "check", check)
        cost = 0.0
        while True:
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            cost += info.get("reward/ledge_ratchet", 0.0) + info.get("reward/fall_penalty", 0.0)
            if terminated or truncated:
                break
        assert terminated and info["termination"] == ("stall" if fall_at is None else "bad_orientation")
        stall = env.cfg.termination.stall_steps
        assert cost == pytest.approx(2 * stall * env.cfg.reward.ledge_ratchet + env.cfg.reward.fall_penalty)
    finally:
        env.close()


@pytest.mark.parametrize("rising", [False, True, "closing"])
def test_a_climb_stalls_after_climb_stall_steps_at_the_wall_without_a_new_best_height(monkeypatch, rising):
    """Climb only (climb_0.0.8): at the wall, ``climb_stall_steps`` steps without the lower body
    beating its best height end the climb as a stall; a climb still rising goes on, and so does
    one closing on the next stage pose with the hips level (climb_0.0.9)."""
    assert tasks.parkour_cfg().termination.climb_stall_steps == 75  # Procedural's ledges too (ledge_rules)
    assert tasks.climb_cfg().termination.climb_stall_steps == 75
    env = climb_env()
    env.cfg.termination = replace(env.cfg.termination, climb_stall_steps=5, ledge_touch_steps=None)
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        top = env._target()[2]
        heights = iter(top - 0.5 + 0.01 * np.arange(100) * (rising is True))
        monkeypatch.setattr(env, "_lower_body_com", lambda: np.array([0.0, 0.0, next(heights)]))
        # every pose 0.3 m off, closing 5 mm a step: out of reach for 20; or not closing at all
        distances = iter(0.3 - 0.005 * np.arange(100) * (rising == "closing"))
        monkeypatch.setattr(env, "_pose_distances", lambda ledge: np.full(len(env._pose_order), next(distances)))
        steps = 0
        while steps < 20:
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            steps += 1
            if terminated or truncated:
                break
        if rising:
            assert steps == 20 and env._height_stall == 0
        else:  # the first step sets the best, the next starts the clock at 0
            assert terminated and info["termination"] == "stall" and steps == 5 + 2
    finally:
        env.close()


def test_a_climb_forfeits_the_steps_left_on_the_sooner_stall_clock():
    env = climb_env()
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        stall = env.cfg.termination.stall_steps
        env._stall_counter, env._height_stall = 100, None
        assert env._stall_steps_left() == stall - 100  # away from the wall: the stall clock
        env._height_stall = 30
        assert env._stall_steps_left() == min(stall - 100, env.cfg.termination.climb_stall_steps - 30)
    finally:
        env.close()


def _at_ledge(env, gap):
    """Put the robot ``gap`` m before the ledge's riser, heading for its top waypoint."""
    from g1_parkour.terrain.parkour import LEDGE_TOP_WAYPOINT

    index = int(np.flatnonzero(env.terrain.waypoint_on_top)[0])
    env._target_index = index
    top = env._waypoints[index]
    riser = top[0] - LEDGE_TOP_WAYPOINT
    env.data.qpos[0:3] = (riser - gap, top[1], 1.27)
    mujoco.mj_forward(env.model, env.data)
    return riser, top


def test_ledge_relaxes_terminations_and_stumbles_only_near_its_wall():
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        from g1_parkour.terrain.parkour import LEDGE_TOP_WAYPOINT

        term = env.cfg.termination
        crawl = env.robot.healthy_height_range[0] * term.crawl_bad_height_scale
        climb = env.robot.healthy_height_range[0] * term.climb_bad_height_scale
        standing = env.robot.healthy_height_range[0] * term.bad_height_scale
        _at_ledge(env, 3.0)  # out of the scan's sight of the wall
        assert env._update_height_floor(0.0) == pytest.approx(standing) and not env._climbing
        _at_ledge(env, 1.2)  # the scan sees the wall: a climb's rules
        assert env._update_height_floor(0.0) == pytest.approx(climb) and env._climbing
        assert env._orientation_limit == pytest.approx(term.crawl_orientation_limit)

        # Mid-mantle: hips just over the edge, 0.17 m above the top, legs hanging. The terrain
        # below the root is the top now, and a crawl's floor would end the climb right here.
        riser, top = _at_ledge(env, -0.05)
        env.data.qpos[2] = top[2] + 0.17
        mujoco.mj_forward(env.model, env.data)
        surface = env._terrain_height_below(env.root_pos[:2], env.root_pos[2] + 0.1)
        assert surface == pytest.approx(top[2], abs=0.01)
        assert climb < env.root_pos[2] - surface < crawl
        assert env._update_height_floor(surface) == pytest.approx(climb)

        # Past the module the crawl's floor is back, for its relief steps: the ledge's own
        # floor holds only on the ledge.
        _at_ledge(env, -(LEDGE_TOP_WAYPOINT + 0.7))
        assert env._update_height_floor(0.0) == pytest.approx(crawl) and not env._climbing
    finally:
        env.close()


def test_ledge_holds_the_speed_command_at_the_wall_until_the_top_is_reached(monkeypatch):
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        _at_ledge(env, 1.2)
        assert env.command_speed > 0.0  # still walking up to it
        _at_ledge(env, 0.3)
        assert env.command_speed > 0.0  # hands still short of the wall (climb_0.0.1 stopped here)
        _at_ledge(env, 0.15)
        assert env.command_speed == 0.0  # at the wall: the climb asks no speed
        env._target_index += 1  # the top reached
        assert env.command_speed > 0.0
        env._target_index -= 1
        _at_ledge(env, 0.3)
        arm_on_top = lambda geoms, z=-np.inf, **kw: geoms is env._arm_geom_ids and z > 0.5  # noqa: E731
        monkeypatch.setattr(env, "_touching_terrain", arm_on_top)
        assert env.command_speed == 0.0  # a forearm or hand on the top holds it too
    finally:
        env.close()


def test_a_held_ledge_shows_the_policy_its_approach_speed_not_a_stop():
    """The hold is the rewards' business: the observation keeps the course's speed, so a 0 that
    procedural_0.0.14's zero-command episodes taught to mean "stand still" never shows at the wall."""
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        speed = env.observation_slices()["speed_command"]
        _at_ledge(env, 0.15)
        assert env._speed_held() and env.command_speed == 0.0
        assert env._course_speed() > 0.0
        assert env._compute_observation()[speed] == pytest.approx([env._course_speed()])
    finally:
        env.close()


@pytest.mark.parametrize("make, low, high", [(tasks.climb_cfg, 2.0, 5.0), (tasks.cat_leap_cfg, 3.0, 6.0),
                                             (tasks.vertical_ramp_cfg, 4.0, 7.0)])
def test_climb_and_cat_leap_draw_one_speed_per_module_and_each_waypoint_near_it(make, low, high):
    """``course_speed_range`` (the user, 2026-12-13/14): one speed per module drawn from the range
    (Climb's 2-5 m/s, CatLeap's 3-6, VerticalRamp's 4-7 from vertical_ramp_0.0.8), the start pad's and the finish's the module's too, then each
    waypoint within 10% of it, kept in the range; so neighbouring targets stay close, the first and
    last vary with the course, and the profile's command never asks under the range off the wall.
    No speed curriculum to step it down while every attempt fails (climb_0.0.2's fell from 0.6 to
    0.5). At the wall the climb still asks 0 (``LedgeActor.holds_speed``)."""
    from g1_parkour.terrain.parkour import LEDGE_TOP_WAYPOINT

    cfg = make()
    assert not cfg.skill_speed_curriculum and cfg.course_speed_range == (low, high)
    assert cfg.course_speed_jitter == 0.1
    assert tasks.parkour_cfg().course_speed_range is None  # Procedural's speeds are its own
    cfg.events = type(cfg.events)(reset_noise_scale=0.0)
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    try:
        firsts, lasts = [], []
        for seed in range(40):
            env.reset(seed=seed)
            speeds = env._waypoint_speeds
            assert env.terrain.modules[1:] and len(env.terrain.modules) == 2  # one module: one speed
            assert np.all((speeds >= low) & (speeds <= high)), speeds
            assert speeds.max() / speeds.min() <= 1.1 / 0.9 + 1e-9, speeds  # all within 10% of one speed
            assert env.terrain.waypoint_modules[0] == 0 and env.terrain.waypoint_modules[-1] == -1
            firsts.append(speeds[0])
            lasts.append(speeds[-1])
            assert np.all(env._entry_speeds >= low - 1e-9)
        assert np.ptp(firsts) > 0.5 * (high - low) and np.ptp(lasts) > 0.5 * (high - low)
        assert not env._skill_speed  # no speed level to step down
        index = int(np.flatnonzero(env.terrain.waypoint_on_top)[0])
        top = env._waypoints[index]
        env._target_index = index
        env.data.qpos[0] = top[0] - LEDGE_TOP_WAYPOINT - 0.5  # running in, 0.5 m out
        mujoco.mj_forward(env.model, env.data)
        assert env.command_speed == 0.0 or env.command_speed >= low - 1e-9
    finally:
        env.close()


def test_holding_still_at_a_held_ledge_pays_no_velocity_tracking():
    """climb_0.0.1 (2026-10-28) waited at the wall: a zero command paid ~1.5 a step for standing
    still there, against the ratchets' 0.5."""
    from g1_parkour.mdp.rewards import terms

    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        assert env.cfg.reward.velocity_tracking > 0.0
        zero = np.zeros(env.model.nu)
        _at_ledge(env, 0.15)
        env.data.qvel[:] = 0.0
        assert env._speed_held()
        _, held, _, _ = env._evaluate(zero, 0.0, False)
        assert "velocity_tracking" not in held
        _at_ledge(env, 1.2)  # walking up to it, the command tracked as before
        assert not env._speed_held()
        _, walking, _, _ = env._evaluate(zero, 0.0, False)
        assert walking["velocity_tracking"] > 0.0
    finally:
        env.close()
    common = dict(dt=0.015, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0, lateral_speed=0.0,
                  ang_vel=np.zeros(3), action=np.zeros(2), prev_action=np.zeros(2), torque_power=0.0,
                  joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False, target_speed=0.0)
    cfg = tasks.parkour_cfg().reward
    assert terms(cfg, **common)["velocity_tracking"] == pytest.approx(cfg.velocity_tracking)  # a zero-command episode
    assert "velocity_tracking" not in terms(cfg, speed_held=True, **common)


def test_ledge_stall_counts_steps_without_a_new_best_height_or_distance():
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        _at_ledge(env, 0.3)
        zero = np.zeros(env.model.nu)
        for _ in range(5):
            env._evaluate(zero, 0.0, False)
        assert env._stall_counter >= 3  # standing at the wall
        env.data.qpos[2] += 0.05
        mujoco.mj_forward(env.model, env.data)
        env._evaluate(zero, 0.0, False)
        assert env._stall_counter == 0  # higher than ever
    finally:
        env.close()


def test_ledge_lift_fades_with_height_and_needs_an_arm_on_the_top(monkeypatch):
    from g1_parkour.terrain.actors import AirLiftActor
    from g1_parkour.terrain.parkour import LEDGE_ASSIST_SHARE

    # Full to 0.75 m, gone from 1.05 m.
    for height, share in ((0.55, LEDGE_ASSIST_SHARE), (0.75, LEDGE_ASSIST_SHARE), (0.9, LEDGE_ASSIST_SHARE / 2),
                          (1.05, None), (1.55, None)):
        out = MODULES["ledge"](np.random.default_rng(0), ledge_level(height), Cursor())
        lifts = [a for a in out.actors if isinstance(a, AirLiftActor)]
        assert (lifts[0].share if lifts else None) == (pytest.approx(share) if share else None)
    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        lift = next(a for a in env._actors if isinstance(a, AirLiftActor))
        _at_ledge(env, 0.3)
        assert lift.force(env) == 0.0  # no arm on the top: no help
        monkeypatch.setattr(AirLiftActor, "arm_on_top", lambda self, env: True)
        assert 0.0 < lift.force(env) < lift.weight  # helps, never floats it
    finally:
        env.close()


def test_training_may_start_at_a_ledges_foot_and_evaluation_never_does():
    from g1_parkour.terrain.parkour import LEDGE_START_GAP, LEDGE_TOP_WAYPOINT

    env = module_env("ledge", difficulty=0.0)
    try:
        env.cfg.events.module_start_share = 1.0
        env.reset(seed=0)
        assert env._target_index == 0  # curriculum off (evaluation): the start pad
        env.cfg.terrain.curriculum = True
        env.reset(seed=0)
        index = int(np.flatnonzero(env.terrain.waypoint_on_top)[0])
        assert env._target_index == env._start_target_index == index
        riser = env._waypoints[index][0] - LEDGE_TOP_WAYPOINT
        assert env.root_pos[0] == pytest.approx(riser - LEDGE_START_GAP)
        assert env._module_results == []  # the skipped start pad is not failed
    finally:
        env.close()


def test_ledge_lift_shows_an_arrow_while_it_pushes(monkeypatch):
    from g1_parkour.terrain.actors import AirLiftActor

    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        lift = next(a for a in env._actors if isinstance(a, AirLiftActor))
        _at_ledge(env, 0.3)
        lift.before_step(env)
        assert lift.markers(env) == []  # no arm on the top: no push, no arrow
        monkeypatch.setattr(AirLiftActor, "arm_on_top", lambda self, env: True)
        lift.before_step(env)
        (arrow,) = lift.markers(env)
        share = lift.force(env) / lift.weight
        assert arrow["type"] == mujoco.mjtGeom.mjGEOM_ARROW and arrow.get("group", 4) == 4
        assert arrow["label"] == f"lift {share:.0%} of weight"
        assert arrow["size"][2] == pytest.approx(0.2 + 0.6 * share)
    finally:
        env.close()



def test_a_ledge_below_its_trailing_level_goes_last_and_other_courses_are_unchanged():
    """While the robot cannot climb yet, ledges go after every other module (a failed ledge ends
    the course); from the trailing level on, and for courses without a ledge, nothing changes.
    (A deferred ledge is built later, so the draws after it differ: the same mix, other courses.)"""
    skills = ("run", "gap", "ledge")
    weights = {"run": 1.0, "gap": 1.0, "ledge": 1.0}
    for seed in range(20):
        common = dict(num_modules=6, skills=skills, skill_weights=weights)
        low = make_parkour(np.random.default_rng(seed), skill_difficulty={"ledge": 0.2},
                           trailing_skills={"ledge": 0.5}, **common)
        modules = low.modules[1:]
        if "ledge" in modules:
            first = modules.index("ledge")
            assert all(m == "ledge" for m in modules[first:])  # every ledge after the rest
        plain = make_parkour(np.random.default_rng(seed), skill_difficulty={"ledge": 0.2}, **common)
        level = make_parkour(np.random.default_rng(seed), skill_difficulty={"ledge": 0.6},
                             trailing_skills={"ledge": 0.5}, **common)
        assert level.modules == make_parkour(np.random.default_rng(seed), skill_difficulty={"ledge": 0.6}, **common).modules
        if "ledge" not in low.modules:  # nothing deferred: drawn and built exactly as before
            assert low.modules == plain.modules
            np.testing.assert_allclose(low.waypoints, plain.waypoints)


def test_ledge_milestone_pays_once_when_the_lower_body_gets_over_the_edge():
    from g1_parkour.terrain.actors import LedgeActor

    env = module_env("ledge", difficulty=0.0)
    try:
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        _at_ledge(env, 0.3)
        assert not ledge.over_edge(env) and not ledge.milestone(env)
        env.data.qpos[0:3] = (ledge.riser_x + 0.5, ledge.y, ledge.top_z + 1.27)  # standing on the top
        mujoco.mj_forward(env.model, env.data)
        assert ledge.over_edge(env)
        assert ledge.milestone(env) and not ledge.milestone(env)  # once
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        assert not ledge.passed_edge  # each episode afresh
    finally:
        env.close()


def test_head_contact_and_upper_body_impacts_are_charged_and_landing_feet_are_not():
    env = module_env("run", difficulty=0.0)
    try:
        env.reset(seed=0)
        floor = env._waypoints[0][2]
        # Face down onto the floor at 3 m/s: the head touches it, the torso hits it hard.
        env.data.qpos[0:3] = (2.0, 0.0, floor + 0.25)
        env.data.qpos[3:7] = (np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0)
        env.data.qvel[:] = 0.0
        env.data.qvel[2] = -3.0
        head, impact = False, 0.0
        for _ in range(40):
            mujoco.mj_step(env.model, env.data)
            head |= env._touching_terrain(env._head_geom_ids)
            impact = max(impact, env._body_impact_excess())
        assert head and impact > 0.0
        # Feet first from 0.4 m: a hard landing, but on the feet alone.
        env.reset(seed=0)
        env.data.qpos[2] += 0.4
        mujoco.mj_forward(env.model, env.data)
        impact = 0.0
        for _ in range(30):
            mujoco.mj_step(env.model, env.data)
            impact = max(impact, env._body_impact_excess())
        assert impact == 0.0
    finally:
        env.close()
    from g1_parkour.mdp.rewards import terms

    common = dict(dt=0.015, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0, lateral_speed=0.0,
                  ang_vel=np.zeros(3), action=np.zeros(2), prev_action=np.zeros(2), torque_power=0.0,
                  joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False)
    out = terms(tasks.parkour_cfg().reward, ledge_milestone=True, head_touch=True, impact_excess=0.5, **common)
    assert out["ledge_milestone"] == pytest.approx(20.0)
    assert out["head_contact"] == pytest.approx(-1.0) and out["body_impact"] == pytest.approx(-0.5)


def test_climb_starts_match_the_ledge_height_and_favour_failed_climbs():
    from g1_parkour.climb_starts import ClimbStarts, ClimbState

    starts = ClimbStarts(failure_weight=3.0, rise_tolerance=0.02)
    blank = dict(offset=np.zeros(3), qpos=np.zeros(4), qvel=np.zeros(6), event="arm")
    passed = starts.add(ClimbState(rise=0.80, failed=False, **blank))
    failed = starts.add(ClimbState(rise=0.81, **blank))
    starts.add(ClimbState(rise=1.00, **blank))
    rng = np.random.default_rng(0)
    assert starts.sample(rng, 0.60) is None  # no ledge that low saved
    draws = [starts.sample(rng, 0.80) for _ in range(4000)]
    assert {id(d) for d in draws} == {id(passed), id(failed)}  # the 1.00 m ledge's never
    assert sum(d is failed for d in draws) / len(draws) == pytest.approx(0.75, abs=0.03)


def test_a_climb_saves_its_states_relative_to_the_ledge_and_a_later_episode_starts_from_one():
    from g1_parkour.terrain.actors import LedgeActor

    env = module_env("ledge", difficulty=0.0)
    try:
        env.cfg.terrain.curriculum = True
        env.cfg.events.module_start_share = 0.0
        env.cfg.events.climb_start_share = 1.0
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        index = int(np.flatnonzero(env.terrain.waypoint_on_top)[0])
        env._target_index = index
        # Over the edge on the top: saved as "over", failed until the climb passes.
        env.data.qpos[0:3] = (ledge.riser_x + 0.5, ledge.y, ledge.top_z + 1.0)
        mujoco.mj_forward(env.model, env.data)
        env._save_climb_states()
        env._save_climb_states()  # once per climb
        (state,) = env._climb_starts.states
        assert state.event == "over" and state.failed and state.rise == pytest.approx(ledge.rise)
        np.testing.assert_allclose(state.offset, (0.5, 0.0, 1.0), atol=1e-9)
        # The next episode on a ledge of the same height may start there instead of at its foot.
        env.cfg.events.module_start_share = 1.0
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        assert env._target_index == index
        np.testing.assert_allclose(env.root_pos, (ledge.riser_x + 0.5, ledge.y, ledge.top_z + 1.0), atol=1e-9)
        assert ledge.passed_edge  # already over it: no free milestone
        # Evaluation never does.
        env.cfg.terrain.curriculum = False
        env.reset(seed=0)
        assert env._target_index == 0
    finally:
        env.close()


def ledge_level(height: float) -> float:
    """The ledge level (``skill_difficulty``) that builds a ledge ``height`` m high."""
    from g1_parkour.terrain.parkour import LEDGE_HEIGHT

    return (height - LEDGE_HEIGHT[0]) / (LEDGE_HEIGHT[1] - LEDGE_HEIGHT[0])


def climb_env(difficulty=0.0, motions=False) -> ParkourEnv:
    """A Climb course at ledge level ``difficulty``; its stage starts the still poses unless
    ``motions`` (``EventCfg.stage_motion_share`` as configured)."""
    cfg = tasks.climb_cfg()
    cfg.terrain.skill_difficulty = {"ledge": difficulty}
    cfg.terrain.skill_review_share = cfg.terrain.skill_preview_share = 0.0
    cfg.terrain.skill_review_shares = {}
    if not motions:
        cfg.events = replace(cfg.events, stage_motion_share=0.0)
    return ParkourEnv(cfg)


@pytest.mark.parametrize("height", [0.55, 0.67, 0.75, 0.838, 1.55])
def test_stage_poses_rest_on_any_ledge_short_of_its_top_waypoint(height):
    """Each stage pose, as drawn and mirrored, rests on the ledge (nothing sunk in, nothing on the
    floor below it but the feet of the poses standing on it, at most a 5 cm step above it; legs
    may rest on the riser), inside its relaxed rules, aimed at the top waypoint and not already on
    it. 0.67 m and 0.838 m are between the heights the floor poses are made for; 0.55 m and 0.75 m
    the lowest the poses for 0.55 m and for any ledge are drawn on; 1.55 m the tallest. Crouch and takeoff stand on the floor at any height, takeoff's hands off the ledge. Only
    the stages started still: a target-only one starts moving, along a recorded push."""
    from g1_parkour.climb_starts import CLIMB_STAGES, TARGET_ONLY
    from g1_parkour.terrain.actors import LedgeActor
    from g1_parkour.terrain.parkour import LEDGE_HEIGHT

    env = climb_env(ledge_level(height))
    try:
        for stage in [stage for stage in CLIMB_STAGES if stage not in TARGET_ONLY]:
            for seed in range(4):  # both sides
                env.reset(seed=seed, options={"climb_stage": stage})
                ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
                assert ledge.rise == pytest.approx(height)
                assert env._on_top_target() and env._start_stage == stage
                assert not env._standing_at_target(on_top=True)
                assert ledge.relaxes_posture(env)
                # The arms rest on the top, or are lifted up to a centimetre by the start's joint
                # jitter: the lift (where the level has one) is on from the start or as they settle.
                top = next(g for g in range(env.model.ngeom) if env.model.geom(g).name.startswith("ledge_")
                           and not env.model.geom(g).name.startswith("ledge_run"))
                arms = min(mujoco.mj_geomDistance(env.model, env.data, g, top, 0.1, None) for g in env._arm_geom_ids)
                assert arms > 0.05 if stage == "takeoff" else arms < 0.01  # takeoff's swung back for the jump
                contacts = env.data.contact[: env.data.ncon]
                assert min([c.dist for c in contacts] or [0.0]) > -0.01
                # Below the top only legs against the riser's face, and the floor poses' feet.
                low = [c for c in contacts if c.pos[2] <= ledge.top_z - 0.05 and abs(c.pos[0] - ledge.riser_x) >= 0.02]
                standing = {"crouch": np.inf, "takeoff": np.inf}
                if ledge.rise < standing.get(stage, 0.0):  # the feet on the floor
                    feet = [env.model.geom(f"{side}_foot").id for side in ("right", "left")]
                    assert all(c.geom1 in feet or c.geom2 in feet for c in low)
                    floor = ledge.top_z - ledge.rise
                    soles = [env.data.geom_xpos[g][2] - env.model.geom_size[g][0] for g in feet]
                    assert all(floor - 0.01 < sole < floor + 0.06 for sole in soles)
                else:
                    assert not low  # on the top or against the riser, never the floor
                _, _, terminated, _, _ = env.step(np.zeros(env.action_space.shape))
                assert not terminated
    finally:
        env.close()


@pytest.mark.parametrize("stage", ["squat", "kneel", "push_up", "crouch"])
def test_stage_poses_balance_where_they_start(stage):
    """Held rigid from its start (turned and moved along the ledge, either side), each pose stays
    put on its contacts: climb_0.0.2-0.0.4's knee pose rolled off the ledge's side on its own and
    its support and leg_up slid back off the wall, and climb_0.0.2-0.0.5's press, hanging behind
    its hands, slid back 0.23 m. The joints are not jittered here: a jitter that lifts a hand off
    the top can tip a pose (one draw in 12 moved the old plant pose 14 cm), a start's noise, not
    its pose."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_climb_keyframes import grip, hold_drift

    env = climb_env()
    env.cfg.events = replace(env.cfg.events, reset_noise_scale=0.0)
    try:
        for seed in range(6):  # both sides
            env.reset(seed=seed, options={"climb_stage": stage})
            grip(env)  # the hands on the top grip, as a climb's first step has them (the hang hangs by them)
            assert hold_drift(env)["drift"] < 0.05
    finally:
        env.close()

@pytest.mark.parametrize("stage", ["squat", "kneel", "push_up", "crouch"])
def test_stage_poses_hold_within_the_joints_torque(stage):
    """Held rigid where it starts, no pose needs more torque at any joint than its actuator has:
    the press climb_0.0.2-0.0.5 started from needed 3.2x the abdomen's and 1.3x the shoulders',
    and in 8 h climb_0.0.5 passed none of its starts. The 44 Nm abdomen is every pose's hardest
    joint: kneel's up to 95% (sitting back on the heels), the lockout's 73% (the wall pushing the
    legs back)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_climb_keyframes import hold_load

    env = climb_env()
    env.cfg.events = replace(env.cfg.events, reset_noise_scale=0.0)
    try:
        for seed in range(4):  # both sides
            env.reset(seed=seed, options={"climb_stage": stage})
            load = hold_load(env)
            assert max(load.values()) < 1.0, max(load.items(), key=lambda kv: kv[1])
    finally:
        env.close()


def test_moving_stage_starts_begin_along_a_push_that_closes_on_the_next_pose():
    """Climb begins half its starts from a stage pose with recorded pushes partway along one
    (climb_0.0.7): moving as recorded, or mirrored, on a ledge of the height the push was made
    for, and from the still pose where none was. Each push ends nearer the pose it makes for (the next, ``move_target``) than
    the still pose is, as the pose score measures it, with a hand on the top: scored on closeness
    alone, one dived onto it. The running jump's gather (run, to takeoff) ends on the floor, the
    hands off the ledge."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_climb_motions import GROUNDED, move_target

    from g1_parkour.climb_motions import CLIMB_MOTIONS
    from g1_parkour.climb_starts import CLIMB_STAGES, stage_pose
    from g1_parkour.terrain.actors import LedgeActor

    assert {"run", "takeoff", "leg_up"} <= set(CLIMB_MOTIONS) <= set(CLIMB_STAGES)  # none for shelved stages
    assert "crouch" not in CLIMB_MOTIONS  # retired for the run's two-footed jump (2026-11-04)

    def env_at(rise):  # a push made for any ledge (rise None) on a 1.0 m one, as it was made
        env = climb_env(ledge_level(1.0 if rise is None else rise), motions=True)
        assert env.cfg.events.stage_motion_share == 0.8
        env.cfg.events = replace(env.cfg.events, stage_motion_share=1.0, reset_noise_scale=0.0,
                                 stage_yaw_range=0.0, stage_lateral_range=0.0)
        return env

    for stage, states in CLIMB_MOTIONS.items():
        j = move_target(stage)  # the next stage
        for rise in sorted({state.rise for state in states}, key=lambda r: -1 if r is None else r):
            push = [state for state in states if state.rise == rise]
            env = env_at(rise)
            try:
                mirrored = 0
                for seed in range(6):
                    env.reset(seed=seed, options={"climb_stage": stage})
                    vel = env.data.qvel[:3]
                    # moving: the body, or the limbs (mid pull-up the body can all but stop)
                    assert np.abs(env.data.qvel[np.r_[0:6, env._robot_dof_adr]]).max() > 0.02
                    # along this push, or at 0.75 m one made for any ledge, drawn beside it
                    same = any(np.allclose(vel, m.qvel[:3], atol=1e-9) for m in states)
                    assert same or any(np.allclose(vel, m.qvel[:3] * (1.0, -1.0, 1.0), atol=1e-9) for m in states)
                    mirrored += not same
                assert 0 < mirrored < 6  # either side
                ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
                top = next(g for g in range(env.model.ngeom) if env.model.geom(g).name.startswith("ledge_")
                           and not env.model.geom(g).name.startswith("ledge_run"))
                _place_pose(env, stage_pose(stage, ledge.rise))
                still = env._pose_distances(ledge)[j]
                _place_pose(env, push[-1])
                assert env._pose_distances(ledge)[j] < still - 0.05
                hand = min(mujoco.mj_geomDistance(env.model, env.data, g, top, 0.1, None) for g in env._arm_geom_ids)
                assert hand > 0.01 if stage in GROUNDED else hand < 0.01  # a hand on the top; a gather's off it
            finally:
                env.close()
    # No push recorded for this pose's height: the still pose, at rest.
    for stage, rise in (("push_up", 1.0),):  # the hands' walk
        env = env_at(rise)
        try:
            env.reset(seed=0, options={"climb_stage": stage})
            assert np.abs(env.data.qvel[:3]).max() == 0.0
        finally:
            env.close()


def test_a_push_made_for_any_ledge_starts_only_where_its_feet_clear_this_floor(monkeypatch):
    """Press's push runs on from the crouch's jump on a 1.0 m ledge: on a 0.75 m one only its
    states with no foot more than 1 cm under the floor are drawn (2026-11-02)."""
    from g1_parkour.climb_motions import CLIMB_MOTIONS

    made = [state for state in CLIMB_MOTIONS["press"] if state.rise is None]
    monkeypatch.setattr("g1_parkour.env.CLIMB_MOTIONS", {"press": tuple(made)})
    env = climb_env(ledge_level(0.75))
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        low, high = env._motion_states("press", None, 0.75), env._motion_states("press", None, 1.0)
        assert high == made and 0 < len(low) < len(made)
        feet = [g for geoms in env._foot_geom_ids for g in geoms]
        ledge = next(a for a in env._actors if hasattr(a, "riser_x"))
        for state in low:
            _place_pose(env, state)
            soles = env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0]
            assert soles.min() >= ledge.top_z - ledge.rise - 0.0101
    finally:
        env.close()


def test_a_push_made_for_this_very_ledge_is_drawn_beside_one_made_for_any(monkeypatch):
    """From 2026-11-04 the jump's pushes run on per ledge height: on a 0.75 m ledge press starts
    along the push made for it and the fitting states of the one for any ledge, on a 1.0 m one,
    with none made for it, along the one for any alone."""
    from g1_parkour.climb_motions import CLIMB_MOTIONS

    anywhere = tuple(state for state in CLIMB_MOTIONS["press"] if state.rise is None)
    here = tuple(replace(state, rise=0.75) for state in anywhere[-3:])
    monkeypatch.setattr("g1_parkour.env.CLIMB_MOTIONS", {"press": anywhere + here, "takeoff": CLIMB_MOTIONS["takeoff"]})
    env = climb_env()
    try:
        env.reset(seed=0, options={"climb_stage": "crouch"})
        low = env._motion_states("press", None, 0.75)
        assert low[-3:] == list(here) and 0 < len(low) - 3 < len(anywhere)  # the fitting ones too
        assert all(state.rise is None for state in low[:-3])
        assert env._motion_states("press", None, 1.0) == list(anywhere)
        assert env._motion_states("takeoff", 0.75, 0.75) == [s for s in CLIMB_MOTIONS["takeoff"] if s.rise == 0.75]  # its pose's own height
    finally:
        env.close()


def test_ledges_drawn_under_one_key_get_the_same_states_after_the_world_is_rebuilt():
    """A push's draws (``_motion_draws``) outlive the world, the fitted states it indexes do not:
    keyed by the ledge rounded to the mm, both must be fitted to that same height. climb_0.0.12
    set press's draws up on a 0.75 m ledge, rebuilt its world onto a 0.7504 m one, fitted it 7
    states fewer and drew past the end (IndexError, 2026-11-04)."""
    env = climb_env(motions=True)
    try:
        env.cfg.events = replace(env.cfg.events, stage_motion_share=1.0)
        rng = np.random.default_rng(0)
        for rise in (0.75, 0.7504, 0.7496):
            env._motion_fit.clear()  # as _build_world does
            assert len(env._motion_states("press", None, rise)) == len(env._motion_states("press", None, 0.75))
            for _ in range(200):
                env._stage_pose("press", rise, rng)
    finally:
        env.close()


def test_a_push_starts_most_climbs_from_its_latest_state_that_does_not_pass_yet(monkeypatch):
    """Each recorded push's states get the stages' reverse curriculum (2026-11-04): half the draws
    go to the last state whose climbs do not pass half the time, the rest evenly; drawn evenly,
    climb_0.0.11's press passed 70% from its late states and 0% from its early ones."""
    from g1_parkour.climb_motions import CLIMB_MOTIONS

    push = tuple(state for state in CLIMB_MOTIONS["takeoff"] if state.rise == 0.75)[:5]
    monkeypatch.setattr("g1_parkour.env.CLIMB_MOTIONS", {"takeoff": push})
    env = climb_env(motions=True)
    try:
        env.cfg.events = replace(env.cfg.events, stage_motion_share=1.0)
        rng = np.random.default_rng(0)

        def draws():
            picked = []
            for _ in range(2000):
                state = env._stage_pose("takeoff", 0.75, rng)
                picked.append(env._start_motion[1])
                assert np.allclose(np.abs(state.qvel[:3]), np.abs(push[picked[-1]].qvel[:3]))  # or mirrored
            return np.bincount(picked, minlength=len(push)) / len(picked)

        share = draws()
        assert share[4] == pytest.approx(0.5, abs=0.04) and np.allclose(share[:4], 0.125, atol=0.03)
        key, _ = env._start_motion
        for index in (4, 3):  # the push's end passes, then the state before it
            for _ in range(env.MOTION_WINDOW):
                env._motion_draws[key].record(index, True)
        share = draws()
        assert share[2] == pytest.approx(0.5, abs=0.04)
        env._start_motion = (key, 2)  # a climb from state 2 passing counts for state 2
        env._module_results = [("ledge", True, "stage_takeoff", None)]
        env._update_skill_levels()
        assert list(env._motion_draws[key].results[2]) == [True]
    finally:
        env.close()


def test_a_running_jump_starts_from_a_run_up_and_joins_the_climb_at_jump(monkeypatch):
    """run (2026-11-04), off the line: climb_0.0.11's own run-up, 1.04 m before the riser, the
    left foot on the floor, moving at 1.9 m/s; its climb's pose score goes run, takeoff (a
    two-footed gather 0.55 m out, the hands off the ledge), jump, leg_up, ... run is never held
    still: with no push recorded for the ledge it starts from the pose, running. takeoff, the
    moment before the jump, starts still too (2026-11-06)."""
    from g1_parkour.climb_starts import CLIMB_ENTRIES, CLIMB_ORDER, CLIMB_STAGES, TARGET_ONLY, climb_path, stage_pose

    assert CLIMB_ENTRIES == {"run": "takeoff", "takeoff": "jump"} and "run" in TARGET_ONLY and "takeoff" not in TARGET_ONLY
    assert climb_path("run") == ("run", "takeoff", "jump", "leg_up", "push_up", "kneel", "squat")
    assert climb_path("takeoff") == climb_path("run")[1:] and climb_path(None) == CLIMB_ORDER
    for stage in ("run", "takeoff"):  # on the floor: one per 5 cm of ledge, crouch's and 1.55 m
        assert [pose.rise for pose in CLIMB_STAGES[stage]] == pytest.approx([round(0.55 + 0.05 * i, 2) for i in range(21)])
    from g1_parkour.climb_motions import CLIMB_MOTIONS

    monkeypatch.setattr("g1_parkour.env.CLIMB_MOTIONS", {k: v for k, v in CLIMB_MOTIONS.items() if k != "run"})
    env = climb_env()  # no push recorded for run: the pose itself
    try:
        env.cfg.events = replace(env.cfg.events, reset_noise_scale=0.0, stage_yaw_range=0.0, stage_lateral_range=0.0)
        env._climb_stages.stages = (*env._climb_stages.stages, "run")
        env.reset(seed=0, options={"climb_stage": "run"})
        ledge = next(a for a in env._actors if hasattr(a, "riser_x"))
        assert env._pose_order == climb_path("run") and env._pose_stage == 0
        assert env.data.qvel[0] == pytest.approx(stage_pose("run", ledge.rise).qvel[0])  # running at the wall
        assert -1.1 < env.data.qpos[0] - ledge.riser_x < -1.0
        feet = [env.model.geom(f"{side}_foot").id for side in ("right", "left")]
        soles = env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0] - (ledge.top_z - ledge.rise)
        assert abs(soles.min()) < 0.02 and soles.max() > 0.1  # one foot down, the other swinging
        _place_pose(env, stage_pose("takeoff", ledge.rise))
        soles = env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0] - (ledge.top_z - ledge.rise)
        assert np.all(np.abs(soles) < 0.02)  # takeoff: both feet down
        assert not env._arm_on(ledge.top_z)  # the hands off the ledge
        env.cfg.events = replace(env.cfg.events, climb_stage_share=0.0)
        env.reset(seed=0)  # a run-up from the course, no stage pose: scored as run's climb
        assert env._start_stage is None and env._pose_order == climb_path("run")
    finally:
        env.close()


def test_takeoff_starts_still_and_along_its_recorded_push():
    """Starts right before the jump (the user, 2026-11-06): takeoff's crouch at rest, and states
    along its recorded push, moving, at ``stage_motion_share``, on a ledge it has one for."""
    env = climb_env(ledge_level(0.75))
    try:
        env.cfg.events = replace(env.cfg.events, stage_motion_share=0.5)
        speeds = []
        for seed in range(16):
            env.reset(seed=seed, options={"climb_stage": "takeoff"})
            speeds.append(np.abs(env.data.qvel[np.r_[0:6, env._robot_dof_adr]]).max())
        assert min(speeds) < 0.02 and max(speeds) > 0.5
    finally:
        env.close()


def test_stage_poses_are_mirrored_half_the_time():
    from types import SimpleNamespace

    env = climb_env()
    try:
        env.reset(seed=0)
        same = env._stage_pose("push_up", 1.0, SimpleNamespace(random=lambda: 0.1))
        mirrored = env._stage_pose("push_up", 1.0, SimpleNamespace(random=lambda: 0.9))
        joints = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in env._robot_joint_ids]
        right, left = joints.index("right_knee"), joints.index("left_knee")
        assert mirrored.qpos[4 + left] == pytest.approx(same.qpos[4 + right])  # the other knee up
        assert mirrored.offset[1] == pytest.approx(-same.offset[1])
        np.testing.assert_allclose(mirrored.qpos[:4], same.qpos[:4] * (1, -1, 1, -1))
        assert len(joints) == len(same.qpos) - 4
    finally:
        env.close()


def test_floor_poses_are_the_ones_made_for_the_highest_ledge_no_higher():
    from g1_parkour.climb_starts import CLIMB_STAGES, SHELVED_STAGES, stage_pose

    heights = [pose.rise for pose in CLIMB_STAGES["crouch"]]
    assert heights == pytest.approx([round(0.55 + 0.05 * i, 2) for i in range(20)])  # 0.55-1.5 m
    assert stage_pose("crouch", 1.0).rise == pytest.approx(1.0)
    assert stage_pose("crouch", 1.149).rise == pytest.approx(1.1)  # the feet a 4.9 cm step above the floor
    assert stage_pose("crouch", 1.15).rise == pytest.approx(1.15)
    assert stage_pose("crouch", 1.4).rise == pytest.approx(1.4)
    assert stage_pose("crouch", 1.55).rise == pytest.approx(1.5)  # made for 1.55 m, its feet hung
    assert stage_pose("crouch", 0.5).rise == pytest.approx(0.55)  # lower than any: the lowest
    assert stage_pose("press", 0.75) is stage_pose("press", 1.55) is CLIMB_STAGES["press"][0]  # in the air: any ledge
    # jump, leg_up and push_up have one for 1.45 m up beside their any-ledge one, the hands wider apart
    for stage in ("jump", "leg_up", "push_up"):
        assert stage_pose(stage, 1.449).rise is None and stage_pose(stage, 0.75).rise is None
        assert stage_pose(stage, 1.45).rise == stage_pose(stage, 1.55).rise == pytest.approx(1.45)
    for stage in ("press", "jump", "leg_up"):  # under 0.75 m the one made for 0.55 m, its feet on the floor
        assert stage_pose(stage, 0.55).rise == stage_pose(stage, 0.749).rise == pytest.approx(0.55)
        assert stage_pose(stage, 0.75).rise is None
    assert [pose.rise for pose in SHELVED_STAGES["support"]] == pytest.approx([0.75, 0.8, 0.85])  # shelved
    assert stage_pose("push_up", 1.3) is CLIMB_STAGES["push_up"][0]  # one pose for any ledge


def test_climb_stages_are_all_open_and_the_frontier_moves_backward_from_the_top():
    """All stages start open; half the draws go to the stage nearest the top not passing yet, the
    rest evenly to the others. climb_0.0.1's gate never let a climb start from the support pose."""
    from g1_parkour.climb_starts import ClimbStages

    stages = ClimbStages(window=4, promote_rate=0.75, frontier_share=0.5)
    assert stages.stages == ("squat", "kneel", "push_up", "leg_up", "jump", "press", "crouch", "run", "takeoff")
    rest = 0.5 / 8
    rng = np.random.default_rng(0)
    draws = [stages.sample(rng) for _ in range(6000)]
    assert stages.frontier == "squat" and draws.count("squat") / len(draws) == pytest.approx(0.5, abs=0.03)
    for stage in stages.stages[1:]:  # all open from the start
        assert draws.count(stage) / len(draws) == pytest.approx(rest, abs=0.03)
    for passed in (True, True, False, True):
        stages.record("squat", passed)
    assert stages.frontier == "kneel"
    draws = [stages.sample(rng) for _ in range(6000)]
    assert draws.count("kneel") / len(draws) == pytest.approx(0.5, abs=0.03)
    assert draws.count("squat") / len(draws) == pytest.approx(rest, abs=0.03)  # still practised
    for _ in range(4):
        stages.record("crouch", True)
    assert stages.frontier == "kneel"  # the stage nearest the top that does not pass
    for _ in range(4):
        stages.record("squat", False)
    assert stages.frontier == "squat"  # a stage that slips back is the frontier again
    for stage in stages.stages:
        for _ in range(4):
            stages.record(stage, True)
    assert stages.frontier == "crouch"  # all pass: the first move on the line (run, takeoff are side entries)


def test_a_stage_failing_every_climb_keeps_the_frontier():
    """climb_0.0.8 let the frontier skip a stage whose climbs never reached the next pose: leg_up
    was skipped for press, which cannot pass without leg_up's move either (removed 2026-11-02)."""
    from g1_parkour.climb_starts import ClimbStages

    stages = ClimbStages(window=4)
    for stage in ("squat", "kneel"):
        for _ in range(4):
            stages.record(stage, True)
    for stage in ("push_up", "leg_up", "jump", "press", "crouch"):
        for _ in range(8):
            stages.record(stage, False)
    assert stages.frontier == "push_up"
    for _ in range(4):
        stages.record("push_up", True)
    assert stages.frontier == "leg_up"


def test_target_only_stages_start_only_along_a_recorded_push():
    """Press and jump, in mid-air, and leg_up are passed through, never held (the user,
    2026-11-02): a climb starts there only partway along a push recorded out of them, moving,
    whatever ``stage_motion_share`` says; without one, not at all. Their hands are where
    push_up's settle, so they land once."""
    from g1_parkour.climb_motions import CLIMB_MOTIONS
    from g1_parkour.climb_starts import CLIMB_ORDER, CLIMB_STAGES, TARGET_ONLY, stage_pose, start_stages

    assert TARGET_ONLY == ("press", "jump", "leg_up", "run")
    assert CLIMB_ORDER == ("crouch", "press", "jump", "leg_up", "push_up", "kneel", "squat")
    assert start_stages({}) == tuple(stage for stage in CLIMB_STAGES if stage not in TARGET_ONLY)
    assert "press" in start_stages({"press": CLIMB_MOTIONS["press"][:1]})
    env = climb_env(ledge_level(0.75))  # still starts: stage_motion_share 0; pushes recorded there
    try:
        for stage in (stage for stage in TARGET_ONLY if CLIMB_MOTIONS.get(stage)):
            here = any(s.rise in (None, 0.75) for s in CLIMB_MOTIONS[stage]) or stage == "run"
            for seed in range(3):
                if not here:  # jump's push is made for 0.55 m only: from 0.75 m it does not start at all
                    with pytest.raises(ValueError):
                        env.reset(seed=seed, options={"climb_stage": stage})
                    continue
                env.reset(seed=seed, options={"climb_stage": stage})
                assert np.abs(env.data.qvel[np.r_[0:6, env._robot_dof_adr]]).max() > 0.02  # moving
        env.cfg.events = replace(env.cfg.events, climb_stage_share=1.0)
        drawn = set()
        for seed in range(40):  # drawn by the curriculum, it is drawn again
            env.reset(seed=seed)
            drawn.add(env._start_stage)
        assert "jump" not in drawn and "leg_up" in drawn
        env.reset(seed=0, options={"climb_stage": "crouch"})
        ledge = next(a for a in env._actors if hasattr(a, "riser_x"))
        hands = [env.model.geom(name).id for name in ("right_hand", "left_hand")]

        def hands_on(stage):
            _place_pose(env, stage_pose(stage, ledge.rise))
            return np.sort(env.data.geom_xpos[hands, 0] - ledge.riser_x)

        for stage in (stage for stage in TARGET_ONLY if stage in CLIMB_ORDER):  # the hands land once, where push_up's are
            np.testing.assert_allclose(hands_on(stage), hands_on("push_up"), atol=0.06)
        _place_pose(env, stage_pose("press", ledge.rise))
        feet = [env.model.geom(f"{side}_foot").id for side in ("right", "left")]
        assert np.all(env.data.geom_xpos[feet, 2] > ledge.top_z - ledge.rise + 0.05)  # off the floor
        env._climb_stages.stages = start_stages({})
        for stage in TARGET_ONLY:
            with pytest.raises(ValueError, match="no climb starts"):
                env.reset(seed=0, options={"climb_stage": stage})
    finally:
        env.close()


def test_climb_trains_stages_from_their_poses_and_only_whole_climbs_move_the_ledge():
    from g1_parkour.climb_starts import CLIMB_STAGES

    env = climb_env()
    try:
        env.cfg.terrain.curriculum = True
        env.cfg.events.climb_stage_share = 1.0
        env.reset(seed=0)
        stage = env._start_stage
        assert stage in CLIMB_STAGES
        info = env._info(reward_terms={}, reason="bad_height")
        assert info["module_results"] == []  # not the ledge's level test
        assert info["module_practice_results"] == [("ledge", False, f"stage_{stage}")]
        assert list(env._climb_stages.results[stage]) == [False] and info["climb_stage_frontier"] == 0
        state = env.curriculum_state()
        assert "climb_stage" not in state  # nothing to restore: all stages are open
        env.set_difficulty({**state, "climb_stage": 2.0})  # a checkpoint from before climb_0.0.2
        assert env._skill_difficulty["ledge"] == state["ledge"] and "climb_stage" not in env._skill_difficulty
        # Evaluation never starts from a pose.
        env.cfg.terrain.curriculum = False
        env.reset(seed=0)
        assert env._start_stage is None and env._target_index == 0
        with pytest.raises(ValueError):
            env.reset(seed=0, options={"climb_stage": "handstand"})
    finally:
        env.close()


def test_every_parkour_task_has_the_one_full_range_body():
    """One body, defined once (the user, 2026-12-14): every parkour task, Procedural and each
    specialist, has parkour_cfg's full-range body (Climb's from climb_0.0.22): the deepest targets
    reach the knee's, hip's and trunk's own limits, and the arm goes straight overhead (shoulder1
    to -130, mirrored). Only Flat and Rough, the walking tasks before parkour, keep the model's."""
    def reach(env):
        low = np.clip(env._default_act_pos - env._action_scale, *env._act_target_range.T)
        return {env.model.actuator(i).name: np.degrees(low[i]) for i in range(env.model.nu)}

    body = tasks.parkour_cfg()
    assert body.joint_action_scale == {"shoulder2": 2.1, **tasks.HUMAN_RANGE_ACTION_SCALE}
    assert body.joint_range == tasks.HUMAN_RANGE_JOINTS
    assert body.joint_torque_scale == tasks.HUMAN_TORQUE_SCALE
    assert body.joint_stiffness == tasks.HUMAN_JOINT_STIFFNESS
    for name, make in tasks.TASKS.items():
        if name in ("Flat", "Rough"):
            continue
        cfg = make()
        for part in ("joint_action_scale", "joint_range", "joint_torque_scale", "joint_stiffness"):
            assert getattr(cfg, part) == getattr(body, part), (name, part)
    climb = ParkourEnv(tasks.parkour_cfg())
    climb.reset(seed=0)
    m, d = climb.model, climb.data
    low = reach(climb)
    for name in ("right_knee", "left_knee", "right_hip_y", "left_hip_y", "abdomen_y", "right_hip_z", "left_hip_z",
                 "right_shoulder1"):
        assert low[name] == pytest.approx(np.degrees(m.jnt_range[m.actuator(name).trnid[0], 0]) - (
            0.5 * 180 / np.pi if "shoulder" in name else 0.0), abs=0.5), name
    assert np.degrees(m.joint("right_shoulder1").range) == pytest.approx((-130, 60))
    assert np.degrees(m.joint("left_shoulder1").range) == pytest.approx((-60, 130))
    assert climb._taught_mirror is not None  # still left/right symmetric
    d.qpos[:] = 0
    d.qpos[3] = 1.0
    for side, sign in (("right", 1), ("left", -1)):
        d.qpos[m.joint(f"{side}_shoulder1").qposadr[0]] = np.radians(-130 * sign)
        d.qpos[m.joint(f"{side}_shoulder2").qposadr[0]] = np.radians(25 * sign)
    mujoco.mj_forward(m, d)
    for side in ("right", "left"):
        arm = d.xpos[m.body(f"{side}_lower_arm").id] - d.xpos[m.body(f"{side}_upper_arm").id]
        assert np.degrees(np.arccos(arm[2] / np.linalg.norm(arm))) < 3.0, side  # straight up
    # From 2026-12-14 (the user): the thigh 45 deg out to the side, the elbow straight (its deepest
    # target still 0.5 rad past the stop), and a trunk twice as strong on springs half as stiff.
    assert low["right_hip_x"] == pytest.approx(-47.0) and low["left_hip_x"] == pytest.approx(-47.0)
    assert low["right_elbow"] == pytest.approx(-110.0 - np.degrees(0.5), abs=0.5)
    for side, sign in (("right", -1), ("left", 1)):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[m.joint(f"{side}_hip_x").qposadr[0]] = np.radians(-47)
        d.qpos[m.joint(f"{side}_elbow").qposadr[0]] = np.radians(-110)
        mujoco.mj_forward(m, d)
        thigh = d.xpos[m.body(f"{side}_shin").id] - d.xpos[m.body(f"{side}_thigh").id]
        assert sign * thigh[1] > 0, side  # outward: the right side is -y
        assert np.degrees(np.arctan2(abs(thigh[1]), -thigh[2])) == pytest.approx(45.6, abs=0.5), side
        upper = d.xpos[m.body(f"{side}_lower_arm").id] - d.xpos[m.body(f"{side}_upper_arm").id]
        fore = d.geom_xpos[m.geom(f"{side}_hand").id] - d.xpos[m.body(f"{side}_lower_arm").id]
        assert np.degrees(np.arccos(upper @ fore / np.linalg.norm(upper) / np.linalg.norm(fore))) < 1.0, side
    nominal = np.max(np.abs(climb._ctrl_range), axis=1) * np.abs(climb._nominal["actuator_gear"][:, 0])
    for name in ("abdomen_y", "abdomen_z", "abdomen_x"):
        assert nominal[m.actuator(name).id] == pytest.approx(2 * 40.0, rel=0.1), name
        assert m.jnt_stiffness[m.joint(name).id] == tasks.HUMAN_JOINT_STIFFNESS[name]
    climb.close()


def test_step_up_draws_cat_leap_speeds_per_module():
    """StepUp and StepUpSpeed from step_up_0.0.7 (the user, 2026-12-14): CatLeap's 3-6 m/s, one
    speed per module, each waypoint within 10% of it, and no speed levels."""
    for step_up in (tasks.step_up_cfg(), tasks.step_up_speed_cfg()):
        # CatLeap's 3-6 m/s per module, no speed levels (step_up_0.0.7, the user, 2026-12-14)
        assert step_up.course_speed_range == tasks.CAT_LEAP_SPEED_RANGE == (3.0, 6.0)
        assert not step_up.skill_speed_curriculum and step_up.course_speed_jitter == 0.1
    env = ParkourEnv(tasks.step_up_speed_cfg())
    try:
        for seed in range(10):
            env.reset(seed=seed)
            speeds = env._waypoint_speeds
            assert np.all((speeds >= 3.0) & (speeds <= 6.0)), speeds
            assert speeds.max() / speeds.min() <= 1.1 / 0.9 + 1e-9, speeds
        assert not env._skill_speed
    finally:
        env.close()


def test_climb_is_procedural_with_one_ledge_per_course_and_shares_its_ledge_rules():
    climb, procedural = tasks.climb_cfg(), tasks.parkour_cfg()
    for seed in range(5):
        course = make_parkour(np.random.default_rng(seed), **{
            key: value for key, value in climb.terrain.params.items()})
        assert course.modules[1:] == ["ledge"]
    # The ledge is in Procedural's mix (from procedural_0.0.16, by distillation from Climb): weight
    # 1.3 (2 until procedural_0.0.25, 1.1 in it), last in its course under level 0.5, joining at 0.5; and Climb's rules on it are
    # Procedural's (tasks.ledge_rules): the same rewards, endings, grip and lifted scan, so the
    # teacher's and the student's ledges agree. Procedural's own practice settings stay its own.
    assert procedural.terrain.params["skill_weights"]["ledge"] == 1.3 and "ledge" in DEFAULT_SKILLS
    assert procedural.terrain.params["trailing_skills"] == {"ledge": 0.5, "cat_leap": 0.5}
    assert "trailing_skills" not in climb.terrain.params
    assert procedural.terrain.skill_difficulty is None  # the ledge starts at the task level, as any new skill
    assert climb.reward == replace(procedural.reward, **dict.fromkeys(tasks.CAT_LEAP_REWARDS, 0.0))
    assert climb.termination == procedural.termination
    assert procedural.reward.ledge_ratchet == -0.25 and procedural.reward.ledge_best == 100.0
    assert procedural.reward.mantle_climb_only and procedural.reward.ledge_forfeit and not procedural.reward.ledge_survival
    assert procedural.reward.stage_pose == 10.0 and procedural.reward.stage_pose_two_sided and procedural.reward.ledge_knee
    assert procedural.reward.ledge_grip_spread == 10.0 and procedural.reward.vertical_refund_on_stall
    assert procedural.termination.ledge_touch_steps == 100 and procedural.termination.climb_stall_steps == 75
    for cfg in (climb, procedural):
        assert cfg.observation.scan_ray_lift == 0.5 and cfg.observation.scan_clip == (-0.5, 1.75)
        assert cfg.ledge_grip and cfg.terrain.skill_review_by_failure[0] == "ledge"
    assert climb.terrain.skill_review_by_failure == ("ledge",)
    assert procedural.terrain.skill_review_by_failure == ("ledge", "cat_leap")
    # Climb's body is Procedural's (test_every_parkour_task_has_the_one_full_range_body), and its rules.
    assert climb.joint_action_scale == procedural.joint_action_scale
    assert climb.base_speed == procedural.base_speed == 2.0
    assert climb.terrain.skill_review_share == 0.5 and procedural.terrain.skill_review_share == 0.2
    assert climb.events.climb_stage_share == 0.75 and procedural.events.climb_stage_share == 0.25
    assert climb.events.module_start_share == 0.5 and procedural.events.module_start_share == 0.25
    assert not climb.skill_speed_curriculum and procedural.skill_speed_curriculum
    assert "Climb" in tasks.TASKS


def gripped_press(difficulty=0.4, grip=True):
    """A Climb env on a ``difficulty`` ledge (0.4: 0.99 m) put in the mid-air press, its hands on
    the top and its hips under it, holding its pose (the joint targets are where it is), stepped
    until both hands are down (gripped, with ``grip``): (env, its ledge, the hands' geom ids).
    The touch timeout is off."""
    from g1_parkour.climb_starts import stage_pose
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env(difficulty)
    env.cfg.ledge_grip = grip
    env.cfg.termination = replace(env.cfg.termination, ledge_touch_steps=None)
    env.reset(seed=0, options={"climb_stage": "crouch"})
    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    _place_pose(env, stage_pose("press", ledge.rise))
    env._default_act_pos = env.data.qpos[env._act_qpos_adr].copy()
    hands = [env.model.geom(name).id for name in ("right_hand", "left_hand")]
    for _ in range(10):
        env.step(np.zeros(env.action_space.shape))
        if all(ledge.gripping) if grip else all(env._touching_terrain((h,), ledge.top_z) for h in hands):
            return env, ledge, hands
    raise AssertionError("the press's hands did not come down on the top")


def test_a_hand_landing_on_the_ledge_top_is_gripped_where_it_landed():
    env, ledge, hands = gripped_press()
    try:
        assert ledge.gripping == [True, True]
        pins = [pin for _, pin in ledge.grips]
        assert all(env.data.eq_active[pin] for pin in pins)
        # Pinned at the hand's centre: where the hand is, within the pin's give.
        assert np.allclose(env.model.eq_data[pins, 3:6], env.data.geom_xpos[hands], atol=0.01)
        assert [marker["label"] for marker in ledge.markers(env)] == ["grip", "grip"]
        env.reset(seed=0)  # a new episode starts with free hands
        ledge = next(a for a in env._actors if type(a) is type(ledge))
        assert not any(env.data.eq_active[pin] for pin in pins) and ledge.gripping == [False, False]
    finally:
        env.close()


@pytest.mark.parametrize("grip", [True, False])
def test_gripping_hands_hold_a_pull_that_drags_bare_hands_off_the_top(grip):
    """Pulled back by 0.3 of its weight for 0.9 s, the held press keeps its gripped hands within
    a centimetre; the sphere hands alone slide off and the robot goes with them."""
    env, ledge, hands = gripped_press(grip=grip)
    try:
        start = env.data.geom_xpos[hands].copy()
        for _ in range(60):
            env.data.xfrc_applied[env._root_body_id, 0] = -0.3 * env._robot_weight()
            env.step(np.zeros(env.action_space.shape))
        moved = np.linalg.norm(env.data.geom_xpos[hands] - start, axis=1)
        assert np.all(moved < 0.01) if grip else np.all(moved > 0.3)
    finally:
        env.close()


@pytest.mark.parametrize("joint, sign", [("elbow", 1), ("shoulder2", -1), ("shoulder1", -1)])
def test_a_gripped_hand_stays_gripped_when_the_arm_lifts_or_pulls_it(joint, sign):
    """Neither the elbow driving the hands up off the top nor the shoulders pulling them back lets
    go (2026-11-01): a lift of 0.2 body weights did, and climb_0.0.6's policy let go 14-23 times a
    climb. The hands stay where they gripped."""
    env, ledge, hands = gripped_press()
    try:
        pins = env.model.eq_data[[pin for _, pin in ledge.grips], 3:6].copy()
        action = np.zeros(env.action_space.shape)
        for i in range(env.model.nu):
            name = env.model.actuator(i).name
            if name.endswith(joint):  # both arms the same way, as make_climb_motions mirrors them
                action[i] = 0.5 * sign * (-1 if name.startswith("left") and joint.startswith("shoulder") else 1)
        for _ in range(25):
            env.step(action)
        assert ledge.gripping == [True, True]
        assert np.allclose(env.model.eq_data[[pin for _, pin in ledge.grips], 3:6], pins)
        assert np.all(np.linalg.norm(env.data.geom_xpos[hands] - pins, axis=1) < 0.01)
    finally:
        env.close()


def test_a_gripped_hand_counts_as_on_the_top_when_its_contact_comes_and_goes(monkeypatch):
    """Pinned, a hand hangs a millimetre over the top and its contact flickers: it still counts
    as a hand on the top, so the touch timeout does not end the climb under it (support's
    recorded pushes ended there, 2026-10-30)."""
    env, ledge, _ = gripped_press()
    try:
        monkeypatch.setattr(env, "_touching_terrain", lambda *args, **kwargs: False)
        assert env._arm_on(ledge.top_z) and not env._arm_on(ledge.top_z + 0.5)
        env.cfg.termination = replace(env.cfg.termination, ledge_touch_steps=1)
        assert ledge.terminates(env) == ""
        ledge.gripping = [False, False]
        assert not env._arm_on(ledge.top_z)
    finally:
        env.close()


def test_a_grip_lets_go_once_both_knees_are_on_the_top_and_the_hips_past_the_edge():
    """With one knee up on the top and the hips high over it, as push_up's, the hands still grip;
    with both knees on it and the hips past the edge, as kneel's, they let go (the user,
    2026-11-03; once the hips were 0.15 m over the top until then)."""
    env, ledge, _ = gripped_press()
    try:
        knees, hips = ledge.knees, env._lower_body_id
        def place(right_knee, left_knee, hips_x):  # the bodies alone, the hands where they grip
            env.data.xpos[knees[1]] = (ledge.riser_x + right_knee[0], 0.0, ledge.top_z + right_knee[1])
            env.data.xpos[knees[0]] = (ledge.riser_x + left_knee[0], 0.0, ledge.top_z + left_knee[1])
            env.data.xpos[hips, 0] = ledge.riser_x + hips_x
            env.data.xpos[hips, 2] = ledge.top_z + 0.3
            ledge.before_step(env)
        place((0.33, 0.05), (-0.15, -0.10), 0.10)  # push_up: the left knee down the wall
        assert ledge.gripping == [True, True]
        place((0.50, 0.05), (0.49, 0.05), -0.02)  # both knees up, the hips short of the edge
        assert ledge.gripping == [True, True]
        place((0.50, 0.05), (0.49, 0.05), 0.27)  # kneel
        assert ledge.gripping == [False, False] and not any(env.data.eq_active[pin] for _, pin in ledge.grips)
        place((0.33, 0.05), (-0.15, -0.10), 0.10)
        assert ledge.gripping == [True, True]  # a leg back down, a hand still on the top grips again
    finally:
        env.close()


def test_a_grip_carries_any_pull_until_the_legs_are_up():
    """No pull breaks a grip (the user, 2026-11-02; a body weight did until then): pulled back by
    three body weights, the gripped hands stay pinned."""
    env, ledge, hands = gripped_press()
    try:
        start = env.data.geom_xpos[hands].copy()
        for _ in range(20):
            env.data.xfrc_applied[env._root_body_id, 0] = -3.0 * env._robot_weight()
            env.step(np.zeros(env.action_space.shape))
        assert ledge.gripping == [True, True]
        assert np.all(np.linalg.norm(env.data.geom_xpos[hands] - start, axis=1) < 0.02)
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 0.25, 0.8, 0.85, 0.9, 1.0])
def test_the_poses_the_hands_grip_through_put_them_in_the_same_place(difficulty):
    """jump, leg_up and push_up's hands within 2 cm across the ledge and 4 cm along it of each
    other on every ledge: the hands grip where they land until the knees are on top, so a pose
    that moved them could not be reached (leg_up's reach is 7 cm, 2026-11-10); 0.70 m apart from
    1.45 m (the user's), about 0.47 m below."""
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env(difficulty)
    try:
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        hands = [env.robot.climb_points.index(g) for g in env.robot.grip_geoms]
        placed = {stage: env._stage_points(stage, ledge)[hands] for stage in ("jump", "leg_up", "push_up")}
        spreads = {stage: abs(h[0, 1] - h[1, 1]) for stage, h in placed.items()}
        assert max(spreads.values()) - min(spreads.values()) < 0.02, spreads
        assert np.ptp([h[:, 0].mean() for h in placed.values()]) < 0.04, placed
        assert spreads["jump"] == pytest.approx(0.70 if ledge.rise >= 1.45 - 1e-6 else 0.48, abs=0.01)
    finally:
        env.close()


@pytest.mark.parametrize("height, target", [(1.0, 0.48), (1.5, 0.70)])
def test_a_first_catch_pays_for_hands_spread_past_the_shoulders_to_the_jump_poses(height, target):
    """``ledge_grip_spread``: once, on the step both hands first grip, all of it at jump's spread
    on that ledge (wider from 1.45 m), nothing 0.3 m narrower or wider, linear between; nothing for
    a climb started past its jump pose."""
    from g1_parkour.climb_starts import STAGE_SETS
    from g1_parkour.terrain.actors import LedgeActor

    env = climb_env(ledge_level(height))
    try:
        env.cfg.terrain.curriculum = False  # the course's start, run-up first, as in evaluation
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        assert env._start_stage is None and ledge.rise == pytest.approx(height)
        hands = env._stage_points("jump", ledge)[[env.robot.climb_points.index(g) for g in env.robot.grip_geoms]]
        jump = abs(hands[0, 1] - hands[1, 1])
        assert jump == pytest.approx(target, abs=0.01)
        pins = [pin for _, pin in ledge.grips]

        def catch(spread: float) -> float:
            ledge.caught = False
            ledge.gripping = [True, True]  # held: the step keeps them and notes the catch
            env.model.eq_data[pins, 4] = (ledge.y - spread / 2, ledge.y + spread / 2)
            ledge.before_step(env)
            return env._grip_spread()

        window = env.GRIP_SPREAD_WINDOW  # nothing 0.3 m either side: the knee's room, then straight arms
        assert catch(jump) == pytest.approx(1.0)
        assert catch(jump - window / 2) == pytest.approx(0.5) and catch(jump + window / 2) == pytest.approx(0.5)
        assert catch(jump - window) == pytest.approx(0.0, abs=1e-9) and catch(jump + window) == pytest.approx(0.0, abs=1e-9)
        assert catch(jump - window - 0.1) == 0.0 and catch(jump + window + 0.3) == 0.0
        # Another obstacle in play (crouch_start_0.0.2, 2026-12-02: a climb's ledge held on the way to
        # a cat leap raised KeyError 'cat_hang' looking up the cat leap's catch in the climb's poses).
        own = env._stage_set
        other = STAGE_SETS["cat_leap"]
        assert other.catch not in own.stages
        env._stage_set, env._pose_order = other, other.path(other.run_in)
        assert catch(jump) == 0.0
        env._stage_set, env._pose_order = own, own.path(own.run_in)
        ledge.before_step(env)
        assert not ledge.caught_now and env._grip_spread() == 0.0  # once an episode
        env.cfg.terrain.curriculum = True
        env.reset(seed=0, options={"climb_stage": "push_up"})  # past jump: its hands placed already
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        ledge.gripping = [True, True]
        env.model.eq_data[[pin for _, pin in ledge.grips], 4] = (ledge.y - target / 2, ledge.y + target / 2)
        ledge.before_step(env)
        assert ledge.caught_now and env._grip_spread() == 0.0
    finally:
        env.close()


def test_climb_episodes_report_how_much_the_hands_gripped():
    """``grip_share`` (steps with a hand gripping, of the episode's) ends each Climb episode's
    info, for training's log; Procedural, without the grip, has none."""
    env, ledge, _ = gripped_press()
    try:
        env.cfg.termination = replace(env.cfg.termination, stall_steps=env._step_count + 3)
        while True:
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            if terminated or truncated:
                break
        assert info["grip_share"] == pytest.approx(ledge.grip_steps / env._step_count)
        assert 0.5 < info["grip_share"] <= 1.0
    finally:
        env.close()
    procedural = ParkourEnv(tasks.parkour_cfg())
    try:
        procedural.reset(seed=0)
        procedural.cfg.termination = replace(procedural.cfg.termination, stall_steps=2)
        while True:
            _, _, terminated, truncated, info = procedural.step(np.zeros(procedural.action_space.shape))
            if terminated or truncated:
                break
        assert info["grip_share"] == 0.0  # Procedural's hands grip too (ledge_rules); none on the start pad
    finally:
        procedural.close()


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_cat_leap_is_an_open_pit_before_a_wall_whose_face_reaches_below_the_take_off(difficulty):
    """``mod_cat_leap``: the run-up ends at an edge, then nothing until the wall (the pit), whose
    top is ``CAT_LEAP_RISE`` over the take-off and whose face runs ``CAT_LEAP_FACE`` below it; the
    wall is a ledge to the rules, its top waypoint reached only standing on it."""
    from g1_parkour.terrain.actors import LedgeActor
    from g1_parkour.terrain.parkour import CAT_LEAP_FACE, CAT_LEAP_GAP, CAT_LEAP_RISE, Cursor, mod_cat_leap

    out = mod_cat_leap(np.random.default_rng(0), difficulty, Cursor(x=5.0))
    run, wall = out.boxes
    edge = run.pos[0] + run.size[0]
    riser = wall.pos[0] - wall.size[0]
    gap = CAT_LEAP_GAP[0] + (CAT_LEAP_GAP[1] - CAT_LEAP_GAP[0]) * difficulty
    rise = CAT_LEAP_RISE[0] + (CAT_LEAP_RISE[1] - CAT_LEAP_RISE[0]) * difficulty
    assert riser - edge == pytest.approx(gap)
    assert wall.pos[2] + wall.size[2] == pytest.approx(rise)
    assert wall.pos[2] - wall.size[2] == pytest.approx(-CAT_LEAP_FACE)
    (ledge,) = [a for a in out.actors if isinstance(a, LedgeActor)]
    assert ledge.riser_x == pytest.approx(riser) and ledge.rise == pytest.approx(rise) and ledge.pit is None
    assert out.on_top == (1,) and out.waypoints[0][0] < edge
    assert "cat_leap" in DEFAULT_SKILLS  # in Procedural's mix by distillation from 2026-11-15


@pytest.mark.parametrize("stage", ["cat_hang", "cat_pull", "cat_transition", "cat_press"])
def test_cat_leap_keyframes_on_the_wall_grip_it_with_a_foot_on_its_face(stage):
    """The cat leap's poses on the wall (``CAT_LEAP_STAGES``) placed on a CatLeap course: both
    hands grip the top, and at least one foot is braced on the face well under it (there is no
    floor under them); the hang and the pull have both feet there."""
    import mujoco
    from g1_parkour.climb_starts import CAT_LEAP_ORDER, CAT_LEAP_STAGES
    from g1_parkour.terrain.actors import LedgeActor

    assert CAT_LEAP_ORDER[:8] == ("cat_takeoff", "cat_launch", "cat_flight", "cat_reach", "cat_hang", "cat_pull",
                                  "cat_transition", "cat_press")
    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": 0.67}
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        state = CAT_LEAP_STAGES[stage][0]
        d = env.data
        d.qpos[0:3] = np.array([ledge.riser_x, ledge.y, ledge.top_z]) + state.offset
        d.qpos[3:7] = state.qpos[:4]
        d.qpos[env._robot_qpos_adr] = state.qpos[4:]
        d.qvel[:] = 0.0
        mujoco.mj_forward(env.model, d)
        ledge.before_step(env)
        assert all(ledge.gripping)
        feet = [env.model.geom(name).id for name in ("right_foot", "left_foot")]
        braced = [abs(d.geom_xpos[g][0] - ledge.riser_x) < 0.2 and d.geom_xpos[g][2] < ledge.top_z - 0.35 for g in feet]
        assert all(braced) if stage in ("cat_hang", "cat_pull") else any(braced)
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_every_stage_the_cat_leaps_curriculum_walks_starts_on_its_walls(difficulty):
    """The curriculum's frontier walks the started stages on the line (``ClimbStages.frontier``)
    and only a stage that starts can pass, so every one must start on every cat-leap wall:
    cat_leap_0.0.1's frontier sat 8 h on Climb's jump, recorded for low ledges only, which never
    started there. jump and leg_up stay on the line as poses to reach (``never_started``)."""
    from g1_parkour.climb_starts import CAT_LEAP
    from g1_parkour.terrain.actors import LedgeActor

    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": difficulty}
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=1)
        rise = next(a for a in env._actors if isinstance(a, LedgeActor)).rise
        line = [stage for stage in env._climb_stages.stages if stage not in env._climb_stages.entries]
        assert set(line) == set(CAT_LEAP.order) - {"jump", "leg_up"}
        assert all(env._starts_on(stage, rise) for stage in line), [s for s in line if not env._starts_on(s, rise)]
    finally:
        env.close()


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_cat_leap_starts_on_its_approach_and_focuses_there(difficulty):
    """``cat_takeoff`` starts with its drive foot planted on the floor 0.05-0.25 m before the
    take-off edge (``StageSet.planted``; cat_leap_0.0.3's never touched it) at the run-up's speed,
    already rising; ``cat_launch`` just off the edge, past the take-off's root and short of the
    flight; ``cat_flight`` over the gap heading for the wall at the run-up's speed, on an arc that
    does not climb past the take-off's height before the catch (``place_approach``). With the
    reach they are the curriculum's focus: ~80% of stage starts, the frontier at the catch (the
    reach) first, walking back through the flight and the launch to the take-off."""
    from g1_parkour.climb_starts import TAKEOFF_BEFORE_EDGE, TAKEOFF_RISE_MIN
    from g1_parkour.terrain.actors import LedgeActor

    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": difficulty}
    cfg.events = replace(cfg.events, stage_motion_share=0.0)  # the placed poses, not the recorded flight's states
    env = ParkourEnv(cfg)
    try:
        for seed in range(3):
            env.reset(seed=seed, options={"climb_stage": "cat_takeoff"})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            floor, d = ledge.top_z - ledge.rise, env.data
            noise = cfg.events.stage_velocity_noise + 1e-9
            feet = [g for geoms in env._foot_geom_ids for g in geoms]
            drive = min(feet, key=lambda g: d.geom_xpos[g][2])
            assert -TAKEOFF_BEFORE_EDGE[1] - 0.05 <= d.geom_xpos[drive][0] - ledge.takeoff_x <= -TAKEOFF_BEFORE_EDGE[0] + 0.05
            assert d.geom_xpos[drive][2] - env.model.geom_rbound[drive] - floor == pytest.approx(
                env.PLANT_CLEARANCE, abs=1e-6)
            assert env._touching_terrain((drive,))
            assert abs(d.qvel[0] - env._module_speed("cat_leap")) <= noise
            assert d.qvel[2] >= TAKEOFF_RISE_MIN - noise
            takeoff_x, takeoff_z = d.qpos[0], d.qpos[2] - floor
            env.reset(seed=seed, options={"climb_stage": "cat_launch"})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            launch_x = env.data.qpos[0]
            env.reset(seed=seed, options={"climb_stage": "cat_flight"})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            floor, d = ledge.top_z - ledge.rise, env.data  # a reset may build a new course and data
            assert ledge.takeoff_x < d.qpos[0] < ledge.riser_x - 0.5
            assert takeoff_x - 0.1 < launch_x < d.qpos[0] + 0.1  # each start's yaw and place are jittered
            assert d.qvel[0] > 2.3 and d.qpos[2] - floor < 1.8  # 1.75 m at 2.4 m (1.62 m at 2.2 m): the reach is caught higher (2026-11-14)
            # Started at the top of the arc where it rises (long gaps; 1.4 m up at 2.6 m/s), else
            # halfway along it falling: at CatLeap's 3-6 m/s (from cat_leap_0.0.8) a 2.2 m gap's
            # arc may never rise.
            if env._approach_pose("cat_flight", ledge, None).qvel[2] == pytest.approx(0.0):
                assert abs(d.qvel[2]) <= noise and d.qpos[2] - floor > takeoff_z
        draws = [env._climb_stages.sample(np.random.default_rng(i)) for i in range(400)]
        assert 0.7 < np.mean([s in ("cat_takeoff", "cat_launch", "cat_flight", "cat_reach") for s in draws]) < 0.9
        stages = env._climb_stages
        for stage in ("cat_reach", "cat_flight", "cat_launch"):
            assert stages.frontier == stage
            stages.results[stage].extend([True] * stages.results[stage].maxlen)
        assert stages.frontier == "cat_takeoff"
    finally:
        env.close()


def test_cat_leap_approach_poses_ride_one_arc():
    """``place_approach`` puts the take-off, the launch and the flight in order along the gap, the
    launch rising on a long gap, and the launch's arms near the flight's overhead reach, far from the
    take-off's (``ledge_arms``' target)."""
    from g1_parkour.climb_starts import CAT_LEAP, CAT_LEAP_STAGES, place_approach

    catch = CAT_LEAP.pose("cat_reach", 1.0)
    for gap, rise in ((0.8, 1.2), (1.5, 1.0), (2.2, 0.8)):
        placed = {stage: place_approach(stage, CAT_LEAP.pose(stage, rise), edge_x=0.0, riser_x=gap, top_z=rise,
                                        rise=rise, speed=2.6, catch=catch) for stage in CAT_LEAP.approach}
        xs = [placed[stage].offset[0] for stage in ("cat_takeoff", "cat_launch", "cat_flight")]
        assert xs == sorted(xs) and xs[0] < xs[1], (gap, xs)
        assert all(placed[stage].qvel[0] == pytest.approx(2.6) for stage in placed)
        if gap > 2.0:
            assert placed["cat_launch"].qvel[2] > 0.5
    arms = slice(4 + 11, None)  # the shoulders and elbows, after the abdomen and the legs
    launch, flight, takeoff = (CAT_LEAP_STAGES[s][0].qpos[arms] for s in ("cat_launch", "cat_flight", "cat_takeoff"))
    assert np.sqrt(np.mean((launch - flight) ** 2)) < 0.5 * np.sqrt(np.mean((takeoff - flight) ** 2))


@pytest.mark.parametrize("group", ["arms", "legs"])
def test_ledge_arms_and_legs_pay_the_joints_closing_on_their_reach_poses(group):
    """``ledge_arms`` and ``ledge_legs`` (2026-11-14) pay per radian the arm joints close on the
    flight's and the leg joints on the reach's tuck on the approach, and charge as much for
    drawing back; nothing on the window's first step, after the catch, or in Climb, whose stage
    set names no reach poses. The legs' window opens only at the take-off edge."""
    import mujoco

    weight = "ledge_" + group
    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        assert getattr(env.cfg.reward, weight) > 0
        assert len(env._joint_groups[group]) == {"arms": 6, "legs": 8}[group]
        env.reset(seed=0, options={"climb_stage": "cat_launch"})  # past the take-off edge: both windows open
        ledge = env._reach_ledge(env.JOINT_REACH_FROM[group])
        assert ledge is not None
        assert env._joint_reach(group, 1.0) == 0.0
        adr = env._robot_qpos_adr[env._joint_groups[group]]
        before = env.data.qpos[adr].copy()
        target = env._joint_targets(env._stage_sets["cat_leap"], group, ledge.rise)
        target = min(target, key=lambda t: np.sum((t - before) ** 2))
        env.data.qpos[adr] = before + 0.5 * (target - before)
        mujoco.mj_forward(env.model, env.data)
        closer = env._joint_reach(group, 1.0)
        assert closer > 0.05
        env.data.qpos[adr] = before
        mujoco.mj_forward(env.model, env.data)
        assert env._joint_reach(group, 1.0) == pytest.approx(-closer, abs=1e-6)
        env.data.qpos[0] = ledge.takeoff_x - 0.5  # on the run-up: the arms' window only
        mujoco.mj_forward(env.model, env.data)
        assert (env._reach_ledge(env.JOINT_REACH_FROM[group]) is None) == (group == "legs")
        ledge.caught = True
        assert env._joint_reach(group, 1.0) == 0.0
    finally:
        env.close()
    climb = ParkourEnv(tasks.climb_cfg())
    try:
        climb.reset(seed=0)
        assert getattr(climb.cfg.reward, weight) == 0 and climb._joint_reach(group, 1.0) == 0.0
    finally:
        climb.close()


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_cat_reach_starts_with_its_hands_over_the_lip(difficulty):
    """``cat_reach`` (2026-11-14, the user) starts with both hands just past the face and clear of
    the top, about to land on it: until then they were 0.10 m short with their bottoms under the top,
    and a forward reach met the face (cat_leap_0.0.1-0.0.2: 0 catches)."""
    from g1_parkour.terrain.actors import LedgeActor

    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": difficulty}
    env = ParkourEnv(cfg)
    try:
        for seed in range(3):
            env.reset(seed=seed, options={"climb_stage": "cat_reach"})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            for geom, _ in ledge.grips:
                centre, radius = env.data.geom_xpos[geom], env.model.geom_size[geom][0]
                assert 0.0 < centre[0] - ledge.riser_x < 0.10
                assert 0.0 < centre[2] - radius - ledge.top_z < 0.06
    finally:
        env.close()


@pytest.mark.parametrize("edge_catch", [True, False])
def test_only_a_cat_leap_ledge_catches_a_hand_hooked_at_its_edge(edge_catch):
    """A hand 3 cm short of the face and 1 cm under the top touches only the face, which the
    contact rule never grips; a cat leap's ledge (``LedgeActor.edge_catch``) grips it there all the
    same, pinned on the top just past the face. Climb's ledges keep the contact rule."""
    import mujoco
    from g1_parkour.terrain.actors import LedgeActor

    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        env.reset(seed=0, options={"climb_stage": "cat_reach"})
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        assert ledge.edge_catch
        ledge.edge_catch = edge_catch
        d = env.data
        hand = ledge.grips[0][0]
        d.qpos[0] += ledge.riser_x - 0.03 - d.geom_xpos[hand][0]
        d.qpos[2] += ledge.top_z - 0.01 - d.geom_xpos[hand][2]
        mujoco.mj_forward(env.model, d)
        assert not env._touching_terrain((hand,), ledge.top_z, support=True)
        ledge.before_step(env)
        assert ledge.gripping[0] == edge_catch
        if edge_catch:
            pin = env.model.eq_data[ledge.grips[0][1], 3:6]
            assert pin[0] >= ledge.riser_x + LedgeActor.CATCH_PIN_PAST - 1e-9
            assert pin[2] == pytest.approx(ledge.top_z + env.model.geom_size[hand][0])
    finally:
        env.close()


def test_ledge_reach_pays_the_hands_closing_on_a_leaps_lip():
    """``ledge_reach`` (2026-11-14) pays per metre the hands close on a leap's lip on the approach
    and charges as much for drawing them back; nothing on the first step of the window, and
    nothing in Climb, whose ledges have no take-off."""
    import mujoco

    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        env.reset(seed=0, options={"climb_stage": "cat_flight"})
        assert env.cfg.reward.ledge_reach > 0
        assert env._hand_reach() == 0.0
        env.data.qpos[0] += 0.10
        mujoco.mj_forward(env.model, env.data)
        closer = env._hand_reach()
        assert 0.0 < closer <= 0.20 + 1e-9  # two hands, each up to 0.10 m nearer
        env.data.qpos[0] -= 0.10
        mujoco.mj_forward(env.model, env.data)
        assert env._hand_reach() == pytest.approx(-closer)
    finally:
        env.close()
    climb = ParkourEnv(tasks.climb_cfg())
    try:
        climb.reset(seed=0)
        assert climb.cfg.reward.ledge_reach == 0 and climb._hand_reach() == 0.0
    finally:
        climb.close()


def test_cat_leap_starts_from_its_own_stages_and_pays_the_hangs_spread():
    """CatLeap draws its starts from ``climb_starts.CAT_LEAP``: every stage it starts from places
    the robot on its wall (those on the wall gripping), the moving ones moving, a run from the pad is scored from
    the reach on, and the catch's spread is the hang's 0.70 m. Climb's set is unchanged."""
    from g1_parkour.climb_motions import CLIMB_MOTIONS
    from g1_parkour.climb_starts import CAT_LEAP, CLIMB, CLIMB_ORDER, start_stages
    from g1_parkour.terrain.actors import LedgeActor

    assert CLIMB.order == CLIMB_ORDER and CLIMB.start_stages(CLIMB_MOTIONS) == start_stages(CLIMB_MOTIONS)
    assert CAT_LEAP.order == ("cat_takeoff", "cat_launch", "cat_flight", "cat_reach", "cat_hang", "cat_pull",
                              "cat_transition", "cat_press", "jump", "leg_up", "push_up", "kneel", "squat")
    assert not {"jump", "leg_up"} & set(CAT_LEAP.start_stages(CLIMB_MOTIONS))
    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": 0.67}
    env = ParkourEnv(cfg)
    try:
        assert env._climb_stages.stages == CAT_LEAP.start_stages(CLIMB_MOTIONS)
        # the pull, transition and press start moving (a velocity), so they start too
        assert {"cat_hang", "cat_pull", "cat_transition", "cat_press", "cat_reach"} <= set(env._climb_stages.stages)
        env.reset(seed=1)
        rise = next(a for a in env._actors if isinstance(a, LedgeActor)).rise
        for stage in [s for s in env._climb_stages.stages if env._starts_on(s, rise)]:
            env.reset(seed=1, options={"climb_stage": stage})
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            assert env._start_stage == stage and env._on_top_target()
            if stage not in CAT_LEAP.approach:  # those start before the gap (cat_leap_starts_on_its_approach)
                assert abs(env.data.qpos[0] - ledge.riser_x) < 1.0
            if stage in ("cat_hang", "cat_pull", "cat_transition", "cat_press"):
                for _ in range(3):  # the hands settle onto the top and grip
                    env.step(np.zeros(env.action_space.shape))
                assert all(ledge.gripping), stage
            if stage in ("cat_reach", "cat_pull", "cat_transition", "cat_press"):  # these start moving
                env.reset(seed=1, options={"climb_stage": stage})
                assert np.linalg.norm(env.data.qvel[0:3]) > 0.2
        env.reset(seed=2)
        assert env._pose_order == CAT_LEAP.order or env._start_stage is not None
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        hands = env._stage_points("cat_hang", ledge)[[env.robot.climb_points.index(g) for g in env.robot.grip_geoms]]
        assert abs(hands[0, 1] - hands[1, 1]) == pytest.approx(0.70, abs=0.06)
    finally:
        env.close()


@pytest.mark.parametrize("skill", ["climb", "hurdle"])
def test_procedural_steps_up_onto_a_climb_and_a_hurdle_from_their_stage_pose(skill):
    """Procedural's climb and hurdle are staged (2026-11-13, ``StepActor``, ``STEP_CLIMB`` /
    ``STEP_HURDLE``): a start from the step-up pose has its leading foot on the top and the other
    near the floor, moves forward at the module's speed, and its pose reward pays closing on the
    pose while the module's waypoints are active; Climb and CatLeap see no steps."""
    from g1_parkour.climb_starts import STAGE_SETS
    from g1_parkour.terrain.actors import StepActor

    stage = f"{skill}_step_up"
    cfg = tasks.parkour_cfg()
    cfg.terrain.skill_difficulty = {skill: 1.0}
    cfg.terrain.params = {**cfg.terrain.params, "skills": (skill,), "skill_weights": {skill: 1.0}, "num_modules": 1,
                          "num_modules_growth": 0}
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=1, options={"climb_stage": stage})
        actor = next(a for a in env._actors if isinstance(a, StepActor))
        d = env.data
        feet = sorted(d.geom_xpos[g][2] - actor.top_z for geoms in env._foot_geom_ids for g in geoms)
        stage_set = STAGE_SETS[actor.stage_set]
        assert env._start_stage == stage and env._pose_order == stage_set.path(stage)
        # One foot on the top, the other pulled up over it (from 2026-11-17; near the floor until then).
        assert 0.0 < feet[0] < 0.12 and feet[-1] > feet[0] + 0.05
        assert d.qvel[0] == pytest.approx(env._module_speed(skill))
        assert env._staged_for(env._target_index) is actor and actor.at_wall(env)
        env.reset(seed=2)  # no stage start: the step's pose is scored on the way
        far = env._pose_distances(actor)[0]
        env.data.qpos[0] = actor.riser_x - 0.4
        mujoco.mj_forward(env.model, env.data)
        assert STAGE_SETS[actor.stage_set].skill == skill
        draws = env._stage_draws[actor.stage_set]
        draws.record(stage, True)
        assert list(draws.results[stage]) == [True] and far > 0.0
        # The whole sequence (2026-11-16): the last stride's plant, the step-up, then over and down
        # the hurdle or the drive on the climb's top; every pose starts, the plant's foot on the floor.
        expected = {"climb": ("climb_lift", "climb_plant", "climb_hover", "climb_step_up", "climb_drive"),
                    "hurdle": ("hurdle_lift", "hurdle_plant", "hurdle_step_up", "hurdle_over", "hurdle_step_down")}[skill]
        assert stage_set.order == expected and stage_set.run_in == expected[0]
        assert stage_set.planted == expected[:2]
        for each in expected:
            env.reset(seed=3, options={"climb_stage": each})
            actor = next(a for a in env._actors if isinstance(a, StepActor))
            assert env._start_stage == each and actor.at_wall(env)
            if each in STEP_MOTIONS:  # from step_up_0.0.3 a state along a recorded step, mid-move
                assert env._start_motion is not None
            elif each in expected[:2]:
                soles = [env.data.geom_xpos[g][2] - env.model.geom_rbound[g] - (actor.top_z - actor.rise)
                         for geoms in env._foot_geom_ids for g in geoms]
                assert min(soles) < 0.01  # the trailing foot planted on the floor
    finally:
        env.close()
    for make in (tasks.climb_cfg, tasks.cat_leap_cfg):
        assert not {"step_climb", "step_hurdle"} & set(make().events.stage_sets)


def test_foot_wall_impact_counts_feet_on_a_face_only():
    """``foot_wall_impact`` (2026-11-14) charges the feet's force on a wall's face over its
    threshold: braced in the hang the feet press the face and count; standing on the run-in the
    feet's force is all on the ground, so nothing does."""
    cfg = tasks.cat_leap_cfg()
    cfg.events = replace(cfg.events, climb_stage_share=0.0)  # a run from the pad
    env = ParkourEnv(cfg)
    try:
        feet = set().union(*env._foot_geom_ids)
        env.reset(seed=0)
        for _ in range(5):  # settled 1 cm over the ground at the reset
            env.step(np.zeros(env.action_space.shape))
        assert sum(env._terrain_contact_forces(feet).values()) > 0.3  # standing on the pad
        assert env._terrain_contact_forces(feet, faces_only=True) == {}
        env.reset(seed=0, options={"climb_stage": "cat_hang"})
        env.step(np.zeros(env.action_space.shape))
        on_face = sum(env._terrain_contact_forces(feet, faces_only=True).values())
        assert on_face > 0.0
        env.cfg.reward = replace(env.cfg.reward, foot_wall_impact_threshold=0.0)
        assert env._foot_wall_impact_excess() == pytest.approx(on_face)
        env.cfg.reward = replace(env.cfg.reward, foot_wall_impact_threshold=on_face + 1.0)
        assert env._foot_wall_impact_excess() == 0.0
    finally:
        env.close()


def test_ledge_wall_push_pays_height_gained_with_a_foot_on_the_face_and_both_hands_gripping():
    """``ledge_wall_push`` (2026-11-14) pays the height ratchet's new metres only while both hands
    grip and a foot pressed the face within ``WALL_PUSH_CARRY`` steps."""
    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        assert env.cfg.reward.ledge_wall_push > 0
        env.reset(seed=0, options={"climb_stage": "cat_hang"})
        env.step(np.zeros(env.action_space.shape))
        ledge = env._ledge_for(env._target_index)
        assert all(ledge.gripping)
        env._ratchet_height_gain = 0.1
        assert env._wall_push() == pytest.approx(0.1)  # the hang's feet are on the face
        env._since_wall_foot = env.WALL_PUSH_CARRY + 1
        feet = set().union(*env._foot_geom_ids)
        if not env._terrain_contact_forces(feet, faces_only=True):
            assert env._wall_push() == 0.0
        ledge.gripping[0] = False
        assert env._wall_push() == 0.0
    finally:
        env.close()


def test_ledge_push_power_pays_leg_extension_work_with_a_foot_on_the_face():
    """``ledge_push_power`` (2026-11-15) pays a leg's extension work over the robot's weight while
    its foot presses the face and the robot rises, up to ``PUSH_WORK_CAP`` an episode; nothing
    without a foot on the face, falling, or in Climb."""
    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        assert env.cfg.reward.ledge_push_power > 0
        env.reset(seed=0, options={"climb_stage": "cat_hang"})
        env.step(np.zeros(env.action_space.shape))
        ledge = env._ledge_for(env._target_index)
        on_face = env._feet_on_face(ledge)
        assert any(on_face)  # the hang's feet are on the face
        leg = env._push_actuators[on_face.index(True)]
        env.data.actuator_force[:] = 0.0
        env.data.actuator_velocity[:] = 0.0
        env.data.actuator_force[leg] = 50.0
        env.data.actuator_velocity[leg] = 2.0
        env.data.qvel[2] = 0.5
        expected = 2 * 50.0 * 2.0 * env.dt / env._robot_weight()
        assert env._push_work() == pytest.approx(expected)
        env.data.actuator_velocity[leg] = -2.0  # flexing: no push
        assert env._push_work() == 0.0
        env.data.actuator_velocity[leg] = 2.0
        env.data.qvel[2] = -0.1  # sinking
        assert env._push_work() == 0.0
        env.data.qvel[2] = 0.5
        env._push_work_done = env.PUSH_WORK_CAP - 0.5 * expected
        assert env._push_work() == pytest.approx(0.5 * expected)
        assert env._push_work() == 0.0
    finally:
        env.close()
    climb = ParkourEnv(tasks.climb_cfg())
    try:
        climb.reset(seed=0)
        assert climb.cfg.reward.ledge_push_power == 0 and climb._push_work() == 0.0
    finally:
        climb.close()


def test_ledge_knee_reach_pays_the_nearer_knee_closing_on_the_face_in_the_air():
    """``ledge_knee_reach`` (2026-11-15) pays per metre the nearer knee closes on ``cat_reach``'s
    knee point on the face, in the air on the approach; a foot on the ground starts it over."""
    import mujoco

    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        assert env.cfg.reward.ledge_knee_reach > 0
        env.reset(seed=0, options={"climb_stage": "cat_flight"})
        ledge = env._reach_ledge(env.KNEE_REACH_FROM)
        assert ledge is not None and not env._feet_on_ground()
        assert env._knee_reach() == 0.0  # the first step only sets it
        target = np.array([ledge.riser_x - env.KNEE_REACH_BACK, env.data.qpos[1], ledge.top_z - env.KNEE_REACH_BELOW])
        before = float(np.min(np.linalg.norm(env.data.xpos[ledge.knees] - target, axis=1)))
        env.data.qpos[0] += 0.3
        mujoco.mj_forward(env.model, env.data)
        after = float(np.min(np.linalg.norm(env.data.xpos[ledge.knees] - target, axis=1)))
        assert after < before
        assert env._knee_reach() == pytest.approx(before - after, abs=1e-6)
        env.data.qpos[0] -= 0.3
        mujoco.mj_forward(env.model, env.data)
        assert env._knee_reach() == pytest.approx(after - before, abs=1e-6)
        ledge.caught = True
        assert env._knee_reach() == 0.0 and env._knee_distance is None
    finally:
        env.close()


def test_stage_pose_scores_a_leaps_approach_and_flight_starts_mix_recorded_moves():
    """From 2026-11-15 ``stage_pose`` scores a leap's approach, from ``REACH_FROM`` before its
    take-off edge (``_on_leap``), not only at the wall; and a ``cat_flight`` start is a state along
    a recorded move (``CAT_LEAP_MOTIONS``) at ``stage_motion_share``, else its placed pose."""
    from g1_parkour.cat_leap_motions import CAT_LEAP_MOTIONS

    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        env.reset(seed=0, options={"climb_stage": "cat_flight"})
        ledge = env._ledge_for(env._target_index)
        assert env._on_leap(ledge) and not ledge.at_wall(env)
        env.step(np.zeros(env.action_space.shape))
        assert env._pose_score is not None  # scored in the air, short of the wall
        env.data.qpos[0] = ledge.takeoff_x - env.REACH_FROM - 0.1
        assert not env._on_leap(ledge)
        if CAT_LEAP_MOTIONS.get("cat_flight"):
            moving = 0
            for seed in range(20):
                env.reset(seed=seed, options={"climb_stage": "cat_flight"})
                moving += env._start_motion is not None
            assert 0 < moving < 20
    finally:
        env.close()


def test_ledge_reach_counts_a_gripping_hand_from_where_it_is_pinned():
    """``ledge_reach`` (2026-11-14) counts a gripping hand at its pin's distance to the lip, not as
    there: a grip 0.30 m back on the top leaves ~0.25 m unpaid where one at the lip leaves none, and
    the step both hands grip still pays its closing (``_reach_ledge`` through ``caught_now``)."""
    import mujoco

    env = ParkourEnv(tasks.cat_leap_cfg())
    try:
        env.reset(seed=0, options={"climb_stage": "cat_flight"})
        ledge = env._reach_ledge()
        radius = float(env.model.geom_size[ledge.grips[0][0]][0])
        lip = lambda i: np.array([ledge.riser_x + env.REACH_PAST, env.data.qpos[1] + (  # noqa: E731
            1.0 if env.model.geom(ledge.grips[i][0]).name.startswith("left") else -1.0) * env.REACH_SPREAD,
            ledge.top_z + radius])
        gains = {}
        for back in (0.0, 0.30):
            env._reach_distance = None
            env._hand_reach()
            free = min(float(np.linalg.norm(env.data.geom_xpos[ledge.grips[0][0]] - lip(0))), env.REACH_CAP)
            ledge.gripping[0] = True
            env.model.eq_data[ledge.grips[0][1], 3:6] = lip(0) + (back, 0.0, 0.0)
            gains[back] = env._hand_reach()
            assert gains[back] == pytest.approx(free - back, abs=1e-6)
            ledge.gripping[0] = False
        assert gains[0.0] - gains[0.30] == pytest.approx(0.30, abs=1e-6)
        ledge.gripping[:] = [True, True]
        ledge.caught = ledge.caught_now = True  # the catch's step: the window is still open
        assert env._reach_ledge() is ledge
        ledge.caught_now = False
        assert env._reach_ledge() is None and env._hand_reach() == 0.0
    finally:
        env.close()


def test_step_up_is_procedural_on_one_hurdle_or_climb_with_its_poses_paid_more():
    """StepUp (2026-11-16): Procedural's rules on courses of one hurdle or one climb, half the
    episodes from a pose of the step-up sequences, going pose to pose paid 30 a stage (each way);
    its observation and actions are Procedural's, so it can teach it."""
    cfg, procedural = tasks.step_up_cfg(), tasks.parkour_cfg()
    assert cfg.terrain.params["skills"] == ("hurdle", "climb") and cfg.terrain.params["num_modules"] == 1
    assert cfg.events.stage_sets == ("step_climb", "step_hurdle") and cfg.events.climb_stage_share == 0.5
    assert cfg.reward.stage_pose == 30.0 and cfg.reward.stage_pose_two_sided and procedural.reward.stage_pose == 10.0
    assert cfg.clean_step_skills == ("hurdle", "climb") and cfg.reward.step_face_touch == -50.0
    assert cfg.skill_speed_floors == {**procedural.skill_speed_floors, "hurdle": 2.2, "climb": 1.8}
    assert cfg.reward.feet_clearance == 2.0 and cfg.reward.feet_clearance_margin == 0.10
    assert cfg.base_speed == procedural.base_speed and "StepUp" in tasks.TASKS
    env, student = ParkourEnv(cfg), ParkourEnv(procedural)
    try:
        assert env.observation_space.shape == student.observation_space.shape
        assert env.action_space.shape == student.action_space.shape
        seen = set()
        for seed in range(30):
            env.reset(seed=seed)
            assert env.terrain.modules[1:] in (["hurdle"], ["climb"])
            seen.add(env._start_stage)
        assert None in seen and len(seen - {None}) >= 3
    finally:
        env.close()
        student.close()


def test_step_up_speed_scales_only_hurdle_and_climb_heights_by_15_percent():
    from g1_parkour.terrain.actors import StepActor
    from g1_parkour.terrain.parkour import make_parkour

    scale = tasks.step_up_speed_cfg().terrain.params["skill_height_scale"]
    assert scale == {"hurdle": 1.15, "climb": 1.15}
    for skill, height in (("hurdle", 0.42), ("climb", 0.43)):
        base = make_parkour(np.random.default_rng(1), difficulty=1.0, num_modules=1, skills=(skill,))
        faster = make_parkour(np.random.default_rng(1), difficulty=1.0, num_modules=1, skills=(skill,),
                              skill_height_scale=scale)
        base_actor = next(actor for actor in base.actors if isinstance(actor, StepActor))
        faster_actor = next(actor for actor in faster.actors if isinstance(actor, StepActor))
        assert base_actor.rise == pytest.approx(height)
        assert faster_actor.rise == pytest.approx(height * 1.15)


def test_a_module_generic_stage_name_starts_whichever_step_the_course_has():
    """``climb_stage="step_up"`` (2026-11-16, play.py --climb-stage step_up) starts the climb's
    climb_step_up on a climb course and the hurdle's hurdle_step_up on a hurdle one; a name on no
    obstacle at all still fails."""
    env = ParkourEnv(tasks.step_up_cfg())
    try:
        seen = {}
        for seed in range(12):
            env.reset(seed=seed, options={"climb_stage": "step_up"})
            seen[env.terrain.modules[1]] = env._start_stage
        assert seen == {"climb": "climb_step_up", "hurdle": "hurdle_step_up"}
        env.set_difficulty({"climb": 1.0, "hurdle": 1.0})
        # In stride at its module's drawn 3-6 m/s (course_speed_range, step_up_0.0.7), the speed its
        # targets ask, not base_speed x its factor (0.6)
        env.reset(seed=0, options={"climb_stage": "step_up"})
        assert env.data.qvel[0] == pytest.approx(env._course_speeds[1])
        assert 3.0 <= env.data.qvel[0] <= 6.0
        env.reset(seed=0, options={"climb_stage": "plant"})
        assert env._start_stage == f"{env.terrain.modules[1]}_plant"
        with pytest.raises(ValueError):
            env.reset(seed=0, options={"climb_stage": "kneel"})
    finally:
        env.close()


def test_a_step_touched_on_its_face_does_not_pass_and_costs_once_per_touch():
    """StepUp (from step_up_0.0.2): a foot or shin on a hurdle's or climb's face is charged once,
    when it starts touching (``step_face_touch``), and its module never counts as at speed
    (``clean_step_skills``; from step_up_0.0.3 a pass still counts for its level), which never
    falls below ``skill_level_floor``."""
    import mujoco
    from g1_parkour.terrain.actors import StepActor

    cfg = tasks.step_up_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("hurdle",), "skill_weights": {"hurdle": 1.0}}
    cfg.events.climb_stage_share = 0.0
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=0)
        actor = next(a for a in env._actors if isinstance(a, StepActor))
        assert env._step_face_touch() == 0.0 and not env._step_face_hits
        # A foot pressed against the face, at its height, just before it.
        foot = env._foot_body_ids[0]
        rbound = max(env.model.geom_rbound[g] for g in env._foot_geom_ids[0])
        env.data.qpos[0] = actor.riser_x - 0.45
        mujoco.mj_forward(env.model, env.data)
        shift = actor.riser_x - rbound + 0.01 - env.data.xpos[foot][0]
        env.data.qpos[0] += shift
        env.data.qpos[2] += (actor.top_z - 0.15) - env.data.xpos[foot][2]
        mujoco.mj_forward(env.model, env.data)
        assert env._step_face_touch() == 1.0 and env._step_face_touch() == 0.0  # once per touch
        module = next(iter(env._step_face_hits))
        assert env.terrain.modules[module] == "hurdle"
        env._record_module(module, True)
        skill, passed, kind, fast = env._module_results[-1]
        assert passed is True and fast in (False, None)  # a pass for its level, never at speed
        assert env.cfg.terrain.skill_level_floor == {"hurdle": 0.7, "climb": 0.7}
        env.set_difficulty({"hurdle": 0.7, "climb": 0.7})
        env._module_results = [("hurdle", False, "level", False)] * env.cfg.terrain.skill_window
        env._update_curriculum(0.0)
        assert env._skill_difficulty["hurdle"] == 0.7  # never demoted below its floor
    finally:
        env.close()


def test_a_step_plant_start_is_a_state_along_a_recorded_clean_step_up():
    """From step_up_0.0.3: a hurdle's plant start is a state along a recorded clean, upright
    step-up (``step_motions.STEP_MOTIONS``), moving as it was, joints and all. A climb's, from
    2026-11-17, is its plant pose in stride: its recorded move, made for the old plant, ran past
    the hover and step-up poses and passed 0% in step_up_0.0.4."""
    env = ParkourEnv(tasks.step_up_cfg())
    try:
        assert STEP_MOTIONS.get("hurdle_plant") and "climb_plant" not in STEP_MOTIONS
        moving, hurdles, seen = 0, 0, set()
        for seed in range(10):
            env.reset(seed=seed, options={"climb_stage": "plant"})
            seen.add(env._start_stage)
            if env._start_stage == "hurdle_plant":
                assert env._start_motion is not None
                hurdles += 1
                moving += bool(np.any(env.data.qvel[env._robot_dof_adr]))
            else:
                assert env._start_motion is None and not np.any(env.data.qvel[env._robot_dof_adr])
                assert env.data.qvel[0] == pytest.approx(env._module_speed("climb"))
        assert seen == {"climb_plant", "hurdle_plant"}
        assert moving == hurdles  # a hurdle's joints move too, unlike a pose's
    finally:
        env.close()
