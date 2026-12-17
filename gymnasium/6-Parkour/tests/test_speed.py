"""The speed curriculum: per-module speed commands and levels, and the rewards that pay for speed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import mdp, tasks  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.parkour import DEFAULT_SKILLS  # noqa: E402


def course_env(skills=("run", "climb"), **overrides) -> ParkourEnv:
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {"num_modules": 6, "skills": skills}
    cfg.zero_command_prob = 0.0
    cfg.skill_speed_floors = {}  # the base speed's rule alone; Procedural's momentum floors have their own test
    cfg.skill_speed_slow_share = 0.0  # every module at its level; the slow ones have their own test
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return ParkourEnv(cfg)


def test_each_waypoint_starts_at_the_base_speed_times_its_modules_factor():
    env = course_env()
    try:
        env.reset(seed=0)
        cfg = env.cfg
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        for speed, owner in zip(env._waypoint_speeds, owners):
            factor = cfg.skill_speed_factor[modules[owner]] if owner > 0 else cfg.default_speed_factor
            asked = min(cfg.base_speed * factor, env._speed_cap(modules[owner]) if owner > 0 else np.inf)
            assert asked * (1 - cfg.speed_jitter) <= speed <= asked * (1 + cfg.speed_jitter)
        runs = [s for s, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "run"]
        climbs = [s for s, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "climb"]
        assert runs and climbs and min(runs) > max(climbs)  # sprints fast, climbs slow
    finally:
        env.close()


def test_procedural_and_the_roll_end_in_a_sprint_to_the_finish_and_the_profile_speeds_up_for_it():
    assert tasks.procedural_cfg().finish_speed == tasks.recovery_roll_cfg().finish_speed == tasks.SPRINT_SPEED == 5.0
    assert tasks.parkour_cfg().finish_speed is None  # the other specialists keep the pads' speed
    env = course_env(skills=("climb",), finish_speed=5.0)
    try:
        env.reset(seed=0)
        assert env.terrain.waypoint_modules[-1] == -1 and env._waypoint_speeds[-1] == 5.0  # exactly, unjittered
        assert env._waypoint_speeds[:-1].max() < 5.0  # nothing else changed: climbs and the start pad stay slow
        last = len(env._waypoint_speeds) - 2  # the last module's exit: its run-out speeds up for the finish
        start, end = env._segment(last)
        length = float(np.linalg.norm(end - start))
        assert env._profiled_speed(last, length, env._entry_speeds[last]) > env._waypoint_speeds[last]
    finally:
        env.close()


def test_procedural_draws_one_speed_a_module_from_3_to_6_metres_a_second():
    """The user, 2026-12-14: no module asks 5 m/s and 2 m/s at once. Procedural draws each module's
    speed from 3-6 m/s as the specialists do (2.5-5 on the careful modules, 2-4 on the tilt passage,
    2026-12-15; the ledge 2-3.5, the double wall run 4.5-6, the vertical ramp 4-6 and the roll 4-5,
    where their specialists pass, and 4-6.5 on the run and wind turbine, 2026-12-16), every waypoint of a module within 10% of it, no speed levels and no
    exit sprint; the finish still sprints at 5."""
    cfg = tasks.procedural_cfg()
    assert cfg.course_speed_range == tasks.PROCEDURAL_SPEED_RANGE == (3.0, 6.0)
    assert tasks.CAREFUL_SPEED_RANGE == (2.5, 5.0) and tasks.TILT_PASSAGE_SPEED_RANGE == (2.0, 4.0)
    ranges = cfg.course_skill_speed_ranges
    assert {skill: ranges[skill] for skill in tasks.CAREFUL_SKILLS} == dict.fromkeys(tasks.CAREFUL_SKILLS, (2.5, 5.0))
    assert ranges["tilt_passage"] == (2.0, 4.0) and ranges["recovery_roll"] == tasks.ROLL_SPEED_RANGE
    # Specialists' modules where their specialist passes (the user, 2026-12-16).
    assert tasks.SPECIALIST_SPEED_RANGES == {"ledge": (2.0, 3.5), "wall_run_double": (4.5, 6.0),
                                             "vertical_ramp": (4.0, 6.0), "recovery_roll": (4.0, 5.0)}
    # ...but the ledge slower while the student learns it again (the user, 2026-12-17).
    assert {skill: ranges[skill] for skill in tasks.SPECIALIST_SPEED_RANGES if skill != "ledge"} == {
        skill: speeds for skill, speeds in tasks.SPECIALIST_SPEED_RANGES.items() if skill != "ledge"}
    assert ranges["ledge"] == tasks.LEDGE_RELEARN_SPEED_RANGE == (1.8, 2.5)
    assert tasks.FAST_SPEED_RANGE == (4.0, 6.5) and tasks.FAST_SKILLS == ("run", "wind_turbine")
    assert {skill: ranges[skill] for skill in tasks.FAST_SKILLS} == dict.fromkeys(tasks.FAST_SKILLS, (4.0, 6.5))
    assert "ledge" not in tasks.CAREFUL_SKILLS and set(tasks.SPECIALIST_SPEED_RANGES) <= set(cfg.terrain.params["skills"])
    assert set(tasks.CAREFUL_SKILLS) - set(tasks.PAUSED_SKILLS) <= set(cfg.terrain.params["skills"])
    assert not cfg.skill_speed_curriculum and cfg.course_speed_jitter == 0.1 and cfg.module_exit_speed is None
    assert cfg.finish_speed == tasks.SPRINT_SPEED
    env = ParkourEnv(cfg)
    try:
        checked = 0
        for seed in range(20):
            env.reset(seed=seed)
            owners, speeds = np.asarray(env.terrain.waypoint_modules), env._waypoint_speeds
            if owners[-1] == -1:
                assert speeds[-1] == tasks.SPRINT_SPEED
            for module in set(owners[owners > 0].tolist()):
                own = speeds[owners == module]
                low, high = ranges.get(env.terrain.modules[module], (3.0, 6.0))
                assert np.all((own >= low) & (own <= high)), (env.terrain.modules[module], own)
                assert own.max() / own.min() <= 1.1 / 0.9 + 1e-9, (env.terrain.modules[module], own)
                checked += 1
        assert checked > 20 and not env._skill_speed
    finally:
        env.close()


def test_module_exits_sprint_and_are_judged_at_speed_on_their_own_stretches():
    """``module_exit_speed`` (Procedural's from 2026-12-10 to 12-14): each module's last waypoint asks
    5 m/s exactly, its other waypoints and the start pad what they did; the speed curriculum's target
    and coverage skip the exits, so a 1 m/s climb is not judged against its 5 m/s run-out."""
    assert tasks.parkour_cfg().module_exit_speed is None and tasks.recovery_roll_cfg().module_exit_speed is None
    plain, sprint = course_env(skills=("climb", "hurdle")), course_env(skills=("climb", "hurdle"), module_exit_speed=5.0)
    try:
        plain.reset(seed=0)
        sprint.reset(seed=0)
        owners = sprint.terrain.waypoint_modules
        exits = {i for i in range(1, len(owners) - 1) if owners[i] > 0 and owners[i - 1] == owners[i] != owners[i + 1]}
        assert exits and sprint._exit_waypoints == exits and len(exits) == len(sprint.terrain.modules) - 1
        for i, (before, after) in enumerate(zip(plain._waypoint_speeds, sprint._waypoint_speeds)):
            assert after == (5.0 if i in exits else before)
        module = int(owners[min(exits)])
        own = max(s for i, s in enumerate(sprint._waypoint_speeds) if owners[i] == module and i not in exits)
        sprint._module_covered[module] = [own * 10, own * 10, 10, own]  # its own stretch, at speed
        assert sprint._at_speed(module, passed=True)  # judged against its own speed, not the exit's 5
        sprint._target_index = min(exits)
        sprint.step(np.zeros(sprint.action_space.shape))  # on the exit: no coverage counted
        assert sprint._module_covered[module][2] == 10
    finally:
        plain.close()
        sprint.close()


def test_procedural_asks_runs_fast_and_obstacles_slow():
    cfg = tasks.parkour_cfg()
    factor = cfg.skill_speed_factor
    assert factor["run"] == 1.0 and cfg.base_speed == 2.0
    assert cfg.default_speed_factor == 1.0  # pads and modules without a factor ask the full base speed
    for slow in ("water_tank", "stairs_up", "stairs_down", "hurdle", "climb"):
        assert factor[slow] <= 0.4
    assert set(factor) >= set(cfg.terrain.params["skill_weights"])  # every training skill has a factor


def test_an_old_checkpoints_pace_is_dropped_and_never_saved():
    """The pace curriculum went after procedural_0.0.27 (the user, 2026-11-19): a saved state's
    ``"pace"`` is ignored on restore, and no state saves one."""
    env = course_env()
    try:
        env.set_difficulty({"run": 0.5, "pace": 3.2})
        state = env.curriculum_state()
        assert "pace" not in state and state["run"] == 0.5
        assert not hasattr(env.cfg, "pace") and not hasattr(env, "_pace")
        other = course_env()
        try:
            other.set_difficulty(state)
            assert other.curriculum_state() == state
        finally:
            other.close()
    finally:
        env.close()


def test_tracking_widens_with_the_command_and_shortfall_costs_linearly():
    cfg = tasks.parkour_cfg().reward
    common = dict(dt=0.015, progress=0.0, heading_alignment=1.0, upright=1.0, height_error=0.0,
                  lateral_speed=0.0, ang_vel=np.zeros(3), action=np.zeros(17), prev_action=np.zeros(17),
                  torque_power=0.0, joint_limit_violation=0.0, waypoints_reached=0, reached_goal=False, fell=False)
    terms = lambda command, speed: mdp.terms(cfg, target_speed=command, velocity_error_squared=(command - speed) ** 2,
                                             speed_toward=speed, **common)
    # 1.1 m/s short of a 2.4 m/s sprint: about 10% of the term, where the fixed 0.5 m/s width gave 0.8%.
    fixed = np.exp(-(1.1 ** 2) / cfg.velocity_tracking_sigma ** 2)
    assert terms(2.4, 1.3)["velocity_tracking"] / cfg.velocity_tracking > 10 * fixed
    # 1.1 m/s short of a 5 m/s sprint is still worth a lot more than standing still.
    assert terms(5.0, 3.9)["velocity_tracking"] > 5 * terms(5.0, 0.0)["velocity_tracking"]
    # The shortfall charge is linear and stops at the command.
    assert terms(4.0, 1.0)["speed_shortfall"] == pytest.approx(-cfg.speed_shortfall * 3.0)
    assert terms(4.0, 2.0)["speed_shortfall"] == pytest.approx(-cfg.speed_shortfall * 2.0)
    assert terms(1.0, 1.5).get("speed_shortfall", 0.0) == 0.0  # faster than asked costs nothing here
    assert cfg.clip_progress >= 5.0  # progress still pays at a 5 m/s sprint


def test_slow_obstacles_stay_slow_at_any_base_speed():
    env = course_env(skills=("run", "climb", "stairs_up"), skill_speed_curriculum=False, base_speed=5.0)
    try:
        env.reset(seed=0)
        cfg, owners, modules = env.cfg, env.terrain.waypoint_modules, env.terrain.modules
        top = 1 + cfg.speed_jitter
        for speed, owner in zip(env._waypoint_speeds, owners):
            if owner > 0 and modules[owner] in ("climb", "stairs_up"):
                assert speed <= env._speed_cap(modules[owner]) * top
            if owner > 0 and modules[owner] == "run":
                assert speed >= 5.0 * (1 - cfg.speed_jitter)  # the uncapped sprint asks the full 5 m/s
    finally:
        env.close()


def test_widening_the_speed_inputs_leaves_the_policy_unchanged():
    import torch as th
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from g1_parkour.symmetric_ppo import SymmetricPPO
    from scripts import train

    venv = VecNormalize(make_vec_env("Procedural", n_envs=1, seed=0, vec_env_cls=DummyVecEnv))
    try:
        model = SymmetricPPO("MlpPolicy", venv, n_steps=64, batch_size=32, seed=0, device="cpu")
        slices = venv.venv.envs[0].unwrapped.observation_slices()
        rms = venv.obs_rms
        rng = np.random.default_rng(0)
        rms.mean[:] = rng.normal(size=rms.mean.size)
        rms.var[:] = rng.uniform(0.2, 0.4, rms.var.size)  # narrow, as a walking policy's are
        raw = rng.normal(size=(8, rms.mean.size))
        raw[:, slices["speed_command"]] = 3.0  # a fast command that the narrow stats would push far out
        before = model.policy.predict(venv.normalize_obs(raw), deterministic=True)[0]
        value_before = model.policy.predict_values(th.as_tensor(venv.normalize_obs(raw), dtype=th.float32)).detach()
        widened = train.widen_inputs(model, venv, slices)
        assert [i for i, _, _ in widened] == [0, 1, 2, slices["speed_command"].start]
        assert np.sqrt(rms.var[0] + venv.epsilon) == pytest.approx(1.5)
        np.testing.assert_allclose(model.policy.predict(venv.normalize_obs(raw), deterministic=True)[0], before, atol=1e-5)
        value_after = model.policy.predict_values(th.as_tensor(venv.normalize_obs(raw), dtype=th.float32)).detach()
        assert th.allclose(value_after, value_before, atol=1e-4)
        assert train.widen_inputs(model, venv, slices) == []  # wide enough now: a second resume changes nothing
    finally:
        venv.close()


def test_a_run_gait_is_paid_its_flight_and_longer_steps():
    env = course_env()
    try:
        env.reset(seed=0)
        reward = env.cfg.reward
        assert reward.feet_air_time_flight_speed == 2.0 and reward.feet_step_ahead_margin_time == 0.15
        env._foot_contacts = lambda: np.array([False, False])  # both feet up: a flight phase
        env._feet_air_time[:] = [0.10, 0.06]
        env._feet_in_contact[:] = False
        walking, _, _, _ = env._update_gait_state(np.array([1.0, 0.0]), command_speed=1.0)
        running, _, _, _ = env._update_gait_state(np.array([1.0, 0.0]), command_speed=3.0)
        assert walking == 0.0 and running == pytest.approx(0.06 + 2 * env.dt)  # the later foot's air time
    finally:
        env.close()
    margin = lambda command: max(reward.feet_step_ahead_margin, reward.feet_step_ahead_margin_time * command)
    assert margin(1.0) == 0.3 and margin(5.0) == pytest.approx(0.75)


def test_fast_open_modules_have_noise_to_explore_and_gaps_a_speed_cap():
    cfg = tasks.parkour_cfg()
    assert cfg.terrain.skill_action_noise["run"] > 1.0 and cfg.terrain.skill_action_noise["lateral_shift"] > 1.0
    assert cfg.skill_speed_cap["gap"] == 3.5 and cfg.skill_speed_cap["rubble"] == (2.0, 3.5)
    assert cfg.reward.speed_shortfall == 1.0
    uncapped = {s for s in cfg.skill_speed_factor if s not in cfg.skill_speed_cap}
    assert uncapped <= {"run", "lateral_shift", "ramp", "wind_turbine"}  # only the open sprints, no ceiling but 5 m/s


def test_skills_are_drawn_about_equally_and_the_hips_and_knees_get_a_wider_range():
    """From procedural_0.0.26 every skill weighs 1, the hurdle, climb, ledge and rubble 1.3, the cat
    leap 3.0 (2.0 in 0.0.26-0.0.27) and the gap 1.05."""
    cfg = tasks.parkour_cfg()
    weights = cfg.terrain.params["skill_weights"]
    assert set(weights) == set(DEFAULT_SKILLS)
    for skill, weight in weights.items():
        expected = {"hurdle": 1.3, "climb": 1.3, "ledge": 1.3, "rubble": 1.3, "cat_leap": 3.0, "gap": 1.05}.get(skill, 1.0)
        assert weight == expected, skill
    env = ParkourEnv(cfg)
    try:
        scale = {env.model.actuator(i).name: env._action_scale[i] for i in range(env.model.nu)}
        for side in ("left", "right"):
            # the one full-range body (tasks.HUMAN_RANGE_ACTION_SCALE, the user, 2026-12-14)
            assert scale[f"{side}_hip_y"] == pytest.approx(1.6) and scale[f"{side}_knee"] == pytest.approx(2.3)
            assert scale[f"{side}_hip_x"] == 1.0 and scale[f"{side}_hip_z"] == pytest.approx(1.05)
            assert scale[f"{side}_shoulder1"] == pytest.approx(2.8)
            assert scale[f"{side}_shoulder2"] == pytest.approx(2.1)  # widened for climbing (2026-10-26)
            assert scale[f"{side}_elbow"] == pytest.approx(2.42)  # 0.5 rad past the straight arm (2026-12-14)
        assert scale["abdomen_y"] == pytest.approx(1.31)
    finally:
        env.close()
    plain = ParkourEnv(tasks.parkour_cfg().replace(joint_action_scale={}))
    try:
        assert np.all(plain._action_scale == plain.cfg.position_action_scale)
    finally:
        plain.close()


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_runs_are_long_enough_to_reach_top_speed(difficulty):
    from g1_parkour.terrain.parkour import MODULES, Cursor

    for seed in range(20):
        out = MODULES["run"](np.random.default_rng(seed), difficulty, Cursor())
        length = out.boxes[0].size[0] * 2.0
        assert 6.0 - 1e-9 <= length <= 20.0 + 1e-9


def profiled_env(**overrides) -> ParkourEnv:
    env = course_env(skills=("run", "climb", "gap", "tilt_passage"), speed_jitter=0.0, **overrides)
    env.reset(seed=3)
    return env


def test_the_speed_profile_ramps_across_every_boundary_without_a_jump():
    env = profiled_env()
    try:
        cfg, speeds, entries = env.cfg, env._waypoint_speeds, env._entry_speeds
        assert cfg.speed_accel == 2.0 and cfg.speed_decel == 2.0
        flats = env.terrain.waypoint_exit_flat
        checked = {"slow_in": 0, "fast_out": 0}
        for k in range(env._start_target_index, len(speeds) - 1):
            start, end = env._segment(k)
            switch = float(np.linalg.norm(end - start)) - cfg.waypoint_radius
            at_switch = env._profiled_speed(k, switch, entries[k])
            assert at_switch == pytest.approx(entries[k + 1])  # the next stretch starts where this one ends
            assert env._profiled_speed(k + 1, 0.0, entries[k + 1]) == pytest.approx(entries[k + 1])
            for along in np.linspace(0.0, max(switch, 0.0), 8):  # never faster than the ramp allows
                rate = max(env._stretch_accel(k), env._stretch_accel(k + 1))  # a sprint's own, faster rate
                assert env._profiled_speed(k, along, entries[k]) <= np.sqrt(entries[k] ** 2 + 2 * rate * along) + 1e-9
            if speeds[k + 1] < speeds[k]:
                assert at_switch == pytest.approx(speeds[k + 1])  # slowed down before the next module
                checked["slow_in"] += 1
            elif speeds[k + 1] > speeds[k] and flats[k] - cfg.speed_up_recovery > cfg.waypoint_radius and switch > 0:
                assert speeds[k] < at_switch <= speeds[k + 1]  # already speeding up on the run-out
                checked["fast_out"] += 1
        assert checked["slow_in"] and checked["fast_out"]
    finally:
        env.close()


def test_the_command_follows_the_robot_along_its_stretch():
    env = profiled_env()
    try:
        k = int(np.argmax(np.diff(env._waypoint_speeds) < 0))  # a stretch before a slower one
        env._target_index = k
        start, end = env._segment(k)
        for t in (0.1, 0.5, 0.9):
            env.data.qpos[0:2] = start + t * (end - start)
            along = t * float(np.linalg.norm(end - start))
            assert env.command_speed == pytest.approx(env._profiled_speed(k, along, env._entry_speeds[k]))
    finally:
        env.close()
    plain = profiled_env(speed_accel=None)
    try:
        assert np.array_equal(plain._entry_speeds, plain._waypoint_speeds)
        for k in range(len(plain._waypoint_speeds)):
            plain._target_index = k
            assert plain.command_speed == plain._waypoint_speeds[k]  # off: constant up to each waypoint
    finally:
        plain.close()


def test_modules_report_their_flat_run_outs():
    from g1_parkour.terrain.parkour import EXIT_RUNOUT, MODULES, Cursor, make_parkour

    for name, build in MODULES.items():
        flat = build(np.random.default_rng(0), 0.5, Cursor()).exit_flat
        if name in ("run", "lateral_shift"):
            assert flat == 0.0
        else:
            assert flat >= 1.2, name
    assert MODULES["tunnel"](np.random.default_rng(0), 0.5, Cursor()).exit_flat == EXIT_RUNOUT
    course = make_parkour(np.random.default_rng(0), difficulty=0.5, num_modules=6)
    flats, owners = course.waypoint_exit_flat, course.waypoint_modules
    assert len(flats) == len(course.waypoints)
    last_of_module = np.append(owners[1:] != owners[:-1], False)
    assert np.all(flats[~last_of_module] == 0.0) and flats[0] > 0.0  # module ends and the start pad only


def test_run_modules_are_6_to_20_metres_with_right_readable_distance_and_title_labels():
    """The run's white marks (2026-11-17, the user): a line every 5 m, its "<d>m" label on the top
    just before it along the robot's right-hand edge (-y, where side_view looks from), reading left
    to right along +x; and "Run" at the module's start along the same edge."""
    from g1_parkour.terrain.parkour import DEFAULT_WIDTH, Cursor, MODULES

    def char_x(strokes, char_index):
        return np.mean([box.pos[0] for box in strokes if int(box.name.split("_")[-2]) == char_index])

    def along_right_edge_on_top(strokes, cursor):
        # Near the -y edge, inside it, and painted just above the top face.
        return all(cursor.y - DEFAULT_WIDTH / 2.0 < box.pos[1] < cursor.y - 0.5 and box.pos[2] > cursor.z
                   for box in strokes)

    for seed in range(100):
        start = 2.0
        cursor = Cursor(x=start)
        out = MODULES["run"](np.random.default_rng(seed), 0.5, cursor)
        length = cursor.x - start
        assert 6.0 <= length <= 20.0
        distances = range(5, int(length // 5) * 5 + 1, 5)
        lines = {int(box.name.rsplit("_", 2)[1]): box for box in out.boxes if box.name.endswith("_line")}
        assert set(lines) == set(distances)
        for distance, line in lines.items():
            assert line.visual and line.rgba == (1.0, 1.0, 1.0, 1.0)
            assert line.pos[0] == pytest.approx(start + distance)
            label = f"run_marker_0_{distance}_"
            strokes = [box for box in out.boxes if box.name.startswith(label) and not box.name.endswith("_line")]
            assert strokes and all(box.visual and box.rgba == (1.0, 1.0, 1.0, 1.0) for box in strokes)
            assert all(line.pos[0] - 1.0 < box.pos[0] < line.pos[0] for box in strokes)  # just before its line
            xs = [char_x(strokes, i) for i in range(len(f"{distance}m"))]
            assert all(a < b for a, b in zip(xs, xs[1:]))  # reading order along +x
            assert along_right_edge_on_top(strokes, cursor)

        title = [box for box in out.boxes if box.name.startswith("run_title_0_")]
        assert title and all(box.visual and box.rgba == (1.0, 1.0, 1.0, 1.0) for box in title)
        assert {int(box.name.split("_")[-2]) for box in title} == {0, 1, 2}  # R, u, n
        assert char_x(title, 0) < char_x(title, 1) < char_x(title, 2)
        assert all(start < box.pos[0] < start + 2.0 for box in title)  # at the module's start
        assert along_right_edge_on_top(title, cursor)


def test_a_level_scaled_cap_rises_with_the_skill_and_a_fixed_one_does_not():
    env = course_env(skills=("stepping_stones", "hurdle"), speed_jitter=0.0, base_speed=5.0, skill_speed_curriculum=False)
    try:
        assert env.cfg.skill_speed_cap["stepping_stones"] == (1.2, 2.5) and env.cfg.skill_speed_cap["hurdle"] == 3.5
        caps = {}
        for level in (0.0, 0.5, 1.0):
            env._skill_difficulty["stepping_stones"] = env._skill_difficulty["hurdle"] = level
            caps[level] = (env._speed_cap("stepping_stones"), env._speed_cap("hurdle"))
        assert caps == {0.0: (pytest.approx(1.2), 3.5), 0.5: (pytest.approx(1.85), 3.5), 1.0: (pytest.approx(2.5), 3.5)}
        env.reset(seed=0)  # at 5 m/s the cap binds: a stone's command is its level's cap
        level = env._skill_difficulty["stepping_stones"]
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        stones = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "stepping_stones"]
        assert stones and np.allclose(stones, 1.2 + 1.3 * level)
    finally:
        env.close()


def speed_env(**overrides) -> ParkourEnv:
    env = course_env(skills=("climb", "run"), speed_jitter=0.0, base_speed=5.0, **overrides)
    env.cfg.terrain.skill_window = 4
    env._speed_results = {skill: __import__("collections").deque(maxlen=4) for skill in env._speed_skills}
    env.reset(seed=0)
    return env


def test_capped_skills_get_their_own_speed_level_starting_at_the_base_speed_times_their_factor():
    env = speed_env()
    try:
        cfg = env.cfg
        assert cfg.skill_speed_curriculum and cfg.skill_speed_headroom == 1.5
        assert env._speed_skills == ("climb", "run")  # runs too, from procedural_0.0.14
        assert env._skill_speed["climb"] == pytest.approx(min(5.0 * 0.3, 3.5))  # the old command, under its cap
        assert env._speed_ceiling("climb") == pytest.approx(min(3.5 + 1.5, 5.0))
        assert env._skill_speed["run"] == pytest.approx(5.0) and env._speed_ceiling("run") == 5.0  # uncapped: the 5 m/s ceiling
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        climbs = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "climb"]
        runs = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "run"]
        assert climbs and np.allclose(climbs, env._skill_speed["climb"]) and np.allclose(runs, env._skill_speed["run"])
        assert env.curriculum_state()["speed:climb"] == env._skill_speed["climb"]
    finally:
        env.close()


def test_a_skill_speeds_up_at_75_percent_passed_at_speed_and_slows_below_50_down_to_its_floor():
    env = speed_env()
    try:
        assert (env.cfg.skill_speed_promote_rate, env.cfg.skill_speed_demote_rate) == (0.75, 0.5)
        env.set_difficulty({"climb": 1.0})  # at full difficulty its level cannot move, only its speed
        start, step = env._skill_speed["climb"], env.cfg.skill_speed_step
        # Its floor is where it starts, the base speed times its factor, at most its cap: here
        # (5 m/s) 1.5 m/s; Procedural's (2 m/s) are lower.
        assert env._speed_floor("climb") == pytest.approx(start) == pytest.approx(1.5)
        procedural = ParkourEnv(tasks.parkour_cfg())
        try:
            floors = {skill: procedural._speed_floor(skill) for skill in ("stairs_up", "climb", "hurdle", "run", "ledge")}
            assert floors == pytest.approx({"stairs_up": 1.0, "climb": 1.8, "hurdle": 2.2, "run": 2.0, "ledge": 1.8})
            assert procedural._speed_floor("gap") == procedural._speed_ceiling("gap") == 3.0  # held at 3 m/s
            assert procedural._speed_floor("tunnel") == pytest.approx(1.0)  # the rule: 2.0 m/s x 0.5
            assert procedural._speed_ceiling("ledge") == procedural._skill_speed["ledge"] == 1.8  # held (skill_speed_fixed)
            procedural.set_difficulty({"stairs_up": 0.9, "speed:stairs_up": 0.5, "speed:ledge": 0.5})
            assert procedural._skill_speed["stairs_up"] == pytest.approx(1.0)  # a sunk saved speed comes up to the floor
            assert procedural._skill_speed["ledge"] == pytest.approx(1.8)
        finally:
            procedural.close()

        def window(results):  # a fresh window of four attempts
            env._speed_results["climb"].clear()
            env._module_results = [("climb", passed, "level", fast) for passed, fast in results]
            env._update_curriculum(0.0)
            return env._skill_speed["climb"]

        assert window([(True, False)] * 4) == pytest.approx(start)  # passed, but slowly: at its floor already
        assert window([(True, False)] + [(True, True)] * 3) == pytest.approx(start + step)  # 75% at speed: faster
        assert not env._speed_results["climb"]  # a move clears the window
        assert window([(True, True), (True, True), (True, True), (True, False)]) == pytest.approx(start + 2 * step)
        assert window([(True, True), (True, False)] * 2) == pytest.approx(start + 2 * step)  # 50%: holds
        assert len(env._speed_results["climb"]) == 4
        assert window([(True, True)] + [(True, False)] * 3) == pytest.approx(start + step)  # 25%: slower
        assert window([(True, None)] * 4) == pytest.approx(start + step) and not env._speed_results["climb"]  # no command
        for _ in range(20):
            window([(True, True)] * 4)
        assert env._skill_speed["climb"] == pytest.approx(env._speed_ceiling("climb"))  # at most 1.5 over its cap, 5 m/s
        for _ in range(40):
            window([(False, False)] * 4)
        assert env._skill_speed["climb"] == pytest.approx(env._speed_floor("climb"))
    finally:
        env.close()


def test_at_speed_means_passed_within_30_percent_of_a_command_that_reached_the_target():
    """From procedural_0.0.26 (90% in 0.0.25, 85% from 0.0.24): passed, tracking 70% of the command
    (``skill_speed_covered``) and within ``skill_speed_gap`` (1.5) m/s of it, where the command
    reached 90% of the module's target (``skill_speed_reach``); else, or on a slow module, it counts
    neither way."""
    env = speed_env()
    try:
        cfg = env.cfg
        assert (cfg.skill_speed_covered, cfg.skill_speed_reach, cfg.skill_speed_gap) == (0.7, 0.9, 1.5)
        owners = env.terrain.waypoint_modules
        module = next(o for o in owners if o > 0)
        target = max(float(env._waypoint_speeds[i]) for i, o in enumerate(owners) if o == module)
        steps = 10
        def tally(per_step, peak):
            env._module_covered = {module: [per_step * steps, target * steps, steps, peak]}
            return env._at_speed(module, True)
        assert tally(0.75 * target, target) is True and tally(0.65 * target, target) is False  # within 30%, or not
        assert tally(0.95 * target, 0.85 * target) is None  # the profile never asked 90% of the target
        env._slow_modules = {module}
        assert tally(0.95 * target, target) is None  # a slow module never counts
        env._slow_modules = set()
        assert env._at_speed(module + 100, True) is None  # nothing asked
    finally:
        env.close()


def test_a_fifth_of_a_skills_modules_run_slower_and_the_speed_ceiling_is_5():
    """``skill_speed_slow_share`` (Procedural 0.2, 2026-11-16): a module of a speed-curriculum skill
    asked between its floor and its level, the whole module alike, never counting for its speed;
    ``skill_speed_max`` keeps every level at 5 m/s at most, a saved 17.5 m/s run too."""
    procedural = tasks.parkour_cfg()
    assert procedural.skill_speed_slow_share == 0.2 and procedural.skill_speed_max == 5.0
    env = course_env(skills=("run", "climb"), speed_jitter=0.0, skill_speed_slow_share=0.5)
    try:
        env.set_difficulty({"run": 1.0, "speed:run": 17.5, "climb": 0.5})
        assert env._skill_speed["run"] == 5.0
        slow = 0
        for seed in range(10):
            env.reset(seed=seed)
            owners, modules = env.terrain.waypoint_modules, env.terrain.modules
            for module in env._slow_modules:
                skill = modules[module]
                speeds = {float(env._waypoint_speeds[i]) for i, o in enumerate(owners) if o == module}
                assert len(speeds) == 1  # one speed for the whole module
                assert env._speed_floor(skill) - 1e-9 <= speeds.pop() <= env._skill_speed[skill] + 1e-9
                assert env._at_speed(module, True) is None
                slow += 1
        assert slow > 0
    finally:
        env.close()


def test_step_up_speed_promotes_only_after_75_percent_pass_at_close_rewarded_speed():
    # From step_up_0.0.7 StepUp draws CatLeap's 3-6 m/s instead (test_step_up_draws_cat_leap_speeds_per_module);
    # its speed rules, Procedural's, still level a speed with the curriculum on.
    cfg = tasks.step_up_speed_cfg()
    assert cfg.course_speed_range is not None and not cfg.skill_speed_curriculum
    cfg.course_speed_range, cfg.skill_speed_curriculum = None, True
    assert cfg.terrain.skill_promote_rate == cfg.skill_speed_promote_rate == 0.75
    assert cfg.skill_speed_demote_rate == 0.5 and cfg.skill_speed_step == 0.25
    assert cfg.skill_speed_covered == cfg.skill_speed_reach == 0.9
    assert cfg.skill_speed_gap == 0.5 and cfg.skill_speed_slow_share == 0.2
    assert cfg.reward.velocity_tracking > 0.0 and cfg.reward.speed_shortfall > 0.0
    env = ParkourEnv(cfg)
    try:
        for skill, floor in (("hurdle", 2.2), ("climb", 1.8)):
            assert env._speed_floor(skill) == pytest.approx(floor)
            assert env._speed_ceiling(skill) == pytest.approx(5.0)
            env.set_difficulty({skill: 0.9, f"speed:{skill}": floor})
            for result, expected in (([True] * 14 + [False] * 6, floor),
                                     ([True] * 15 + [False] * 5, floor + cfg.skill_speed_step)):
                env._speed_results[skill].clear()
                env._skill_speed[skill] = floor
                for passed_at_speed in result:
                    env._update_skill_speed(skill, passed_at_speed)
                assert env._skill_speed[skill] == pytest.approx(expected)
            env.set_difficulty({skill: 0.9, f"speed:{skill}": 5.0})
            assert env._skill_speed[skill] == pytest.approx(5.0)
    finally:
        env.close()


def test_speed_levels_are_saved_and_older_checkpoints_start_from_the_caps_at_their_levels():
    env = speed_env()
    try:
        env.set_difficulty({"climb": 0.4, "speed:climb": 1.75, "pace": 5.0})  # an old checkpoint's pace: ignored
        assert env._skill_speed["climb"] == 1.75 and env.curriculum_state()["speed:climb"] == 1.75
        env.set_difficulty({"climb": 0.4, "speed:climb": 9.0})
        assert env._skill_speed["climb"] == pytest.approx(env._speed_ceiling("climb"))  # clipped to the ceiling
        env.set_difficulty({"climb": 0.6})  # no speed saved: from the base speed and cap again
        assert env._skill_speed["climb"] == pytest.approx(env._speed_floor("climb"))  # 5 x 0.3, its floor
    finally:
        env.close()


def test_sprint_modules_ramp_up_faster_than_obstacles():
    """``speed_accel_skills`` (2026-11-16): the open sprints ramp up at 3.5 m/s², obstacles at the
    2 m/s² ``speed_accel``; slowing down is ``speed_decel`` for all."""
    cfg = tasks.parkour_cfg()
    assert cfg.speed_accel == 2.0 and cfg.speed_decel == 2.0
    assert cfg.speed_accel_skills == dict.fromkeys(
        ("run", "lateral_shift", "ramp", "wind_turbine", "icy_slide", "stairs_down"), 3.5)
    env = profiled_env()
    try:
        for seed in range(50):  # a course with a run, a climb and a gap
            env.reset(seed=seed)
            if {"run", "climb", "gap"} <= set(env.terrain.modules):
                break
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        rates = {modules[o]: env._stretch_accel(i) for i, o in enumerate(owners) if o > 0}
        assert rates["run"] == 3.5 and rates["climb"] == 2.0 and rates["gap"] == 2.0
        k = next(i for i, o in enumerate(owners) if o > 0 and modules[o] == "run")
        entry = 1.0
        assert env._profiled_speed(k, 1.0, entry) <= np.sqrt(entry**2 + 2 * 3.5 * 1.0) + 1e-9
    finally:
        env.close()


def test_every_module_but_the_run_is_labelled_on_the_flat_before_it():
    """``MODULE_LABELS`` (2026-11-17, the user): each module's name painted on the run-out just
    before it, one word a line, along the right-hand edge like the run's marks; the run keeps its
    own "Run". A label never reaches back past ``EXIT_RUNOUT``, the shortest flat before a module."""
    from g1_parkour.terrain.parkour import (DEFAULT_WIDTH, EXIT_RUNOUT, MODULE_LABEL_GAP, MODULE_LABELS,
                                            MODULES, STROKE_FONT, make_parkour)

    assert set(MODULE_LABELS) == set(MODULES) - {"run"}
    assert all(char in STROKE_FONT for label in MODULE_LABELS.values() for char in label.replace(" ", ""))
    skills = tuple(MODULES)
    course = make_parkour(np.random.default_rng(0), difficulty=0.5, num_modules=len(skills), skills=skills,
                          skill_weights=dict.fromkeys(skills, 1.0))
    labelled = set()
    for module, name in enumerate(course.modules):
        strokes = [box for box in course.boxes if box.name.startswith(f"module_label_{module}_")]
        if name in ("start_pad", "run"):
            assert not strokes
            continue
        labelled.add(name)
        assert strokes and all(box.visual for box in strokes)
        first = int(np.argmax(course.waypoint_modules == module))
        start_x, y, z = course.waypoints[first - 1]  # the module starts where the one before ended
        xs = [box.pos[0] for box in strokes]
        assert max(xs) < start_x - MODULE_LABEL_GAP and min(xs) > start_x - EXIT_RUNOUT
        assert all(y - DEFAULT_WIDTH / 2.0 < box.pos[1] < y - 0.3 and 0 < box.pos[2] - z < 0.02 for box in strokes)
        rows = {int(box.name.split("_")[3]) for box in strokes}
        assert rows == set(range(len(MODULE_LABELS[name].split())))
    assert len(labelled) >= 5  # a fair sample of the skills, whichever the draw gave
