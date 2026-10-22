"""The speed curriculum: paced, per-module speed commands and the rewards that pay for speed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import mdp, tasks  # noqa: E402
from g1_parkour.env import ParkourEnv, mean_curriculum_state  # noqa: E402
from g1_parkour.terrain.parkour import DEFAULT_SKILLS  # noqa: E402


def paced_env(skills=("run", "climb"), **overrides) -> ParkourEnv:
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {"num_modules": 6, "skills": skills}
    cfg.zero_command_prob = 0.0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return ParkourEnv(cfg)


def test_each_waypoint_asks_for_the_pace_times_its_modules_factor():
    env = paced_env()
    try:
        env.reset(seed=0)
        cfg = env.cfg
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        for speed, owner in zip(env._waypoint_speeds, owners):
            factor = cfg.skill_speed_factor[modules[owner]] if owner > 0 else cfg.default_speed_factor
            asked = min(cfg.pace * factor, env._speed_cap(modules[owner]) if owner > 0 else np.inf)
            assert asked * (1 - cfg.speed_jitter) <= speed <= asked * (1 + cfg.speed_jitter)
        runs = [s for s, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "run"]
        climbs = [s for s, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "climb"]
        assert runs and climbs and min(runs) > max(climbs)  # sprints fast, climbs slow
    finally:
        env.close()


def test_procedural_paces_runs_fast_and_obstacles_slow():
    cfg = tasks.parkour_cfg()
    factor = cfg.skill_speed_factor
    assert factor["run"] == 1.0 and cfg.pace == 2.0 and cfg.pace_range == (1.0, 7.0)
    assert cfg.default_speed_factor == 1.0  # pads and modules without a factor ask the full pace
    for slow in ("water_tank", "stairs_up", "stairs_down", "hurdle", "climb"):
        assert factor[slow] <= 0.4
    assert set(factor) >= set(cfg.terrain.params["skill_weights"])  # every training skill has a factor


def test_the_pace_rises_when_kept_up_with_and_falls_when_not():
    env = paced_env(pace_window=3)
    try:
        env.reset(seed=0)
        start, step = env._pace, env.cfg.pace_step

        def episode(covered):
            env._pace_covered, env._pace_asked = covered * 100.0, 100.0
            env._update_pace()

        for _ in range(3):
            episode(0.85)
        assert env._pace == pytest.approx(start + step) and not env._pace_results
        for _ in range(3):
            episode(0.7)  # between the lines: holds
        assert env._pace == pytest.approx(start + step)
        for _ in range(3):
            episode(0.4)
        assert env._pace == pytest.approx(start)
        env.set_difficulty({"pace": 9.0})
        assert env._pace == env.cfg.pace_range[1]  # clipped to the range
    finally:
        env.close()


def test_the_pace_is_saved_restored_and_averaged_with_the_skill_levels():
    env = paced_env()
    try:
        env.set_difficulty({"run": 0.5, "pace": 3.2})
        state = env.curriculum_state()
        assert state["pace"] == 3.2 and state["run"] == 0.5
        assert mean_curriculum_state([state, {**state, "pace": 3.4}], 0.05)["pace"] == pytest.approx(3.3)
        other = paced_env()
        try:
            other.set_difficulty(state)
            assert other.curriculum_state() == state
        finally:
            other.close()
    finally:
        env.close()
    plain = paced_env(skill_speed_factor={})
    try:
        assert "pace" not in plain.curriculum_state()  # no speed curriculum, no pace
    finally:
        plain.close()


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


def test_slow_obstacles_stay_slow_at_any_pace():
    env = paced_env(skills=("run", "climb", "stairs_up"), skill_speed_curriculum=False)  # the pace alone
    try:
        env.set_difficulty({"pace": 5.0})
        env.reset(seed=0)
        cfg, owners, modules = env.cfg, env.terrain.waypoint_modules, env.terrain.modules
        top = 1 + cfg.speed_jitter
        for speed, owner in zip(env._waypoint_speeds, owners):
            if owner > 0 and modules[owner] in ("climb", "stairs_up"):
                assert speed <= env._speed_cap(modules[owner]) * top
            if owner > 0 and modules[owner] == "run":
                assert speed >= 5.0 * (1 - cfg.speed_jitter)  # the sprint keeps growing with the pace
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
    env = paced_env()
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
    assert uncapped <= set(tasks.SPRINT_SKILLS)  # only the sprints keep growing with the pace


def test_only_the_fast_modules_judge_the_pace():
    env = paced_env(skills=("run", "climb"), skill_speed_curriculum=False)  # the pace alone
    try:
        env.reset(seed=0)
        assert set(env.cfg.pace_skills) == {"run", "lateral_shift", "gap", "ramp", "wind_turbine", "stepping_stones"}
        modules, owners = env.terrain.modules, env.terrain.waypoint_modules
        judged = {}
        for index, owner in enumerate(owners):
            env._target_index = index
            judged.setdefault(modules[owner] if owner > 0 else "pad", set()).add(env._judges_pace())
        assert judged["run"] == {True} and judged["climb"] == {False} and judged["pad"] == {False}
        env.cfg.pace_skills = ()
        assert env._judges_pace()  # empty: every step with a command counts
    finally:
        env.close()
    own = paced_env(skills=("run", "climb"))  # with per-skill speed levels the pace sets the pads alone
    try:
        own.reset(seed=0)
        modules, owners = own.terrain.modules, own.terrain.waypoint_modules
        judged = {}
        for index, owner in enumerate(owners):
            own._target_index = index
            judged.setdefault(modules[owner] if owner > 0 else "pad", set()).add(own._judges_pace())
        assert judged["pad"] == {True} and judged["run"] == {False} and judged["climb"] == {False}
    finally:
        own.close()


def test_sprints_get_practice_and_the_hips_and_knees_a_wider_range():
    cfg = tasks.parkour_cfg()
    weights = cfg.terrain.params["skill_weights"]
    assert cfg.pace_skills == tasks.SPRINT_SKILLS and set(weights) == set(DEFAULT_SKILLS)
    for skill, weight in weights.items():
        expected = {"wind_turbine": 2.0, "stepping_stones": 0.5}.get(skill, 3.0 if skill in tasks.SPRINT_SKILLS else 0.5)
        assert weight == expected, skill
    env = ParkourEnv(cfg)
    try:
        scale = {env.model.actuator(i).name: env._action_scale[i] for i in range(env.model.nu)}
        for side in ("left", "right"):
            assert scale[f"{side}_hip_y"] == pytest.approx(1.3) and scale[f"{side}_knee"] == pytest.approx(1.4)
            assert scale[f"{side}_hip_x"] == scale[f"{side}_elbow"] == 1.0
        assert scale["abdomen_y"] == 1.0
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
        assert 6.0 - 1e-9 <= length <= 10.0 + 1e-9


def profiled_env(**overrides) -> ParkourEnv:
    env = paced_env(skills=("run", "climb", "gap", "tilt_passage"), speed_jitter=0.0, **overrides)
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
                assert env._profiled_speed(k, along, entries[k]) <= np.sqrt(entries[k] ** 2 + 2 * cfg.speed_accel * along) + 1e-9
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


def test_a_level_scaled_cap_rises_with_the_skill_and_a_fixed_one_does_not():
    env = paced_env(skills=("stepping_stones", "hurdle"), speed_jitter=0.0, pace=5.0, skill_speed_curriculum=False)
    try:
        assert env.cfg.skill_speed_cap["stepping_stones"] == (1.2, 2.5) and env.cfg.skill_speed_cap["hurdle"] == 1.2
        caps = {}
        for level in (0.0, 0.5, 1.0):
            env._skill_difficulty["stepping_stones"] = env._skill_difficulty["hurdle"] = level
            caps[level] = (env._speed_cap("stepping_stones"), env._speed_cap("hurdle"))
        assert caps == {0.0: (pytest.approx(1.2), 1.2), 0.5: (pytest.approx(1.85), 1.2), 1.0: (pytest.approx(2.5), 1.2)}
        env.reset(seed=0)  # at pace 5 the cap binds: a stone's command is its level's cap
        level = env._skill_difficulty["stepping_stones"]
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        stones = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "stepping_stones"]
        assert stones and np.allclose(stones, 1.2 + 1.3 * level)
    finally:
        env.close()


def speed_env(**overrides) -> ParkourEnv:
    env = paced_env(skills=("climb", "run"), speed_jitter=0.0, pace=5.0, **overrides)
    env.cfg.terrain.skill_window = 4
    env._speed_results = {skill: __import__("collections").deque(maxlen=4) for skill in env._speed_skills}
    env.reset(seed=0)
    return env


def test_capped_skills_get_their_own_speed_level_starting_where_the_pace_put_them():
    env = speed_env()
    try:
        cfg = env.cfg
        assert cfg.skill_speed_curriculum and cfg.skill_speed_headroom == 1.5
        assert env._speed_skills == ("climb", "run")  # runs too, from procedural_0.0.14
        assert env._skill_speed["climb"] == pytest.approx(min(5.0 * 0.3, 0.8))  # the old command: its cap
        assert env._speed_ceiling("climb") == pytest.approx(0.8 + 1.5)
        assert env._skill_speed["run"] == pytest.approx(5.0) and env._speed_ceiling("run") == np.inf  # uncapped
        owners, modules = env.terrain.waypoint_modules, env.terrain.modules
        climbs = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "climb"]
        runs = [v for v, o in zip(env._waypoint_speeds, owners) if o > 0 and modules[o] == "run"]
        assert climbs and np.allclose(climbs, env._skill_speed["climb"]) and np.allclose(runs, env._skill_speed["run"])
        assert env.curriculum_state()["speed:climb"] == env._skill_speed["climb"]
    finally:
        env.close()


def test_a_skill_speeds_up_only_while_it_passes_at_speed_and_slows_below_half():
    env = speed_env()
    try:
        env.set_difficulty({"climb": 1.0})  # at full difficulty its level cannot move, only its speed
        start, step = env._skill_speed["climb"], env.cfg.skill_speed_step

        def window(results):
            env._module_results = [("climb", passed, "level", fast) for passed, fast in results]
            env._update_curriculum(0.0)
            return env._skill_speed["climb"]

        assert window([(True, False)] * 4) == pytest.approx(start - step)  # passed, but slowly: slower
        assert window([(True, True)] * 3 + [(True, False)]) == pytest.approx(start)  # 75% at speed: faster
        assert window([(True, True), (True, False)] * 2) == pytest.approx(start)  # 50%: holds
        assert len(env._speed_results["climb"]) == 4
        env._speed_results["climb"].clear()
        assert window([(True, None)] * 4) == pytest.approx(start) and not env._speed_results["climb"]  # no command
        for _ in range(20):
            window([(True, True)] * 4)
        assert env._skill_speed["climb"] == pytest.approx(env._speed_ceiling("climb"))  # at most 1.5 over its cap
        for _ in range(40):
            window([(False, False)] * 4)
        assert env._skill_speed["climb"] == pytest.approx(env.cfg.skill_speed_floor)
    finally:
        env.close()


def test_at_speed_means_passed_covering_three_quarters_and_within_a_metre_per_second():
    env = speed_env()
    try:
        assert env.cfg.skill_speed_gap == 1.0
        # [covered, asked, steps]: per step 0.8 of 1.0 m/s, 0.7 of 1.0, 5.0 of 7.0 and 6.2 of 7.0.
        env._module_covered = {1: [8.0, 10.0, 10], 2: [7.0, 10.0, 10], 4: [50.0, 70.0, 10], 5: [62.0, 70.0, 10]}
        assert env._at_speed(1, True) is True and env._at_speed(1, False) is False
        assert env._at_speed(2, True) is False and env._at_speed(3, True) is None  # 70%; nothing asked
        assert env._at_speed(4, True) is False  # 71% of a 7 m/s sprint, but 2 m/s short
        assert env._at_speed(5, True) is True  # 0.8 m/s short
    finally:
        env.close()


def test_speed_levels_are_saved_and_older_checkpoints_start_from_the_caps_at_their_levels():
    env = speed_env()
    try:
        env.set_difficulty({"climb": 0.4, "speed:climb": 1.75, "pace": 5.0})
        assert env._skill_speed["climb"] == 1.75 and env.curriculum_state()["speed:climb"] == 1.75
        env.set_difficulty({"climb": 0.4, "speed:climb": 9.0})
        assert env._skill_speed["climb"] == pytest.approx(env._speed_ceiling("climb"))  # clipped to the ceiling
        env.set_difficulty({"climb": 0.6, "pace": 2.0})  # no speed saved: from the pace and cap again
        assert env._skill_speed["climb"] == pytest.approx(min(2.0 * 0.3, 0.8))
    finally:
        env.close()
