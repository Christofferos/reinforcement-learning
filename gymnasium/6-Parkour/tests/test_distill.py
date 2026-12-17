"""Distillation (``g1_parkour.distill``): a frozen teacher labels the states the student visits,
on the modules it knows, and ``SymmetricPPO`` pulls the student's action means toward its."""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402


def _flat_vec_env(seed: int = 0, n_envs: int = 1):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    # Rewards normalised as in training: raw Flat returns run to thousands, and the value loss on
    # them would take the whole clipped gradient, leaving the distillation term nothing to show.
    return VecNormalize(make_vec_env("Flat", n_envs=n_envs, seed=seed), norm_reward=True)


def _ppo(cls, env, **kwargs):
    return cls("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, seed=0, device="cpu", **kwargs)


def _save_teacher(model, env, directory: Path, skills=None, bias: float = 0.0) -> Path:
    """Save ``model`` as a run would (its .zip, its .vecnormalize.pkl, a run_config.json naming
    ``skills``), its action biases set to ``bias`` so it is a distinct policy."""
    import torch as th

    with th.no_grad():
        model.policy.action_net.bias.fill_(bias)
    directory.mkdir(parents=True, exist_ok=True)
    model.save(str(directory / "final"))
    env.save(str(directory / "final.vecnormalize.pkl"))
    environment = asdict(env.unwrapped.envs[0].unwrapped.cfg)
    environment["observation"].pop("scan_points")
    if skills is not None:
        environment["terrain"]["params"] = {**environment["terrain"]["params"], "skills": list(skills)}
    (directory / "run_config.json").write_text(json.dumps(
        {"arguments": {"task": "Flat"}, "environment": environment}, default=lambda v: v.tolist()))
    return directory / "final.zip"


def _label_distance(policy, buffer, labels: str = "teacher_actions") -> float:
    """Mean squared distance between ``policy``'s action means and the ``labels`` kept in the
    rollout ``buffer``, over the states it holds (where the loss acts) that carry a label."""
    import torch as th

    weights = buffer.teacher_weights.flatten() if labels == "teacher_actions" else 1.0 - buffer.teacher_weights.flatten()
    observations = th.as_tensor(buffer.observations.reshape(-1, buffer.observations.shape[-1]), dtype=th.float32)
    with th.no_grad():
        mean = policy.get_distribution(observations).mode().numpy()
    distance = np.mean((mean - getattr(buffer, labels).reshape(-1, mean.shape[-1])) ** 2, axis=1)
    return float(np.sum(distance * weights) / np.sum(weights))


def test_a_teacher_labels_raw_observations_through_its_own_statistics(tmp_path):
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        rng = np.random.default_rng(0)
        size = env.observation_space.shape[0]
        env.obs_rms.mean = rng.normal(size=size)  # statistics of its own, unlike the student's
        env.obs_rms.var = rng.uniform(0.1, 4.0, size)
        model = _ppo(SymmetricPPO, env)
        checkpoint = _save_teacher(model, env, tmp_path / "specialist", skills=("ledge",), bias=0.3)
        teacher = Teacher(checkpoint, env)
        assert teacher.skills == ("ledge",) and teacher.labels == "the ledge modules"
        raw = rng.normal(size=(5, size)) * 3.0  # wide: some labels reach the action clip
        expected = model.predict(env.normalize_obs(raw), deterministic=True)[0]  # clipped, as predict does
        np.testing.assert_allclose(teacher.actions(raw), expected, atol=1e-6)
        assert np.all(teacher.actions(raw) <= 1.0) and np.all(teacher.actions(raw) >= -1.0)
        np.testing.assert_array_equal(teacher.weights(["", "ledge", "run", "ledge"]), [0.0, 1.0, 0.0, 1.0])
        # A run without named skills (Procedural) labels every step; skills given win over the run's.
        everywhere = Teacher(_save_teacher(model, env, tmp_path / "generalist"), env)
        assert everywhere.skills is None and everywhere.labels == "every step"
        np.testing.assert_array_equal(everywhere.weights(["", "ledge"]), [1.0, 1.0])
        assert Teacher(checkpoint, env, skills=None).skills is None
        assert Teacher(checkpoint, env, skills=("run",)).weights(["ledge", "run"]).tolist() == [0.0, 1.0]
    finally:
        env.close()


def test_a_teacher_must_share_the_spaces(tmp_path):
    import gymnasium as gym
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    other = gym.make("Pendulum-v1")
    try:
        checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist")
        with pytest.raises(ValueError, match="observation space"):
            Teacher(checkpoint, other)
    finally:
        env.close()
        other.close()


def test_distillation_pulls_the_means_toward_the_teacher_where_it_labels(tmp_path):
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist", bias=0.5)
        teacher = Teacher(checkpoint, env)  # a Flat run: it labels every step
        # Adam's steps are the learning rate's size whatever the loss's weight, so the rate sets
        # how far 10 updates can move the output layer from its near-zero start.
        student = _ppo(SymmetricPPO, env, teacher=teacher, distill_coef=100.0, learning_rate=5e-3)
        untrained = copy.deepcopy(student.policy)
        student.learn(640)
        buffer = student.rollout_buffer  # the last rollout's states, their labels beside them
        assert _label_distance(student.policy, buffer) < 0.5 * _label_distance(untrained, buffer)
        logged = student.logger.name_to_value
        assert logged["train/distill_share"] == 1.0 and logged["train/distill_loss"] > 0.0
        assert "train/retain_loss" not in logged
        assert np.all(buffer.teacher_weights == 1.0) and np.all(np.abs(buffer.teacher_actions - 0.5) < 0.2)  # the teacher's bias
    finally:
        env.close()


def test_a_teacher_of_other_skills_labels_nothing_on_flat_ground(tmp_path):
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist", skills=("ledge",), bias=0.5)
        teacher = Teacher(checkpoint, env)
        student = _ppo(SymmetricPPO, env, teacher=teacher, distill_coef=10.0)
        student.learn(64)
        logged = student.logger.name_to_value
        assert logged["train/distill_share"] == 0.0 and "train/distill_loss" not in logged
        assert np.all(student.rollout_buffer.teacher_weights == 0.0) and np.all(student.rollout_buffer.teacher_actions == 0.0)
    finally:
        env.close()


def test_a_retention_teacher_labels_the_steps_the_teacher_leaves(tmp_path):
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist", skills=("ledge",), bias=0.5)
        teacher = Teacher(checkpoint, env)  # nothing on Flat
        start = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "start", bias=-0.4)
        retain = Teacher(start, env, skills=None)
        student = _ppo(SymmetricPPO, env, teacher=teacher, distill_coef=100.0, retain_teacher=retain,
                       retain_coef=100.0, learning_rate=5e-3)
        untrained = copy.deepcopy(student.policy)
        student.learn(640)
        buffer = student.rollout_buffer
        assert _label_distance(student.policy, buffer, "retain_actions") < 0.5 * _label_distance(untrained, buffer, "retain_actions")
        logged = student.logger.name_to_value
        assert logged["train/retain_loss"] > 0.0 and logged["train/distill_share"] == 0.0
        assert np.all(student.rollout_buffer.retain_actions != 0.0)
    finally:
        env.close()


def test_a_retention_teacher_leaves_the_skills_it_skips(tmp_path):
    """``--retain-skip`` (2026-11-13): a retention teacher kept off a skill being retrained labels
    none of its modules, weighs them 0 in the retention loss, and the rest as before."""
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        start = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "start", bias=-0.4)
        skipping = Teacher(start, env, skills=None, skip=("climb", "hurdle"))
        assert skipping.weights(["climb", "run", "hurdle", ""]).tolist() == [0.0, 1.0, 0.0, 1.0]
        flat = Teacher(start, env, skills=None, skip=("",))  # Flat's steps are on no module: all skipped
        student = _ppo(SymmetricPPO, env, retain_teacher=flat, retain_coef=100.0)
        student.learn(640)
        assert np.all(student.rollout_buffer.retain_weights == 0.0)
        assert np.all(student.rollout_buffer.retain_actions == 0.0)
    finally:
        env.close()


def test_checkpoints_save_without_their_teachers_and_load_in_plain_ppo(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.save_util import load_from_zip_file
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        teacher = Teacher(_save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist"), env)
        student = _ppo(SymmetricPPO, env, teacher=teacher, distill_coef=1.0, retain_teacher=teacher, retain_coef=1.0)
        student.learn(64)
        student.save(str(tmp_path / "student"))
        saved, _, _ = load_from_zip_file(str(tmp_path / "student.zip"))
        assert not {"teacher", "retain_teacher", "_module_skills", "mirror"} & set(saved) and "distill_coef" in saved
        loaded = PPO.load(str(tmp_path / "student.zip"), env=env)
        assert not hasattr(loaded, "teacher") and loaded.distill_coef == 1.0
        resumed = SymmetricPPO.load(str(tmp_path / "student.zip"), env=env)
        resumed.learn(64)  # no teacher given: plain training, the coefficient idle
        assert "train/distill_share" not in resumed.logger.name_to_value
    finally:
        env.close()


def test_module_skill_names_the_active_waypoints_module():
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("ledge", "run"), "skill_weights": {"ledge": 1.0, "run": 1.0},
                          "num_modules": 2, "num_modules_growth": 0}
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    try:
        obs, info = env.reset(seed=3)
        assert info["module_skill"] == "" and env._target_index == 0  # the start pad
        modules = env.terrain.modules
        assert set(modules[1:]) <= {"ledge", "run"} and len(modules) == 3
        owners = env.terrain.waypoint_modules
        for index in range(len(env._waypoints)):
            env._target_index = index
            owner = int(owners[index])
            expected = modules[owner] if owner > 0 else ""
            assert env._module_skill() == expected and env._info({})["module_skill"] == expected
        assert env._module_skill() == ""  # the finish
        env._target_index = 1
        assert env._module_skill() == modules[1] and env._action_noise_scale() == cfg.terrain.skill_action_noise.get(modules[1], 1.0)
    finally:
        env.close()


def test_a_teacher_labels_a_ledge_only_once_its_wall_is_in_the_scans_reach():
    """``info["teacher_skill"]`` is the module's skill, but on a ledge's run-in "" until the wall
    is within the height scan's reach: before that a run looks like any other run."""
    from g1_parkour.terrain.actors import LedgeActor

    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("ledge",), "skill_weights": {"ledge": 1.0},
                          "num_modules": 1, "num_modules_growth": 0}
    cfg.terrain.curriculum = False
    env = ParkourEnv(cfg)
    try:
        _, info = env.reset(seed=0)
        ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
        assert info["module_skill"] == info["teacher_skill"] == ""  # the start pad
        env._target_index = 1  # the ledge's run-in waypoint
        for x, labelled in ((ledge.riser_x - ledge.SCAN_REACH - 0.3, False), (ledge.riser_x - ledge.SCAN_REACH + 0.1, True),
                            (ledge.riser_x - 0.3, True)):
            env.data.qpos[0] = x
            assert env._module_skill() == "ledge" and env._teacher_skill() == ("ledge" if labelled else "")
        env._target_index = 2  # its top waypoint
        assert env._teacher_skill() == "ledge"
        env.data.qpos[0] = ledge.riser_x + 1.0
        env._target_index = 3  # on to the ledge's end
        assert env._teacher_skill() == "ledge"
    finally:
        env.close()


def test_train_checks_its_distillation_flags(tmp_path):
    import argparse
    from scripts import train

    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--distill-from", default=None)
    args = train.parse_with_task_defaults(parser, ["Procedural", "--distill-from", str(tmp_path / "none.zip")])
    assert args.distill_from.endswith("none.zip")  # parsing is fine; main() refuses a missing teacher
    with pytest.raises(SystemExit):
        sys.argv = ["train.py", "Procedural", "--distill-from", str(tmp_path / "none.zip"), "--run-name", "x"]
        train.main()


def test_a_teacher_set_routes_each_row_to_its_skills_teacher(tmp_path):
    """Several specialists (``TeacherSet``, 2026-11-15: Climb's ledge and CatLeap's cat leap) label
    each its own skill's rows, nothing elsewhere; their skills may not overlap, and each must name
    some. ``make_teacher`` gives a plain ``Teacher`` for one checkpoint."""
    from stable_baselines3 import PPO

    from g1_parkour.distill import Teacher, TeacherSet, make_teacher

    env = _flat_vec_env()
    try:
        model = _ppo(PPO, env)
        ledge = _save_teacher(model, env, tmp_path / "climb", skills=("ledge",), bias=0.3)
        leap = _save_teacher(model, env, tmp_path / "cat_leap", skills=("cat_leap",), bias=-0.3)
        assert isinstance(make_teacher(str(ledge), env), Teacher)
        both = make_teacher([str(ledge), str(leap)], env)
        assert isinstance(both, TeacherSet) and set(both.skills) == {"ledge", "cat_leap"}
        skills = ["ledge", "run", "cat_leap", ""]
        assert both.weights(skills).tolist() == [1.0, 0.0, 1.0, 0.0]
        env.reset()
        raw = np.repeat(env.get_original_obs(), 2, axis=0)  # two rows: a ledge's and a leap's
        labels = both.actions(raw, ["ledge", "cat_leap"])
        assert np.allclose(labels[0], Teacher(ledge, env).actions(raw[:1]))
        assert np.allclose(labels[1], Teacher(leap, env).actions(raw[1:]))
        assert not np.allclose(labels[0], labels[1])
        with pytest.raises(ValueError):
            TeacherSet([Teacher(ledge, env), Teacher(ledge, env)])  # both teach the ledge
        with pytest.raises(ValueError):
            TeacherSet([Teacher(ledge, env), Teacher(ledge, env, skills=None)])  # one labels every step
        # Per-teacher weights (train.py --distill-coef, one per teacher, from procedural_0.0.26).
        weighted = make_teacher([str(ledge), str(leap)], env, weights=[3.0, 6.0])
        assert weighted.weights(skills).tolist() == [3.0, 0.0, 6.0, 0.0]
        with pytest.raises(ValueError):
            make_teacher([str(ledge), str(leap)], env, weights=[3.0])
    finally:
        env.close()


def test_taught_modules_train_at_the_taught_noise_unless_the_task_sets_theirs(tmp_path):
    """``with_taught_action_noise`` (the user, 2026-11-18): every skill a teacher checkpoint trained
    gets ``TAUGHT_ACTION_NOISE`` (0.5) where Procedural names no scale; the ones it names keep
    theirs (the cat leap's and rubble's 0.6), and a teacher of every skill adds nothing."""
    from g1_parkour.distill import TAUGHT_ACTION_NOISE, with_taught_action_noise

    def checkpoint(name, skills):
        directory = tmp_path / name
        directory.mkdir()
        params = {"skills": list(skills)} if skills else {}
        (directory / "run_config.json").write_text(json.dumps({"environment": {"terrain": {"params": params}}}))
        return str(directory / "final.zip")

    cfg = tasks.parkour_cfg()
    before = dict(cfg.terrain.skill_action_noise)
    assert TAUGHT_ACTION_NOISE == 0.5 and "gap" not in before and before["cat_leap"] == 0.6
    with_taught_action_noise(cfg, [checkpoint("leap", ("cat_leap",)), checkpoint("gap", ("gap", "ramp", "rubble")),
                                   checkpoint("every", None)])
    assert cfg.terrain.skill_action_noise == {**before, "gap": 0.5, "ramp": 0.5}  # rubble keeps its 0.6


def test_teacher_weights_scale_the_loss_and_never_leak_into_retention():
    """The distillation loss averages weight x distance over the labelled rows, so a heavier teacher
    pulls harder (dividing by the weights' sum only shifted the balance between teachers), and with
    0/1 weights it is the plain mean as before; retention labels exactly the rows no teacher does."""
    import torch as th

    from g1_parkour.symmetric_ppo import SymmetricPPO

    mean, target = th.zeros(4, 2), th.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [3.0, 3.0]])
    plain = SymmetricPPO._weighted_mse(mean, target, th.tensor([1.0, 1.0, 0.0, 0.0]))
    assert plain.item() == pytest.approx((1.0 + 4.0) / 2)
    heavy = SymmetricPPO._weighted_mse(mean, target, th.tensor([3.0, 6.0, 0.0, 0.0]))
    assert heavy.item() == pytest.approx((3.0 * 1.0 + 6.0 * 4.0) / 2)

    class Stub:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def weights(self, _skills):
            return self.values

        def actions(self, raw, _skills=None):
            return np.zeros((len(raw), 2), dtype=np.float32)

    ppo = SymmetricPPO.__new__(SymmetricPPO)
    ppo.teacher, ppo.distill_coef = Stub([5.0, 0.0, 3.0, 0.0]), 1.0
    ppo.retain_teacher, ppo.retain_coef = Stub([1.0, 1.0, 1.0, 0.0]), 3.0
    ppo._module_skills = ["hurdle", "run", "ledge", "climb"]
    ppo._last_obs = np.zeros((4, 3), dtype=np.float32)
    ppo.action_space = type("Box", (), {"shape": (2,)})()
    labels = ppo._label(None)  # no VecNormalize: the raw observations are _last_obs
    assert labels["teacher_weight"].tolist() == [5.0, 0.0, 3.0, 0.0]
    assert labels["retain_weight"].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_a_recorded_moves_actions_label_its_steps_at_motion_coef():
    """A recorded move's steps (``info["motion_action"]``) are labelled with its own action at
    ``motion_coef``, in place of a teacher's, and the retention teacher leaves them (2026-11-25)."""
    from g1_parkour.symmetric_ppo import SymmetricPPO

    class Stub:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def weights(self, _skills):
            return self.values

        def actions(self, raw, _skills=None):
            return np.full((len(raw), 2), -0.5, dtype=np.float32)

    ppo = SymmetricPPO.__new__(SymmetricPPO)
    ppo.teacher, ppo.distill_coef, ppo.motion_coef = None, 0.0, 2.0
    ppo.retain_teacher, ppo.retain_coef = None, 0.0
    ppo._module_skills = ["wall_run"] * 4
    ppo._motion_actions = [None, np.array([0.3, -0.2]), None, np.array([1.0, 0.0])]
    ppo._last_obs = np.zeros((4, 3), dtype=np.float32)
    ppo.action_space = type("Box", (), {"shape": (2,)})()
    labels = ppo._label(None)
    assert labels["teacher_weight"].tolist() == [0.0, 2.0, 0.0, 2.0]
    assert np.allclose(labels["teacher_action"][[1, 3]], [[0.3, -0.2], [1.0, 0.0]])
    ppo.teacher, ppo.distill_coef = Stub([1.0, 1.0, 0.0, 0.0]), 1.0  # a row the move also labels is the move's
    ppo.retain_teacher, ppo.retain_coef = Stub([1.0, 1.0, 1.0, 1.0]), 1.0
    labels = ppo._label(None)
    assert labels["teacher_weight"].tolist() == [1.0, 2.0, 0.0, 2.0]
    assert np.allclose(labels["teacher_action"][1], [0.3, -0.2]) and np.allclose(labels["teacher_action"][0], -0.5)
    assert labels["retain_weight"].tolist() == [0.0, 0.0, 1.0, 0.0]
    ppo.motion_coef = 0.0  # off: no labels from it
    ppo.teacher = ppo.retain_teacher = None
    assert ppo._label(None) == {}


def test_a_recorded_move_pulls_the_means_toward_its_actions(tmp_path):
    """Trained with ``motion_coef`` and no teacher, the policy's means move toward the actions the
    environment labels its steps with (``info["motion_action"]``)."""
    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    from g1_parkour.symmetric_ppo import SymmetricPPO

    class Taught(gym.Wrapper):
        def _label(self, info):
            return {**info, "motion_action": np.full(self.action_space.shape, 0.5, dtype=np.float32)}

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            return obs, self._label(info)

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            return obs, reward, terminated, truncated, self._label(info)

    env = VecNormalize(make_vec_env("Flat", n_envs=1, seed=0, wrapper_class=Taught), norm_reward=True)
    try:
        student = _ppo(SymmetricPPO, env, motion_coef=100.0, learning_rate=5e-3)
        untrained = copy.deepcopy(student.policy)
        student.learn(640)
        buffer = student.rollout_buffer
        assert np.all(buffer.teacher_weights == 100.0) and np.allclose(buffer.teacher_actions, 0.5)
        assert _label_distance(student.policy, buffer) < 0.5 * _label_distance(untrained, buffer)
        assert student.logger.name_to_value["train/distill_loss"] > 0.0
    finally:
        env.close()


def test_a_cat_leap_is_labelled_from_the_scans_reach_before_its_take_off():
    """``info["teacher_skill"]`` names the cat leap from ``SCAN_REACH`` before its take-off edge,
    where its pit is in view and the jump is made, not along the run-in before it."""
    from g1_parkour.terrain.actors import LedgeActor

    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("cat_leap",), "skill_weights": {"cat_leap": 1.0},
                          "num_modules": 1, "num_modules_growth": 0}
    cfg.events.climb_stage_share = cfg.events.module_start_share = 0.0
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=0)
        leap = next(a for a in env._actors if isinstance(a, LedgeActor) and a.takeoff_x is not None)
        env._target_index = 1
        env.data.qpos[0] = leap.takeoff_x - LedgeActor.SCAN_REACH - 0.2
        assert env._module_skill() == "cat_leap" and env._teacher_skill() == ""
        env.data.qpos[0] = leap.takeoff_x - LedgeActor.SCAN_REACH + 0.2
        assert env._teacher_skill() == "cat_leap"
        env.data.qpos[0] = leap.riser_x - 0.3  # at the wall
        assert env._teacher_skill() == "cat_leap"
    finally:
        env.close()


def test_procedural_pays_the_cat_leaps_wall_push_on_leaps_alone():
    """Procedural has the CatLeap teacher's leap rewards (``tasks.CAT_LEAP_REWARDS``) and its fixed
    2.6 m/s run-up; its wall-push terms pay nothing on Climb's ledges, which have no take-off."""
    cfg = tasks.parkour_cfg()
    for name, weight in tasks.CAT_LEAP_REWARDS.items():
        assert getattr(cfg.reward, name) == weight
    assert cfg.skill_speed_fixed["cat_leap"] == 2.6 and "cat_leap" in cfg.events.stage_sets
    climb = ParkourEnv(cfg_with_ledge := tasks.climb_cfg())
    try:
        assert all(getattr(cfg_with_ledge.reward, name) == 0.0 for name in tasks.CAT_LEAP_REWARDS)
        climb.cfg.reward = cfg.reward  # the weights on, on a plain ledge
        climb.reset(seed=0, options={"climb_stage": "push_up"})
        climb.step(np.zeros(climb.action_space.shape))
        climb._ratchet_height_gain = 0.1
        climb.data.qvel[2] = 0.5
        assert climb._wall_push() == 0.0 and climb._push_work() == 0.0
    finally:
        climb.close()


def test_the_kl_stop_goes_by_the_steps_no_teacher_labels():
    """Distillation moves the labelled steps' means on purpose, under their scaled-down noise, and
    counted they ended every procedural_0.0.30 update after ~11 of its 320 gradient steps
    (2026-12-07). Without ``kl_taught`` the stop goes by the other steps; a minibatch all labelled
    keeps its whole mean, and ``kl_taught`` restores the old rule."""
    import torch as th

    from g1_parkour.symmetric_ppo import SymmetricPPO

    ppo = SymmetricPPO.__new__(SymmetricPPO)
    row_kl = th.tensor([0.2, 0.0, 0.4, 0.02])
    taught = th.tensor([True, False, True, False])
    ppo.kl_taught = False
    assert ppo._stop_kl(row_kl, taught) == pytest.approx(0.01)
    assert ppo._stop_kl(row_kl, th.ones(4, dtype=th.bool)) == pytest.approx(0.155)
    assert ppo._stop_kl(row_kl, None) == pytest.approx(0.155)
    ppo.kl_taught = True
    assert ppo._stop_kl(row_kl, taught) == pytest.approx(0.155)


def test_the_distill_phase_trains_the_labels_after_ppo(tmp_path):
    """``distill_epochs`` passes over each rollout on the distillation losses alone, after PPO's
    update and outside its KL stop (2026-12-07): from the same start, one update brings the student
    much nearer its teacher's labels than PPO's steps alone, and logs the phase's steps and loss."""
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist", bias=0.5)
    env.close()
    closer, logged = {}, {}
    for epochs in (0, 3):  # each its own fresh environment: one rollout, one update
        env = _flat_vec_env()
        try:
            student = _ppo(SymmetricPPO, env, teacher=Teacher(checkpoint, env), distill_coef=10.0,
                           learning_rate=1e-3, target_kl=1e-4, distill_epochs=epochs)
            untrained = copy.deepcopy(student.policy)
            student.learn(64)
            buffer = student.rollout_buffer
            closer[epochs] = _label_distance(student.policy, buffer) / _label_distance(untrained, buffer)
            logged[epochs] = dict(student.logger.name_to_value)
        finally:
            env.close()
    assert closer[3] < 0.6 and closer[3] < closer[0] - 0.3  # 0.34 vs 0.92
    assert logged[3]["train/distill_phase_steps"] == 3 * 2  # 64 steps / 32 per minibatch, 3 passes
    assert logged[3]["train/distill_phase_loss"] > 0.0 and "train/distill_phase_steps" not in logged[0]
    with pytest.raises(ValueError):
        SymmetricPPO("MlpPolicy", _flat_vec_env(), distill_epochs=-1)


def test_each_teachers_rewards_are_paid_on_its_own_modules(tmp_path):
    """``with_taught_rewards`` (2026-12-07): every skill a teacher trained is paid the reward
    settings its run had where they differ from the task's (terms the code still has, lists as the
    tuples ``RewardCfg`` holds); a task's own ``skill_rewards`` entry wins, and a teacher of every
    skill adds nothing."""
    from dataclasses import asdict

    from g1_parkour.distill import taught_rewards, with_taught_rewards

    def teacher(name, reward, skills):
        directory = tmp_path / name
        directory.mkdir()
        params = {"skills": list(skills)} if skills else {}
        (directory / "run_config.json").write_text(json.dumps(
            {"arguments": {}, "environment": {"terrain": {"params": params}, "reward": reward}}))
        return directory / "final.zip"

    cfg = tasks.TASKS["Procedural"]()
    recorded = {**asdict(cfg.reward), "wall_plant_speed": 40.0, "wall_plant_speed_range": [3.5, 4.5],
                "stage_pose": 30.0, "a_retired_term": 5.0, "touchdown_reach": None}
    ramp = teacher("ramp", recorded, ("vertical_ramp",))
    assert taught_rewards(cfg, ramp) == {"wall_plant_speed": 40.0, "wall_plant_speed_range": (3.5, 4.5), "stage_pose": 30.0}
    everything = teacher("all", {**asdict(cfg.reward), "stage_pose": 99.0}, None)
    cfg.skill_rewards = {"vertical_ramp": {"stage_pose": 12.0}}
    cfg = with_taught_rewards(cfg, [ramp, everything])
    assert cfg.skill_rewards == {"vertical_ramp": {"wall_plant_speed": 40.0, "wall_plant_speed_range": (3.5, 4.5),
                                                   "stage_pose": 12.0}}  # the task's entry wins


def test_the_reward_settings_follow_the_module_the_robot_is_on():
    """``ParkourEnvCfg.skill_rewards``: on a module of that skill (the active waypoint's) the reward
    settings are ``cfg.reward`` with the skill's overrides, elsewhere ``cfg.reward`` itself."""
    cfg = tasks.parkour_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("hurdle",), "num_modules": 1, "num_modules_growth": 0}
    cfg.events.climb_stage_share = 0.0
    cfg.skill_rewards = {"hurdle": {"feet_clearance": 7.0, "feet_clearance_window": [0.1, 0.2]}}
    env = ParkourEnv(cfg)
    try:
        env.reset(seed=0)
        assert env._module_skill() == "" and env.reward_cfg is env.cfg.reward  # the start pad
        for env._target_index in range(len(env._waypoints)):  # the hurdle's first waypoint
            if env._module_skill() == "hurdle":
                break
        env.step(np.zeros(env.action_space.shape))
        assert env.reward_cfg.feet_clearance == 7.0 and env.reward_cfg.feet_clearance_window == (0.1, 0.2)
        assert env.cfg.reward.feet_clearance == 0.5 and env.reward_cfg.progress == env.cfg.reward.progress
        env._target_index = len(env._waypoints) - 1  # the finish
        env._update_reward_cfg()
        assert env.reward_cfg is env.cfg.reward
    finally:
        env.close()


def test_the_teacher_drives_fresh_attempts_at_its_modules_and_hands_back():
    """``teacher_drive`` (DAgger's mixing, 2026-12-07): an attempt at a taught module, entered afresh, is
    driven at the current share; a driven one hands back at ``teacher_handover`` and stays the
    policy's for the rest of the attempt; untaught steps are never driven; the share falls to 0."""
    from g1_parkour.symmetric_ppo import SymmetricPPO

    ppo = SymmetricPPO.__new__(SymmetricPPO)
    ppo.teacher, ppo.seed, ppo.num_timesteps = object(), 0, 1000
    ppo.teacher_drive, ppo.teacher_drive_steps, ppo.teacher_handover = 1.0, 100, 0.0
    ppo._module_skills = ["ledge", "run", "ledge"]
    labels = {"teacher_weight": np.array([3.0, 0.0, 3.0], dtype=np.float32)}
    none = np.zeros(3, dtype=bool)
    assert ppo._drive(labels, none).tolist() == [True, False, True]
    ppo.teacher_handover = 1.0
    assert ppo._drive(labels, none).tolist() == [False, False, False]  # handed back
    ppo.teacher_handover = 0.0
    assert ppo._drive(labels, none).tolist() == [False, False, False]  # the same attempt stays the policy's
    assert ppo._drive(labels, np.array([True, False, False])).tolist() == [True, False, False]  # a new episode
    ppo.num_timesteps = 1050
    assert ppo.drive_share() == pytest.approx(0.5)
    ppo.num_timesteps = 5000
    assert ppo.drive_share() == 0.0


def test_a_held_drive_hands_back_after_its_point_and_moves_the_point_earlier_as_hand_backs_pass():
    """``teacher_drive_held`` (the user, 2026-12-17): an attempt at a module with hand-back points is
    driven at the held share whatever ``drive_share`` is, hands back within ``DRIVE_HANDBACK_STEPS`` of
    passing its point (``info["drive_points"]``), not at ``teacher_handover``; the module's outcome
    (``info["modules_recorded"]``) moves the point a step earlier after a window passing at
    ``DRIVE_PROMOTE``, later under ``DRIVE_DEMOTE``; before the first point the module is not driven.
    The points are saved and restored by name."""
    from g1_parkour.env import DRIVE_POINTS
    from g1_parkour.symmetric_ppo import SymmetricPPO

    ppo = SymmetricPPO.__new__(SymmetricPPO)
    ppo.teacher, ppo.seed, ppo.num_timesteps = object(), 0, 1000
    ppo.teacher_drive, ppo.teacher_drive_steps, ppo.teacher_handover = 0.0, 100, 1.0
    ppo.teacher_drive_held, ppo.teacher_drive_points = 1.0, dict(DRIVE_POINTS)
    assert ppo.drive_handback_points() == {"ledge": "knee_on_top", "wall_run_double": "wall_b", "recovery_roll": "rolled"}
    ppo._module_skills = ["ledge", "cat_leap"]
    labels = {"teacher_weight": np.array([6.0, 6.0], dtype=np.float32)}
    none = np.zeros(2, dtype=bool)
    assert ppo._drive(labels, none).tolist() == [True, False]  # held share 1; the cat leap's share 0
    ppo._drive_points_now = [("catch",), ()]
    for _ in range(5):  # handover 1.0 is not the held module's: it waits for its point
        assert ppo._drive(labels, none).tolist() == [True, False]
    ppo._drive_points_now = [("catch", "knee_on_top"), ()]
    steps = 0
    while ppo._drive(labels, none)[0]:
        steps += 1
    assert steps <= SymmetricPPO.DRIVE_HANDBACK_STEPS
    assert ppo._handback_pending[0] == ("ledge", 1)
    ppo._handback_outcomes([{"modules_recorded": [("ledge", True)]}, {}], [False, False])
    assert ppo._handback_pending[0] is None and ppo._handback_results["ledge"] == [True]
    for _ in range(SymmetricPPO.DRIVE_WINDOW - 1):
        ppo._record_handback("ledge", 1, True)
    assert ppo.drive_handback_points()["ledge"] == "catch" and ppo._handback_results["ledge"] == []
    ppo._record_handback("ledge", 1, False)  # a hand-back at the old point says nothing of the new
    assert ppo._handback_results["ledge"] == []
    for _ in range(SymmetricPPO.DRIVE_WINDOW):
        ppo._record_handback("ledge", 0, False)
    assert ppo.drive_handback_points()["ledge"] == "knee_on_top"  # back later under DRIVE_DEMOTE
    assert ppo.set_drive_handback_points({"ledge": "none", "gone": "x", "wall_run_double": "wall_a"}) == {
        "ledge": "none", "wall_run_double": "wall_a"}
    assert ppo._drive(labels, np.ones(2, dtype=bool)).tolist() == [False, False]  # none: the policy's alone


def test_the_drive_share_holds_then_falls_and_wall_plants_are_counted_by_hand():
    """``teacher_drive_hold`` keeps the share at its full value for that many steps before the linear
    fall (procedural_0.0.33); ``info["wall_plant"]`` steps are counted under the teacher's hand and
    the student's own, logged with the update."""
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        ppo = _ppo(SymmetricPPO, env)
        ppo.teacher_drive, ppo.teacher_drive_steps, ppo.teacher_drive_hold = 0.5, 100, 50
        ppo._drive_from, ppo.num_timesteps = 0, 0
        assert ppo.drive_share() == 0.5
        ppo.num_timesteps = 50
        assert ppo.drive_share() == 0.5
        ppo.num_timesteps = 100
        assert ppo.drive_share() == pytest.approx(0.25)
        ppo.num_timesteps = 150
        assert ppo.drive_share() == 0.0
        with pytest.raises(ValueError):
            SymmetricPPO("MlpPolicy", env, teacher_drive_hold=-1)
    finally:
        env.close()


def test_driven_steps_take_the_teachers_actions_and_stay_out_of_ppos_loss(tmp_path):
    """A rollout the teacher drives throughout (share 1, no handover) holds its action means as the
    actions, every step flagged ``driven``; PPO's policy loss then has no step of its own (0) while the
    labels still pull the policy toward the teacher."""
    from g1_parkour.distill import Teacher
    from g1_parkour.symmetric_ppo import SymmetricPPO

    env = _flat_vec_env()
    try:
        checkpoint = _save_teacher(_ppo(SymmetricPPO, env), env, tmp_path / "specialist", bias=0.5)
        teacher = Teacher(checkpoint, env)
        student = _ppo(SymmetricPPO, env, teacher=teacher, distill_coef=10.0, learning_rate=1e-3,
                       teacher_drive=1.0, teacher_handover=0.0)
        untrained = copy.deepcopy(student.policy)
        student.learn(64)
        buffer = student.rollout_buffer
        assert np.all(buffer.driven == 1.0)
        assert np.allclose(buffer.actions.reshape(-1, buffer.action_dim), buffer.teacher_actions.reshape(-1, buffer.action_dim))
        logged = student.logger.name_to_value
        assert logged["train/policy_gradient_loss"] == 0.0 and logged["train/teacher_driven_steps"] == 1.0
        assert _label_distance(student.policy, buffer) < _label_distance(untrained, buffer)
        with pytest.raises(ValueError):
            SymmetricPPO("MlpPolicy", env, teacher_drive=1.5)
    finally:
        env.close()
