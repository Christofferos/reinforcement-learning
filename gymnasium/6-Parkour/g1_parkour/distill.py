"""Distilling a specialist into the main policy.

A frozen teacher labels the states the student visits with its own action means (DAgger: Ross,
Gordon & Bagnell 2011), and :class:`~g1_parkour.symmetric_ppo.SymmetricPPO` adds the squared
distance from the student's means to them to its PPO loss on the steps the teacher knows
(kickstarting: Schmitt et al. 2018), so the student keeps learning from the reward where the
teacher is silent and can pass it where it is not. Robot Parkour Learning (Zhuang et al., CoRL
2023) trained one policy per obstacle and distilled them into a single parkour policy this way;
here the Climb specialist (``tasks.climb_cfg``) teaches Procedural the ledge.

The teacher reads the raw observation through its own normalisation statistics
(``.vecnormalize.pkl``), so the student's can keep moving, and labels only the modules of the
skills its run trained (its ``run_config.json``; Climb's ``("ledge",)``), told apart by the
environment's ``info["teacher_skill"]``. A second, retention teacher can be the student's own
starting checkpoint, labelling every step the first leaves, so the old skills are held while the
new one is learned (Progress & Compress: Schwarz et al. 2018); PPO's own practice on them is the
first line of defence, so it is off unless asked for (train.py ``--retain-coef``).
"""

from __future__ import annotations

import pickle

import numpy as np
import torch as th

from .checkpoints import match_action_scale, match_last_action_inputs, normalizer_path, run_config, trained_action_range


class Teacher:
    """A frozen PPO policy that labels observations with its action means.

    ``checkpoint`` is its ``.zip``, read with the ``.vecnormalize.pkl`` beside it (without one
    the raw observation is taken as it is) and its ``run_config.json`` for the skills it trained
    and the action scales it trained at, which are matched to ``env``'s
    (``checkpoints.match_action_scale``). Its observation and action spaces must be ``env``'s.
    ``skills`` names the modules it labels, by ``info["teacher_skill"]``; None takes the run's
    (``trained_skills``), and a run without named skills (Procedural) labels every step."""

    def __init__(self, checkpoint, env, skills: tuple[str, ...] | None = ..., device: str = "cpu",
                 skip: tuple[str, ...] = (), weight: float = 1.0):
        from stable_baselines3 import PPO

        self.checkpoint = str(checkpoint)
        self.model = PPO.load(self.checkpoint, device=device)
        base = getattr(env, "unwrapped", env)
        if hasattr(base, "envs"):  # a vectorised env: its first environment stands for all
            base = base.envs[0].unwrapped
        if (self.model.observation_space.shape != base.observation_space.shape
                or self.model.action_space.shape != base.action_space.shape):
            raise ValueError(f"teacher {self.checkpoint} has observation space {self.model.observation_space.shape} "
                             f"and action space {self.model.action_space.shape}; the environment has "
                             f"{base.observation_space.shape} and {base.action_space.shape}")
        self.rescaled = match_action_scale(self.model, self.checkpoint, base)
        """(actuator, its scale, the environment's) for each action output rescaled."""
        self.policy = self.model.policy
        self.policy.set_training_mode(False)
        self.normalizer = None
        stats = normalizer_path(self.checkpoint)
        if stats.exists():
            with stats.open("rb") as handle:
                self.normalizer = pickle.load(handle)
            self.normalizer.training = False
            match_last_action_inputs(self.normalizer, self.rescaled, base)
        self.skills = self.trained_skills(self.checkpoint) if skills is ... else skills
        """The skills whose modules it labels; None labels every step."""
        self.weight = float(weight)
        """How hard its labels pull, relative to the other teachers' (train.py ``--distill-coef``,
        one value per teacher, from procedural_0.0.26): each labelled row's weight in the loss."""
        self.skip = tuple(skip)
        """Skills whose modules it never labels, whatever ``skills`` says: a retention teacher kept
        off a skill being retrained (train.py ``--retain-skip``)."""
        self.low, self.high = trained_action_range(self.rescaled, base.action_space.low, base.action_space.high)
        """Its labels' bounds: the action space's, narrowed for a widened action to the reach it
        trained with (``checkpoints.trained_action_range``)."""

    @staticmethod
    def trained_skills(checkpoint) -> tuple[str, ...] | None:
        """The skills the run that saved ``checkpoint`` named for its courses (``TerrainCfg.params
        ["skills"]``), or None: every skill, or no run config."""
        config = run_config(checkpoint)
        if config is None:
            return None
        skills = config.get("environment", {}).get("terrain", {}).get("params", {}).get("skills")
        return tuple(skills) if skills else None

    @property
    def labels(self) -> str:
        """What it labels, for a log line: ``"the ledge modules"`` or ``"every step"``."""
        return "every step" if self.skills is None else "the " + ", ".join(self.skills) + " modules"

    def weights(self, module_skills) -> np.ndarray:
        """Its ``weight`` for each of ``module_skills`` (``info["teacher_skill"]`` per environment) it
        labels, else 0."""
        return np.array([self.weight if (self.skills is None or skill in self.skills) and skill not in self.skip else 0.0
                         for skill in module_skills], dtype=np.float32)

    def actions(self, raw_observations: np.ndarray, module_skills=None) -> np.ndarray:
        """Its action means at ``raw_observations`` (rows, as the environment emits them), clipped
        to the action space: what it does there. Deterministic, so a label is the same every time.
        ``module_skills`` (the rows' ``info["teacher_skill"]``) is for ``TeacherSet``; one teacher
        labels every row it is given."""
        obs = np.asarray(raw_observations, dtype=np.float64)
        if self.normalizer is not None:
            obs = self.normalizer.normalize_obs(obs)
        with th.no_grad():
            mean = self.policy.get_distribution(self.policy.obs_to_tensor(obs)[0]).mode()
        return np.clip(mean.cpu().numpy().astype(np.float32), self.low, self.high)


class TeacherSet:
    """Several specialists behind one ``Teacher``'s interface: each labels its own skills' modules
    (Robot Parkour Learning's one specialist per obstacle), the Climb teacher the ledge and the
    CatLeap teacher the cat leap (2026-11-15). Their skills must not overlap, and each must name
    its skills: one labelling every step would leave the others nothing."""

    def __init__(self, teachers):
        self.teachers = tuple(teachers)
        if not self.teachers:
            raise ValueError("a TeacherSet needs at least one teacher")
        owner: dict[str, Teacher] = {}
        for teacher in self.teachers:
            if teacher.skills is None:
                raise ValueError(f"teacher {teacher.checkpoint} labels every step; with others each must name its skills")
            for skill in teacher.skills:
                if skill in owner:
                    raise ValueError(f"skill {skill!r} is taught by both {owner[skill].checkpoint} and {teacher.checkpoint}")
                owner[skill] = teacher
        self._owner = owner
        self.skills = tuple(owner)
        self.skip = ()
        self.rescaled = [r for teacher in self.teachers for r in teacher.rescaled]
        self.checkpoint = ", ".join(teacher.checkpoint for teacher in self.teachers)

    @property
    def labels(self) -> str:
        return "; ".join(f"{teacher.checkpoint}: {teacher.labels}" for teacher in self.teachers)

    def weights(self, module_skills) -> np.ndarray:
        """Each row's owning teacher's ``weight``, 0 where no teacher labels it."""
        return np.array([self._owner[skill].weight if skill in self._owner else 0.0 for skill in module_skills],
                        dtype=np.float32)

    def actions(self, raw_observations: np.ndarray, module_skills=None) -> np.ndarray:
        """Each row labelled by the teacher of its module's skill (``module_skills``, one per row)."""
        if module_skills is None:
            raise ValueError("a TeacherSet labels by each row's module skill")
        raw = np.asarray(raw_observations)
        out = np.zeros((len(raw), self.teachers[0].low.shape[0]), dtype=np.float32)
        for teacher in self.teachers:
            rows = [i for i, skill in enumerate(module_skills) if self._owner.get(skill) is teacher]
            if rows:
                out[rows] = teacher.actions(raw[rows])
        return out


TAUGHT_ACTION_NOISE = 0.5
"""Training's action-noise scale (``TerrainCfg.skill_action_noise``) on a module a teacher labels,
for skills the task does not set one for (the user, 2026-11-18): a taught skill gets its moves from
the labels, not from exploring, and full noise breaks the precise ones it is taught. The cat leap
passed 32/40 noise-free but 21/40 at full noise (procedural_0.0.26)."""


def with_taught_action_noise(cfg, checkpoints, scale: float = TAUGHT_ACTION_NOISE):
    """``cfg`` with ``scale`` as the action-noise scale of every skill the teacher ``checkpoints``
    trained (``Teacher.trained_skills``) that its ``skill_action_noise`` leaves out; the ones it
    names keep theirs. A teacher of every skill (no named skills) adds nothing."""
    taught = [skill for checkpoint in checkpoints for skill in (Teacher.trained_skills(checkpoint) or ())]
    cfg.terrain.skill_action_noise = {**dict.fromkeys(taught, scale), **cfg.terrain.skill_action_noise}
    return cfg


def taught_rewards(cfg, checkpoint) -> dict:
    """The reward settings the teacher ``checkpoint`` trained with (its ``run_config.json``) that
    differ from ``cfg.reward``'s: only terms ``RewardCfg`` still has (a renamed or retired one is
    left out) and that the teacher's run recorded (a term newer than it keeps ``cfg``'s value), lists
    as the tuples ``RewardCfg`` holds. Empty without a run config."""
    from dataclasses import fields

    config = run_config(checkpoint)
    recorded = (config or {}).get("environment", {}).get("reward", {})
    current = {f.name for f in fields(cfg.reward)}
    overrides = {}
    for name, value in recorded.items():
        if name not in current or value is None:
            continue
        mine = getattr(cfg.reward, name)
        value = tuple(value) if isinstance(value, list) and isinstance(mine, tuple) else value
        if value != mine:
            overrides[name] = value
    return overrides


def with_taught_rewards(cfg, checkpoints):
    """``cfg`` paying each teacher's rewards on its skills' modules (``ParkourEnvCfg.skill_rewards``,
    2026-12-07, the user: rewarded by the module it is on, as its teacher was): for every skill a
    teacher ``checkpoint`` trained (``Teacher.trained_skills``), the reward settings its run differed
    in (``taught_rewards``), under the task's own entries for that skill, which win. A teacher of
    every skill (no named skills) adds nothing. Procedural's double wall run and vertical ramp had
    paid none of their teachers' ``wall_plant_speed`` 40, the reward their plants were learned for."""
    skill_rewards = dict(cfg.skill_rewards)
    for checkpoint in checkpoints:
        overrides = taught_rewards(cfg, checkpoint)
        for skill in Teacher.trained_skills(checkpoint) or ():
            merged = {**overrides, **cfg.skill_rewards.get(skill, {})}
            if merged:
                skill_rewards[skill] = merged
    cfg.skill_rewards = skill_rewards
    return cfg


def make_teacher(checkpoints, env, weights=None):
    """A ``Teacher`` for one checkpoint, a ``TeacherSet`` for several; ``weights``, one per
    checkpoint, are their ``Teacher.weight`` (1 each by default)."""
    checkpoints = [checkpoints] if isinstance(checkpoints, (str, bytes)) or not hasattr(checkpoints, "__iter__") else list(checkpoints)
    weights = [1.0] * len(checkpoints) if weights is None else list(weights)
    if len(weights) != len(checkpoints):
        raise ValueError(f"{len(weights)} teacher weights for {len(checkpoints)} teachers")
    teachers = [Teacher(checkpoint, env, weight=weight) for checkpoint, weight in zip(checkpoints, weights)]
    return teachers[0] if len(teachers) == 1 else TeacherSet(teachers)
