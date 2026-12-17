"""PPO with left/right mirror symmetry.

``symmetry`` selects how the mirror maps from :mod:`g1_parkour.symmetry` enter training:

- ``"loss"``: a mirror loss pulling the policy mean at each mirrored state toward the mirrored
  mean at the original state (Yu, Turk & Liu 2018, also used for Digit by van Marum et al.
  2024). Abdolhosseini et al. (2019) found it the most consistent way to get symmetric gaits.
  It works from any starting policy, including an asymmetric one being resumed.
- ``"augment"``: every minibatch also trains on its mirrored copy, which keeps the original
  advantages, returns and old log-probabilities (Mittal et al. 2024). It learns fastest from a
  near-symmetric policy, but mirrored samples of a strongly asymmetric policy fall far outside
  the PPO clip range and teach almost nothing. Augmentation also keeps the action std mirror
  symmetric (see :meth:`SymmetricPPO.symmetrise_action_std`).
- ``"both"``, or ``"none"`` for plain PPO.

Action noise can be scaled per step: each environment's ``info["action_noise_scale"]`` (the
environment sets it from the module the robot is on, ``TerrainCfg.skill_action_noise``) scales
the policy's std for the next action it samples. The scale is stored with the step and the update
evaluates log-probabilities and entropy under the same scaled distribution, so the PPO ratio
stays exact. With every scale 1 training follows stable_baselines3's own code paths.

``bounds_coef`` adds an action-bounds loss (as rl_games' ``bounds_loss_coef``): the squared
amount by which each action's mean lies outside the action space ([-1, 1] here), summed over
actions and averaged over the minibatch. Actions are clipped to [-1, 1], so a mean of 5 acts like a mean of 1 but no noise
can ever move it, and nothing stopped the policy drifting there: procedural_0.0.4-0.0.7 had a
median |mean| of 2.2 and 88% of hip and knee means outside the bounds, which made their control
bang-bang. The loss pulls such means back to the bound without changing what the clipped action
does; inside it there is no loss at all.

Observations reach the policy normalised by ``VecNormalize``, whose statistics need not be
symmetric, so they are mirrored in raw units: un-normalise, mirror, normalise again.

``teacher`` (a :class:`~g1_parkour.distill.Teacher`) distils a specialist in: each rollout step is
labelled with the teacher's action means, where it labels (its skills' modules, by the
environment's ``info["teacher_skill"]``), and ``distill_coef`` times the mean squared distance of
the policy's means from them, over the labelled steps of a minibatch, joins the loss, as the
mirror loss does. PPO's own loss stays on every step, so the policy keeps learning from the
reward where the teacher is silent and may pass it where it is not (kickstarting). A
``retain_teacher`` labels the steps the teacher leaves, at ``retain_coef``. A recorded move teaches
the same way (``motion_coef``): after a start along it, the environment gives the move's own action
for each step (``info["motion_action"]``) as the label, in place of a teacher's.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import explained_variance, obs_as_tensor
from torch.nn import functional as F

from .symmetry import Mirror


class NoiseScaledSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    noise_scales: th.Tensor
    teacher_actions: th.Tensor
    teacher_weights: th.Tensor
    retain_actions: th.Tensor
    retain_weights: th.Tensor
    driven: th.Tensor


class NoiseScaledRolloutBuffer(RolloutBuffer):
    """A rollout buffer that also keeps the action-noise scale each step was sampled with and,
    for distillation (``SymmetricPPO.teacher``), the teacher's action means at each step with the
    weight of its label there (0 off its modules), and the retention teacher's means."""

    EXTRAS = ("noise_scales", "teacher_actions", "teacher_weights", "retain_actions", "retain_weights", "driven")

    def reset(self) -> None:
        self.noise_scales = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)
        self.teacher_actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)
        self.teacher_weights = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.retain_actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)
        self.retain_weights = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.driven = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)  # the teacher's action taken
        super().reset()

    def add(self, *args, noise_scale: np.ndarray | None = None, teacher_action: np.ndarray | None = None,
            teacher_weight: np.ndarray | None = None, retain_action: np.ndarray | None = None,
            retain_weight: np.ndarray | None = None, driven: np.ndarray | None = None, **kwargs) -> None:
        for name, value in zip(self.EXTRAS, (noise_scale, teacher_action, teacher_weight, retain_action, retain_weight, driven)):
            if value is not None:
                getattr(self, name)[self.pos] = value
        super().add(*args, **kwargs)

    def get(self, batch_size: int | None = None):
        if not self.generator_ready:
            for name in self.EXTRAS:
                setattr(self, name, self.swap_and_flatten(getattr(self, name)))
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds: np.ndarray, env=None) -> NoiseScaledSamples:
        samples = super()._get_samples(batch_inds, env)
        return NoiseScaledSamples(*samples, self.to_torch(self.noise_scales[batch_inds].flatten()),
                                  self.to_torch(self.teacher_actions[batch_inds]),
                                  self.to_torch(self.teacher_weights[batch_inds].flatten()),
                                  self.to_torch(self.retain_actions[batch_inds]),
                                  self.to_torch(self.retain_weights[batch_inds].flatten()),
                                  self.to_torch(self.driven[batch_inds].flatten()))


class SymmetricPPO(PPO):
    MODES = ("none", "loss", "augment", "both")

    def __init__(self, *args, symmetry: str = "none", symmetry_coef: float = 1.0,
                 mirror: tuple[Mirror, Mirror] | None = None, max_std: float | None = None,
                 bounds_coef: float = 0.0, teacher=None, distill_coef: float = 0.0,
                 retain_teacher=None, retain_coef: float = 0.0, motion_coef: float = 0.0,
                 kl_taught: bool = False, distill_epochs: int = 1, teacher_drive: float = 0.0,
                 teacher_drive_steps: int = 20_000_000, teacher_handover: float = 0.01,
                 teacher_drive_hold: int = 0, teacher_drive_held: float = 0.0,
                 teacher_drive_points: dict[str, tuple[str, ...]] | None = None, **kwargs):
        if max_std is not None and not max_std > 0:
            raise ValueError("max_std must be positive")
        if not bounds_coef >= 0:
            raise ValueError("bounds_coef must be non-negative")
        if not distill_coef >= 0 or not retain_coef >= 0 or not motion_coef >= 0:
            raise ValueError("distill_coef, retain_coef and motion_coef must be non-negative")
        self.bounds_coef = bounds_coef
        """Weight of the action-bounds loss; 0 leaves it out."""
        self.teacher = teacher
        """A ``distill.Teacher`` whose action means the policy's are pulled toward on the steps it
        labels (its skills' modules); None for plain training. Not saved: given on every run."""
        self.distill_coef = distill_coef
        """Weight of the distillation loss (an MSE on action means, as the mirror loss)."""
        self.retain_teacher = retain_teacher
        """A second teacher for the steps the first leaves: the policy's own starting checkpoint,
        so what it could do is held while it learns (Progress & Compress). Not saved either."""
        self.retain_coef = retain_coef
        self.motion_coef = motion_coef
        """Weight of a recorded move's labels (``info["motion_action"]``) in the distillation loss,
        each labelled step's as a teacher's ``weight``; 0 leaves them out. The wall run's last
        stride (2026-11-25): wall_run_0.0.16, paid for tracking the push's joints, still never made
        it, and given its actions to the lift-off finished the run 4-8/8."""
        if distill_epochs < 0:
            raise ValueError("distill_epochs must be non-negative")
        if not 0.0 <= teacher_drive <= 1.0 or teacher_drive_steps < 1 or not 0.0 <= teacher_handover <= 1.0 or teacher_drive_hold < 0:
            raise ValueError("teacher_drive and teacher_handover are shares in [0, 1], teacher_drive_steps positive, "
                             "teacher_drive_hold non-negative")
        self.teacher_drive = teacher_drive
        """The share of attempts at a taught module (a step the teacher labels, entered afresh) that the
        teacher drives, at the run's start (DAgger's mixing, Ross et al. 2011; the user, 2026-12-07):
        its action is taken in place of the policy's until it hands over, so the policy reaches, with
        labels, the states it cannot yet reach itself. procedural_0.0.31 never put a foot on the double
        wall run's first wall, whose labels then came only from stage starts there that fail at once.
        Falls linearly to 0 over ``teacher_drive_steps`` of this run; the driven steps are left out of
        PPO's own loss and KL (off-policy: not the policy's actions) and kept as labels."""
        self.teacher_drive_steps = teacher_drive_steps
        self.teacher_drive_hold = teacher_drive_hold
        """Environment steps of this run the share is held at ``teacher_drive`` before it starts to
        fall (procedural_0.0.33, the user, 2026-12-08: 0.0.32's 20M-step decay from 0.5 put the
        teacher on the double wall run's first wall but the student never planted there itself)."""
        self.teacher_handover = teacher_handover
        """Each driven step's chance the teacher hands back control there (0.01: ~100 steps, ~2 s at
        Procedural's 50 Hz, on average), so the policy carries on from states along the teacher's way."""
        if not 0.0 <= teacher_drive_held <= 1.0:
            raise ValueError("teacher_drive_held is a share in [0, 1]")
        self.teacher_drive_held = teacher_drive_held
        """The share of attempts at a module in ``teacher_drive_points`` the teacher drives, the whole run
        (in place of ``teacher_drive`` there; the user, 2026-12-17), handing back within
        ``DRIVE_HANDBACK_STEPS`` of passing its hand-back point, not at ``teacher_handover``: the policy
        finishes the move from the teacher's own states. Each module's point starts at its last and
        moves a point earlier once ``DRIVE_PROMOTE`` of a window of ``DRIVE_WINDOW`` hand-backs there
        pass the module, back later under ``DRIVE_DEMOTE``; before its first the policy runs the
        module alone (no drive). procedural_0.0.38's drive, fading out over 20M steps and handing
        back ~2 s after the ledge's wall came in view, left it climbing none of 40 noise-free ledges."""
        self.teacher_drive_points = dict(teacher_drive_points or {})
        """Per module, its hand-back points, first to last (``env.DRIVE_POINTS``), as
        ``info["drive_points"]`` reports them passed."""
        self.distill_epochs = distill_epochs
        """Passes over each rollout on the distillation losses alone, after PPO's update
        (``_distill_phase``); 0 leaves the labels to PPO's own steps. 1 by default, so every run with
        teachers gets it (train.py ``--distill-epochs``; Procedural 2, ``TASK_DEFAULTS``)."""
        self.kl_taught = kl_taught
        """Whether the steps a teacher or a recorded move labels count toward the KL early stop
        (``target_kl``). Until 2026-12-07 they did: the distill loss moves exactly those steps' means,
        under their scaled-down noise (``skill_action_noise`` 0.5-0.6, 3-4x the KL per unit of mean
        moved), so procedural_0.0.29/0.0.30 stopped every update after ~11 of its 320 gradient steps
        and ~80% of each rollout's labels were never trained on. Without them the stop guards PPO's
        own steps, as it does in a run without teachers."""
        self.symmetry = symmetry
        self.symmetry_coef = symmetry_coef
        self.mirror = mirror
        """(observation mirror, action mirror), rebuilt from the environment on every run."""
        self.max_std = max_std
        """Ceiling on the learned action std; None leaves it free."""
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        # Also on load, where the checkpoint's saved buffer class would replace a constructor's.
        self.rollout_buffer_class = NoiseScaledRolloutBuffer
        super()._setup_model()

    def _setup_learn(self, *args, **kwargs):
        # Cap a resumed policy's std before the first rollout, not after the first update.
        result = super()._setup_learn(*args, **kwargs)
        self.cap_action_std()
        infos = self._next_infos(self.env, np.ones(self.env.num_envs, dtype=bool), [{}] * self.env.num_envs)
        self._noise_scales = np.array([float(info.get("action_noise_scale", 1.0)) for info in infos], dtype=np.float32)
        self._module_skills = [info.get("teacher_skill", "") for info in infos]  # distill
        self._motion_actions = [info.get("motion_action") for info in infos]
        self._drive_points_now = [info.get("drive_points", ()) for info in infos]
        return result

    def _excluded_save_params(self) -> list[str]:
        # Checkpoints stay loadable by plain PPO.load; the maps and teachers come with each run.
        return super()._excluded_save_params() + [
            "mirror", "rollout_buffer_class", "_noise_scales", "teacher", "retain_teacher", "_module_skills",
            "_motion_actions", "_driving", "_drive_skill", "_drive_from", "_drive_rng", "_driven_share", "_plants",
            "_drive_points_now", "_handback", "_handback_in", "_handback_used", "_handback_pending", "_handback_results"]

    @staticmethod
    def _next_infos(env, dones, infos) -> list[dict]:
        """Each environment's info for the state its next action is chosen in: the step's, or at
        an episode's end the new episode's reset info (the innermost VecEnv's ``reset_infos``;
        the wrappers each keep a stale copy), so a start on a module reads as on it."""
        inner = env
        while hasattr(inner, "venv"):
            inner = inner.venv
        resets = getattr(inner, "reset_infos", None) or [{}] * len(dones)
        return [reset if done else info for done, info, reset in zip(dones, infos, resets)]

    def _label(self, env) -> dict:
        """The teachers' labels for the states in ``_last_obs`` (their raw observations, which
        ``VecNormalize`` keeps), for the rollout buffer: ``teacher_action`` and ``teacher_weight``
        where the teacher labels (``_module_skills``), ``retain_action`` and ``retain_weight``
        everywhere else but the retention teacher's ``skip`` modules; nothing without teachers, and
        no teacher is run where it has nothing to label."""
        teacher = self.teacher if getattr(self, "teacher", None) is not None and self.distill_coef > 0 else None
        retain = self.retain_teacher if getattr(self, "retain_teacher", None) is not None and self.retain_coef > 0 else None
        motions = getattr(self, "_motion_actions", None) if getattr(self, "motion_coef", 0.0) > 0 else None
        taught = [] if motions is None else [i for i, action in enumerate(motions) if action is not None]
        if teacher is None and retain is None and not taught:
            return {}
        raw = env.get_original_obs() if hasattr(env, "get_original_obs") else self._last_obs
        weights = teacher.weights(self._module_skills) if teacher is not None else np.zeros(len(raw), dtype=np.float32)
        weights = weights.copy()
        weights[taught] = 0.0  # a recorded move's steps are its own (below), no teacher's
        labels = {}
        # The rows no teacher labels (not 1 - weight: a teacher's weight may exceed 1, Teacher.weight).
        kept = (weights == 0) * retain.weights(self._module_skills) if retain is not None else np.zeros(len(raw), np.float32)
        kept[taught] = 0.0
        for key, model, rows in (("teacher_action", teacher, np.flatnonzero(weights)),
                                 ("retain_action", retain, np.flatnonzero(kept))):
            if model is None:
                continue
            actions = np.zeros((len(raw), self.action_space.shape[0]), dtype=np.float32)
            if len(rows):
                actions[rows] = model.actions(raw[rows], [self._module_skills[i] for i in rows])
            labels[key] = actions
        if taught:  # a recorded move's labels, as a teacher's: its action, at motion_coef
            actions = labels.setdefault("teacher_action", np.zeros((len(raw), self.action_space.shape[0]), dtype=np.float32))
            actions[taught] = np.array([motions[i] for i in taught], dtype=np.float32)
            weights[taught] = self.motion_coef
        if teacher is not None or taught:
            labels["teacher_weight"] = weights
        if retain is not None:
            labels["retain_weight"] = kept.astype(np.float32)
        return labels

    def _stop_kl(self, row_kl: th.Tensor, taught: th.Tensor | None) -> float:
        """The KL the early stop compares with ``target_kl``: the minibatch's mean, or with
        ``kl_taught`` off the mean over the steps no teacher labels (all of them if every step is
        labelled, so a fully taught minibatch still has a stop)."""
        if not len(row_kl):
            return 0.0  # every step driven by the teacher (SymmetricPPO.teacher_drive): none of the policy's
        if taught is None or getattr(self, "kl_taught", True) or not bool(taught.any()) or bool(taught.all()):
            return float(row_kl.mean())
        return float(row_kl[~taught].mean())

    def _label_loss(self, rollout_data, mean: th.Tensor, teaching: bool, retaining: bool,
                    distill_losses: list, retain_losses: list) -> th.Tensor | float:
        """The distillation losses on a minibatch: the means toward the teachers' labels (and a
        recorded move's) at ``distill_coef``, and toward the retention teacher's at ``retain_coef``,
        each step by its weight; each part's value appended to its list. 0 without labels."""
        loss = 0.0
        weights = rollout_data.teacher_weights
        if teaching and bool(weights.any()):
            distill_loss = self._weighted_mse(mean, rollout_data.teacher_actions, weights)
            # A recorded move's rows carry motion_coef themselves (no teacher: 1).
            loss = loss + (self.distill_coef if getattr(self, "teacher", None) is not None else 1.0) * distill_loss
            distill_losses.append(distill_loss.item())
        kept = rollout_data.retain_weights
        if retaining and bool((kept > 0).any()):
            retain_loss = self._weighted_mse(mean, rollout_data.retain_actions, kept)
            loss = loss + self.retain_coef * retain_loss
            retain_losses.append(retain_loss.item())
        return loss

    def _distill_phase(self, teaching: bool, retaining: bool) -> tuple[int, list, list]:
        """``distill_epochs`` passes over the rollout after PPO's update, on the distillation losses
        alone (``_label_loss``): no PPO loss, so no KL stop. The PPO update reaches only ~11 of its
        320 gradient steps before the stop, too few for the labels (procedural_0.0.30: one update
        moved the vertical ramp's error 0.0771 -> 0.0768; 64 steps of these 0.0771 -> 0.0654, 320
        0.0549, while the retention teacher's fell 0.0091 -> 0.0059). The teachers' and the retention
        teacher's rows together: the teachers' alone pulled every other module with them (retention
        error 0.0091 -> 0.0216 in 320 steps). Phasic Policy Gradient's auxiliary phase (Cobbe et al.
        2021) the same way. Gradient steps taken, and each part's losses."""
        distill_losses, retain_losses, steps = [], [], 0
        for _ in range(getattr(self, "distill_epochs", 0)):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                labelled = (rollout_data.teacher_weights > 0) | (rollout_data.retain_weights > 0)
                if not bool(labelled.any()):
                    continue
                mean = self.policy.get_distribution(rollout_data.observations).mode()
                loss = self._label_loss(rollout_data, mean, teaching, retaining, distill_losses, retain_losses)
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                steps += 1
        return steps, distill_losses, retain_losses

    @staticmethod
    def _weighted_mse(mean: th.Tensor, target: th.Tensor, weights: th.Tensor) -> th.Tensor:
        """The mean over the labelled rows (weight > 0) of each row's weight times the mean squared
        distance between the means. With 0/1 weights (until procedural_0.0.26) it is the plain mean
        over the labelled rows; a heavier teacher's rows (``Teacher.weight``) now pull harder rather
        than only shifting the balance between teachers, as dividing by the weights' sum would."""
        return (((mean - target) ** 2).mean(dim=1) * weights).sum() / (weights > 0).sum()

    def _scaled_distribution(self, obs: th.Tensor, scales: th.Tensor) -> th.distributions.Normal:
        """The behaviour distribution: the policy's Gaussian with its std times each row's scale."""
        normal = self.policy.get_distribution(obs).distribution
        return th.distributions.Normal(normal.mean, normal.stddev * scales.reshape(-1, 1))

    def evaluate_scaled_actions(self, obs: th.Tensor, actions: th.Tensor, scales: th.Tensor | None):
        """``policy.evaluate_actions`` under the distribution the actions were sampled from."""
        if scales is None or bool(th.all(scales == 1.0)):
            return self.policy.evaluate_actions(obs, actions)
        distribution = self._scaled_distribution(obs, scales)
        values = self.policy.predict_values(obs)
        return values, distribution.log_prob(actions).sum(dim=1), distribution.entropy().sum(dim=1)

    def drive_share(self) -> float:
        """``teacher_drive`` now: falling linearly from its value at this run's first rollout to 0
        over ``teacher_drive_steps`` environment steps."""
        if not getattr(self, "teacher_drive", 0.0):
            return 0.0
        start = getattr(self, "_drive_from", None)
        done = 0 if start is None else self.num_timesteps - start
        done = max(0, done - getattr(self, "teacher_drive_hold", 0))  # held at the full share first
        return self.teacher_drive * max(0.0, 1.0 - done / self.teacher_drive_steps)

    DRIVE_HANDBACK_STEPS = 33
    """At most this many steps (0.5 s at Procedural's 0.015 s step) after its hand-back point a held
    drive hands back, at random."""
    DRIVE_WINDOW = 20
    DRIVE_PROMOTE = 0.6
    DRIVE_DEMOTE = 0.2

    def _handbacks(self) -> dict[str, int]:
        """Each held module's hand-back point, an index into its ``teacher_drive_points`` (-1: none,
        the policy alone), its last to start with."""
        if getattr(self, "_handback", None) is None:
            self._handback = {skill: len(points) - 1 for skill, points in getattr(self, "teacher_drive_points", {}).items()}
            self._handback_results = {skill: [] for skill in self._handback}
        return self._handback

    def drive_handback_points(self) -> dict[str, str]:
        """Each held module's hand-back point by name ("none": the policy runs it alone), for the
        checkpoint's state (train.py ``save_state``)."""
        points = getattr(self, "teacher_drive_points", {})
        return {skill: points[skill][index] if index >= 0 else "none" for skill, index in self._handbacks().items()}

    def set_drive_handback_points(self, saved: dict[str, str]) -> dict[str, str]:
        """Restore ``drive_handback_points`` as saved (a module or point no longer held is skipped); returns those set."""
        handbacks, points, done = self._handbacks(), getattr(self, "teacher_drive_points", {}), {}
        for skill, name in saved.items():
            if skill in handbacks and (name == "none" or name in points[skill]):
                handbacks[skill] = -1 if name == "none" else points[skill].index(name)
                done[skill] = name
        return done

    def _record_handback(self, skill: str, index: int, passed: bool) -> None:
        """A hand-back at point ``index`` of ``skill`` passed its module or not: move the point a step
        earlier once a full window passes at ``DRIVE_PROMOTE``, later under ``DRIVE_DEMOTE``."""
        handbacks = self._handbacks()
        if handbacks.get(skill) != index:
            return  # handed back at a point since moved: says nothing about the new one
        results = self._handback_results[skill]
        results.append(passed)
        if len(results) < self.DRIVE_WINDOW:
            return
        rate = sum(results) / len(results)
        last = len(self.teacher_drive_points[skill]) - 1
        if rate >= self.DRIVE_PROMOTE:
            handbacks[skill] = index - 1
        elif rate < self.DRIVE_DEMOTE and index < last:
            handbacks[skill] = index + 1
        if handbacks[skill] != index:
            results.clear()
        else:
            del results[0]

    def _drive(self, labels: dict, dones_before: np.ndarray) -> np.ndarray:
        """Which environments the teacher drives this step: on entering a step it labels afresh (a new
        taught module, or a new episode on one) an attempt is drawn driven at ``drive_share``, or at
        ``teacher_drive_held`` on a module with hand-back points (``teacher_drive_points``); a driven
        attempt hands back at ``teacher_handover`` a step, or on a held module within
        ``DRIVE_HANDBACK_STEPS`` of passing its hand-back point, and ends where the teacher stops labelling."""
        n = len(self._module_skills)
        if getattr(self, "_drive_from", None) is None:
            self._drive_from = self.num_timesteps
            self._drive_rng = np.random.default_rng(self.seed)
            self._driving = np.zeros(n, dtype=bool)
            self._drive_skill = [None] * n
        if getattr(self, "_handback_in", None) is None:
            self._handback_in = [None] * n  # steps left to a held drive's hand-back, once its point is passed
            self._handback_used = [None] * n  # the point index the attempt hands back at
            self._handback_pending = [None] * n  # (skill, point index) handed back, its module's outcome due
        share = self.drive_share()
        held, handbacks = getattr(self, "teacher_drive_held", 0.0), self._handbacks()
        points_now = getattr(self, "_drive_points_now", None) or [()] * n
        weights = labels.get("teacher_weight")
        for i in range(n):
            if dones_before[i]:
                self._drive_skill[i] = None
            taught = weights is not None and weights[i] > 0 and getattr(self, "teacher", None) is not None
            if not taught:
                self._driving[i], self._drive_skill[i] = False, None
                continue
            skill = self._module_skills[i]
            if self._drive_skill[i] != skill:  # a fresh attempt at this module
                self._drive_skill[i], self._handback_in[i] = skill, None
                if held and skill in handbacks:
                    self._handback_used[i] = handbacks[skill]
                    self._driving[i] = handbacks[skill] >= 0 and self._drive_rng.random() < held
                else:
                    self._driving[i] = bool(share) and self._drive_rng.random() < share
            elif self._driving[i] and held and skill in handbacks:
                if self._handback_in[i] is None and self.teacher_drive_points[skill][self._handback_used[i]] in points_now[i]:
                    self._handback_in[i] = int(self._drive_rng.integers(0, self.DRIVE_HANDBACK_STEPS + 1))
                if self._handback_in[i] is not None:
                    if self._handback_in[i] <= 0:
                        self._driving[i] = False  # handed back for the rest of the attempt
                        self._handback_pending[i] = (skill, self._handback_used[i])
                    self._handback_in[i] -= 1
            elif self._driving[i] and self._drive_rng.random() < self.teacher_handover:
                self._driving[i] = False  # handed back for the rest of the attempt
        return self._driving.copy()

    def _handback_outcomes(self, infos, dones) -> None:
        """Each pending hand-back's module outcome, from the attempts the step ended
        (``info["modules_recorded"]``); an episode ending without one drops it."""
        pending = getattr(self, "_handback_pending", None)
        if pending is None:
            return
        for i, info in enumerate(infos):
            if pending[i] is None:
                continue
            skill, index = pending[i]
            outcome = next((passed for name, passed in info.get("modules_recorded", ()) if name == skill), None)
            if outcome is not None:
                self._record_handback(skill, index, bool(outcome))
                pending[i] = None
            elif dones[i]:
                pending[i] = None

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> bool:
        # Follows stable_baselines3 2.6.0 OnPolicyAlgorithm.collect_rollouts; lines marked "noise"
        # are additions. gSDE (use_sde) is not supported with noise scales.
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)

        n_steps = 0
        drive_steps, driven_plants, own_plants = 0, 0, 0  # drive: and the wall plants under each hand
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)

            scales = self._noise_scales.copy()  # noise
            labels = self._label(env)  # distill: the teachers' means at these states
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                if np.all(scales == 1.0) or self.use_sde:
                    actions, values, log_probs = self.policy(obs_tensor)
                else:  # noise: sample from the policy's Gaussian with each env's scaled std
                    distribution = self._scaled_distribution(obs_tensor, th.as_tensor(scales, device=self.device))
                    actions = distribution.sample()
                    log_probs = distribution.log_prob(actions).sum(dim=1)
                    values = self.policy.predict_values(obs_tensor)
            actions = actions.cpu().numpy()
            driving = getattr(self, "teacher_drive", 0.0) or getattr(self, "teacher_drive_held", 0.0)
            driven = self._drive(labels, self._last_episode_starts) if driving and labels else None
            if driven is not None and driven.any():  # drive: the teacher's means taken in place of the policy's
                actions[driven] = labels["teacher_action"][driven]
                drive_steps += int(driven.sum())

            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            self._handback_outcomes(infos, dones)  # drive: how the held drive's hand-backs did
            n_steps += 1
            for i, info in enumerate(infos):  # drive: whose hand a wall plant came under
                if info.get("wall_plant"):
                    if driven is not None and driven[i]:
                        driven_plants += 1
                    else:
                        own_plants += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

            rollout_buffer.add(
                self._last_obs,  # type: ignore[arg-type]
                actions,
                rewards,
                self._last_episode_starts,  # type: ignore[arg-type]
                values,
                log_probs,
                noise_scale=scales,  # noise
                driven=None if driven is None else driven.astype(np.float32),  # drive
                **labels,  # distill
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones
            # noise, distill: the scale and the module for each env's next state (a new episode's
            # from its reset info: until 2026-11-10 it started at scale 1, as on the start pad).
            next_infos = self._next_infos(env, dones, infos)
            self._noise_scales = np.array([float(info.get("action_noise_scale", 1.0)) for info in next_infos], dtype=np.float32)
            self._module_skills = [info.get("teacher_skill", "") for info in next_infos]
            self._motion_actions = [info.get("motion_action") for info in next_infos]
            self._drive_points_now = [info.get("drive_points", ()) for info in next_infos]

        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        self._driven_share = drive_steps / (n_steps * env.num_envs)  # drive: logged by train(), with its update
        self._plants = (driven_plants, own_plants)

        callback.update_locals(locals())

        callback.on_rollout_end()

        return True

    def mirror_functions(self):
        """Torch functions mirroring a batch of policy observations and of actions."""
        observation, action = self.mirror
        if len(observation) != self.observation_space.shape[0] or len(action) != self.action_space.shape[0]:
            raise ValueError("mirror maps do not match the observation and action spaces")
        scale, offset, clip = observation.sign, np.zeros(len(observation)), float("inf")
        normalizer = self.get_vec_normalize_env()
        if normalizer is not None and normalizer.norm_obs:
            # normalised x_k = (raw_k - mean_k) / std_k and mirrored raw_k = sign_k * raw_perm(k).
            std = np.sqrt(normalizer.obs_rms.var + normalizer.epsilon)
            mean = normalizer.obs_rms.mean
            scale = observation.sign * std[observation.perm] / std
            offset = (observation.sign * mean[observation.perm] - mean) / std
            clip = normalizer.clip_obs

        def tensor(values, dtype=th.float32):
            return th.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        obs_perm, obs_scale, obs_offset = tensor(observation.perm, th.long), tensor(scale), tensor(offset)
        act_perm, act_sign = tensor(action.perm, th.long), tensor(action.sign)

        def mirror_observations(obs: th.Tensor) -> th.Tensor:
            return th.clamp(obs[:, obs_perm] * obs_scale + obs_offset, -clip, clip)

        def mirror_actions(actions: th.Tensor) -> th.Tensor:
            return actions[:, act_perm] * act_sign

        return mirror_observations, mirror_actions

    def symmetrise_action_std(self) -> None:
        """Average each action's log std with its mirror partner's.

        The std is one learned value per action, the same in every state, and the mirror loss
        only matches means, so left and right std drift apart (by up to 0.055 on flat_0.0.10).
        Augmentation scores a mirrored action against the original's old log-probability, which
        assumes both are equally likely; unequal std alone kept 60% of flat_0.0.10's mirrored
        samples outside the clip range, even with its means made exactly mirrored.
        """
        log_std = getattr(self.policy, "log_std", None)
        if log_std is None:
            return
        perm = th.as_tensor(self.mirror[1].perm, dtype=th.long, device=log_std.device)
        with th.no_grad():
            log_std.copy_(0.5 * (log_std + log_std[..., perm]))

    def cap_action_std(self) -> None:
        """Clamp each action's std at ``max_std``.

        Actions are clipped to [-1, 1] before the robot gets them, so once the noise overshoots
        the limits a wider std changes nothing the robot does and nothing in the reward pushes
        back, while the entropy bonus keeps pushing up: rough_0.0.2's std drifted to 2.32, with
        66% of its training actions clipped. Below the cap the std is still learned.
        """
        log_std = getattr(self.policy, "log_std", None)
        if self.max_std is None or log_std is None:
            return
        with th.no_grad():
            log_std.clamp_(max=float(np.log(self.max_std)))

    def train(self) -> None:
        noise_scales = getattr(self.rollout_buffer, "noise_scales", np.ones(1))
        scaled = not np.all(noise_scales == 1.0)  # noise
        self.logger.record("train/noise_scaled_share", float(np.mean(noise_scales != 1.0)))  # noise
        bounds_coef = getattr(self, "bounds_coef", 0.0)  # bounds (absent from older checkpoints)
        # distill: teachers given this run, and a buffer that carried their labels
        teaching = getattr(self, "teacher", None) is not None and self.distill_coef > 0
        motion_coef = getattr(self, "motion_coef", 0.0)  # absent from older checkpoints
        teaching = teaching or motion_coef > 0
        retaining = getattr(self, "retain_teacher", None) is not None and self.retain_coef > 0
        distilling = (teaching or retaining) and hasattr(self.rollout_buffer, "teacher_weights")
        if self.symmetry == "none" and not scaled and not bounds_coef and not distilling:
            super().train()
            self.cap_action_std()
            return
        if self.symmetry not in self.MODES:
            raise ValueError(f"symmetry must be one of {self.MODES}")
        symmetric = self.symmetry != "none"
        if symmetric and (self.mirror is None or not isinstance(self.action_space, spaces.Box)):
            raise ValueError("symmetric PPO needs mirror maps and a continuous action space")
        if symmetric:
            mirror_observations, mirror_actions = self.mirror_functions()
        use_loss = self.symmetry in ("loss", "both")
        use_augment = self.symmetry in ("augment", "both")

        # Follows stable_baselines3 2.6.0 PPO.train; lines marked "symmetry", "max_std" or "noise"
        # are additions.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        symmetry_losses, mirrored_clip_fractions = [], []  # symmetry
        bounds_losses, beyond_shares = [], []  # bounds
        distill_losses, retain_losses = [], []  # distill
        taught_kls, untaught_kls = [], []  # kl: on the steps a teacher labels, and on the rest

        continue_training = True
        steps_taken, first_kl = 0, None  # kl: gradient steps this update, the KL before the first
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                scales = getattr(rollout_data, "noise_scales", None)  # noise
                values, log_prob, entropy = self.evaluate_scaled_actions(rollout_data.observations, actions, scales)
                values = values.flatten()
                # drive: the policy's own steps; the teacher's (driven) are off-policy, labels only
                own = (rollout_data.driven == 0) if hasattr(rollout_data, "driven") else th.ones_like(values, dtype=th.bool)
                advantages = rollout_data.advantages
                if self.normalize_advantage and int(own.sum()) > 1:
                    advantages = (advantages - advantages[own].mean()) / (advantages[own].std() + 1e-8)

                def surrogate_loss(ratio: th.Tensor) -> th.Tensor:
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    return -(th.min(policy_loss_1, policy_loss_2) * own).sum() / own.sum().clamp(min=1)

                def critic_loss(values: th.Tensor) -> th.Tensor:
                    if self.clip_range_vf is None:
                        values_pred = values
                    else:
                        values_pred = rollout_data.old_values + th.clamp(
                            values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                        )
                    return F.mse_loss(rollout_data.returns, values_pred)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = surrogate_loss(ratio)
                clip_fraction = ((th.abs(ratio - 1) > clip_range).float() * own).sum().item() / max(int(own.sum()), 1)
                clip_fractions.append(clip_fraction)
                value_loss = critic_loss(values)

                # symmetry: mirrored copies of the minibatch.
                if symmetric:
                    mirrored_obs = mirror_observations(rollout_data.observations)
                if use_augment:
                    # The mirrored action has the original's probability under the mirrored
                    # behaviour policy, so the ratio keeps the original old log-probability. It
                    # was sampled at the same noise scale (a mirror does not change the module).
                    mirrored_values, mirrored_log_prob, _ = self.evaluate_scaled_actions(
                        mirrored_obs, mirror_actions(actions), scales
                    )
                    mirrored_ratio = th.exp(mirrored_log_prob - rollout_data.old_log_prob)
                    policy_loss = 0.5 * (policy_loss + surrogate_loss(mirrored_ratio))
                    value_loss = 0.5 * (value_loss + critic_loss(mirrored_values.flatten()))
                    mirrored_clip_fractions.append(
                        th.mean((th.abs(mirrored_ratio - 1) > clip_range).float()).item()
                    )
                if symmetric:
                    with th.no_grad():
                        target = mirror_actions(self.policy.get_distribution(rollout_data.observations).mode())
                    with th.set_grad_enabled(use_loss):
                        mirrored_mean = self.policy.get_distribution(mirrored_obs).mode()
                        symmetry_loss = F.mse_loss(mirrored_mean, target)
                    symmetry_losses.append(symmetry_loss.item())

                pg_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                if use_loss:
                    loss = loss + self.symmetry_coef * symmetry_loss  # symmetry
                if bounds_coef or distilling:
                    mean = self.policy.get_distribution(rollout_data.observations).mode()
                if distilling:  # distill: the means toward the teachers' labels, each step by its weight
                    loss = loss + self._label_loss(rollout_data, mean, teaching, retaining, distill_losses, retain_losses)
                if bounds_coef:  # bounds: means outside the action clip
                    low = th.as_tensor(self.action_space.low, dtype=mean.dtype, device=mean.device)
                    high = th.as_tensor(self.action_space.high, dtype=mean.dtype, device=mean.device)
                    outside = th.relu(mean - high) + th.relu(low - mean)
                    bounds_loss = (outside ** 2).sum(dim=1).mean()
                    loss = loss + bounds_coef * bounds_loss
                    bounds_losses.append(bounds_loss.item())
                    beyond_shares.append((outside > 0).float().mean().item())

                # Early stopping on the original samples only: mirrored samples of an
                # asymmetric policy are far off-policy and would end every update at once.
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    row_kl = ((th.exp(log_ratio) - 1) - log_ratio)[own]  # drive: the policy's own steps
                    approx_kl_div = (th.mean(row_kl) if len(row_kl) else th.zeros(())).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                    if first_kl is None:
                        first_kl = float(approx_kl_div)
                    taught = rollout_data.teacher_weights[own] > 0 if distilling else None
                    stop_kl = self._stop_kl(row_kl, taught)  # kl: what the early stop goes by
                    if taught is not None and bool(taught.any()):
                        taught_kls.append(row_kl[taught].mean().item())
                        if bool((~taught).any()):
                            untaught_kls.append(row_kl[~taught].mean().item())

                if self.target_kl is not None and stop_kl > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                steps_taken += 1  # kl
                if use_augment:
                    self.symmetrise_action_std()  # symmetry
                self.cap_action_std()  # max_std

            self._n_updates += 1
            if not continue_training:
                break
        if distilling:  # distill: the labels' own passes, after PPO's
            phase_steps, phase_distill, phase_retain = self._distill_phase(teaching, retaining)
            if phase_steps:
                self.logger.record("train/distill_phase_steps", phase_steps)
                if phase_distill:
                    self.logger.record("train/distill_phase_loss", np.mean(phase_distill))
                if phase_retain:
                    self.logger.record("train/retain_phase_loss", np.mean(phase_retain))

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        # kl: how much of its n_epochs x minibatches an update took before the KL stop (every
        # WallRun update through 0.0.18 stopped in epoch 0), and the KL its first minibatch had
        # before any step: above 0 only if the policy acting and the one trained disagree.
        self.logger.record("train/gradient_steps", steps_taken)
        self.logger.record("train/first_kl", first_kl if first_kl is not None else 0.0)
        if getattr(self, "teacher_drive_held", 0.0):  # drive: each held module's hand-back point and its window's passes
            for skill, index in self._handbacks().items():
                self.logger.record(f"drive_handback/{skill}", index)
                results = self._handback_results[skill]
                if results:
                    self.logger.record(f"drive_handback_pass/{skill}", float(np.mean(results)))
        if getattr(self, "teacher_drive", 0.0) or getattr(self, "teacher_drive_held", 0.0):  # drive: the share now, and how much of the rollout the teacher drove
            self.logger.record("train/teacher_drive_share", self.drive_share())
            self.logger.record("train/teacher_driven_steps", getattr(self, "_driven_share", 0.0))
            driven_plants, own_plants = getattr(self, "_plants", (0, 0))  # wall waypoints counted under each hand
            self.logger.record("train/wall_plants_driven", driven_plants)
            self.logger.record("train/wall_plants_own", own_plants)
        if taught_kls:  # kl: the steps a teacher labels move most (the distill loss), the rest by PPO
            self.logger.record("train/approx_kl_taught", np.mean(taught_kls))
        if untaught_kls:
            self.logger.record("train/approx_kl_untaught", np.mean(untaught_kls))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if symmetry_losses:
            self.logger.record("train/symmetry_loss", np.mean(symmetry_losses))  # symmetry
        if bounds_losses:  # bounds
            self.logger.record("train/bounds_loss", np.mean(bounds_losses))
            self.logger.record("train/mean_beyond_bounds", np.mean(beyond_shares))
        if mirrored_clip_fractions:
            self.logger.record("train/mirrored_clip_fraction", np.mean(mirrored_clip_fractions))
        if teaching:  # distill: the share of the rollout's steps the teacher labelled, and the loss there
            self.logger.record("train/distill_share", float(np.mean(self.rollout_buffer.teacher_weights > 0)))
            if distill_losses:
                self.logger.record("train/distill_loss", np.mean(distill_losses))
        if retain_losses:
            self.logger.record("train/retain_loss", np.mean(retain_losses))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
