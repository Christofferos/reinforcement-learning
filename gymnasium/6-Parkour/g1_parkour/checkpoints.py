"""What a saved checkpoint was trained with, and adapting its policy to the current task."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def run_config(checkpoint) -> dict | None:
    """The ``run_config.json`` of the run that saved ``checkpoint``, or None if it has none."""
    path = Path(checkpoint).parent / "run_config.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def normalizer_path(checkpoint) -> Path:
    """Observation/reward running statistics (``VecNormalize``) stored next to a ``.zip`` checkpoint."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.stem + ".vecnormalize.pkl")


def match_action_scale(model, checkpoint, env) -> list[tuple[int, float, float]]:
    """Rescale a loaded policy's action outputs to ``env``'s action scales, from the ones its run
    trained with, so every unclipped joint target stays exactly what it was: the mean's weights,
    bias and std of each rescaled action shrink by the factor its scale grows (and its log std
    moves by the log of it), so its sampled targets keep their spread too. A mean beyond the
    old +-1 clip used to stop at the old range's edge and now reaches further, as the widening
    intends. Returns (actuator, old scale, new scale) for each rescaled one; nothing without the
    checkpoint's run config, or for a policy without a Gaussian ``action_net`` head (SAC, TQC).

    The output-side twin of ``train.widen_inputs``. Used on resume and in playback, so an older
    checkpoint keeps its behaviour when a task widens a joint's action range (Procedural's arms
    went 1.0 -> 2.1 on 2026-10-26). The policy's ``last_action`` input follows with
    ``match_last_action_inputs`` on its observation normaliser."""
    policy = getattr(model, "policy", model)
    action_net = getattr(policy, "action_net", None)
    if action_net is None:
        return []
    changes = action_scale_changes(checkpoint, env)
    if not changes:
        return []
    import torch as th

    changed = [i for i, _, _ in changes]
    ratio = th.as_tensor([old / new for _, old, new in changes], dtype=action_net.weight.dtype,
                         device=action_net.weight.device)
    index = th.as_tensor(changed, device=action_net.weight.device)
    with th.no_grad():
        action_net.weight[index] *= ratio.unsqueeze(1)
        action_net.bias[index] *= ratio
        log_std = getattr(policy, "log_std", None)
        if log_std is not None:
            log_std[index] += th.log(ratio)
    return changes


def trained_action_range(changes: list[tuple[int, float, float]], low: np.ndarray, high: np.ndarray):
    """The action bounds that give a rescaled checkpoint's targets the reach it trained with:
    each widened action's ``low`` and ``high`` times old / new. ``match_action_scale`` keeps every
    unclipped target, but a mean the old scale clipped at +-1 now reaches further: VerticalRamp's
    checkpoints climbed 37-40/40 as trained and 27-31/40 with the knee widened 1.4 -> 2.0, falling
    at the curve's foot (the reinforcement-learning-a9 session, 2026-12-03). Clipped here, a
    teacher's labels and a playback are the checkpoint's own; training on keeps the full range."""
    low, high = np.array(low, dtype=np.float32), np.array(high, dtype=np.float32)
    for index, old, new in changes:
        if new > old:
            low[index], high[index] = low[index] * old / new, high[index] * old / new
    return low, high


class TrainedRangePolicy:
    """A loaded model whose ``predict`` clips actions to ``trained_action_range``: the checkpoint as
    it ran when trained. Anything else is the model's."""

    def __init__(self, model, low: np.ndarray, high: np.ndarray):
        self.model, self.low, self.high = model, low, high

    def predict(self, observation, *args, **kwargs):
        action, state = self.model.predict(observation, *args, **kwargs)
        return np.clip(action, self.low, self.high), state

    def __getattr__(self, name):
        return getattr(self.model, name)


def action_scale_changes(checkpoint, env) -> list[tuple[int, float, float]]:
    """(actuator, the scale its run trained with, ``env``'s) for each action whose scale differs;
    nothing without the checkpoint's run config."""
    config = run_config(checkpoint)
    if config is None:
        return []
    env = getattr(env, "unwrapped", env)
    trained = config.get("environment", {})
    old = env.action_scales(trained.get("position_action_scale", 1.0), trained.get("joint_action_scale") or {})
    new = env.action_scales(env.cfg.position_action_scale, env.cfg.joint_action_scale)
    return [(int(i), float(old[i]), float(new[i])) for i in np.flatnonzero(~np.isclose(old, new))]


def match_last_action_inputs(normalizer, changes: list[tuple[int, float, float]], env) -> list[int]:
    """The input twin of ``match_action_scale``: after its rescale, a rescaled action's value, read
    back as the ``last_action`` observation, is old / new times what it was for the same target.
    Scaling that input's running mean by the same factor and its variance by its square keeps
    every normalised observation (``VecNormalize.normalize_obs``) what it was, in each stacked
    frame. Returns the observation indices changed; nothing without a normaliser, changes or a
    ``last_action`` input. (The knee's 1.4 -> 2.0 of 2026-12-03 moved it to 0.7 of its value.)"""
    if normalizer is None or not changes:
        return []
    env = getattr(env, "unwrapped", env)
    last_action = env.observation_slices().get("last_action")
    if last_action is None:
        return []
    rms = normalizer.obs_rms
    frames = max(1, env.cfg.observation.history_length)
    frame = rms.mean.shape[0] // frames
    indices = []
    for start in range(0, frames * frame, frame):
        for actuator, old, new in changes:
            index = start + last_action.start + actuator
            rms.mean[index] *= old / new
            rms.var[index] *= (old / new) ** 2
            indices.append(index)
    return indices
