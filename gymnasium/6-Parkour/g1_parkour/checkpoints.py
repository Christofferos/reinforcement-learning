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
    went 1.0 -> 2.1 on 2026-10-26)."""
    config = run_config(checkpoint)
    policy = getattr(model, "policy", model)
    action_net = getattr(policy, "action_net", None)
    if config is None or action_net is None:
        return []
    env = getattr(env, "unwrapped", env)
    trained = config.get("environment", {})
    old = env.action_scales(trained.get("position_action_scale", 1.0), trained.get("joint_action_scale") or {})
    new = env.action_scales(env.cfg.position_action_scale, env.cfg.joint_action_scale)
    changed = np.flatnonzero(~np.isclose(old, new))
    if not len(changed):
        return []
    import torch as th

    ratio = th.as_tensor(old[changed] / new[changed], dtype=action_net.weight.dtype, device=action_net.weight.device)
    index = th.as_tensor(changed, device=action_net.weight.device)
    with th.no_grad():
        action_net.weight[index] *= ratio.unsqueeze(1)
        action_net.bias[index] *= ratio
        log_std = getattr(policy, "log_std", None)
        if log_std is not None:
            log_std[index] += th.log(ratio)
    return [(int(i), float(old[i]), float(new[i])) for i in changed]
