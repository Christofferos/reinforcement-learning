"""


New Training::

caffeinate -i python scripts/train.py Flat --run-name "flat_0.0.1" --hours 1




Resume Training::

caffeinate -i python scripts/train.py Procedural --resume models/.../final.zip --hours 1


"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402,F401
from g1_parkour.env import DRIVE_POINTS  # noqa: E402
from g1_parkour.terrain.actors import RollActor  # noqa: E402
from g1_parkour.checkpoints import match_action_scale, match_last_action_inputs, normalizer_path, run_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TERMINATION_REASONS = (
    "bad_orientation", "bad_height", "stall", "goal", "timeout", "fell_off_course",
    "out_of_bounds", "too_slow", *RollActor.ENDINGS,
)
TASK_DEFAULTS = {
    # A new skill, a little more exploration than Procedural's (std ~0.33 under 0.35, entropy
    # 0.001 in its runs), not much: the ledge's 0.6 noise scale (skill_action_noise) puts an arm's
    # target noise at ~0.13 rad, 1.2x Procedural's on its hurdles and climbs. Climb ran at entropy
    # 0.005 under a 0.5 ceiling until 2026-10-28: climb_0.0.1's std sat at the ceiling and it still
    # learned to wait (a reward problem), and climb_0.0.2's reached it in 45 min, its arms' targets
    # jittering ~0.26 rad a step while holding the body up (79% of episodes fell). The papers' 0.005-
    # 0.01 entropy with a 1.0 initial std is for training from scratch, where the std must not
    # collapse early; this resumes a trained walker.
    "Climb": {"max_std": 0.4, "ent_coef": 0.002},
    # The run (2026-12-03): run_0.0.4's std sat at 0.315 under 0.35, ~18 deg of knee target noise a
    # step at the Run's knee scale; it trained a gait that survives that and played another
    # (noise-free 285 steps a minute and 0.82 m a step against training's 300 and 0.57).
    "Run": {"max_std": 0.2, "ent_coef": 0.001},
    # The last stride's recorded push taught from wall_run_0.0.17 (2026-11-25): 0.0.16, paid only
    # for tracking its joints, never made it in 8 h, and given its actions to the lift-off finished
    # the run 4-8/8. 2: the labelled steps are 2-3% of a batch, and the loss averages over them alone.
    # Learning rate 3e-5 from wall_run_0.0.19 (2026-11-26): at 1e-4 every update hit the KL stop
    # after ~26-35 of its 320 minibatch steps, inside epoch 0, so ~45% of each rollout (its rare
    # hard starts among it) never reached a gradient. In a 1 h A/B from 0.0.18 at 3e-5: 293 steps
    # an update, clip fraction 0.14 (0.23), explained variance 0.988 (0.984), the taught push's
    # loss 0.08 (0.14), stage pass rates the same or higher, 15% fewer env steps an hour.
    # No push labels from wall_run_0.0.20 (2026-11-27): 0.0.19 had learned them step for step and
    # they held it to their early, turned plant; 0.0.20 without them planted from the run-up 8/16.
    # 2e-5 from wall_run_0.0.21 (2026-11-28): with the std down to 0.177 the KL stop cut 0.0.20's
    # updates to ~164 of 320 steps again.
    # Procedural (2026-12-07): at 1e-4 every update hit the KL stop after ~11-34 of its 320 steps, in
    # epoch 0, and one replayed procedural_0.0.30 update left PPO's clipped objective lower than it
    # started (-0.005 on the untaught steps). At 5e-5 it took all 320 within a KL of 0.017 and gained
    # +0.036, as a 0.05 target_kl at 1e-4 did (+0.037) with about twice the KL (0.031), so the KL
    # limit stays. Two supervised passes (--distill-epochs) at 5e-5 then teach more than one at 1e-4
    # (the vertical ramp's error 0.0771 -> 0.0606 vs 0.0622, the double wall run's 0.148 -> 0.125
    # vs 0.129), the retention teacher's held at 0.009.
    # ent_coef 0.001 and retention at 3 as every Procedural run passed them since procedural_0.0.25.
    # teacher_drive 0.5 from procedural_0.0.32 (2026-12-07, the user): procedural_0.0.31 never reached the
    # double wall run's first wall itself, so its labels there came only from failing stage starts.
    # teacher_drive_held 0.3 from procedural_0.0.39 (the user, 2026-12-17): see --teacher-drive-held.
    "Procedural": {"learning_rate": 5e-5, "distill_epochs": 2, "ent_coef": 0.001, "retain_coef": 3.0,
                   "teacher_drive": 0.5, "teacher_drive_held": 0.3},
    "WallRun": {"learning_rate": 2e-5},
    "WallRunDouble": {"learning_rate": 2e-5},  # WallRun's, the checkpoint it starts from
    # RecoveryRoll 3e-5 from recovery_roll_0.0.6 (2026-12-07, the user): at 1e-4 0.0.5's updates took ~47
    # of their 320 steps before the KL stop, its mean episode reward fell 225 -> 204 in 4.7 h, and it
    # unlearned the roll its start made from the shoulder (16/16 -> 1/16, noise-free).
    "RecoveryRoll": {"learning_rate": 3e-5},
}
"""Per-task flag defaults; a flag given on the command line still wins."""
PROCEDURAL_TEACHERS = {
    # From procedural_0.0.33 (2026-12-14, the user) every teacher is a retrain on the one full-range body.
    # The ledge at 6 from procedural_0.0.39 (3 before; the user, 2026-12-17), as the cat leap and the
    # double wall run: procedural_0.0.38 climbed none of 40 noise-free ledges, its teacher 39.
    "models/climb_0.0.23/final.zip": 6.0,  # the ledge
    "models/cat_leap_0.0.8/final.zip": 6.0,  # the cat leap
    "models/step_up_0.0.7/final.zip": 5.0,  # the hurdle and the climb
    "models/wall_run_double_0.0.2/final.zip": 6.0,  # the double wall run (procedural_0.0.29)
    "models/vertical_ramp_0.0.8/final.zip": 5.0,  # the vertical ramp (procedural_0.0.29)
    # Getting up after a fall (the user, 2026-12-14): its skill, fall_pad, is what info["teacher_skill"]
    # reads while down (TerminationCfg.get_up; the GET_UP_EXEMPT_SKILLS modules still end at a fall). Each
    # fall is a fresh attempt for --teacher-drive. Before it nothing labelled those steps but retention:
    # procedural_0.0.32 and 0.0.33 got up from none of their falls (progress/get_up_share 0).
    # catastrophic_fall_0.0.6 from procedural_0.0.36 (the user, 2026-12-15): driving in Procedural it
    # stood from 34 of 64 falls, 0.0.5 from 16 of 53 (200 courses of procedural_0.0.35).
    # catastrophic_fall_0.0.7 from procedural_0.0.39 (the user, 2026-12-17): on 20 recorded course falls
    # of each module it stood from 265/440, 0.0.6 from 211; driving procedural_0.0.38's falls 15/25, 0.0.6 13/25.
    "models/catastrophic_fall_0.0.7/final.zip": 5.0,
    "models/recovery_roll_0.0.17/final.zip": 5.0,  # the recovery roll (the user, 2026-12-14)
}
"""The specialists Procedural distils from, each checkpoint (under the project root) with its
``--distill-coef`` (the user, 2026-12-07: the command grew with every specialist). A new
specialist joins Procedural by a line here; it gets the labels' own passes, its teacher's noise
and rewards on its modules (distill.with_taught_action_noise, with_taught_rewards) with nothing
more to name."""
TASK_TEACHERS = {"Procedural": PROCEDURAL_TEACHERS}
"""Per-task teachers, used when ``--distill-from`` is not given (``--no-teachers`` for none)."""


def apply_task_teachers(args) -> None:
    """Fill ``--distill-from`` (and ``--distill-coef``, unless given) from ``TASK_TEACHERS`` when
    neither ``--distill-from`` nor ``--no-teachers`` is: a ``--distill-from`` names every teacher
    itself, so the table's coefficients never pair with a list of other teachers."""
    teachers = TASK_TEACHERS.get(args.task)
    if args.distill_from is not None or args.no_teachers or not teachers:
        return
    args.distill_from = [str(ROOT / checkpoint) for checkpoint in teachers]
    if args.distill_coef == [1.0]:
        args.distill_coef = list(teachers.values())


def keep_awake() -> None:
    """Hold off idle sleep while this process runs (macOS ``caffeinate -i -w``, gone with it): a
    sleeping Mac stalled --hours runs. Nothing elsewhere, or where caffeinate is missing; an outer
    ``caffeinate -i`` prefix does no harm."""
    import os
    import shutil
    import subprocess

    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
TASK_START_STD = {"Climb": 0.4}
"""The action std a policy resumed from another task's checkpoint starts at (``--reset-std``
when not given): Climb from a Procedural checkpoint. A Climb checkpoint keeps its own."""


def parse_with_task_defaults(parser, argv=None):
    """Parse ``argv`` with the task's ``TASK_DEFAULTS`` in place of the parser's own."""
    known, _ = parser.parse_known_args(argv)
    parser.set_defaults(**TASK_DEFAULTS.get(known.task, {}))
    return parser.parse_args(argv)


def start_std(task: str, resume: str | None, reset_std: float | None) -> float | None:
    """The std to reset a resumed policy to: ``reset_std`` if given, else ``TASK_START_STD`` when
    the checkpoint was trained on another task, else None (keep its own)."""
    if reset_std is not None or not resume:
        return reset_std
    return TASK_START_STD.get(task) if checkpoint_task(resume) not in (None, task) else None


def evaluate_progress(model, env, episodes: int = 20) -> dict:
    completions, durations, rewards = [], [], []
    velocity_errors = []
    endings = Counter()
    normalizer = getattr(model, "get_vec_normalize_env", lambda: None)()
    for seed in range(episodes):
        obs, _ = env.reset(seed=seed)
        reward_sum = 0.0
        for step in range(env.max_episode_steps):
            policy_obs = normalizer.normalize_obs(obs) if normalizer is not None else obs
            action, _ = model.predict(policy_obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            reward_sum += reward
            if terminated or truncated:
                break
        endings[info["termination"] or "timeout"] += 1
        completions.append(info["course_completion"])
        durations.append((step + 1) * env.dt)
        rewards.append(reward_sum)
        if "velocity_tracking_error" in info:
            velocity_errors.append(info["velocity_tracking_error"])
    stats = {
        "success_rate": endings["goal"] / episodes,
        "completion_mean": float(np.mean(completions)),
        "duration_s_mean": float(np.mean(durations)),
        "reward_mean": float(np.mean(rewards)),
        "difficulty": env.terrain.difficulty,
        "endings": dict(endings),
    }
    if isinstance(env.curriculum_state(), dict):
        stats["skill_difficulty"] = env.curriculum_state()
    if velocity_errors:
        stats["velocity_tracking_error_mean"] = float(np.mean(velocity_errors))
    return stats


def load_return_stats(checkpoint):
    """The running return statistics (``VecNormalize.ret_rms``) saved with a ``.zip`` checkpoint."""
    import pickle

    with normalizer_path(checkpoint).open("rb") as handle:
        return pickle.load(handle).ret_rms


def state_path(checkpoint) -> Path:
    """Curriculum state (each worker's terrain difficulty) stored next to a ``.zip`` checkpoint."""
    return Path(checkpoint).with_suffix(".state.json")


def adopt_constant_inputs(model, normalizer, threshold: float = 1e-4) -> list[int]:
    """Prepare observation inputs a resumed checkpoint only ever saw constant; returns their indices.

    VecNormalize divides by each input's running std. The upward scan read a constant 2 m
    through all of Flat and Rough (variance ~1e-12 after 236M samples), so its first tunnel
    reading normalises to ~-13,000 std, clipped to -10, and statistics weighted by that count
    take tens of millions of steps to adapt. Its first-layer weights never trained either, so
    the clipped values reached the network through random weights. Such inputs get unit
    variance around their old mean (the constant still reads 0) and zero first-layer weights
    in the actor and critic: both behave as before until training learns to use them.
    The threshold sits between rough_0.0.3's constant inputs (up to 7.3e-6, where the last
    upward ray's rare pushes and resets left a trace) and its least varying real one (5.6e-3).
    """
    rms = normalizer.obs_rms
    indices = np.flatnonzero(rms.var < threshold)
    if not len(indices):
        return []
    rms.var[indices] = 1.0
    import torch as th

    with th.no_grad():
        for layer in _first_layers(model):
            layer.weight[:, indices] = 0.0
    return indices.tolist()


def reset_action_std(model, std: float) -> None:
    """Set every action's std of a resumed policy to ``std``: a policy fine-tuned for a new skill
    explores at its old, narrowed noise otherwise (procedural_0.0.14 had shrunk to ~0.28), and a
    higher ``max_std`` only lifts the ceiling."""
    import torch as th

    with th.no_grad():
        model.policy.log_std.fill_(float(np.log(std)))


def _first_layers(model):
    """The actor's and critic's first linear layers, which read the normalised observation."""
    extractor = model.policy.mlp_extractor
    return extractor.policy_net[0], extractor.value_net[0]


SPEED_INPUT_STD = {"base_lin_vel": (1.5, 0.75, 0.75), "speed_command": (1.3,)}
"""Smallest normaliser std for the inputs the speed curriculum takes far out (``widen_inputs``):
procedural_0.0.8's forward velocity had std 0.50 and its speed command 0.54, so 5 m/s would read
8.1 and 7.0 std (lateral and vertical velocity at 3 m/s ~7), where extreme inputs saturate the
first layer (the beam's -7 std did 30%) and the +-10 clip is close. At these stds 5 m/s reads
2.7 and 2.9."""


def widen_inputs(model, normalizer, slices: dict, minimum_std: dict = SPEED_INPUT_STD) -> list[tuple[int, float, float]]:
    """Widen the normaliser's std for named inputs to at least ``minimum_std``, without changing
    the policy: each input's first-layer weights grow by the same factor its std does, so every
    unclipped observation gives the actor and critic exactly the same values. Returns
    (index, old std, new std) for each input widened; already wide enough is left alone, so it
    can run on every resume. The mean is kept, so no bias moves."""
    import torch as th

    rms = normalizer.obs_rms
    eps = normalizer.epsilon
    widened = []
    for name, stds in minimum_std.items():
        if name not in slices:
            continue
        for index, minimum in zip(range(slices[name].start, slices[name].stop), stds):
            old = float(np.sqrt(rms.var[index] + eps))
            if old >= minimum:
                continue
            rms.var[index] = minimum ** 2 - eps
            with th.no_grad():
                for layer in _first_layers(model):
                    layer.weight[:, index] *= minimum / old
            widened.append((index, old, minimum))
    return widened


def ignore_interrupts(env):
    """Make the process ``env`` is created in ignore Ctrl+C (SIGINT), and return ``env``.

    Used as SubprocVecEnv's wrapper, so it runs in each worker: Ctrl+C reaches every process the
    terminal started, and the workers used to die at once, so the main process could no longer
    ask them for their curriculum levels and ``interrupted.zip`` had no ``.state.json``
    (procedural_0.0.5 and 0.0.8). Now only the main process handles it and saves everything.
    """
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    return env


def finish_pending_step(env) -> None:
    """Collect a step the workers are still answering, so the next command gets its own reply.

    Ctrl+C lands while the main process waits for a step's results; the workers (which ignore it)
    still send them, and an env_method sent next would read those instead of its own answer and
    hang. Walks VecNormalize-style wrappers down to the SubprocVecEnv. Only the replies still to
    come are read: Ctrl+C partway through ``step_wait``'s reads left the workers already read with
    nothing more to send, and reading every worker again (catastrophic_fall_0.0.1, 2026-12-02)
    hung the run before it saved."""
    while env is not None:
        if getattr(env, "waiting", False):
            for remote in env.remotes:
                if remote.poll(10.0):  # a step takes milliseconds; nothing in 10 s was read already
                    remote.recv()
            env.waiting = False
            return
        env = getattr(env, "venv", None)


def checkpoint_task(checkpoint) -> str | None:
    """Task the run that saved ``checkpoint`` trained on, from its ``run_config.json``; None if unknown."""
    config = run_config(checkpoint)
    return None if config is None else config.get("arguments", {}).get("task")


def restore_handbacks(model, checkpoint) -> dict[str, str]:
    """Where the held teacher drive hands back per module (``SymmetricPPO.drive_handback_points``), as
    saved with ``checkpoint``; nothing if it saved none (each module then starts at its last point)."""
    path = state_path(checkpoint)
    saved = json.loads(path.read_text()).get("drive_handbacks") if path.exists() else None
    if not saved or not hasattr(model, "set_drive_handback_points"):
        return {}
    return model.set_drive_handback_points(saved)


def restore_difficulties(env, checkpoint, num_envs: int, task: str | None = None) -> list[float] | None:
    """Put each worker back at the difficulty saved with ``checkpoint``.

    Returns None, leaving the task's initial difficulty, if there is no state file or the
    checkpoint was trained on a different ``task``: Flat's difficulty 1.0 restored into Rough
    started rough_0.0.1 on full-height rubble. Tasks sharing one curriculum
    (``tasks.CURRICULUM_TASK``: CrouchStart's is Procedural's) count as the same.
    """
    path = state_path(checkpoint)
    if not path.exists():
        return None
    saved = checkpoint_task(checkpoint)
    if task is not None and saved is not None and tasks.CURRICULUM_TASK.get(saved, saved) != tasks.CURRICULUM_TASK.get(task, task):
        return None
    difficulties = json.loads(path.read_text())["difficulties"]
    if len(difficulties) != num_envs:
        raise ValueError("resume difficulty state requires the same number of environments")
    for index, difficulty in enumerate(difficulties):
        # Go through the environment's own method: set_attr would only set the attribute on the
        # outer Monitor wrapper, leaving the real environment at its initial difficulty and
        # hiding its later curriculum changes from get_attr.
        env.env_method("set_difficulty", difficulty, indices=index)
    return difficulties


def format_levels(state) -> str:
    """A curriculum state (``ParkourEnv.curriculum_state``) one line per module and measure:
    ``air_vent d=1.00`` (its difficulty level), then ``air_vent s=4.40`` (its speed level, m/s)
    where it has one (the user, 2026-11-19: one dict on one line was unreadable); a one-level
    state as ``d=0.50``."""
    if not isinstance(state, dict):
        return f"d={float(state):.2f}"
    lines = []
    for skill, level in state.items():
        if skill.startswith("speed:"):
            continue
        lines.append(f"{skill} d={level:.2f}")
        if f"speed:{skill}" in state:
            lines.append(f"{skill} s={state[f'speed:{skill}']:.2f}")
    return "\n".join(lines)


def save_checkpoint(model, model_dir: Path, name: str) -> None:
    model.save(str(model_dir / name))
    normalizer = getattr(model, "get_vec_normalize_env", lambda: None)()
    if normalizer is not None:
        normalizer.save(str(normalizer_path(model_dir / f"{name}.zip")))


class ProgressCallback(BaseCallback):
    def __init__(self, model_dir: Path, eval_env, eval_every: int, hours: float | None = None):
        super().__init__()
        self.model_dir = model_dir
        self.eval_env = eval_env
        self.eval_every = eval_every
        self.episodes = deque(maxlen=100)
        self.last_eval_step = 0
        self.hours = hours
        self.deadline = None
        self.last_checkpoint_time = None

    def save_state(self, name: str) -> None:
        state = {
            "num_timesteps": self.model.num_timesteps,
            "difficulties": self.training_env.env_method("curriculum_state"),
        }
        handbacks = getattr(self.model, "drive_handback_points", None)
        if handbacks:  # where the held drive hands back per module, for a resumed run (restore_handbacks)
            state["drive_handbacks"] = handbacks()
        (self.model_dir / f"{name}.state.json").write_text(json.dumps(state, indent=2))

    def _on_training_start(self) -> None:
        self.last_eval_step = self.model.num_timesteps
        self.last_checkpoint_time = time.monotonic()
        if self.hours is not None:
            self.deadline = self.last_checkpoint_time + self.hours * 3600.0
        self._evaluate()
        self.logger.dump(step=self.model.num_timesteps)

    def _on_training_end(self) -> None:
        self._evaluate()
        self.logger.dump(step=self.model.num_timesteps)

    def _evaluate(self) -> None:
        # Follow the workers so evaluation measures the current curriculum level (each skill's,
        # for a per-skill task), snapped to the difficulty grid they train on.
        from g1_parkour.env import mean_curriculum_state

        step = self.eval_env.cfg.terrain.difficulty_step
        self.eval_env.set_difficulty(mean_curriculum_state(self.training_env.env_method("curriculum_state"), step))
        stats = evaluate_progress(self.model, self.eval_env)
        stats["num_timesteps"] = self.model.num_timesteps
        with (self.model_dir / "evaluations.jsonl").open("a") as output:
            output.write(json.dumps(stats) + "\n")
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                self.logger.record(f"eval/{key}", value)
        for reason in TERMINATION_REASONS:
            self.logger.record(f"eval/end_{reason}", stats["endings"].get(reason, 0) / 20)
        summary = {key: value for key, value in stats.items() if key != "skill_difficulty"}
        print(f"fixed-course evaluation: {summary}", flush=True)
        if "skill_difficulty" in stats:
            print(format_levels(stats["skill_difficulty"]), flush=True)

    def _on_step(self) -> bool:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            print(f"wall-clock limit of {self.hours:g} hours reached; saving final checkpoint", flush=True)
            return False
        if self.last_checkpoint_time is not None and time.monotonic() - self.last_checkpoint_time >= 600.0:
            name = f"checkpoint_{self.model.num_timesteps}_steps"
            save_checkpoint(self.model, self.model_dir, name)
            self.save_state(name)
            self.last_checkpoint_time = time.monotonic()
            print(f"saved periodic checkpoint to {self.model_dir / f'{name}.zip'}", flush=True)
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.episodes.append(info)
        if self.model.num_timesteps - self.last_eval_step >= self.eval_every:
            self.last_eval_step = self.model.num_timesteps
            self._evaluate()
        return True

    def _on_rollout_end(self) -> None:
        if not self.episodes:
            return
        for key in ("course_completion", "difficulty", "is_success"):
            self.logger.record(f"progress/{key}", float(np.mean([info[key] for info in self.episodes])))
        for key in ("avg_speed", "avg_height", "climb_stage_frontier", "grip_share", "knee_up", "foot_up", "assist",
                    "start_risen", "start_rise_time", "start_x_1s", "start_step_length", "start_step_rate",
                    "get_up_falls", "get_up_share", "get_up_seconds"):
            values = [info[key] for info in self.episodes if key in info]
            if values:
                self.logger.record(f"progress/{key}", float(np.mean(values)))
        # How it ran at a run's speed (the env's _stride_step): steps a minute, metres a step, the
        # share of time in the air, and the arms' and legs' closeness to the stride's poses (0-1).
        for key in ("cadence", "step_length", "flight_share", "arm_pose", "leg_pose"):
            values = [info[f"gait_{key}"] for info in self.episodes if f"gait_{key}" in info]
            if values:
                self.logger.record(f"gait/{key}", float(np.mean(values)))
        # Starts from the policy's own arrivals at a stage (StageSet.arrivals): their pass rate per
        # stage, and how many each worker keeps (the mean over the episodes that report it).
        arrivals, kept = {}, {}
        for info in self.episodes:
            for stage, passed in info.get("arrival_results", ()):
                arrivals.setdefault(stage, []).append(passed)
            for stage, count in info.get("arrivals_kept", {}).items():
                kept.setdefault(stage, []).append(count)
        for stage, values in arrivals.items():
            self.logger.record(f"arrival_pass_rate/{stage}", float(np.mean(values)))
        for stage, values in kept.items():
            self.logger.record(f"arrivals_kept/{stage}", float(np.mean(values)))
        # The knee and foot ratchets' bests per climb, by where the climb started (a stage, or run_in).
        for key in ("knee_up", "foot_up"):
            by_start = {}
            for info in self.episodes:
                if key in info:
                    by_start.setdefault(info["climb_from"], []).append(info[key])
            for start, values in by_start.items():
                self.logger.record(f"{key}/{start}", float(np.mean(values)))
        # Per-skill runs: each skill's mean level, and the share of its modules passed.
        # skill_pass_rate is at the skills' levels (what promotion counts); review and preview
        # modules (easier and harder practice) have their own sections.
        levels, attempts, practice, shares = {}, {}, {}, {}
        for info in self.episodes:
            for skill, level in info.get("skill_difficulty", {}).items():
                levels.setdefault(skill, []).append(level)
            for skill, passed in info.get("module_results", []):
                attempts.setdefault(skill, []).append(passed)
                shares[skill] = shares.get(skill, 0) + 1
            for skill, passed, kind in info.get("module_practice_results", []):
                practice.setdefault((kind, skill), []).append(passed)
                shares[skill] = shares.get(skill, 0) + 1
        for skill, values in levels.items():
            self.logger.record(f"skill_difficulty/{skill}", float(np.mean(values)))
        # The skill speed curriculum: each capped skill's speed level and its share of attempts
        # passed at speed (what moves that level).
        speeds, fast = {}, {}
        for info in self.episodes:
            for skill, speed in info.get("skill_speed", {}).items():
                speeds.setdefault(skill, []).append(speed)
            for skill, at_speed in info.get("module_speed_results", []):
                fast.setdefault(skill, []).append(at_speed)
        for skill, values in speeds.items():
            self.logger.record(f"skill_speed/{skill}", float(np.mean(values)))
        for skill, values in fast.items():
            self.logger.record(f"skill_speed_pass_rate/{skill}", float(np.mean(values)))
        if levels:  # the skill-weighted mean, as progress/difficulty, beside the skills
            self.logger.record("skill_difficulty/mean", float(np.mean([info["difficulty"] for info in self.episodes])))
        for skill, values in attempts.items():
            self.logger.record(f"skill_pass_rate/{skill}", float(np.mean(values)))
        for (kind, skill), values in practice.items():
            self.logger.record(f"skill_{kind}_pass_rate/{skill}", float(np.mean(values)))
        total = sum(shares.values())
        for skill, count in shares.items():
            self.logger.record(f"skill_share/{skill}", count / total)  # of all module attempts
        velocity_errors = [info["velocity_tracking_error"] for info in self.episodes
                           if "velocity_tracking_error" in info]
        if velocity_errors:
            self.logger.record("progress/velocity_tracking_error", float(np.mean(velocity_errors)))
        for reason in TERMINATION_REASONS:
            self.logger.record(f"termination/{reason}", sum(info["termination"] == reason for info in self.episodes) / len(self.episodes))
        term_names = {name for info in self.episodes for name in info.get("episode_reward_terms", {})}
        for name in sorted(term_names):
            self.logger.record(f"reward_terms/{name}", float(np.mean([
                info.get("episode_reward_terms", {}).get(name, 0.0) for info in self.episodes
            ])))
            per_step = [
                info.get("episode_reward_terms", {}).get(name, 0.0) / info["episode"]["l"]
                for info in self.episodes if info.get("episode", {}).get("l", 0) > 0
            ]
            if per_step:
                self.logger.record(f"reward_terms_per_step/{name}", float(np.mean(per_step)))


def build_algo(name: str):
    from stable_baselines3 import SAC
    from g1_parkour.symmetric_ppo import SymmetricPPO

    # SymmetricPPO is plain PPO when --symmetry none.
    algos = {"PPO": SymmetricPPO, "SAC": SAC}
    try:
        from sb3_contrib import TQC

        algos["TQC"] = TQC
    except ImportError:
        pass
    if name not in algos:
        raise SystemExit(f"Algorithm '{name}' unavailable. Installed: {sorted(algos)}")
    return algos[name]


def main() -> None:
    import signal

    # A run started in the background (nohup ... &) inherits SIGINT ignored, so kill -INT did
    # nothing to procedural_0.0.26 (2026-11-18): Python's own handler back, so it saves
    # interrupted.zip as Ctrl+C does, and SIGTERM (a plain kill) the same way.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", help="registered task id, see scripts/list_envs.py")
    parser.add_argument("--algo", default="PPO")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=100_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None, help="path to a .zip checkpoint")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-dir", default=str(ROOT / "logs"),
                        help="parent directory for per-run TensorBoard, CSV and JSON logs")
    parser.add_argument("--subproc", action=argparse.BooleanOptionalAction, default=True,
                        help="step the environments in parallel worker processes (default; about 2.4x faster "
                             "on 8 cores); --no-subproc steps them in this process, easier to debug")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="PPO learning rate, also applied on resume")
    parser.add_argument("--gamma", type=float, default=0.999, help="PPO discount factor")
    parser.add_argument("--batch-size", type=int, default=256, help="PPO minibatch size")
    parser.add_argument("--n-epochs", type=int, default=5, help="PPO update epochs")
    parser.add_argument("--target-kl", type=float, default=0.02, help="PPO early-stop KL threshold")
    parser.add_argument("--distill-epochs", type=int, default=1,
                        help="with teachers (--distill-from, --retain-coef, --motion-coef): passes over each rollout "
                             "on the distillation losses alone after PPO's update, outside its KL stop (0: none, as "
                             "before 2026-12-07, when PPO's update trained on ~11 of 320 minibatches' labels)")
    parser.add_argument("--teacher-drive", type=float, default=0.0,
                        help="with teachers: the share of attempts at a taught module the teacher drives at the run's "
                             "start (its actions taken until it hands back), falling to 0 over --teacher-drive-steps; "
                             "those steps are labels only, out of PPO's loss (DAgger's mixing)")
    parser.add_argument("--teacher-drive-steps", type=int, default=20_000_000,
                        help="environment steps of this run over which --teacher-drive falls to 0")
    parser.add_argument("--teacher-drive-hold", type=int, default=0,
                        help="environment steps of this run --teacher-drive is held at its full share before it falls")
    parser.add_argument("--teacher-drive-held", type=float, default=0.0,
                        help="with teachers: the share of attempts at a module with hand-back points (env.DRIVE_POINTS: "
                             "the ledge, the double wall run, the roll) the teacher drives for the whole run, in place "
                             "of --teacher-drive there; it hands back within 0.5 s of passing the point in turn, the "
                             "last first, a point earlier once 60%% of a window of 20 hand-backs pass the module")
    parser.add_argument("--teacher-handover", type=float, default=0.01,
                        help="each driven step's chance the teacher hands back control (0.01: ~2 s on average)")
    parser.add_argument("--kl-taught", action="store_true",
                        help="count the steps a teacher labels toward the KL early stop, as before 2026-12-07 "
                             "(by default the stop goes by the other steps' KL: distillation moves the labelled "
                             "steps' means on purpose, and counted they ended every update after ~11 of 320 "
                             "gradient steps)")
    parser.add_argument("--ent-coef", type=float, default=0.002, help="PPO entropy regularization weight")
    parser.add_argument("--policy-hidden-sizes", type=int, nargs="+", default=None, metavar="WIDTH",
                        help="PPO hidden layer widths for a fresh policy (default 256 256); cannot be changed on resume")
    parser.add_argument("--log-std-init", type=float, default=-1.0,
                        help="initial log standard deviation of a fresh PPO policy (exp(-1) ~ 0.37 of the action range)")
    parser.add_argument("--max-std", type=float, default=0.35,
                        help="ceiling on the PPO action std, also applied to a resumed policy before its first "
                             "rollout (actions are clipped to [-1, 1]; rough_0.0.2's std drifted to 2.32 without one, "
                             "and procedural_0.0.3-0.0.4 sat at a 0.5 ceiling throughout)")
    parser.add_argument("--reset-std", type=float, default=None,
                        help="set a resumed policy's action std to this before its first rollout, to explore "
                             "a new skill (at most --max-std); the entropy bonus then decides where it goes. "
                             "Climb resumed from another task's checkpoint starts at 0.4 without it")
    parser.add_argument("--symmetry", choices=("loss", "augment", "both", "none"), default="both",
                        help="left/right mirror symmetry for PPO: a mirror loss on the policy mean (loss), "
                             "mirrored minibatch copies with a mirror-symmetric action std (augment), "
                             "both (default), or none")
    parser.add_argument("--bounds-coef", type=float, default=0.02,
                        help="weight of the PPO action-bounds loss on action means outside [-1, 1] (0 turns it "
                             "off). procedural_0.0.4-0.0.7 kept 88%% of hip and knee means outside, bang-bang "
                             "control no noise could reach (a loss of ~78 per sample). Resuming 0.0.7, 25 "
                             "updates took it to 78 at 0.001, 57 at 0.02 and 47 at 0.1, KL unchanged")
    parser.add_argument("--symmetry-coef", type=float, default=1.0,
                        help="weight of the mirror loss for --symmetry loss/both")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="wrap training in VecNormalize (running observation/reward normalisation, saved with each checkpoint)")
    parser.add_argument("--reward-norm-from", default=None, metavar="CHECKPOINT",
                        help="with --resume, take the reward normalisation (the running return statistics) from this "
                             ".zip checkpoint's .vecnormalize.pkl instead, keeping --resume's observation statistics. "
                             "climb_0.0.7's return std grew 674 -> 880 on episodes spawned inside the floor, "
                             "shrinking every other reward ~24%%")
    parser.add_argument("--distill-from", default=None, nargs="+", metavar="CHECKPOINT",
                        help="PPO: specialists' .zip checkpoints (each with its .vecnormalize.pkl) whose action means this "
                             "policy's are pulled toward on the modules of the skills each one's run trained (its "
                             "run_config.json; Climb's ledge, CatLeap's cat leap), at --distill-coef times their mean "
                             "squared distance. They label the states this policy visits (DAgger) while PPO keeps training "
                             "everywhere (kickstarting), so the other skills stay in practice. See g1_parkour/distill.py")
    parser.add_argument("--distill-coef", type=float, nargs="+", default=[1.0],
                        help="weight of the distillation loss, an MSE on action means like the mirror loss (default 1.0); "
                             "one value for every teacher, or one per --distill-from checkpoint in its order "
                             "(e.g. --distill-coef 3 6 5) to pull harder on some modules than others")
    parser.add_argument("--retain-coef", type=float, default=0.0,
                        help="with --resume: weight of the same loss toward the resumed checkpoint's own action means on "
                             "every step --distill-from leaves unlabelled (all of them without it), to hold what it could "
                             "do while it learns (Progress & Compress); 0 (default) leaves the old skills to PPO's practice")
    parser.add_argument("--retain-from", default=None, metavar="CHECKPOINT",
                        help="the checkpoint --retain-coef holds the policy to instead of --resume's: the one whose "
                             "skills to keep when resuming a run that has already drifted from it")
    parser.add_argument("--no-teachers", action="store_true",
                        help="train without the task's own teachers (TASK_TEACHERS: Procedural's specialists)")
    parser.add_argument("--retain-skip", nargs="+", default=(), metavar="SKILL",
                        help="with --retain-coef: modules of these skills the retention teacher leaves unlabelled, so a "
                             "skill being retrained is not held to the old checkpoint's way of doing it")
    parser.add_argument("--motion-coef", type=float, default=0.0,
                        help="PPO: weight of a recorded move's actions as labels after a start along it "
                             "(info['motion_action'], scripts/make_step_motions.py TAUGHT_UNTIL), in the --distill-coef "
                             "loss; 0 leaves them out (WallRun's 2 until wall_run_0.0.20: the last stride's push)")
    parser.add_argument("--speed-level", nargs="+", default=(), metavar="SKILL=M/S",
                        help="on resume, set these skills' speed levels after the checkpoint's are restored "
                             "(within each skill's floor and ceiling): a task that changed how its level moves "
                             "(VerticalRamp 2026-12-01: vertical_ramp=3.0)")
    parser.add_argument("--eval-every", type=int, default=1_000_000)
    parser.add_argument("--hours", type=float, default=None,
                        help="stop after this many wall-clock hours and save final.zip; timesteps is still an upper limit")
    args = parse_with_task_defaults(parser)
    apply_task_teachers(args)
    if not args.resume and args.retain_coef and args.retain_coef == parser.get_default("retain_coef"):
        args.retain_coef = 0.0  # a task's default retention holds a resumed policy; a fresh one has none
    if args.num_envs < 1 or args.timesteps < 1 or args.eval_every < 1:
        parser.error("environment count and step intervals must be positive")
    if not 0 < args.gamma < 1 or args.learning_rate <= 0 or args.target_kl <= 0:
        parser.error("gamma must be between 0 and 1; learning rate and target KL must be positive")
    if args.batch_size < 2 or args.n_epochs < 1:
        parser.error("invalid PPO batch size or epoch count")
    if not np.isfinite(args.ent_coef) or args.ent_coef < 0:
        parser.error("entropy coefficient must be finite and non-negative")
    if args.policy_hidden_sizes is not None:
        if args.algo != "PPO" or args.resume or any(width < 1 for width in args.policy_hidden_sizes):
            parser.error("policy hidden sizes require a fresh PPO policy and positive widths")
    try:
        speed_levels = {skill: float(speed) for skill, speed in (item.split("=", 1) for item in args.speed_level)}
    except ValueError:
        parser.error("--speed-level takes SKILL=M/S pairs")
    if speed_levels and not args.resume:
        parser.error("--speed-level sets levels on resume; a fresh run starts each skill at its own")
    if args.hours is not None and (not np.isfinite(args.hours) or args.hours <= 0):
        parser.error("hours must be a finite positive number")
    if args.symmetry != "none" and args.algo != "PPO":
        parser.error("--symmetry needs PPO; pass --symmetry none for other algorithms")
    if not np.isfinite(args.symmetry_coef) or args.symmetry_coef < 0:
        parser.error("symmetry coefficient must be finite and non-negative")
    if not np.isfinite(args.bounds_coef) or args.bounds_coef < 0:
        parser.error("bounds coefficient must be finite and non-negative")
    if args.reset_std is not None and not (args.resume and args.algo == "PPO" and 0 < args.reset_std <= args.max_std):
        parser.error("--reset-std needs a resumed PPO policy and a std above 0, at most --max-std")
    if args.reward_norm_from is not None:
        if not (args.resume and args.normalize and normalizer_path(args.resume).exists()):
            parser.error("--reward-norm-from needs --resume with normalisation statistics and --normalize")
        if not normalizer_path(args.reward_norm_from).exists():
            parser.error(f"--reward-norm-from: no {normalizer_path(args.reward_norm_from)}")
    if args.distill_epochs < 0:
        parser.error("--distill-epochs must be 0 or more")
    if not all(np.isfinite(c) and c >= 0 for c in (*args.distill_coef, args.retain_coef)):
        parser.error("distillation and retention coefficients must be finite and non-negative")
    if len(args.distill_coef) > 1 and len(args.distill_coef) != len(args.distill_from or ()):
        parser.error(f"--distill-coef: one value, or one per --distill-from checkpoint ({len(args.distill_from or ())})")
    if args.distill_from is not None:
        for checkpoint in args.distill_from:
            if args.algo != "PPO" or not Path(checkpoint).exists():
                parser.error(f"--distill-from needs PPO and existing .zip checkpoints ({checkpoint})")
            if not normalizer_path(checkpoint).exists():
                parser.error(f"--distill-from: no {normalizer_path(checkpoint)} (the teacher reads its own statistics)")
    if args.retain_coef and not (args.resume and args.algo == "PPO"):
        parser.error("--retain-coef needs a resumed PPO policy")
    if args.retain_from is not None and not (args.retain_coef and Path(args.retain_from).exists()):
        parser.error("--retain-from needs --retain-coef and an existing .zip checkpoint")

    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from g1_parkour.env import ParkourEnv

    run_name = args.run_name or f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
    model_dir = ROOT / "models" / run_name
    log_dir = Path(args.log_dir).expanduser().resolve()
    run_log_dir = log_dir / run_name
    model_dir.mkdir(parents=True, exist_ok=False)
    keep_awake()

    vec_cls = SubprocVecEnv if args.subproc and args.num_envs > 1 else DummyVecEnv
    env_kwargs = {}
    if args.distill_from:
        # Taught modules train at distill.TAUGHT_ACTION_NOISE unless the task sets their scale.
        # And pay each teacher's rewards on its modules (distill.with_taught_rewards).
        from g1_parkour.distill import with_taught_action_noise, with_taught_rewards
        env_kwargs["cfg"] = with_taught_rewards(with_taught_action_noise(tasks.TASKS[args.task](), args.distill_from),
                                                args.distill_from)
        for skill, overrides in env_kwargs["cfg"].skill_rewards.items():
            print(f"rewards on {skill} modules (its teacher's): "
                  + ", ".join(f"{name} {value}" for name, value in sorted(overrides.items())))
    env = make_vec_env(
        args.task,
        n_envs=args.num_envs,
        seed=args.seed,
        vec_env_cls=vec_cls,
        env_kwargs=env_kwargs,
        # Workers ignore Ctrl+C so the main process can still read their levels when it saves;
        # in-process environments must not, or Ctrl+C would stop nothing.
        wrapper_class=ignore_interrupts if vec_cls is SubprocVecEnv else None,
    )
    if args.normalize:
        stats_path = normalizer_path(args.resume) if args.resume else None
        if stats_path is not None and stats_path.exists():
            env = VecNormalize.load(str(stats_path), env)
            env.training = True
            print(f"restored normalisation statistics from {stats_path}")
            if args.reward_norm_from:
                env.ret_rms = load_return_stats(args.reward_norm_from)
                print(f"reward normalisation from {normalizer_path(args.reward_norm_from)}: "
                      f"return std {np.sqrt(env.ret_rms.var).item():.1f}")
        else:
            # Wide reward clip so the waypoint/goal bonuses survive return scaling.
            env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0,
                               clip_reward=100.0, gamma=args.gamma)
    eval_cfg = tasks.TASKS[args.task]()
    if args.distill_from:  # the training's rewards module by module, so evaluation's returns compare
        from g1_parkour.distill import with_taught_rewards
        eval_cfg = with_taught_rewards(eval_cfg, args.distill_from)
    eval_cfg.terrain.curriculum = False
    eval_cfg.terrain.resample_every_n_resets = 1
    # Evaluation draws course falls evenly (no course_fall_by_failure): its success compares across runs.
    eval_cfg.events = replace(eval_cfg.events, course_fall_by_failure=False)
    eval_env = ParkourEnv(eval_cfg)
    teacher = retain_teacher = None
    if args.distill_from or args.retain_coef:
        from g1_parkour.distill import Teacher, make_teacher
    if args.distill_from:
        # One value: the loss's coefficient, every teacher's rows at weight 1. One per teacher: each
        # one's rows weighted by its value under a coefficient of 1 (distill.Teacher.weight).
        per_teacher = len(args.distill_coef) > 1
        teacher = make_teacher(args.distill_from, eval_env, weights=args.distill_coef if per_teacher else None)
        print(f"distilling from {', '.join(args.distill_from)}: their action means label {teacher.labels}"
              + (", rescaled to this task's action scales" if teacher.rescaled else ""))
    if args.retain_coef:
        retain_teacher = Teacher(args.retain_from or args.resume, eval_env, skills=None, skip=tuple(args.retain_skip))
        print(f"retaining {args.retain_from or args.resume}: its action means label every step the teacher leaves"
              + (f" but on {', '.join(args.retain_skip)} modules" if args.retain_skip else ""))
    config = {"arguments": vars(args), "environment": asdict(env.get_attr("cfg")[0]),
              "log_directory": str(run_log_dir)}
    (model_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=lambda value: value.tolist()))

    algo = build_algo(args.algo)
    options = {}
    if args.algo == "PPO":
        options = dict(learning_rate=args.learning_rate, gamma=args.gamma,
                       batch_size=args.batch_size, n_epochs=args.n_epochs, target_kl=args.target_kl,
                       ent_coef=args.ent_coef, symmetry=args.symmetry, symmetry_coef=args.symmetry_coef,
                       max_std=args.max_std, bounds_coef=args.bounds_coef,
                       mirror=(eval_env.observation_mirror(), eval_env.action_mirror())
                       if args.symmetry != "none" else None,
                       teacher=teacher, distill_coef=(1.0 if per_teacher else args.distill_coef[0]) if teacher is not None else 0.0,
                       retain_teacher=retain_teacher, retain_coef=args.retain_coef, motion_coef=args.motion_coef,
                       kl_taught=args.kl_taught, distill_epochs=args.distill_epochs,
                       teacher_drive=args.teacher_drive if args.distill_from else 0.0,
                       teacher_drive_steps=args.teacher_drive_steps, teacher_handover=args.teacher_handover,
                       teacher_drive_hold=args.teacher_drive_hold,
                       teacher_drive_held=args.teacher_drive_held if args.distill_from else 0.0,
                       teacher_drive_points=DRIVE_POINTS)
        if not args.resume:
            options["policy_kwargs"] = {
                "net_arch": args.policy_hidden_sizes or [256, 256],
                "log_std_init": args.log_std_init,
            }
    if args.resume:
        model = algo.load(args.resume, env=env, tensorboard_log=str(log_dir), **options)
        model.ep_info_buffer = deque(maxlen=model._stats_window_size)
        model.ep_success_buffer = deque(maxlen=model._stats_window_size)
        print(f"resumed from {args.resume}")
        rescaled = match_action_scale(model, args.resume, eval_env)
        if rescaled:
            print("rescaled policy outputs to this task's action scales (targets unchanged): "
                  + ", ".join(f"#{i} {old:g} -> {new:g}" for i, old, new in rescaled))
        std = start_std(args.task, args.resume, args.reset_std)
        if std is not None:
            reset_action_std(model, min(std, args.max_std))
            print(f"action std reset to {min(std, args.max_std):g}")
        difficulties = restore_difficulties(env, args.resume, args.num_envs, task=args.task)
        handbacks = restore_handbacks(model, args.resume)
        if handbacks:
            print("held teacher drive hands back at: " + ", ".join(f"{skill} {point}" for skill, point in handbacks.items()))
        if args.speed_level:  # set_difficulty takes a "speed:<skill>" level alone, the rest kept
            env.env_method("set_difficulty", {f"speed:{skill}": speed for skill, speed in speed_levels.items()})
            print("speed levels set: " + ", ".join(f"{skill} {speed:g} m/s" for skill, speed in speed_levels.items()))
        resumed_task = checkpoint_task(args.resume)
        if difficulties is not None:
            from g1_parkour.env import mean_curriculum_state

            print("restored terrain difficulties (the workers' mean):\n"
                  + format_levels(mean_curriculum_state(env.env_method("curriculum_state"))))
            if not isinstance(difficulties[0], dict) and isinstance(env.env_method("curriculum_state", indices=0)[0], dict):
                print("one-level checkpoint into per-skill levels: every skill starts at its worker's saved level")
        elif resumed_task not in (None, args.task):
            print(f"checkpoint trained on {resumed_task}; starting {args.task} at its initial difficulty")
        else:
            print("no difficulty state in this older checkpoint; using the task's initial difficulty")
        if isinstance(env, VecNormalize):
            if match_last_action_inputs(env, rescaled, eval_env):
                print("rescaled the normaliser's last-action inputs to match (normalised inputs unchanged)")
            adopted = adopt_constant_inputs(model, env)
            if adopted:
                print(f"observation inputs {adopted} were constant in the checkpoint: unit variance, zero weights")
            widened = widen_inputs(model, env, eval_env.observation_slices())
            if widened:
                print("widened normaliser std for speed inputs (policy unchanged): "
                      + ", ".join(f"#{i} {old:.2f} -> {new:.2f}" for i, old, new in widened))
    else:
        model = algo("MlpPolicy", env, verbose=1, seed=args.seed, tensorboard_log=str(log_dir), **options)
    model.set_logger(configure(str(run_log_dir), ["stdout", "csv", "json", "tensorboard"]))
    print(f"training options: { {key: value for key, value in options.items() if key not in ('mirror', 'teacher', 'retain_teacher')} }")
    print(f"monitor with TensorBoard: {sys.executable} -m tensorboard.main --logdir {log_dir}")

    metrics = ProgressCallback(model_dir, eval_env, args.eval_every, args.hours)
    try:
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=args.resume is None,
            callback=metrics,
            tb_log_name=run_name,
        )
        save_checkpoint(model, model_dir, "final")
        metrics.save_state("final")
        print(f"saved to {model_dir / 'final.zip'}")
    except KeyboardInterrupt:
        finish_pending_step(env)  # the workers kept running; take the step they were answering
        save_checkpoint(model, model_dir, "interrupted")
        metrics.save_state("interrupted")
        print(f"\ninterrupted at {model.num_timesteps} steps, saved to {model_dir / 'interrupted.zip'}")
        raise SystemExit(130)  # non-zero so all_curriculum.sh stops instead of starting the next stage
    finally:
        if model.logger.name_to_value:
            model.logger.dump(step=model.num_timesteps)
        model.logger.close()
        eval_env.close()
        env.close()


if __name__ == "__main__":
    main()