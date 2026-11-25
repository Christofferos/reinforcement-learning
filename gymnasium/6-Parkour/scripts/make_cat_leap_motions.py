"""Record the CatLeap task's moving stage starts (``cat_leap_motions.CAT_LEAP_MOTIONS``): states
along a move that carries the robot from one cat-leap stage pose through the next ones, joint
velocities and all, as ``make_climb_motions.py`` does for Climb (the user, 2026-11-15).

The cat leap's stage starts were its poses, the body moving and every joint still: flight starts,
tucked, caught and climbed (cat_leap_0.0.4, 94%), but no start showed a knee being driven up or a
foot pushing up the face, and from the take-off and the hang the policy did neither. Each move here
is a cross-entropy search over open-loop action targets (``PHASES`` phases of every leg, arm and
the trunk's joints and when each starts, around the start pose: action 0 holds it), scored by the
env's own pose score (``stage_pose``, ``_pose_step``: the stages reached along the leap's path and
how far toward the next) at its best step, up to the move's last pose (``MOVES``), plus
``PUSH_WEIGHT`` stages per metre of the legs' push off the face (``ledge_push_power``'s
``_push_work``) for the moves up it. The best move is replayed and every ``EVERY``-th state up to
its best step, and that one, recorded relative to the wall's riser, centre line and top.

Only moves made at the wall are recorded, so they fit every gap and wall: the take-off and the
launch sit by the take-off edge, a gap's length from the wall, and a state recorded at one gap
would start over the pit, or short of it, at another. The flight's start is ~0.7 m from the face,
over the pit at every gap. The hang's moves keep both hands gripping (``LedgeActor.gripping``):
a move that lets go stops counting there.

Writes ``g1_parkour/cat_leap_motions.py`` (``--dry-run`` only prints), keeping the moves not made
this time.

    python scripts/make_cat_leap_motions.py
    python scripts/make_cat_leap_motions.py --moves cat_hang --seeds 4 --iterations 40
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.cat_leap_motions import CAT_LEAP_MOTIONS  # noqa: E402
from g1_parkour.climb_starts import CAT_LEAP, ClimbState  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402

MOVES = {"cat_flight": ("cat_hang", 0.9), "cat_hang": ("cat_press", 2.0)}
"""Each move's start stage: (the last stage it is scored up to, seconds). The flight's runs through
the reach to the catch, the knees driven up at the face; the hang's up the wall to the press."""
GROUPS = ("abdomen_y", "abdomen_x", "right_hip_y", "left_hip_y", "right_hip_x", "left_hip_x",
          "right_knee", "left_knee", "right_shoulder1", "right_shoulder2", "right_elbow",
          "left_shoulder1", "left_shoulder2", "left_elbow")
"""Actuators a move sets, each its own: a knee driven up or a foot planted on the face is one
leg's, not both."""
PHASES = {"cat_flight": 3, "cat_hang": 4}
SPREAD = 0.4
"""The first draws' spread around the start pose's targets."""
PUSH_WEIGHT = {"cat_flight": 0.0, "cat_hang": 2.0}
"""Stages of the pose score a metre of the legs' push off the face is worth (``_push_work``,
capped at ``PUSH_WORK_CAP``, 0.5 m: a stage), by move. None for the flight's: paid for it, the
first search caught and then kicked up the face at 3.7 m/s, the hang's move, not the flight's."""
EVERY = 4
"""Control steps between recorded states (60 ms); the best step's state is recorded too, last."""
OUT = Path(__file__).resolve().parents[1] / "g1_parkour" / "cat_leap_motions.py"


def search_env(difficulty: float) -> ParkourEnv:
    """A CatLeap course at ``difficulty`` whose stage starts are the poses as made (no noise,
    turn, shift, recorded move or speed jitter), ending only in a fall."""
    cfg = tasks.cat_leap_cfg()
    cfg.terrain.skill_difficulty = {"cat_leap": difficulty}
    cfg.events = replace(cfg.events, reset_noise_scale=0.0, stage_yaw_range=0.0, stage_lateral_range=0.0,
                         stage_motion_share=0.0, stage_velocity_noise=0.0, randomize_mass=False, randomize_gear=False)
    cfg.termination = replace(cfg.termination, stall=False, ledge_touch_steps=None, climb_stall_steps=None)
    return ParkourEnv(cfg)


def start(env: ParkourEnv, stage: str) -> int:
    """Reset ``env`` to ``stage``'s pose, unmirrored (the first seed that draws it so): the seed."""
    for seed in range(64):
        env.reset(seed=seed, options={"climb_stage": stage})
        if env._start_stage == stage and env.data.qpos[1] - env._ledge_for(env._target_index).y >= -1e-9:
            return seed
    raise RuntimeError(f"no unmirrored start from {stage}")


def actions(env: ParkourEnv, theta: np.ndarray, phases: int) -> tuple[np.ndarray, np.ndarray]:
    """Each phase's start time (s) after the first, and its action vectors (phases, nu)."""
    names = [env.model.actuator(a).name for a in range(env.model.nu)]
    columns = [names.index(group) for group in GROUPS]
    times = np.cumsum(0.1 + 0.4 * (np.tanh(theta[-(phases - 1):]) + 1) / 2)
    values = np.tanh(theta[:-(phases - 1)]).reshape(phases, len(GROUPS))
    out = np.zeros((phases, env.model.nu))
    out[:, columns] = values
    return times, out


def rollout(env: ParkourEnv, seed: int, stage: str, theta: np.ndarray, record: bool = False):
    """The move ``theta`` from ``stage``'s pose: (its best score, the step it came at, the states
    up to it if ``record``)."""
    until, seconds = MOVES[stage]
    env.reset(seed=seed, options={"climb_stage": stage})
    env._default_act_pos = env.data.qpos[env._act_qpos_adr].copy()  # action 0 holds the start pose
    ledge = env._ledge_for(env._target_index)
    origin = np.array([ledge.riser_x, ledge.y, ledge.top_z])
    last = float(env._pose_order.index(until))
    times, phases = actions(env, theta, PHASES[stage])
    best, best_step, states, caught = -np.inf, -1, [], False
    for step in range(int(seconds / env.dt)):
        phase = min(int(np.searchsorted(times, step * env.dt, side="right")), len(phases) - 1)
        _, _, terminated, truncated, _ = env.step(phases[phase])
        caught = caught or all(ledge.gripping)
        if caught and not all(ledge.gripping):
            break  # let go: nothing after counts
        if record:
            d = env.data
            states.append((d.qpos[0:3] - origin, np.concatenate([d.qpos[3:7], d.qpos[env._robot_qpos_adr]]),
                           np.concatenate([d.qvel[0:6], d.qvel[env._robot_dof_adr]])))
        score = env._pose_score
        if score is not None:
            score = min(float(score), last) + PUSH_WEIGHT[stage] * env._push_work_done
            if score > best:
                best, best_step = score, step
        if terminated or truncated:
            break
    if not record or best_step < 0:
        return best, best_step, []
    return best, best_step, [states[i] for i in [*range(EVERY - 1, best_step, EVERY), best_step]]


def search(job: tuple[str, float, int, int, int]):
    """The cross-entropy search for ``stage``'s move at ``difficulty``, seeded ``seed``: (stage,
    seed, best score, best step, recorded states, seconds)."""
    stage, difficulty, seed, iterations, population = job
    began = time.time()
    env = search_env(difficulty)
    reset_seed = start(env, stage)
    phases = PHASES[stage]
    dim = phases * len(GROUPS) + phases - 1
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(dim), np.full(dim, SPREAD)
    elite = max(2, population // 6)
    top_theta, top = mean.copy(), rollout(env, reset_seed, stage, mean)[0]  # holding the pose
    for _ in range(iterations):
        thetas = mean + std * rng.standard_normal((population, dim))
        scores = np.array([rollout(env, reset_seed, stage, theta)[0] for theta in thetas])
        order = np.argsort(-scores)[:elite]
        mean, std = thetas[order].mean(0), thetas[order].std(0) + 0.05
        if scores[order[0]] > top:
            top, top_theta = float(scores[order[0]]), thetas[order[0]]
    best, step, states = rollout(env, reset_seed, stage, top_theta, record=True)
    env.close()
    return stage, seed, best, step, states, time.time() - began


def fmt(values) -> str:
    return "(" + ", ".join(f"{float(v):.4f}" for v in values) + ")"


def write(moves: dict[str, list[tuple[str, list]]]) -> None:
    """Write ``OUT``: ``moves``' states by stage, with the stages not made this time as they were."""
    lines = [
        '"""States along the cat leap\'s moves from one stage pose to the next, to start leaps from mid-move',
        '(``EventCfg.stage_motion_share``). Written by scripts/make_cat_leap_motions.py; do not edit."""',
        "",
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        "from g1_parkour.climb_starts import ClimbState",
        "",
        "",
        "def _motion(offset, qpos, qvel) -> ClimbState:",
        '    return ClimbState(rise=None, offset=np.array(offset), qpos=np.array(qpos), qvel=np.array(qvel), event="motion")',
        "",
        "",
        "CAT_LEAP_MOTIONS: dict[str, tuple[ClimbState, ...]] = {",
    ]
    for stage in [*MOVES, *[s for s in CAT_LEAP_MOTIONS if s not in MOVES]]:
        if stage in moves:
            blocks = moves[stage]
        elif stage in CAT_LEAP_MOTIONS:
            blocks = [("kept from the last run", [(s.offset, s.qpos, s.qvel) for s in CAT_LEAP_MOTIONS[stage]])]
        else:
            continue
        lines.append(f'    "{stage}": (')
        for note, states in blocks:
            lines.append(f"        # {note}")
            for offset, qpos, qvel in states:
                lines.append(f"        _motion({fmt(offset)},")
                lines.append(f"            {fmt(qpos)},")
                lines.append(f"            {fmt(qvel)}),")
        lines.append("    ),")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moves", nargs="+", default=list(MOVES), choices=list(MOVES))
    parser.add_argument("--difficulty", type=float, default=0.5, help="the CatLeap level searched at")
    parser.add_argument("--seeds", type=int, default=4, help="searches per move; the best is recorded")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--dry-run", action="store_true", help="print the results, write nothing")
    args = parser.parse_args()
    jobs = [(stage, args.difficulty, seed, args.iterations, args.population) for stage in args.moves for seed in range(args.seeds)]
    results: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for stage, seed, best, step, states, seconds in pool.map(search, jobs):
            until = MOVES[stage][0]
            print(f"{stage} -> {until}: seed {seed} score {best:.3f} at step {step}, {len(states)} states, {seconds:.0f} s",
                  flush=True)
            results.setdefault(stage, []).append((best, seed, step, states))
    moves = {}
    for stage, runs in results.items():
        best, seed, step, states = max(runs, key=lambda r: r[0])
        start_index = CAT_LEAP.path(stage).index(stage)
        if not states or best <= start_index:
            print(f"{stage}: no search got past its own pose (best {best:.3f}); nothing recorded")
            continue
        note = (f"to {MOVES[stage][0]} at d = {args.difficulty}: score {best:.3f} (stage {start_index} at the start), "
                f"step {step}, {len(states)} states, seed {seed} of {len(runs)}")
        moves[stage] = [(note, states)]
        print("recorded", stage, note)
    if not args.dry_run and moves:
        write(moves)
        print("wrote", OUT)


if __name__ == "__main__":
    main()
