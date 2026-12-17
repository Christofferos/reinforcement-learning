"""Make the catastrophic-fall specialist's recorded starts (``g1_parkour/fall_starts.npz``): the
robot's real falls, recorded running other tasks' policies, and limp drops from random poses, each
placed on the fall pad's floor and filed under the get-up's start stage its posture is nearest
(``climb_starts.GET_UP``, its ``variants``).

Record falls first, one file per policy, running it as in training (sampled actions, its saved
levels); every episode ending in a fall on the course (bad height or tilt, not a pit) keeps its
last state, where Procedural's fall rule would hand over to a get-up::

    python scripts/make_fall_starts.py --collect Procedural models/procedural_0.0.28/final.zip falls_procedural.npz --episodes 150
    python scripts/make_fall_starts.py --collect WallRun models/wall_run_0.0.23/interrupted.zip falls_wall_run.npz --episodes 80
    python scripts/make_fall_starts.py --collect Procedural models/procedural_0.0.28/final.zip falls_icy.npz --skills icy_slide

then write the starts from them, with half as many drops as falls::

    python scripts/make_fall_starts.py --falls falls_procedural.npz falls_wall_run.npz

A task with a get-up (Procedural's ``TerminationCfg.get_up``) records the state each fall hands to
it, where ``ParkourEnv._may_get_up`` allows one (not in a tunnel, on a climb, over a pit), and where
on the course it lay: the module, its level, and the root's offset from the waypoint it was making
for. Those make CatastrophicFall's course starts (``g1_parkour/course_falls.npz``,
``EventCfg.course_fall_share``), each set back down on a module like the one it fell on::

    python scripts/make_fall_starts.py --collect Procedural models/procedural_0.0.28/final.zip falls_course.npz --episodes 600
    python scripts/make_fall_starts.py --course-falls falls_course.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_parkour import tasks  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import GetUpActor  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "g1_parkour" / "fall_starts.npz"
COURSE_OUT = Path(__file__).resolve().parents[1] / "g1_parkour" / "course_falls.npz"
FALL_ENDINGS = ("bad_height", "bad_orientation")
"""Endings kept: a fall on the course. A fall into a pit (``fell_off_course``) stays an ending."""
FLOOR_CLEARANCE = 0.003
"""Metres the lowest robot part starts over the pad's floor."""
DROP_HEIGHT = (0.3, 0.8)
"""Metres the lowest robot part starts over the floor before a limp drop."""
DROP_SETTLE = (0.2, 0.8)
"""Seconds a drop runs on after it first touches the floor, drawn per drop: some still moving."""
DROP_JOINT_SHARE = 0.8
"""Of each joint's range, the middle share a drop's joints are drawn from."""


def posture(xmat: np.ndarray, knees_below_pelvis: bool) -> str:
    """The get-up start stage nearest a lying robot's torso axes (its root's world rotation, 3x3):
    face down (and head down, which collapses face down), on its back, on its side, or upright,
    sitting or, with the knees under the pelvis, kneeling."""
    forward, left, up = xmat[:, 0], xmat[:, 1], xmat[:, 2]
    scores = {"getup_prone": max(-forward[2], -up[2]), "getup_supine": forward[2], "getup_side": abs(left[2]),
              "getup_kneel" if knees_below_pelvis else "getup_sit": up[2]}
    return max(scores, key=scores.get)


def pad_env() -> ParkourEnv:
    cfg = tasks.catastrophic_fall_cfg()
    cfg.events = type(cfg.events)(reset_noise_scale=0.0)
    env = ParkourEnv(cfg)
    env.reset(seed=0)
    return env


def lowest_point(env: ParkourEnv) -> float:
    """World height of the robot's lowest point: exact for spheres and capsules, bounding sphere otherwise."""
    m, d = env.model, env.data
    geoms = np.array(sorted(env._robot_geom_ids))
    size = m.geom_size[geoms]
    low = d.geom_xpos[geoms, 2] - m.geom_rbound[geoms]
    capsule = m.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE
    axis_z = np.abs(d.geom_xmat[geoms, 8])
    low = np.where(capsule, d.geom_xpos[geoms, 2] - size[:, 0] - size[:, 1] * axis_z, low)
    sphere = m.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_SPHERE
    return float(np.min(np.where(sphere, d.geom_xpos[geoms, 2] - size[:, 0], low)))


def place(env: ParkourEnv, state: np.ndarray, spot: np.ndarray) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """A recorded state (root qpos 7, joints, root qvel 6, joint velocities) set on the pad at its
    spot, its lowest part ``FLOOR_CLEARANCE`` over the floor, its heading kept: (stage, root offset
    from the spot, root quat and joints, velocities)."""
    m, d = env.model, env.data
    n = len(env._robot_qpos_adr)
    d.qpos[0:7] = state[0:7]
    d.qpos[0:2] = spot[:2]
    d.qpos[env._robot_qpos_adr] = state[7:7 + n]
    d.qvel[:] = 0.0
    d.qvel[0:6] = state[7 + n:13 + n]
    d.qvel[env._robot_dof_adr] = state[13 + n:]
    mujoco.mj_forward(m, d)
    d.qpos[2] += spot[2] + FLOOR_CLEARANCE - lowest_point(env)
    mujoco.mj_forward(m, d)
    knees = np.mean([d.xpos[m.body(f"{side}_shin").id, 2] for side in ("right", "left")])
    stage = posture(d.xmat[env._root_body_id].reshape(3, 3), knees < d.xpos[m.body("pelvis").id, 2] - 0.2)
    return (stage, d.qpos[0:3] - spot, np.concatenate([d.qpos[3:7], d.qpos[env._robot_qpos_adr]]),
            np.concatenate([d.qvel[0:6], d.qvel[env._robot_dof_adr]]))


def drop(env: ParkourEnv, rng: np.random.Generator) -> np.ndarray:
    """A limp drop (``DROP_HEIGHT``, ``DROP_SETTLE``, ``DROP_JOINT_SHARE``) from a random orientation
    and joint angles, the motors off: the state, as ``place`` takes it."""
    m, d = env.model, env.data
    joints = env._robot_joint_ids
    low, high = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    middle, half = (low + high) / 2.0, (high - low) / 2.0 * DROP_JOINT_SHARE
    quat = rng.normal(size=4)
    d.qpos[:] = env._init_qpos
    d.qpos[3:7] = quat / np.linalg.norm(quat)
    d.qpos[env._robot_qpos_adr] = rng.uniform(middle - half, middle + half)
    d.qvel[:] = 0.0
    d.ctrl[:] = 0.0
    d.xfrc_applied[:] = 0.0
    mujoco.mj_forward(m, d)
    d.qpos[2] += rng.uniform(*DROP_HEIGHT) - lowest_point(env)
    mujoco.mj_forward(m, d)
    after = rng.uniform(*DROP_SETTLE)
    touched = None
    for step in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if touched is None and any(
                (c.geom1 in env._robot_geom_ids) != (c.geom2 in env._robot_geom_ids) for c in d.contact[:d.ncon]):
            touched = step
        if touched is not None and (step - touched) * m.opt.timestep >= after:
            break
    return np.concatenate([d.qpos[0:7], d.qpos[env._robot_qpos_adr], d.qvel[0:6], d.qvel[env._robot_dof_adr]])


def where(env: ParkourEnv) -> dict:
    """Where on its course the robot is: the module of the waypoint it makes for, the level it
    was built at, that waypoint's place in the module, and the root's offset from it."""
    module = env._waypoint_module(env._target_index)
    first = int(np.flatnonzero(env.terrain.waypoint_modules == module)[0])
    return dict(skill=env.terrain.modules[module], level=float(env.terrain.module_levels[module]),
                waypoint=env._target_index - first,
                offset=[float(v) for v in env.root_pos - env._waypoints[env._target_index]])


def collect(task: str, checkpoint: str, out: Path, episodes: int, seed: int, skills: list[str] | None = None) -> None:
    """Run ``checkpoint`` on ``task`` as in training (or on courses of ``skills`` alone) and save each
    course fall's last state; with a get-up (``TerminationCfg.get_up``) the state the fall hands to
    it, and where on the course (``where``), the episode ended there."""
    from play import configure_difficulty, configure_skills, load_obs_normalizer, load_policy

    cfg = tasks.TASKS[task]()
    configure_difficulty(cfg, None, checkpoint)
    configure_skills(cfg, skills, True)
    env = ParkourEnv(cfg)
    policy, normalize = load_policy(checkpoint, "PPO", env), load_obs_normalizer(checkpoint, env)
    states, rows, endings = [], [], Counter()
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        while True:
            obs, _, terminated, truncated, info = env.step(policy.predict(normalize(obs), deterministic=False)[0])
            if env._get_up_falls:  # handed to a get-up: the fall's state, on its course
                reason = "get_up"
                break
            if terminated or truncated:
                reason = info.get("termination") or "timeout"
                break
        endings[reason] += 1
        if reason in FALL_ENDINGS or reason == "get_up":
            states.append(np.concatenate([env.data.qpos[0:7], env.data.qpos[env._robot_qpos_adr],
                                          env.data.qvel[0:6], env.data.qvel[env._robot_dof_adr]]))
            row = dict(episode=episode, reason=reason, skill=env._module_skill() or "pad")
            rows.append({**row, **where(env)} if reason == "get_up" else row)
        if (episode + 1) % 50 == 0:
            print(f"  {episode + 1}/{episodes} episodes, {len(states)} falls", flush=True)
    print(f"{task}: {dict(endings)}; kept {len(states)} falls")
    np.savez(out, states=np.array(states), rows=json.dumps(rows))


def write(falls: list[Path], drops: int | None, seed: int) -> None:
    env = pad_env()
    actor = next(a for a in env._actors if isinstance(a, GetUpActor))
    spot = np.array([actor.riser_x, actor.y, actor.top_z])
    recorded = []
    for path in falls:
        data = np.load(path)
        rows = json.loads(str(data["rows"]))
        for state, row in zip(data["states"], rows):
            if row.get("reason", "bad_height") in (*FALL_ENDINGS, "get_up"):  # the survey's files kept pit falls too
                recorded.append((f"fall:{path.stem}:{row.get('skill', '')}", state))
    rng = np.random.default_rng(seed)
    count = len(recorded) // 2 if drops is None else drops
    made = [(f"drop:{i}", drop(env, rng)) for i in range(count)]
    starts = [(source, *place(env, state, spot)) for source, state in recorded + made]
    print("starts by stage:", dict(Counter(stage for _, stage, *_ in starts)))
    print("falls by stage:", dict(Counter(stage for source, stage, *_ in starts if source.startswith("fall"))))
    np.savez(OUT, source=np.array([s[0] for s in starts]), stage=np.array([s[1] for s in starts]),
             offset=np.array([s[2] for s in starts]), qpos=np.array([s[3] for s in starts]),
             qvel=np.array([s[4] for s in starts]))
    print(f"wrote {len(starts)} starts ({len(recorded)} falls, {count} drops) to {OUT}")


def write_course(falls: list[Path]) -> None:
    """CatastrophicFall's course starts (``COURSE_OUT``, ``climb_starts.course_falls``): each fall
    handed to a get-up (``collect``), with where it lay, as recorded."""
    env = pad_env()
    n = len(env._robot_qpos_adr)
    kept = []
    for path in falls:
        data = np.load(path)
        kept += [(f"{path.stem}:{row['episode']}", row, state)
                 for state, row in zip(data["states"], json.loads(str(data["rows"]))) if "waypoint" in row]
    if not kept:
        raise SystemExit("no falls with a place on the course: record them with --collect on a task with a get-up")
    np.savez(COURSE_OUT, source=np.array([source for source, _, _ in kept]),
             skill=np.array([row["skill"] for _, row, _ in kept]),
             level=np.array([row["level"] for _, row, _ in kept]),
             waypoint=np.array([row["waypoint"] for _, row, _ in kept]),
             offset=np.array([row["offset"] for _, row, _ in kept]),
             qpos=np.array([np.concatenate([state[3:7], state[7:7 + n]]) for _, _, state in kept]),
             qvel=np.array([state[7 + n:] for _, _, state in kept]))
    print("course falls by module:", dict(Counter(row["skill"] for _, row, _ in kept).most_common()))
    print(f"wrote {len(kept)} course falls to {COURSE_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", nargs=3, metavar=("TASK", "CHECKPOINT", "OUT"), help="record a policy's falls")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--skills", nargs="+", default=None, help="with --collect: courses of these modules only")
    parser.add_argument("--falls", nargs="+", type=Path, default=[], help="recorded falls to write starts from")
    parser.add_argument("--drops", type=int, default=None, help="limp drops to add (half the falls by default)")
    parser.add_argument("--course-falls", nargs="+", type=Path, default=[],
                        help="recorded falls to write CatastrophicFall's course starts from (those with a place)")
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()
    if args.collect:
        task, checkpoint, out = args.collect
        collect(task, checkpoint, Path(out), args.episodes, args.seed, args.skills)
    if args.falls or args.drops:
        write(args.falls, args.drops, args.seed)
    if args.course_falls:
        write_course(args.course_falls)


if __name__ == "__main__":
    main()
