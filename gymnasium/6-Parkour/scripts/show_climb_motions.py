"""Check the Climb task's moving stage starts (``climb_motions.CLIMB_MOTIONS``) before training on them.

Each push recorded by scripts/make_climb_motions.py is shown state by state (one every 60 ms of
the push), on a ledge of the height it was made for, with a line per state:

- how far the climb points are from the stage pose the push leaves and from the one it makes
  for (the next; the pose score's measure, ``stage_pose``), against
  that pose's reach: a push that works closes on it and its last state is inside the reach;
- the root's speed and its height over the top: a start from it begins moving like this;
- whether a hand or forearm is on the top (within 1 cm, as the still poses' test takes it),
  where every pose from press up has one;
- the deepest contact and what touches the terrain: a state sunk into the ledge or the floor is
  kicked out when a climb starts from it.

A push ends with OK when its last state, a hand on the top (but for a gather on the floor,
``GROUNDED``), is close enough to the next pose
(``make_climb_motions.close_enough``) and closer to it than the still pose is.

    python scripts/show_climb_motions.py                          # the checks for every push
    python scripts/show_climb_motions.py --stage press --viewer   # step through press's pushes, in one window
    python scripts/show_climb_motions.py --out /tmp/motions       # a filmstrip and a GIF per push
    python scripts/show_climb_motions.py --poses /tmp/poses       # a picture per still stage pose, in climb order

To see a policy start from them: ``play.py Climb --checkpoint ... --climb-stage press --motion-start``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_parkour.climb_motions import CLIMB_MOTIONS  # noqa: E402
from g1_parkour.climb_starts import CLIMB_ENTRIES, CLIMB_ORDER, CLIMB_STAGES, OVER_PIT, stage_pose  # noqa: E402
from g1_parkour.env import ParkourEnv  # noqa: E402
from g1_parkour.terrain.actors import LedgeActor  # noqa: E402
from make_climb_keyframes import ledge_env, snapshot  # noqa: E402
from make_climb_motions import GROUNDED, close_enough, move_target, place  # noqa: E402


def hand_gap(env: ParkourEnv) -> float:
    """Metres from the nearest hand or forearm to the ledge's top (0 touching, up to 0.1)."""
    m = env.model
    top = next(g for g in range(m.ngeom) if m.geom(g).name.startswith("ledge_") and not m.geom(g).name.startswith("ledge_run"))
    return max(0.0, min(mujoco.mj_geomDistance(m, env.data, g, top, 0.1, None) for g in env._arm_geom_ids))


def touching(env: ParkourEnv) -> tuple[float, list[str]]:
    """(the deepest contact's depth, m, negative when sunk; the robot's geoms touching terrain)."""
    m, d = env.model, env.data
    depth, names = 0.0, set()
    for contact in d.contact[: d.ncon]:
        for geom, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
            if m.body_rootid[m.geom_bodyid[geom]] == env._root_body_id and m.geom_group[other] == 1:
                depth = min(depth, contact.dist)
                names.add(m.geom(geom).name)
    return depth, sorted(names)


def watch(viewer, env: ParkourEnv, origin: np.ndarray):
    """The one viewer window, showing ``env``'s model and data from now on, looking at the ledge
    ``origin`` the first time (after that, wherever it was turned): each ledge height compiles its
    own model, and a window per push, each closed with GLFW torn down, went dark by the third."""
    if viewer is None:
        from gymnasium.envs.mujoco.mujoco_rendering import WindowViewer

        viewer = WindowViewer(env.model, env.data, width=1280, height=800)
        viewer._hide_menu = True
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.6, -10.0, 90.0
    else:  # the same window, its scene and drawing context rebuilt for this model
        viewer.make_context_current()
        viewer.con.free()
        viewer.model, viewer.data = env.model, env.data
        viewer.scn = mujoco.MjvScene(env.model, 1000)
        viewer.con = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        viewer._set_mujoco_buffer()
    viewer.cam.lookat[:] = origin + (0.1, 0.0, 0.1)
    return viewer


def save_pose_picture(env: ParkourEnv, ledge: LedgeActor, path: Path) -> None:
    import imageio.v2 as imageio

    com = env.data.subtree_com[env._root_body_id]
    origin = np.array([ledge.riser_x, ledge.y, com[2] - 0.1])  # snapshot looks 0.1 m above it
    imageio.imwrite(path, np.hstack([snapshot(env, origin, azimuth) for azimuth in (90.0, 45.0)]))


def render_poses(out: Path, height: float) -> None:
    """A picture of each still stage pose on a ``height`` m ledge, from the side and from the
    run-in at 45 deg (the ledge hid the robot three-quarters on from past it), centred on the
    robot's centre of mass, so a hang's feet are in it, in the order a climb passes them
    (``CLIMB_ORDER``): ``01_crouch.png`` on; a side entry (``CLIMB_ENTRIES``) as
    ``<stage>_into_<the stage it goes on to>.png``. A line per pose gives its
    distance to the next pose (the pose score's measure) against that pose's reach, and whether a
    push into it is recorded (``CLIMB_MOTIONS``) for this height."""
    out.mkdir(parents=True, exist_ok=True)
    env = ledge_env(height, render=True)
    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    gaps, reach = env._pose_reach(ledge)
    print(f"stage poses on a {height:.2f} m ledge, in climb order")
    print("  file                     to next   next's reach  push recorded")
    for i, stage in enumerate(CLIMB_ORDER):
        pose = stage_pose(stage, height)
        name = f"{i + 1:02d}_{stage}.png"
        place(env, ledge, pose)
        save_pose_picture(env, ledge, out / name)
        if i + 1 < len(CLIMB_ORDER):
            recorded = any(s.rise == pose.rise for s in CLIMB_MOTIONS.get(stage, ()))
            print(f"  {name:22s}  {gaps[i]:7.3f}  {reach[i + 1]:12.3f}  {'yes' if recorded else 'no':>13s}")
        else:
            print(f"  {name:22s}  (last)")
    for stage, joins in CLIMB_ENTRIES.items():
        ledge.open_pit(env, stage in OVER_PIT)
        name = f"{stage}_into_{joins}.png"
        place(env, ledge, stage_pose(stage, height))
        save_pose_picture(env, ledge, out / name)
        print(f"  {name}: off the line, goes on to {joins}")
    ledge.open_pit(env, False)
    env.close()
    print(f"pictures in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=list(CLIMB_MOTIONS), default=None, help="only this stage's pushes")
    parser.add_argument("--viewer", action="store_true", help="step through the pushes in the MuJoCo viewer")
    parser.add_argument("--hold", type=float, default=0.4, help="seconds each state shows in the viewer")
    parser.add_argument("--out", type=Path, default=None, help="directory for a filmstrip (PNG) and a GIF per push")
    parser.add_argument("--poses", type=Path, default=None,
                        help="directory for a picture of each still stage pose, numbered in climb order, then stop")
    parser.add_argument("--height", type=float, default=0.75,
                        help="ledge height for --poses, m (0.75: the ledge's lowest level, where Climb trains now)")
    args = parser.parse_args()
    if args.poses is not None:
        render_poses(args.poses, args.height)
        return
    if not CLIMB_MOTIONS:
        sys.exit("climb_motions.py has no pushes: run scripts/make_climb_motions.py first")
    stages = [args.stage] if args.stage else [s for s in reversed(CLIMB_STAGES) if s in CLIMB_MOTIONS]
    viewer = None
    for stage in stages:
        j = move_target(stage)
        rises = sorted({s.rise for s in CLIMB_MOTIONS[stage]}, key=lambda r: -1 if r is None else r)
        for rise in rises:
            states = [s for s in CLIMB_MOTIONS[stage] if s.rise == rise]
            height = 1.0 if rise is None else rise
            env = ledge_env(height, render=args.out is not None)
            env.reset(seed=0, options={"climb_stage": stage})  # its climb's path, and a hang's pit
            ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
            path = env._pose_order
            origin = np.array([ledge.riser_x, ledge.y, ledge.top_z])
            if args.viewer:
                viewer = watch(viewer, env, origin)
            reach = env._pose_reach(ledge)[1][j]
            place(env, ledge, stage_pose(stage, height))
            still = env._pose_distances(ledge)[j]
            print(f"\n{stage} -> {path[j]} on a {height:.2f} m ledge: {len(states)} states, "
                  f"the still pose {still:.3f} m from {path[j]} (reach {reach:.3f})")
            print("  state  from %-8s  to %-8s  speed m/s  root over top  hand on top  deepest  touching"
                  % (stage, path[j]))
            frames = []
            for i, state in enumerate(states):
                place(env, ledge, state)
                distances = env._pose_distances(ledge)
                depth, names = touching(env)
                hand = hand_gap(env) < 0.01
                print(f"  {i:5d}  {distances[path.index(stage)]:13.3f}  {distances[j]:11.3f}  {np.linalg.norm(state.qvel[:3]):9.2f}"
                      f"  {state.offset[2]:+13.2f}  {'yes' if hand else 'NO':>11s}  {depth:+7.3f}  {', '.join(names)}")
                if args.out is not None:
                    frames.append(snapshot(env, origin))
                if args.viewer:
                    until = time.perf_counter() + args.hold
                    while time.perf_counter() < until:
                        if glfw.window_should_close(viewer.window):  # closed by hand: done
                            viewer.close()
                            return
                        viewer.make_context_current()  # a snapshot (--out) may have taken it
                        viewer.render()
                        time.sleep(1 / 30)
            place(env, ledge, states[-1])
            last = env._pose_distances(ledge)[j]
            ok = close_enough(last, reach, stage) and last < still and (stage in GROUNDED or hand_gap(env) < 0.01)
            print(f"  {'OK' if ok else 'CHECK'}: ends {last:.3f} m from {path[j]} (reach {reach:.3f}), "
                  f"{still - last:+.3f} m closer than the still pose")
            if args.out is not None:
                import imageio.v2 as imageio

                args.out.mkdir(parents=True, exist_ok=True)
                name = f"{stage}_{height:.2f}"
                imageio.imwrite(args.out / f"{name}.png", np.hstack(frames))
                imageio.mimsave(args.out / f"{name}.gif", frames, duration=0.15, loop=0)
            env.close()
    if viewer is not None:
        viewer.close()
    if args.out is not None:
        print(f"\nfilmstrips and GIFs in {args.out}")


if __name__ == "__main__":
    main()
