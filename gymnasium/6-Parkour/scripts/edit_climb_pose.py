"""Hand-edit a Climb stage pose (``climb_starts.CLIMB_STAGES``) in MuJoCo's viewer.

``export`` writes the Climb scene (one ledge) with the stage's pose as keyframe 0 and prints the
viewer command; ``import`` reads the viewer's copied keyframe and prints the pose as a ``_stage``
entry to paste into ``climb_starts.py``, with how far it drifts held rigid and the torque it needs.

    python scripts/edit_climb_pose.py export jump --rise 1.0
    python -m mujoco.viewer --mjcf=<printed path>
    #   Space to pause, Simulation > Key 0 > Load key, edit, then Copy pose (Copy state)
    pbpaste | python scripts/edit_climb_pose.py import jump --rise 1.0
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_parkour.climb_starts import CLIMB_STAGES, RECORDING_POSES, ClimbState, stage_pose  # noqa: E402
from g1_parkour.terrain.actors import LedgeActor  # noqa: E402
from make_climb_keyframes import hold_drift, hold_load, ledge_env  # noqa: E402
from make_climb_motions import place  # noqa: E402


def export(stage: str, rise: float) -> None:
    env = ledge_env(rise)
    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    place(env, ledge, stage_pose(stage, rise))
    scene = next(env.build_dir.glob("scene_*.xml"))
    numbers = lambda values: " ".join(f"{v:.6f}" for v in values)
    key = (f'  <keyframe>\n    <key name="{stage}" qpos="{numbers(env.data.qpos)}" qvel="{numbers(env.data.qvel)}"/>\n'
           "  </keyframe>\n</mujoco>")
    out = scene.with_name(f"edit_{stage}_{rise}.xml")  # beside the scene, so its relative paths still resolve
    out.write_text(scene.read_text().rstrip().removesuffix("</mujoco>") + key + "\n")
    env.close()
    print(f"python -m mujoco.viewer --mjcf={out}")


def import_(stage: str, rise: float, text: str, keep_velocity: bool) -> None:
    values = lambda name: np.array(re.search(rf'{name}=["\']([^"\']+)["\']', text).group(1).split(), dtype=float)
    env = ledge_env(rise)
    qpos = values("qpos")
    if len(qpos) != env.model.nq:
        sys.exit(f"qpos has {len(qpos)} values, the scene {env.model.nq}: export and import with the same --rise")
    qvel = values("qvel") if keep_velocity and "qvel=" in text else np.zeros(env.model.nv)
    ledge = next(a for a in env._actors if isinstance(a, LedgeActor))
    state = ClimbState(
        rise=stage_pose(stage, rise).rise,
        offset=qpos[0:3] - (ledge.riser_x, ledge.y, ledge.top_z),
        qpos=np.concatenate([qpos[3:7], qpos[env._robot_qpos_adr]]),
        qvel=np.concatenate([qvel[0:6], qvel[env._robot_dof_adr]]),
        event="stage",
    )
    place(env, ledge, state)
    hardest = sorted(hold_load(env).items(), key=lambda kv: -kv[1])[:3]
    print(f"# {stage} at {rise} m: drifts {hold_drift(env)['drift']:.3f} m in 1 s held rigid, needs "
          + ", ".join(f"{joint} {share:.0%}" for joint, share in hardest) + " of the joints' torque")
    fmt = lambda v: "(" + ", ".join(f"{x:.4f}" for x in v) + ")"
    extra = (f", rise={state.rise}" if state.rise is not None else "") + (f", qvel={fmt(state.qvel)}" if keep_velocity else "")
    print(f"        _stage({fmt(state.offset)},\n            {fmt(state.qpos)}{extra}),")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("export", "import"))
    parser.add_argument("stage", choices=[*CLIMB_STAGES, *RECORDING_POSES])
    parser.add_argument("--rise", type=float, default=1.0, help="ledge height, m")
    parser.add_argument("--keep-velocity", action="store_true",
                        help="import the keyframe's qvel too (a pose in motion, as run's); else at rest")
    args = parser.parse_args()
    if args.action == "export":
        export(args.stage, args.rise)
    else:
        import_(args.stage, args.rise, sys.stdin.read(), args.keep_velocity)


if __name__ == "__main__":
    main()
