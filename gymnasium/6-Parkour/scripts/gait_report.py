"""How a checkpoint runs: its gait on the Run task's flat runs at fixed speed commands, noise-free.

Per speed: the speed it ran, steps a minute, metres covered a step (speed / step rate), the feet's
gap along the run at each touchdown (what ``feet_step_ahead`` scores), the share of time in the air and the
arms' and legs' closeness to the stride's poses (0-1), all as the env counts them for training's
``gait/*`` (``ParkourEnv._stride_step``); and from the joints, the thighs' swing relative to the
torso (hip pitch, flexion negative), the hands' fore-aft swing, how far the arms swing with the
legs (correlation of the hands' fore-aft gap with the feet's, contralateral; 1 is a textbook arm
swing) and the torso's forward lean.

    python scripts/gait_report.py models/procedural_0.0.28/final.zip --speeds 3 4 5 6
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from g1_parkour import mdp, tasks  # noqa: E402
from play import load_obs_normalizer, load_policy  # noqa: E402

GAIT_KEYS = ("cadence", "step_length", "flight_share", "arm_pose", "leg_pose")


def run_speed(checkpoint: str, speed: float, episodes: int, start_pose: str | None,
              full_range: bool = False) -> dict[str, float]:
    cfg = tasks.TASKS["Run"]()
    cfg.terrain.curriculum = False
    cfg.skill_speed_fixed = {**cfg.skill_speed_fixed, "run": speed}
    cfg.skill_speed_slow_share, cfg.speed_jitter = 0.0, 0.0
    cfg.events = replace(cfg.events, start_pose_share=0.0)
    env = gym.make("Run", cfg=cfg)
    policy = load_policy(checkpoint, "PPO", env, trained_range=not full_range)
    normalize = load_obs_normalizer(checkpoint, env)
    u = env.unwrapped
    hips = [u.model.joint(f"{side}_hip_y").qposadr[0] for side in ("left", "right")]
    hands = [u.model.geom(f"{side}_hand").id for side in ("left", "right")]
    feet = list(u._foot_body_ids)
    gait, speeds, hip, hand_x, foot_x, lean, falls = {k: [] for k in GAIT_KEYS}, [], [], [], [], [], 0
    for episode in range(episodes):
        obs, info = env.reset(seed=1000 + episode, options={"start_pose": start_pose} if start_pose else None)
        while True:
            action, _ = policy.predict(normalize(obs), deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if u._module_skill() == "run" and u.command_speed >= 0.85 * speed:
                frame = mdp.quat_to_mat(u.root_quat)
                local = lambda p: float((frame.T @ (p - u.root_pos))[0])  # noqa: E731
                speeds.append(float(u.data.qvel[0]))
                hip.extend(u.data.qpos[hips])
                hand_x.append([local(u.data.geom_xpos[g]) for g in hands])
                foot_x.append([local(u.data.xpos[b]) for b in feet])
                lean.append(u._lean(u.root_quat))
            if terminated or truncated:
                falls += info["termination"] in ("bad_height", "bad_orientation", "fell_off_course")
                for key in GAIT_KEYS:
                    if f"gait_{key}" in info:
                        gait[key].append(info[f"gait_{key}"])
                break
    env.close()
    hand_x, foot_x = np.array(hand_x), np.array(foot_x)
    arms, legs = hand_x[:, 0] - hand_x[:, 1], foot_x[:, 1] - foot_x[:, 0]  # left hand forward with the right foot
    return {
        "speed": speed, "ran": float(np.mean(speeds)), "falls": falls, "episodes": episodes,
        **{key: float(np.mean(values)) if values else float("nan") for key, values in gait.items()},
        "hip_flex": float(np.degrees(np.percentile(hip, 2))), "hip_ext": float(np.degrees(np.percentile(hip, 98))),
        "hand_swing": float(np.mean([np.percentile(hand_x[:, i], 95) - np.percentile(hand_x[:, i], 5) for i in (0, 1)])),
        "arm_leg": float(np.corrcoef(arms, legs)[0, 1]) if arms.std() > 1e-6 else 0.0,
        "lean": float(np.degrees(np.mean(lean))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--speeds", type=float, nargs="+", default=[3.0, 4.0, 5.0, 6.0], help="run speed commands, m/s")
    parser.add_argument("--episodes", type=int, default=4, help="episodes per speed (two 6-20 m runs each)")
    parser.add_argument("--start-pose", default=None, help="start each episode in this pose (run_contact: in stride)")
    parser.add_argument("--full-range", action="store_true",
                        help="a checkpoint trained at a narrower action scale gets the task's full reach "
                             "(by default it runs as trained: checkpoints.trained_action_range)")
    args = parser.parse_args()
    print(f"{'asked':>5s} {'ran':>5s} {'falls':>5s} {'steps/min':>9s} {'m/step':>6s} {'feet m':>6s} {'flight':>6s} {'arms':>5s} {'legs':>5s} "
          f"{'hip flex..ext':>13s} {'hand cm':>7s} {'arm-leg':>7s} {'lean':>5s}")
    for speed in args.speeds:
        r = run_speed(args.checkpoint, speed, args.episodes, args.start_pose, args.full_range)
        print(f"{r['speed']:5.1f} {r['ran']:5.2f} {r['falls']:2d}/{r['episodes']:<2d} {r['cadence']:9.0f} {60 * r['ran'] / r['cadence']:6.2f} {r['step_length']:6.2f} "
              f"{r['flight_share']:6.2f} {r['arm_pose']:5.2f} {r['leg_pose']:5.2f} {r['hip_flex']:6.0f}..{r['hip_ext']:<5.0f} "
              f"{100 * r['hand_swing']:7.0f} {r['arm_leg']:7.2f} {r['lean']:5.1f}", flush=True)


if __name__ == "__main__":
    main()
