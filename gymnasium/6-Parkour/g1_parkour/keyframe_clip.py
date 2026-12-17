"""Kinematic reference clips through a stage set's poses, for imitation (DeepMimic, Peng et al. 2018:
start along the reference, pay for tracking it). The recovery roll (2026-12-09, the user): no run
from recovery_roll_0.0.2 to 0.0.9 got the head over, and open-loop holds of the roll's poses from
the shoulder and the reach stall head-down at a turn of ~3.1 rad. ``StageSet.clip`` names the poses
a clip runs through; ``keyframe_clip`` times and interpolates them into states one control step
apart, which ``ParkourEnv`` starts from (``EventCfg.stage_motion_share``) and tracks
(``RewardCfg.motion_tracking`` and ``motion_tracking_root``).

The head angle (``head_angle``) is the trunk's up axis's angle in the course's vertical plane
(x, z), forward from upright; ``RollActor`` counts a roll by it too (``head_turn_rate``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import mujoco
import numpy as np

from .climb_starts import ClimbState

SIDEWAYS_PLANE = 0.25
"""Squared length of the up axis's projection on the course's vertical plane under which its angle
there is undefined (within 60 deg of sideways): ``head_turn_rate`` is 0."""


def head_angle(rot: np.ndarray) -> float:
    """The trunk's up axis's angle in the course's vertical plane, forward from upright: 0 standing,
    pi/2 face down head first, +-pi head down. ``rot`` the trunk's rotation matrix (9 or 3x3)."""
    rot = np.asarray(rot).reshape(9)
    return float(np.arctan2(rot[2], rot[8]))


def head_turn_rate(rot: np.ndarray, omega: np.ndarray) -> float:
    """rad/s ``head_angle`` changes with the trunk turning at world rate ``omega``: about the
    course's lateral axis as it moves the head over, not a twist about the trunk's own length; 0
    while the up axis points within 60 deg of sideways (``SIDEWAYS_PLANE``), where the angle is
    undefined: a log roll lying across the course, or a cartwheel, turns the head over nothing."""
    up_x, up_y, up_z = np.asarray(rot).reshape(3, 3)[:, 2]
    plane = up_x * up_x + up_z * up_z
    if plane < SIDEWAYS_PLANE:
        return 0.0
    return float(omega[1] - up_y * (omega[0] * up_x + omega[2] * up_z) / plane)


def _matrix(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def _pitch(theta: float) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 1.0, 0.0]), theta)
    return quat


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def slerp(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The rotation ``share`` of the way from quaternion ``a`` to ``b``, the short way round."""
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        quat = a + share * (b - a)
        return quat / np.linalg.norm(quat)
    angle = np.arccos(dot)
    return (np.sin((1.0 - share) * angle) * a + np.sin(share * angle) * b) / np.sin(angle)


def quat_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Radians of rotation between unit quaternions ``a`` and ``b``."""
    return float(2.0 * np.arccos(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0)))


def _hermite(p0, p1, v0, v1, duration: float, share: float):
    s2, s3 = share * share, share * share * share
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + share) * duration * v0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * duration * v1)


def _carried(step: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> float:
    """Seconds the mean of root velocities ``v0`` and ``v1`` takes to carry the root across ``step``
    (its least-squares fit), 0 unless both move: exactly a flight's time between two states on its
    arc, whose velocity changes at a constant rate (gravity's) so its mean carries it."""
    if not (np.any(v0) and np.any(v1)):
        return 0.0
    mean = 0.5 * (np.asarray(v0, float) + np.asarray(v1, float))
    return max(0.0, float(np.dot(step, mean) / np.dot(mean, mean)))


FORWARD_UNWRAP = (-np.pi / 2, 3 * np.pi / 2)
"""The window a head turn between consecutive keyframes is unwrapped into: forward up to 3pi/2, back
up to pi/2. The roll's back -> sit turns 3.03 rad forward, which the nearest turn (-3.25) gets
wrong by 0.11 rad; its rise from the sit to standing turns back 1.1."""


def keyframe_clip(keys: Sequence[tuple[str, ClimbState]], dt: float, min_speed: float = 1.0,
                  min_turn_rate: float = 3.0) -> list[tuple[str, ClimbState]]:
    """States ``dt`` s apart through the poses ``keys`` (stage, pose), each tagged with the stage
    whose pose it leaves from (the last pose's own state tagged with its stage).

    Timing: each step between poses takes the longest of its root's travel at the poses' mean own
    speed (``qvel``'s root, at least ``min_speed`` m/s), its head turn (``head_angle``) at their
    mean own turn rate (at least ``min_turn_rate`` rad/s; a roll's ~1 turn in 1.5 s), and, between
    two moving poses, the time their mean velocity carries the root across (``_carried``): a
    flight's own time from the take-off to the drop, whose root then follows its arc exactly.
    The root's position and head angle follow cubic Hermite curves through the poses at their own
    velocities where a pose has them, else the neighbours' (Catmull-Rom); the rest of its turn (yaw,
    sideways tilt) slerps; the joints run straight. Velocities are the clip's own finite
    differences, so a start along it moves as it does; each state carries its head angle unwrapped
    along the clip (``ClimbState.turn``)."""
    stages = [stage for stage, _ in keys]
    poses = [pose for _, pose in keys]
    quats = [np.asarray(pose.qpos[:4], float) / np.linalg.norm(pose.qpos[:4]) for pose in poses]
    mats = [_matrix(quat) for quat in quats]
    positions = np.array([pose.offset for pose in poses], float)
    thetas = [head_angle(mats[0])]
    low, high = FORWARD_UNWRAP
    for mat in mats[1:]:
        thetas.append(thetas[-1] + (head_angle(mat) - thetas[-1] - low) % (2 * np.pi) + low)
    thetas = np.array(thetas)
    assert np.all((np.diff(thetas) >= low) & (np.diff(thetas) < high))
    residuals = [_mul(_pitch(-theta), quat) for theta, quat in zip(thetas, quats)]  # quat = pitch(theta) * residual
    own_speed = [float(np.linalg.norm(pose.qvel[:3])) for pose in poses]
    own_rate = [abs(head_turn_rate(mat, mat @ pose.qvel[3:6])) if np.any(pose.qvel[3:6]) else 0.0
                for mat, pose in zip(mats, poses)]
    durations = np.array([
        max(float(np.linalg.norm(positions[k + 1] - positions[k])) / max(0.5 * (own_speed[k] + own_speed[k + 1]), min_speed),
            abs(thetas[k + 1] - thetas[k]) / max(0.5 * (own_rate[k] + own_rate[k + 1]), min_turn_rate),
            _carried(positions[k + 1] - positions[k], poses[k].qvel[:3], poses[k + 1].qvel[:3]))
        for k in range(len(poses) - 1)])
    times = np.concatenate([[0.0], np.cumsum(durations)])

    def slope(values: np.ndarray, k: int) -> np.ndarray:  # Catmull-Rom; one-sided at the ends
        before, after = max(k - 1, 0), min(k + 1, len(values) - 1)
        return (values[after] - values[before]) / (times[after] - times[before])

    velocities = [pose.qvel[:3].astype(float) if np.any(pose.qvel[:3]) else slope(positions, k) for k, pose in enumerate(poses)]
    turn_rates = [head_turn_rate(mat, mat @ pose.qvel[3:6]) if np.any(pose.qvel[3:6]) else float(slope(thetas, k))
                  for k, (mat, pose) in enumerate(zip(mats, poses))]

    frames = []  # (stage, position, quaternion, joints, head angle unwrapped)
    for k in range(len(poses) - 1):
        count = max(1, int(round(durations[k] / dt)))
        for i in range(count):
            share = i / count
            position = _hermite(positions[k], positions[k + 1], velocities[k], velocities[k + 1], durations[k], share)
            theta = _hermite(thetas[k], thetas[k + 1], turn_rates[k], turn_rates[k + 1], durations[k], share)
            quat = _mul(_pitch(theta), slerp(residuals[k], residuals[k + 1], share))
            joints = poses[k].qpos[4:] + share * (poses[k + 1].qpos[4:] - poses[k].qpos[4:])
            frames.append((stages[k], position, quat, joints, float(theta)))
    frames.append((stages[-1], positions[-1], quats[-1], np.asarray(poses[-1].qpos[4:], float), float(thetas[-1])))

    clip = []
    for i, (stage, position, quat, joints, theta) in enumerate(frames):
        j = min(i + 1, len(frames) - 1)
        i0 = j - 1 if j == i else i  # the last frame moves as the one before it
        _, p0, q0, a0, _ = frames[i0]
        _, p1, q1, a1, _ = frames[i0 + 1]
        omega = np.zeros(3)
        mujoco.mju_subQuat(omega, q1, q0)  # q0's frame, as a free root's rate is
        qvel = np.concatenate([(p1 - p0) / dt, omega / dt, (a1 - a0) / dt])
        clip.append((stage, replace(poses[0], offset=np.asarray(position, float), qpos=np.concatenate([quat, joints]),
                                    qvel=qvel, event="clip", step=i, turn=theta)))
    return clip
