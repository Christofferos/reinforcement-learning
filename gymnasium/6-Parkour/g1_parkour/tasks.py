"""Task registry.

Importing this module registers every task with Gymnasium, e.g.::

    import gymnasium as gym
    import g1_parkour.tasks  # noqa: F401
    env = gym.make("Parkour-Procedural-v0")
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Callable

from gymnasium.envs.registration import register, registry

from .env_cfg import ParkourEnvCfg, TerrainCfg
from .mdp import EventCfg, ObservationCfg, RewardCfg, TerminationCfg
from .terrain.parkour import DEFAULT_SKILLS

ENTRY_POINT = "g1_parkour.env:ParkourEnv"

SPRINT_SKILLS = ("run", "lateral_shift", "gap", "ramp", "wind_turbine", "stepping_stones")
"""Procedural's fast, open modules: they judge the pace and get the most practice."""


# --------------------------------------------------------------------------------------
# Base configs
# --------------------------------------------------------------------------------------

# Reward weights shared by every stage. One reward scale from Flat to Procedural keeps the
# VecNormalize return statistics and the value function restored by --resume valid when a
# run moves to the next stage, and keeps the gait terms worth as much there as on Flat.
LOCOMOTION_REWARDS = dict(
    # clip_progress 4 -> 6 m/s for the speed curriculum (from procedural_0.0.9): progress pays the
    # speed toward the waypoint up to the command, so it must not cap a 5 m/s sprint. Over a fixed
    # distance it totals the same at any speed, so a larger weight would not reward speed.
    progress=1.0, progress_per_second=True, clip_progress=6.0,
    waypoint_bonus=20.0, goal_bonus=200.0, fall_penalty=-30.0,
    # Per stride from the step terms: the flat_0.0.9 gallop (one foot leads 0.56 m, the other
    # catches up 0.19 m behind it) nets -13.2, the flat_0.0.10 skip (0.30 m lead, -0.02 m
    # catch-up) -1.7, an even 0.3 m walk +10 and an even 0.15 m shuffle +5. The 0.3 m margin
    # keeps paying for longer steps, which faster commands need.
    feet_air_time=2.0, feet_step_ahead=5.0, feet_step_ahead_margin=0.3,
    # A run's gait (from procedural_0.0.9): flight phases count as air time from a 2 m/s
    # command, and the step-ahead saturation grows to 0.15 s of the command (0.75 m at 5 m/s).
    feet_air_time_flight_speed=2.0, feet_step_ahead_margin_time=0.15,
    feet_step_symmetry=-10.0, feet_slide=-0.1,
    # rough_0.0.1 at d=0.5 had ~9 stumble steps per episode, and 8 of 19 falls came within 1 s
    # of one; never on flat ground. A trip of a few steps costs a few points against the -30 fall.
    feet_stumble=-1.0,
    # rough_0.0.2 at d=1 stood a foot within 5 cm of a block-top edge on ~25 foot-steps per
    # episode (never on hills alone), and 4 of 22 falls followed one within 1 s: about -13 per
    # episode, in line with the stumble penalty. On a Procedural beam it keeps feet off the sides.
    feet_edge=-0.5,
    # Swing-foot lift with a hurdle, climb, stair or block ahead (0 on flat ground): at most 0.5
    # per step and foot, about a sixth of a good walk's ~3 per step, and only near an obstacle.
    feet_clearance=0.5,
    # Standing upright (1.53 m head top) under a d=1 tunnel roof (1.25 m) is 0.33 m over (0.28 m
    # too tall plus the 5 cm margin), -1.98 per step while the upward rays see it, from 0.4 m
    # before the roof: still under the ~3 per step a good walk earns. Under
    # the roof the robot's top can be no higher than the roof, so scraping along it is charged by
    # contact instead: -1 a step, about a third of what a good walk earns, so ducking pays well
    # and stopping short of a tunnel never does. procedural_0.0.5 scraped every d = 0.9 roof at
    # -3 and no contact charge (about -7 per episode of a ~3600 return). Zero without a ceiling.
    ceiling_clearance=-6.0, ceiling_contact=-1.0,
    # Facing the waypoint: walking 33 deg sideways at 0.58 m/s costs ~0.17 per step.
    heading=0.3, lateral_velocity=-0.2,
    # Per-step budget at a good 1 m/s walk: progress ~1, tracking ~1, gait ~0.5, posture ~0.8,
    # so no single term dominates the return. Procedural used to pay alive 0.05 and charge
    # action_rate and angular_velocity -0.01, which changed the return scale a resumed value
    # function expects.
    velocity_tracking_sigma=0.5, base_height=0.5, alive=0.15, upright=0.1,
    # Speed (from procedural_0.0.9): the tracking kernel widens to 30% of the command (1.5 m/s at
    # 5 m/s), and each m/s short of the command costs 0.5 a step. procedural_0.0.8 ran 1.2-1.4
    # m/s whatever it was asked: at a fixed 0.5 m/s width a 1.1 m/s shortfall earned 1% of the
    # tracking term, so nothing paid for speeding up.
    # Shortfall 0.5 -> 1.0 (from procedural_0.0.10). Played at its levels and pace 2.9,
    # procedural_0.0.9 earned 2.2-2.8 a step on the slow modules, where commands are easily met
    # (tracking 1.0-1.2), but 1.1-1.5 on sprints run at half their command (tracking 0.06-0.14),
    # so the tracking it earned came from slow obstacles, not from speed. On a 9 m run asking
    # 2.9 m/s, going from 1.45 to 1.8 m/s now gains ~240 instead of ~125, and a full sprint
    # ~740 instead of ~440, against a fall's -30 plus the course it ends. Sprints still pay
    # 0.4-0.8 a step at its speeds, so stopping never beats running slowly.
    velocity_tracking_sigma_rel=0.3, speed_shortfall=1.0,
    # Posture and step-ups (from procedural_0.0.8): a crouched gait costs every step, -0.07 at
    # procedural_0.0.7's 10 cm below standing height (its knees at -83 deg left no bend for a
    # step-up), and the torso rising to standing height over a higher waypoint pays like progress
    # (~23 for a 0.35 m climb), where climbs failed after a foot was already on top.
    base_height_low=1.0, vertical_progress=1.0,
    ctrl_cost=-0.01, action_rate=-0.02, angular_velocity=-0.05,
)

# Keeps the height scan (flat => constant)
def flat_cfg() -> ParkourEnvCfg:
    return ParkourEnvCfg(
        terrain=TerrainCfg(
            kind="flat",
            difficulty=0.0,
            params={
                "course_length": 12.0, "waypoint_spacing": 3.0, "lateral_jitter": 1.25,
                "course_length_growth": 6.0, "lateral_jitter_growth": 1.25,
            },
            resample_every_n_resets=1,
            curriculum=True,
            difficulty_range=(0.0, 1.0),
        ),
        episode_length_s=40.0,
        command_speed_range=(0.5, 1.5),
        command_speed_difficulty_shift=1.0,
        zero_command_prob=0.0,
        observation=ObservationCfg(speed_command=True, overhead_scan=True),
        reward=RewardCfg(**LOCOMOTION_REWARDS, velocity_tracking=1.0),
        termination=TerminationCfg(
            bad_height_scale=0.75, recovery_grace_steps=20,
            stall_steps=500, stall_distance=0.15,
        ),
        events=EventCfg(
            reset_noise_scale=0.01, reset_yaw_range=0.25,
            # 0.12-0.25 m/s kicks at difficulty 0, ramping to 0.3-0.6 m/s (Procedural's level) at 1.
            push_robot=True, push_interval_steps=200, push_velocity=0.25,
            push_velocity_difficulty_shift=0.35,
        ),
        debug_scan_markers=True,
    )


def rough_cfg() -> ParkourEnvCfg:
    cfg = ParkourEnvCfg(
        terrain=TerrainCfg(
            kind="rough",
            difficulty=0.0,
            # 16 m at difficulty 0 to 25 m at 1; difficulty also raises hills, deepens pits,
            # shortens bumps and adds rubble along the route (see make_rough).
            params={"course_length": 16.0, "course_length_growth": 9.0, "course_width": 12.0},
            resample_every_n_resets=5,
            curriculum=True,
            difficulty_range=(0.0, 1.0),
        ),
        episode_length_s=60.0,
        command_speed_range=(1.0, 2.0),
        command_speed_difficulty_shift=0,
        zero_command_prob=0.0,
        observation=ObservationCfg(speed_command=True, overhead_scan=True),
        reward=RewardCfg(**LOCOMOTION_REWARDS, velocity_tracking=1.5),
        termination=TerminationCfg(
            bad_height_scale=0.75, recovery_grace_steps=20,
            stall_steps=500, stall_distance=0.15,
        ),
        events=EventCfg(
            reset_noise_scale=0.02, reset_yaw_range=0.25, 
            randomize_friction=True, randomize_mass=True, randomize_gear=True,
            push_robot=True, push_interval_steps=200, 
            push_velocity=0.25, push_velocity_difficulty_shift=0.5,
        ),
        debug_scan_markers=True,
    )
    return cfg


def parkour_cfg() -> ParkourEnvCfg:
    return ParkourEnvCfg(
        terrain=TerrainCfg(
            kind="parkour",
            difficulty=0.05,
            # 4 modules to 8 as the skills' mean level goes from 0 to 1. Each skill has its own
            # level, promoted at 85% of its last 20 modules passed and demoted under 60%
            # (TerrainCfg.per_skill_difficulty), every module built at its skill's level along
            # the whole course. One course level promoted on 80% of whole courses finished held
            # every skill back to the weakest: procedural_0.0.5 ran clean at d = 0.9 on ramps,
            # rubble and lateral shifts while hurdles stopped at 0.31 m. Before that, courses
            # ramped from 0.35 x the level at the start to the level at the end.
            # Extra practice where the last run failed (each weighted module ~16% of courses' modules,
            # the rest ~5%). procedural_0.0.2 at d=0.38/0.6 failed hurdles 100%/100%, climbs 36%/71%
            # and stepping stones 22%/55%, but beams 0% and gaps 6%/20%; procedural_0.0.1 had failed
            # beam, stones and gap at d=0, which 3x practice there fixed. Every skill stays in the mix.
            params={
                "num_modules": 4, "num_modules_growth": 4,
                # Sprint training (from procedural_0.0.10): the sprint skills at 3.0, the rest at
                # 0.5 to keep them up. procedural_0.0.9 (hurdle, beam, climb 3.0, run and lateral
                # shift 0.5) gave runs ~1.3% of modules and ran 1.37 m/s at a 2.9 m/s command;
                # its hurdles and climbs, still levelling up, took 28%. Wind turbines (mastered,
                # so a quarter of their weight) at 2.0; stepping stones (at level 0.73, 16% of
                # modules at 3.0) at 0.5 with the rest; tilt passages, rebuilt with low walls,
                # get their full 0.5 at level 0 (12% of modules at 1.0). Before 0.0.10: hurdle,
                # beam, climb 3.0; stones, gap, stairs up, tunnel 2.0; stairs down 1.5; run and
                # lateral shift 0.5; the modules introduced from procedural_0.0.7 0.3 (at 0.5 the
                # eight took 30% of procedural_0.0.6's modules); the rest 1.0 (ramp and rubble at
                # 0.5 slipped at d = 0.9 in procedural_0.0.4: ramp 16 -> 12, rubble 16 -> 13 of 16).
                "skill_weights": {
                    **{skill: 0.5 for skill in DEFAULT_SKILLS},
                    **{skill: 3.0 for skill in SPRINT_SKILLS},
                    "wind_turbine": 2.0, "stepping_stones": 0.5, "tilt_passage": 0.5,
                },
            },
            resample_every_n_resets=1,
            curriculum=True,
            difficulty_range=(0.0, 1.0),
            per_skill_difficulty=True,
            # A skill at level 1 gets a quarter of the modules it would at 0: procedural_0.0.6
            # ended with six skills at 0.97-1.0 still drawn at their full weights, while stepping
            # stones (0.38), hurdles (0.61) and stairs up (0.62) were the ones still climbing.
            skill_maintain_share=0.25,
            # Precise foot placement: procedural_0.0.6 passed d = 0.5 stones 83% deterministic but
            # 67% with its sampled noise (std 0.35), so their level sank 0.58 -> 0.38 against the
            # 60% demotion line while the noise-free policy did well even at d = 0.7.
            # Precise foot placement, at 0.6x the policy's noise: stones first (procedural_0.0.6
            # passed d = 0.5 stones 84% noise-free but 66% with its noise, so their level sank),
            # and from procedural_0.0.9 hurdles, climbs, stairs up and the crumbling bridge, once
            # the bounds loss had brought the actions back inside their range (0.0.8: 75% of means
            # outside -> 22%), where noise reaches them.
            skill_action_noise={**{skill: 0.6 for skill in (
                "hurdle", "climb", "stairs_up", "crumbling_bridge")},
                # 0.6 -> 0.8 from procedural_0.0.11, to find one step a stone at speed: 0.0.10 took
                # two on each. Full noise sank their level 0.58 -> 0.38 in procedural_0.0.6.
                "stepping_stones": 0.8,
                # More exploration where the robot should find a running gait (from 0.0.9).
                "run": 1.2, "lateral_shift": 1.2},
            # A fifth of modules at a random easier level and a tenth up to two steps above:
            # procedural_0.0.6 trained each skill only at its level and lost easy gaps (d = 0.5
            # 16 -> 12 of 16) while its d = 0.9 gaps went 5 -> 15, and saw no hurdle taller than
            # its level before a promotion.
            skill_review_share=0.2, skill_preview_share=0.1, skill_preview_range=0.1,
            # The levels are judged on noisy training attempts, which pass 16-28 points less
            # often than the noise-free policy (hurdle at 0.6: 97% vs 69%; climb at 0.7: 100% vs
            # 75%), so 85% / 60% held every skill a step or two below what it can do.
            skill_promote_rate=0.75, skill_demote_rate=0.5,
        ),
        episode_length_s=75.0,
        # The speed curriculum (from procedural_0.0.9): each waypoint asks for the pace times its
        # module's factor, the pace rising 0.1 m/s whenever a worker's last 20 episodes covered
        # 80% of the commanded speed, from 2.0 towards 5.0 m/s. Runs and open ground are fast;
        # water, stairs, hurdles and climbs slow, where speed would only trip the robot.
        # procedural_0.0.8 ran 1.2-1.4 m/s at any command and fell at every 4 m/s one.
        skill_speed_factor={
            "run": 1.0, "lateral_shift": 0.8, "gap": 0.75, "ramp": 0.7, "wind_turbine": 0.7,
            "crumbling_bridge": 0.65, "rubble": 0.6, "tunnel": 0.5, "beam": 0.5,
            "stepping_stones": 0.5, "seesaw": 0.5, "icy_slide": 0.5, "spinning_barrel": 0.45,
            "ball_balance": 0.4, "stairs_down": 0.4, "hurdle": 0.4, "stairs_up": 0.35,
            "sliding_elevator": 0.35, "water_tank": 0.3, "climb": 0.3, "tilt_passage": 0.3,
            # In training from procedural_0.0.11: a duck-walk through a 1.32 m duct, then standing up.
            "air_vent": 0.5,
        },
        # Caps, m/s: slow obstacles stay slow however high the pace climbs. Without them the slow
        # modules' small commands, easily met, carried the pace up (2.0 -> 2.1 in 0.3M steps while
        # the robot still ran 1.1 m/s) and would have asked 1.5 m/s of climbs at pace 5.
        skill_speed_cap={
            # Held where falls cost most and the levels are still climbing.
            "hurdle": 1.2, "climb": 0.8, "stairs_up": 1.0,
            # Raised from procedural_0.0.11 (the user's choice): at 0.0.10's levels and pace 3.65
            # these all asked their cap (0.6-1.5 m/s), so the cap, not the robot, set their speed.
            # The crumbling bridge's planks drop 0.5-1 s after a touch, so speed helps there.
            "crumbling_bridge": 3.0, "air_vent": 3.0, "spinning_barrel": 3.0, "ball_balance": 3.0,
            "sliding_elevator": 3.0, "tilt_passage": 1.5, "water_tank": 3.5,
            # Rising with the skill's level (from procedural_0.0.11), so a skill earns its speed:
            # promotion raises the cap, demotion lowers it. procedural_0.0.10 ran 2.85 m/s on runs
            # but crossed stones at 1.26 m/s against their 1.5 cap, two steps a stone.
            "stepping_stones": (1.2, 2.5), "beam": (1.2, 3.0), "tunnel": (1.2, 2.5),
            "seesaw": (1.0, 3.0),
            # Raised from procedural_0.0.14 (the user's choice): 0.0.13 reached its speed ceiling on
            # these (icy slide 4.41 of 4.5 m/s, stairs down 3.1 of 3.1, water tank 3.0 of 3.0).
            # With the 1.5 m/s headroom they may now reach 6.5, 5.0 and 5.0 m/s.
            "icy_slide": (1.2, 5.0), "stairs_down": (0.8, 3.5),
            # The height scan sees 1.4 m ahead, 0.4 s at 3.5 m/s.
            "gap": 3.5, "rubble": (2.0, 3.5),
        },
        # The ceiling 5.0 -> 7.0 from procedural_0.0.12: 0.0.11 reached pace 5.0 after 37M steps
        # and covered 77-80% of it from there on (runs at 3.65 m/s, p90 3.87), held by the ceiling.
        pace=2.0, pace_range=(1.0, 7.0),
        # Judged on the open, fast modules alone (from procedural_0.0.10): procedural_0.0.9's pace
        # rose 2.0 -> 2.9 on every module's covered share, carried by the slow ones, while its
        # runs stayed at 1.4 m/s.
        pace_skills=SPRINT_SKILLS,
        # Each capped skill's speed is its own curriculum (from procedural_0.0.12): it starts at
        # what the pace asked of it, at most its cap, and moves 0.25 m/s up once 75% of a window
        # of 20 attempts passed at speed (covering 75% of the command) and down below 50%, up to
        # 1.5 m/s over its cap. 0.0.11 at pace 5 asked its cap of ten of them and passed most at
        # full difficulty 74-95% of the time, so the caps, not the robot, set their speed. From
        # procedural_0.0.14 the uncapped sprints (run, lateral shift, ramp, wind turbine) have one
        # too, with no ceiling: 0.0.13's pace reached its 7.0 ceiling, holding them there.
        skill_speed_curriculum=True, skill_speed_headroom=1.5,
        # The speed profile (from procedural_0.0.10): commands ramp at 2 m/s² across waypoint
        # boundaries instead of jumping, slowing to a slower module's speed before it and speeding
        # up for a faster one over a module's run-out. A climb's 0.8 m/s used to jump to a run's
        # 2.9 m/s, charging a second of shortfall no robot could avoid, and a run asked 2.9 m/s
        # until 0.7 m (0.24 s) before a climb's riser. procedural_0.0.9 gained only 0.6 m/s in the
        # second after a command rise and lost 0.1 m/s after a drop, so 2 m/s² asks more of it
        # both ways (0 -> 3 m/s in 1.5 s, 3 -> 1 m/s in 2 m).
        speed_accel=2.0, speed_decel=2.0,
        # Start and finish pads and modules without a factor of their own ask the full pace
        # (until procedural_0.0.11: 0.6 of it).
        default_speed_factor=1.0,
        # A longer stride, widened a step per run: hip pitch and knee targets reach 1.15x and 1.2x
        # further from procedural_0.0.10, 1.22x and 1.3x from 0.0.11. Each step was chosen by
        # playing the last run at its levels and pace: 0.0.9 passed 16% of courses at 1x, 25% at
        # 1.15 / 1.2 and 0% at 1.3 / 1.4; 0.0.10 passed 11/24 at 1.15 / 1.2, 16/24 at 1.22 / 1.3
        # (completion 0.67 -> 0.81, runs 2.58 m/s either way) and 7/24 at 1.3 / 1.4. 1.3 / 1.4
        # from procedural_0.0.12: 0.0.11 at pace 5 passed 9/24 at 1.22 / 1.3 (completion 0.70),
        # 10/24 at 1.27 / 1.35, 14/24 at 1.3 / 1.4 (0.80) and 16/24 at 1.38 / 1.5.
        joint_action_scale={"hip_y": 1.3, "knee": 1.4},
        # Rough's commands. (0.5, 2.0) plus a 1.0 difficulty shift asked for up to 3 m/s, far
        # beyond the ~1 m/s the walker reaches, which taught rough_0.0.1 to ignore the command.
        # Procedural's speed commands v1. (0.75, 1.5)
        command_speed_range=(1.0, 1.75),
        command_speed_difficulty_shift=0.0,
        observation=ObservationCfg(
            speed_command=True, overhead_scan=True,
            # The same 9 x 5 rays at 0.2 m instead of 0.25 m: from 0.2 m behind to 1.4 m ahead and
            # 0.4 m to each side, so beam and stone edges are placed to within 0.1 m.
            scan_forward=(-0.2, 1.4), scan_lateral=(-0.4, 0.4),
            # Off-course rays read -0.5, not -1.0: on Rough's scale (std ~0.12 m) -1.0 normalised to
            # -7 std and saturated ~30% of the first tanh layer on beams, stones and gaps; at -0.5,
            # 12-26%. procedural_0.0.1's beam went from 0/20 to 4/20 at -0.5 (14/20 at -0.3, which
            # blurred pits with steps down). Ground 0.4 m or more below a robot at nominal height
            # (the reading counts from 0.1 m above the torso) now reads the same as a pit.
            scan_clip=(-0.5, 1.5),
        ),
        reward=RewardCfg(**LOCOMOTION_REWARDS, velocity_tracking=1.5),
        # Under a tunnel bar the torso may drop to 0.475 m above the floor instead of 0.665 m:
        # procedural_0.0.3 fell crouching under 7 of 16 d = 0.9 bars and got stuck at 8.
        termination=TerminationCfg(
            bad_height_scale=0.70, recovery_grace_steps=20, ceiling_bad_height_scale=0.5,
            # On hands and knees under an air vent's roof (at most 1.22 m; tunnels are 1.25 m or
            # more): the torso down to 0.24 m above the floor and tilted up to 110 degrees. The
            # deepest kneeling pose the actions reach (hips 76 deg, knees 87 deg, shins and forearms
            # down) held at 0.31 m and -0.16 upright, so 0.285 m and -0.17 left no room to rock.
            crawl_bad_height_scale=0.25, crawl_orientation_limit=-0.35,
        ),
        events=EventCfg(
            reset_noise_scale=0.02,
            reset_yaw_range=0.25,
            randomize_mass=True,
            randomize_gear=True,
        ),
        debug_scan_markers=True,
    )


def equal_module_mix(cfg: ParkourEnvCfg, skills: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Make an evaluation's parkour courses draw ``skills`` (by default the training skills, those
    with a positive weight) each equally often, without training's level-scaled practice, which
    makes mastered skills rare. Returns the skills; non-parkour configs are left alone."""
    terrain = cfg.terrain
    if terrain.kind != "parkour":
        return ()
    if skills is None:
        weights = terrain.params.get("skill_weights") or {}
        skills = tuple(s for s in terrain.params.get("skills", DEFAULT_SKILLS) if weights.get(s, 1.0 if not weights else 0.0) > 0)
    terrain.params = {**terrain.params, "skills": tuple(skills), "skill_weights": dict.fromkeys(skills, 1.0)}
    terrain.skill_maintain_share = None
    return tuple(skills)


# --------------------------------------------------------------------------------------
# MDP ablations, applied on top of the procedural parkour task
# --------------------------------------------------------------------------------------

def _blind(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.observation = replace(cfg.observation, height_scan=False)
    return cfg


def _no_waypoints(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.observation = replace(cfg.observation, waypoint_command=False)
    return cfg


def _no_privileged_velocity(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.observation = replace(cfg.observation, base_lin_vel=False, base_height=False)
    return cfg


def _noisy_observations(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.observation = replace(
        cfg.observation,
        noise_lin_vel=0.1,
        noise_ang_vel=0.2,
        noise_gravity=0.05,
        noise_joint_pos=0.01,
        noise_joint_vel=1.5,
        noise_height_scan=0.05,
        exteroceptive_delay=2,
    )
    cfg.events = replace(cfg.events, action_delay_steps=1)
    return cfg


def _history(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.observation = replace(cfg.observation, history_length=5)
    return cfg


def _sparse_reward(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.reward = RewardCfg(
        progress=0.0, waypoint_bonus=10.0, goal_bonus=100.0, heading=0.0,
        alive=0.0, upright=0.0, lateral_velocity=0.0, angular_velocity=0.0,
        action_rate=0.0, ctrl_cost=0.0, joint_limit=0.0, fall_penalty=-10.0,
    )
    return cfg


def _no_style_costs(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.reward = replace(
        cfg.reward, action_rate=0.0, ctrl_cost=0.0, joint_limit=0.0,
        lateral_velocity=0.0, angular_velocity=0.0,
    )
    return cfg


def _energy_penalty(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.reward = replace(cfg.reward, energy=-2e-4)
    return cfg


def _no_early_termination(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.termination = TerminationCfg(
        bad_height=False, bad_orientation=False, out_of_bounds=True,
        fell_off_course=True, stall=False,
    )
    return cfg


def _no_domain_randomization(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.events = EventCfg(reset_noise_scale=0.02)
    return cfg


def _reset_along_course(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.events = replace(cfg.events, reset_along_course=True)
    return cfg


def _fixed_course(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.terrain = replace(cfg.terrain, resample_every_n_resets=0, curriculum=False)
    return cfg


def _no_curriculum(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    cfg.terrain = replace(cfg.terrain, curriculum=False, difficulty=1.0)
    return cfg


ABLATIONS: dict[str, Callable[[ParkourEnvCfg], ParkourEnvCfg]] = {
    "blind": _blind,
    "no-waypoints": _no_waypoints,
    "no-privileged-velocity": _no_privileged_velocity,
    "noisy-obs": _noisy_observations,
    "obs-history": _history,
    "sparse-reward": _sparse_reward,
    "no-style-costs": _no_style_costs,
    "energy-penalty": _energy_penalty,
    "no-early-termination": _no_early_termination,
    "no-domain-rand": _no_domain_randomization,
    "reset-along-course": _reset_along_course,
    "fixed-course": _fixed_course,
    "no-curriculum": _no_curriculum,
}


def make_ablation_cfg(name: str, base: ParkourEnvCfg | None = None) -> ParkourEnvCfg:
    if name not in ABLATIONS:
        raise KeyError(f"Unknown ablation '{name}'. Available: {sorted(ABLATIONS)}")
    return ABLATIONS[name](copy.deepcopy(base) if base else parkour_cfg())


# --------------------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------------------

TASKS: dict[str, Callable[[], ParkourEnvCfg]] = {
    "Flat": flat_cfg,
    "Rough": rough_cfg,
    "Procedural": parkour_cfg,
}

for _ablation in ABLATIONS:
    _slug = "".join(part.capitalize() for part in _ablation.split("-"))
    TASKS[f"Parkour-Ablation-{_slug}-v0"] = (
        lambda name=_ablation: make_ablation_cfg(name)
    )


def register_tasks() -> None:
    for task_id, cfg_fn in TASKS.items():
        if task_id in registry:
            continue
        register(
            id=task_id,
            entry_point=ENTRY_POINT,
            max_episode_steps=None,
            disable_env_checker=True,
            kwargs={"cfg": None},
        )
        registry[task_id].kwargs["cfg"] = cfg_fn()


register_tasks()
