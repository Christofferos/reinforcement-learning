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
    # Ledges only (an on-top waypoint active): APEX's two ratchets, the lower body's height and the
    # centre of mass's distance to the top, each step one did not beat its best costing 0.25, so
    # standing at the wall costs 0.5, a sixth of a good walk's ~3. APEX charged -4 each against
    # its own scale; here 0.9 s stuck already matches a -30 fall, and more would make falling the
    # cheaper way out. Getting the lower body over the edge pays a waypoint's 20 once.
    ledge_ratchet=-0.25, ledge_milestone=20.0,
    # A head on the terrain costs a step what scraping a ceiling does; an upper-body or knee
    # impact over 1.5 body weights (~620 N) costs 1 per body weight above it (APEX: 500 N on a
    # ~35 kg G1). The feet are left out, so runs and landings pay nothing new.
    head_contact=-1.0, body_impact=-1.0,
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
    cfg = ParkourEnvCfg(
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
                # Every skill about equally often from procedural_0.0.25 (the user, 2026-11-17: keep
                # the old skills while three specialists teach), the taught ones 10% more: the
                # hurdle and climb (StepUp's teacher, and their speed floors raised to its), the
                # ledge (Climb's) and the cat leap (CatLeap's, at level 0.1 in procedural_0.0.24),
                # and the gap 5% (its 3 m/s run-up from 0.0.24, its level fell to 0). Until then
                # sprints 3.0, ledge and cat leap 2.0, wind turbine 2.0, stairs up, hurdle and
                # climb 1.5, the rest 0.5, each scaled down by its level (skill_maintain_share
                # 0.25): procedural_0.0.24 drew the gap at level 0 ~24 times as often as a
                # mastered tunnel or beam. Ledges in the mix at weight 3 (~34% of modules) kept
                # procedural_0.0.15 at the wall for 36M steps; stairs up at ~3% of modules slipped
                # from 33/40 to 2/40 (0.0.17-0.0.18).
                # From procedural_0.0.26 (the user, 2026-11-18) the taught modules and rubble 1.3
                # (~5% of modules each) and the cat leap 2.0 (~7.6%): procedural_0.0.25 passed
                # hurdles 84% and climbs 75% in training, but stayed at the cat leap's level 0
                # (38% passed); rubble, untaught, was still improving (58% -> 63%).
                # From procedural_0.0.28 (the user, 2026-11-19) the cat leap 3.0 (~11%):
                # procedural_0.0.27 moved it from level 0 to 0.36 but passed only 14/40 there.
                "skill_weights": {
                    **dict.fromkeys(DEFAULT_SKILLS, 1.0),
                    **dict.fromkeys(("hurdle", "climb", "ledge", "rubble"), 1.3),
                    "cat_leap": 3.0,
                    "gap": 1.05,
                },
                # While the robot cannot pass a ledge (under level 0.5) it goes last in its course,
                # so a failure there does not cut the practice of every module after it. Like any
                # skill new to a checkpoint, the ledge starts at the task's level (0.05, a 0.6 m
                # ledge) and rises 5 cm per window of 20 attempts passed at 75%.
                "trailing_skills": {"ledge": 0.5, "cat_leap": 0.5},
            },
            resample_every_n_resets=1,
            curriculum=True,
            difficulty_range=(0.0, 1.0),
            per_skill_difficulty=True,
            # Off from procedural_0.0.25 (the equal mix above). Until then 0.25: a skill at level 1
            # got a quarter of the modules it would at 0 (procedural_0.0.6 ended with six skills at
            # 0.97-1.0 still drawn at their full weights while others were still climbing).
            skill_maintain_share=None,
            # Precise foot placement: procedural_0.0.6 passed d = 0.5 stones 83% deterministic but
            # 67% with its sampled noise (std 0.35), so their level sank 0.58 -> 0.38 against the
            # 60% demotion line while the noise-free policy did well even at d = 0.7.
            # Precise foot placement, at 0.6x the policy's noise: stones first (procedural_0.0.6
            # passed d = 0.5 stones 84% noise-free but 66% with its noise, so their level sank),
            # and from procedural_0.0.9 hurdles, climbs, stairs up and the crumbling bridge, once
            # the bounds loss had brought the actions back inside their range (0.0.8: 75% of means
            # outside -> 22%), where noise reaches them.
            # The ledge too (2026-10-28): placing and holding the hands is as precise, and at full
            # noise climb_0.0.2's arms shook loose under the body's weight.
            # From procedural_0.0.27 (the user, 2026-11-18), played from procedural_0.0.26 at its
            # levels, 40 each, noise-free vs at training's noise: the cat leap 32 vs 21 at full
            # noise (28 at 0.6), the water tank 40 vs 13, the spinning barrel 39 vs 24, rubble 35
            # vs 24, the air vent 40 vs 29, all passing 41-64% in training, under the 75% that
            # moves a level; those go to 0.6. The ledge still fell 39 -> 26 at 0.6, so 0.5, the
            # default for a taught module (distill.TAUGHT_ACTION_NOISE, which modules taught later
            # get unless named here). The other modules lost 0-6 of 40.
            skill_action_noise={**{skill: 0.6 for skill in (
                "hurdle", "climb", "stairs_up", "crumbling_bridge", "cat_leap",
                "water_tank", "spinning_barrel", "rubble", "air_vent")},
                "ledge": 0.5,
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
            # 75%), so 85% / 60% held every skill a step or two below what it can do. 75% / 50%
            # until procedural_0.0.26; from 0.0.27 50% / 30% (the user, 2026-11-18: the ~70% goal
            # is for noise-free evaluation): procedural_0.0.26's cat leap passed 32/40 noise-free
            # and ~41% in training, its water tank 40/40 and 63%. The stage curricula (stage
            # starts) take the same rate; the speed levels keep their own 75% / 50% below.
            skill_promote_rate=0.5, skill_demote_rate=0.3,
        ),
        episode_length_s=75.0,
        # Speed factors (from procedural_0.0.9): a module starts asking base_speed (2 m/s) times its
        # factor, its speed level's start and floor. Until procedural_0.0.27 they scaled the pace, a
        # course-wide speed curriculum (0.1 m/s up when a worker's last 20 episodes covered 80% of
        # the commanded speed, 2.0 to 5.0 m/s), gone once every skill had its own speed level
        # (the user, 2026-11-19). Runs and open ground are fast;
        # water, stairs, hurdles and climbs slow, where speed would only trip the robot.
        # procedural_0.0.8 ran 1.2-1.4 m/s at any command and fell at every 4 m/s one.
        skill_speed_factor={
            "run": 1.0, "lateral_shift": 0.8, "gap": 0.75, "ramp": 0.7, "wind_turbine": 0.7,
            "crumbling_bridge": 0.65, "rubble": 0.6, "tunnel": 0.5, "beam": 0.5,
            "stepping_stones": 0.5, "seesaw": 0.5, "icy_slide": 0.5, "spinning_barrel": 0.45,
            "ball_balance": 0.4, "stairs_down": 0.4, "hurdle": 0.4, "stairs_up": 0.35,
            "sliding_elevator": 0.35, "water_tank": 0.3, "climb": 0.3, "tilt_passage": 0.3,
            # A run-up (the user's call, 2026-10-28): 1.8 m/s (0.9 x base_speed), held at 0 at
            # the wall (LedgeActor.holds_speed). At 0.3 (0.6 m/s, the climb's) climb_0.0.1 walked up.
            "ledge": 0.9,
            # The CatLeap specialist's 2.6 m/s run-up (1.3 x base_speed), held fixed below.
            "cat_leap": 1.3,
            # In training from procedural_0.0.11: a duck-walk through a 1.32 m duct, then standing up.
            "air_vent": 0.5,
        },
        # Caps, m/s: slow obstacles stay slow however fast the robot gets. Without them the slow
        # modules' small commands, easily met, carried the pace up (2.0 -> 2.1 in 0.3M steps while
        # the robot still ran 1.1 m/s) and would have asked 1.5 m/s of climbs at pace 5.
        skill_speed_cap={
            # Held where falls cost most and the levels are still climbing. The hurdle and climb at
            # StepUpSpeed's 3.5 from procedural_0.0.25 (1.2 and 0.8 until then): their teacher steps
            # at 2.45-2.7 and 1.8-2.05 m/s, so with the headroom their levels may reach 5 m/s.
            "hurdle": 3.5, "climb": 3.5, "ledge": 2.0, "stairs_up": 1.0,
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
            "cat_leap": 2.6,
        },
        # 2 m/s, the pace's floor from procedural_0.0.17 to 0.0.27: 0.0.16's pace (the pads' speed,
        # with the skills on their own levels) drifted 2.1 -> 1.8; 0.0.27's sat at 2.0-2.1.
        base_speed=2.0,
        # Each capped skill's speed is its own curriculum (from procedural_0.0.12): it starts at
        # base_speed times its factor, at most its cap, and moves 0.25 m/s up once 75% of a window
        # of 20 attempts passed at speed (covering 75% of the command) and down below 50%, up to
        # 1.5 m/s over its cap. 0.0.11 at pace 5 asked its cap of ten of them and passed most at
        # full difficulty 74-95% of the time, so the caps, not the robot, set their speed. From
        # procedural_0.0.14 the uncapped sprints (run, lateral shift, ramp, wind turbine) have one
        # too, with no ceiling: 0.0.13's pace reached its 7.0 ceiling, holding them there.
        skill_speed_curriculum=True, skill_speed_headroom=1.5,
        # Faster on every module (the user's, 2026-11-11, from procedural_0.0.17): a speed level
        # goes up at 70% of a window passed at speed and down under 40% (the difficulty levels'
        # 75% / 50% until then, where every skill settled at ~60%), never below where it starts
        # (ParkourEnv._speed_floor: a run 2.0 m/s, a tunnel 1.0).
        # procedural_0.0.16's stairs up sank 1.34 -> 0.62 m/s and its climb 1.11 -> 0.75.
        # From procedural_0.0.24 (the user, 2026-11-16): faster wherever the skill stays reliable, at
        # most 5 m/s. A speed level goes up at 75% of a window passed at speed (passed, tracking 85% of
        # the command: within 15%) and down under 50%; an attempt counts only once the speed profile
        # actually asked 85% of the module's target (skill_speed_reach), so a level is not promoted on
        # a ramp that never reached it, as procedural_0.0.23's run level was, to 17.5 m/s. A fifth of a
        # skill's modules run slower, anywhere between its floor and its level, and never count for its
        # speed: the skill kept stable at any speed.
        # From procedural_0.0.25 the StepUpSpeed specialist's stricter rules (the user, 2026-11-17),
        # on every skill: an attempt counts once the profile asked 90% of the target (0.85 until
        # then), and is at speed when it passed tracking 90% of the command, averaging within
        # 0.5 m/s of it (0.85 and 1.0 until then); a hurdle or climb also only cleanly, no foot or
        # shin on its face (clean_step_skills below; its level takes any pass).
        # From procedural_0.0.26 at speed tracking 70% of the command (the user, 2026-11-18), within
        # 1.5 m/s, 30% of the 5 m/s ceiling, so the 70% alone decides at any speed (0.5 m/s would
        # bind above 1.7 m/s). At 90% procedural_0.0.25's speed levels fell (run 4.25 -> 3.53 m/s,
        # rubble 3.69 -> 2.38) and its hurdles and climbs passed at speed ~20%, never promoted.
        skill_speed_promote_rate=0.75, skill_speed_demote_rate=0.5, skill_speed_covered=0.7,
        skill_speed_reach=0.9, skill_speed_gap=1.5, skill_speed_max=5.0, skill_speed_slow_share=0.2,
        # These need momentum: at the rule's floors 0.0.14 passed 4/40 climbs and 14/40 hurdles,
        # at the speeds it trained at (1.1 and 2.15 m/s) 13 and 20 (env_cfg.skill_speed_floors).
        # From procedural_0.0.25 the hurdle and climb at StepUp's 2.2 and 1.8 m/s (1.5 and 1.0 until
        # then; the user, 2026-11-17, from step_up_0.0.5): where it steps cleanly, and where its
        # teacher was trained, so the teacher's labels come from speeds it knows.
        skill_speed_floors={"climb": 1.8, "hurdle": 2.2, "stairs_up": 1.0},
        clean_step_skills=("hurdle", "climb"),
        # The ledge's run-up stays at the Climb teacher's 1.8 m/s: the curriculum took it to the
        # 0.5 m/s floor in procedural_0.0.16, where no whole climb passed.
        # The gap at 3 m/s (the user, 2026-11-16): a running jump over its 1.2 m. procedural_0.0.23's gap
        # speed sank to 1.5 m/s with its level, and it crossed at 0.95 m/s, 4/20.
        skill_speed_fixed={"ledge": 1.8, "cat_leap": 2.6, "gap": 3.0},
        # The speed profile (from procedural_0.0.10): commands ramp at 2 m/s² across waypoint
        # boundaries instead of jumping, slowing to a slower module's speed before it and speeding
        # up for a faster one over a module's run-out. A climb's 0.8 m/s used to jump to a run's
        # 2.9 m/s, charging a second of shortfall no robot could avoid, and a run asked 2.9 m/s
        # until 0.7 m (0.24 s) before a climb's riser. procedural_0.0.9 gained only 0.6 m/s in the
        # second after a command rise and lost 0.1 m/s after a drop, so 2 m/s² asks more of it
        # both ways (0 -> 3 m/s in 1.5 s, 3 -> 1 m/s in 2 m).
        speed_accel=2.0, speed_decel=2.0,
        # The open sprints ramp up at 3.5 m/s² (the user, 2026-11-16): at 2 they were seldom asked their
        # level on the module (procedural_0.0.24's runs: 3.81 m/s asked on average at a 4.15 level).
        speed_accel_skills=dict.fromkeys(("run", "lateral_shift", "ramp", "wind_turbine", "icy_slide", "stairs_down"), 3.5),
        # Start and finish pads and modules without a factor of their own ask the full base speed
        # (until procedural_0.0.11: 0.6 of it).
        default_speed_factor=1.0,
        # A longer stride, widened a step per run: hip pitch and knee targets reach 1.15x and 1.2x
        # further from procedural_0.0.10, 1.22x and 1.3x from 0.0.11. Each step was chosen by
        # playing the last run at its levels and pace: 0.0.9 passed 16% of courses at 1x, 25% at
        # 1.15 / 1.2 and 0% at 1.3 / 1.4; 0.0.10 passed 11/24 at 1.15 / 1.2, 16/24 at 1.22 / 1.3
        # (completion 0.67 -> 0.81, runs 2.58 m/s either way) and 7/24 at 1.3 / 1.4. 1.3 / 1.4
        # from procedural_0.0.12: 0.0.11 at pace 5 passed 9/24 at 1.22 / 1.3 (completion 0.70),
        # 10/24 at 1.27 / 1.35, 14/24 at 1.3 / 1.4 (0.80) and 16/24 at 1.38 / 1.5.
        # Arms 2.1 (from 2026-10-26, for climbing): targets reach 0.5 rad past every arm joint's
        # stop (the elbow's -90 deg plus 0.5 rad is 2.07 rad from the default 0), so a press can
        # straighten and lock the elbow (robots.HUMANOID.target_beyond_limit). At 1.0 the
        # straightest elbow it could command was 54 deg bent. A checkpoint trained at another
        # scale is rescaled on load (checkpoints.match_action_scale): unclipped targets unchanged.
        joint_action_scale={"hip_y": 1.3, "knee": 1.4, "shoulder1": 2.1, "shoulder2": 2.1, "elbow": 2.1},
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
            # On a ledge the root may drop to 0.095 m above the top (pelvis on it): mid-mantle the
            # hips cross the edge 0.17-0.21 m above it. stall ends a robot lying there.
            climb_bad_height_scale=0.10,
        ),
        events=EventCfg(
            reset_noise_scale=0.02,
            reset_yaw_range=0.25,
            randomize_mass=True,
            randomize_gear=True,
            # A quarter of the episodes on a course with a ledge start from a stage pose on it
            # (Climb's reverse curriculum, mostly mid-push), so the student is labelled deep in
            # the climb from the first rollouts, not only where its own climbs get to; the rest
            # run the whole course. Poses turned and moved as in Climb.
            climb_stage_share=0.25, stage_motion_share=0.8, stage_yaw_range=0.1, stage_lateral_range=0.1,
            # From procedural_0.0.21 (2026-11-13) the climb and hurdle are staged too: their step-up
            # poses (climb_starts.STEP_CLIMB / STEP_HURDLE), started in stride at the module's speed
            # and scored by stage_pose on the way. Of the stage starts on a course with more than one
            # kind, the steps get two parts each to the ledge's one (the user's focus).
            stage_sets=("climb", "step_climb", "step_hurdle", "cat_leap"),
            stage_set_weights={"climb": 1.0, "step_climb": 2.0, "step_hurdle": 2.0, "cat_leap": 1.0},
            # Of the rest, a quarter start at the ledge's foot (from procedural_0.0.17): whole
            # climbs, which move its level. 0.0.16 climbed from the stage poses (jump 90%, push_up
            # 64%) but reached a ledge on its feet only at the end of a course, and passed 0.6%.
            module_start_share=0.25,
        ),
        debug_scan_markers=True,
    )
    return cat_leap_rules(ledge_rules(cfg))


def ledge_rules(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    """The ledge's climbing rules, the same in Procedural and Climb (2026-11-10, when the ledge
    joined Procedural by distillation from the specialist, so the teacher's and the student's
    observations, physics and rewards agree on it): the height scan's rays start higher, the
    hands grip the top, only climbing pays at the wall, and a climb that stops ends soon. All of
    it acts at a ledge alone (``LedgeActor``), so the other modules are as they were."""
    # Height-scan rays 0.5 m higher (from 2026-11-09, ledges to 1.55 m): from 0.1 m over the torso a
    # 1.35 m top read 1.23 and every taller one 1.25, a wall's reading. Readings below the old start
    # are unchanged; the clip's top rises to the highest reading now possible, a top at the start.
    lift = 0.5
    cfg.observation = replace(cfg.observation, scan_ray_lift=lift,
                              scan_clip=(cfg.observation.scan_clip[0], cfg.nominal_base_height + lift))
    # Lower ledges by how often whole climbs fail on them (from climb_0.0.18): a low ledge is not
    # a smaller tall one, and climb_0.0.17's tall-ledge climb pitched head-first over 0.55 m.
    cfg.terrain.skill_review_by_failure = ("ledge",)
    # Half the ledges at an easier height, not Procedural's fifth (from procedural_0.0.20): at
    # ledge level 0.86-0.91 procedural_0.0.19 climbed 1.55 m 25/40 but 0.55 m 2/40 and 0.75 m
    # 17/40, as climb_0.0.19 did before Climb's share went to 0.5.
    cfg.terrain.skill_review_shares = {**cfg.terrain.skill_review_shares, "ledge": 0.5}
    # Only climbing pays at the wall (climb_0.0.5). The ratchets pay each new best at 100 per
    # metre: a 0.3 m push of the lower body earns 30, a whole climb from the wall's foot ~150
    # against the goal's 200. Closing on the next stage pose pays 10 per stage each step, drawing
    # back costs as much (climb_0.0.7; a new best only until then). Living, upright and facing the
    # waypoint pay nothing on the ledge module, and at the wall, below the edge, posture, gait and
    # effort cost nothing either: climb_0.0.4 stood there earning +0.16-0.22 a step until the stall.
    # Waiting costs again (climb_0.0.7): -0.25 per ratchet each step without a new best, as
    # through climb_0.0.4, and every ending short of the top waypoint, a stall too, costs a fall's
    # 30 and the charges left on the stall clock (ledge_forfeit), so toppling off saves nothing,
    # as it did for climb_0.0.3, and a stall is not free, as it was for climb_0.0.6, which held its
    # start pose until the stall: waiting earned -26 to +15 an episode there, falling -14 to -121.
    # Drops are repaid at a stall as at a fall, so the two endings cost the same.
    cfg.reward = replace(
        cfg.reward, ledge_ratchet=-0.25, ledge_forfeit=True, ledge_best=100.0, stage_pose=10.0,
        stage_pose_two_sided=True, mantle_climb_only=True, ledge_survival=False, ledge_knee=True,
        # A catch with the hands as far apart as jump's pose pays as much as a whole stage pose
        # (from climb_0.0.20, the user's): spread out of the knee's way. Through the pose score
        # alone (the hands 2 of its 8 points) 0.12 m wider each side was worth ~0.5.
        # From climb_0.0.21 nothing 0.3 m narrower or wider than the pose's (env.GRIP_SPREAD_WINDOW).
        ledge_grip_spread=10.0,
    )
    # 1.5 s at the wall without a hand or forearm on the top ends the climb as a stall: half of
    # climb_0.0.4's episodes stood there for its 3.75 s. So do 75 steps (1.1 s) there without a
    # new best height (climb_0.0.8) or, from climb_0.0.9, pose score: climb_0.0.7's passing
    # climbs never went 5 steps without one, while its failed climbs stopped rising within ~30
    # and hung on ~250 more.
    cfg.termination = replace(cfg.termination, ledge_touch_steps=100, climb_stall_steps=75)
    # Hands that grip the top until both knees are on it and the hips past the edge (climb_0.0.7,
    # at every level; until 0.15 m over the top before climb_0.0.10):
    # the sphere hands could only push, so no hang or pull up was possible and planted hands slid.
    cfg.ledge_grip = True
    return cfg


CAT_LEAP_REWARDS = dict(ledge_reach=60.0, ledge_arms=20.0, ledge_legs=20.0, ledge_knee_reach=30.0,
                        ledge_wall_push=100.0, ledge_push_power=100.0)
"""The cat leap's own rewards, as the CatLeap specialist was trained with them: each acts on a leap
alone (a ledge with a take-off edge), so Climb's ledges and every other module are untouched."""


def cat_leap_rules(cfg: ParkourEnvCfg) -> ParkourEnvCfg:
    """The cat leap in Procedural (2026-11-15, by distillation from the CatLeap specialist, as the
    ledge from Climb's): its leap-only rewards (``CAT_LEAP_REWARDS``) and, like the ledge, practice
    on easier walls by failure. Not its ``foot_wall_impact`` (it charges every face, stair risers
    and hurdles too) nor its ``stage_pose`` of 30, which would weigh Climb's ledges and the step-ups
    too: the student keeps Procedural's 10 there and the teacher's labels carry the leap."""
    cfg.reward = replace(cfg.reward, **CAT_LEAP_REWARDS)
    cfg.terrain.skill_review_by_failure = (*cfg.terrain.skill_review_by_failure, "cat_leap")
    cfg.terrain.skill_review_shares = {**cfg.terrain.skill_review_shares, "cat_leap": 0.5}
    return cfg


def climb_cfg() -> ParkourEnvCfg:
    """The ledge specialist (2026-10-27): Procedural's body, rewards and rules on courses of one
    ledge, so every episode is a climb and no old skill can be trained away. Resumed from a
    Procedural checkpoint, the approach walk comes for free; a good specialist then teaches the
    main policy by distillation.

    Most climbs start from a hand-set pose on the ledge (``climb_starts.CLIMB_STAGES``): squatting
    or kneeling on the top, a knee on it, a leg swung up, the chest down over the edge, up on
    straight arms, on the toes leaning in to jump, or crouched at its foot with the hands at the
    edge (a mantle's moves, from 2026-10-29), or hanging from the edge over a pit, where only the
    arms lift it (from 2026-11-01), all from the start, most often the one nearest
    the top that does not pass yet (``ClimbStages``). procedural_0.0.15, with only the wall's foot and its own saved states to
    start from, never got a knee up in 36M steps: no start showed it what follows. The rest start
    at the wall's foot or the course's start, and only those (whole climbs) move the ledge's
    height."""
    cfg = parkour_cfg()  # with the ledge's climbing rules (ledge_rules)
    cfg.reward = replace(cfg.reward, **dict.fromkeys(CAT_LEAP_REWARDS, 0.0))  # no leaps here
    cfg.terrain.skill_review_by_failure = tuple(s for s in cfg.terrain.skill_review_by_failure if s != "cat_leap")
    cfg.terrain.skill_review_shares = {k: v for k, v in cfg.terrain.skill_review_shares.items() if k != "cat_leap"}
    cfg.terrain.params = {
        **{key: value for key, value in cfg.terrain.params.items() if key != "trailing_skills"},
        "skills": ("ledge",), "skill_weights": {"ledge": 1.0}, "num_modules": 1, "num_modules_growth": 0,
    }
    # Half the ledges at an easier height, not Procedural's fifth (from climb_0.0.20): at level
    # 0.85-0.95 a fifth left climb_0.0.19 climbing 0.55 m 6/40 and 0.75 m 2/40 (0.0.16: 36/40).
    cfg.terrain.skill_review_share = 0.5
    # Levels and stages as climb_0.0.1-0.0.21 and cat_leap_0.0.1-0.0.6 moved them (Procedural
    # promotes at 50% from procedural_0.0.27).
    cfg.terrain.skill_promote_rate, cfg.terrain.skill_demote_rate = 0.75, 0.5
    # The ledge's noise as climb_0.0.1-0.0.21 trained it: Procedural's student takes 0.5 from
    # procedural_0.0.27 (2026-11-18), this specialist keeps its 0.6.
    cfg.terrain.skill_action_noise = {**cfg.terrain.skill_action_noise, "ledge": 0.6}
    # A run-up at a fixed speed: the ledge's speed curriculum steps it down after slow attempts,
    # and every attempt fails until a climb is learned (climb_0.0.2's fell from 0.6 to 0.5 m/s).
    cfg.skill_speed_curriculum = False
    cfg.episode_length_s = 30.0  # a 3 m pad, the ledge and its run-out
    cfg.events = replace(
        cfg.events,
        stage_sets=("climb",), stage_set_weights={},  # the ledge's alone (Procedural's steps have no modules here)
        # Three in four climbs from a stage pose: the frontier half the time, the rest spread over
        # the other stages.
        climb_stage_share=0.75,
        # Of the rest, half at the wall's foot, half of those from a state an earlier climb on a
        # ledge this high passed through, failed ones 3x as often (climb_starts). Perceptive
        # Humanoid Parkour's high-wall expert "fails to converge" without starts where it fails.
        module_start_share=0.5, climb_start_share=0.5,
        # Stage poses turned up to ~6 degrees and moved up to 10 cm along the ledge: Procedural
        # reaches its ledges at an angle, and every stage start used to face the wall square on.
        stage_yaw_range=0.1, stage_lateral_range=0.1,
        # Most starts from a stage with recorded pushes begin partway along one, moving (half
        # until climb_0.0.9): the crouch's jump into the mid-air press, run on through jump and
        # leg_up to push_up, the flow to train (the user, 2026-11-02). Press, jump and leg_up
        # start only so (TARGET_ONLY); the crouch's and takeoff's other fifth starts still, to
        # learn the take-off.
        stage_motion_share=0.8,
    )
    return cfg


def cat_leap_cfg() -> ParkourEnvCfg:
    """The cat-leap specialist (2026-11-12): Climb's rules on courses of one cat leap (``mod_cat_leap``):
    a run-up, an open pit and a wall to jump at, catch the top with the hands, brace the feet on
    the face and climb out. Its wall is a ledge to the rules (``LedgeActor``: grip, relaxed
    posture, top waypoint reached standing on the top), so the climb out is the one Climb learned,
    and a Climb checkpoint is the natural start. Three in four episodes start from a stage pose of
    the cat leap's (``climb_starts.CAT_LEAP``: flying at the wall, braced in the hang, up over the
    hands, then Climb's from the knee over the edge to the squat on the top), drawn by the stage
    curriculum from the top down; the rest run the whole leap from the pad, and only those move the
    gap and the wall's height."""
    cfg = climb_cfg()
    cfg.terrain.params = {**cfg.terrain.params, "skills": ("cat_leap",), "skill_weights": {"cat_leap": 1.0}}
    cfg.terrain.skill_review_by_failure = ("cat_leap",)
    cfg.terrain.skill_review_shares = {"cat_leap": 0.5}
    # Full noise on the leap, as cat_leap_0.0.1-0.0.6 trained: Procedural's student takes 0.6
    # from procedural_0.0.27 (2026-11-18).
    cfg.terrain.skill_action_noise = {**cfg.terrain.skill_action_noise, "cat_leap": 1.0}
    # A 2.6 m/s run-up at every level (1.3 times the 2 m/s base speed), 0 at the wall (``LedgeActor.
    # holds_speed``): slow enough that the long gaps take a jump up, not just a run off the edge,
    # for a visible arc (the user, 2026-11-13; 3.4 m/s at level 1 cleared 2.2 m falling all the way).
    cfg.skill_speed_factor = {**cfg.skill_speed_factor, "cat_leap": 1.3}
    cfg.skill_speed_cap = {**cfg.skill_speed_cap, "cat_leap": 2.6}
    # The flight and the moves up the wall cannot be held still, so their starts move (the reach
    # at 1.6 m/s, the pull, transition and press rising), each axis of the speed jittered 0.2 m/s.
    cfg.events = replace(cfg.events, stage_sets=("cat_leap",), climb_stage_share=0.75, module_start_share=0.0,
                         climb_start_share=0.0, stage_velocity_noise=0.2)
    # The hands drawn to the lip from the run-up's last metre to the catch (2026-11-14, the user):
    # cat_leap_0.0.2 dropped its arms in the air and never caught. 30 a metre: a flight's ~1.5 m of
    # the two hands' reach is worth ~45, about a third of a whole climb's ledge_best.
    # 2026-11-14 (the user): cat_leap_0.0.3 still dropped its arms from the take-off (ledge_reach
    # ~-29 an episode), so 60 a metre, and ledge_arms draws the arm joints to the flight's overhead
    # reach: 20 a radian, ~16 for raising them from the take-off's (0.8 rad off) to the flight's.
    # 2026-11-14 (the user): cat_leap_0.0.4 caught every time and stalled in a straight-legged dead
    # hang. ledge_wall_push doubles ledge_best's 100 a metre for height gained with a foot braced on
    # the face and both hands gripping; foot_wall_impact charges 2 a body weight of a foot's force on
    # a face over 3 (0.0.3's 8-body-weight kick: ~16). ledge_legs (the user, 2026-11-14) draws the
    # legs to the reach's tuck from the take-off edge: 20 a radian, ~27 for a straight-legged
    # arrival's (~1.4 rad off) whole tuck, as ledge_arms is for the arms.
    # 2026-11-15 (the user): ledge_push_power pays the legs' extension work against the face, 100
    # a metre of body weight lifted (ledge_best's rate) to 0.5 m an episode; ledge_knee_reach draws
    # the nearer knee to cat_reach's, 0.12 m before the face and 0.38 m under the top, from the
    # drive foot's push: 30 a metre, ~10 for a knee tucked up (~0.35 m) against one dangling.
    # stage_pose scores the approach too (env._on_leap, the user, 2026-11-15), 30 a stage: at 10,
    # next to ledge_reach's 60 and ledge_best's 100 a metre, going pose to pose was barely worth it.
    cfg.reward = replace(cfg.reward, ledge_reach=60.0, ledge_arms=20.0, ledge_legs=20.0, ledge_wall_push=100.0,
                         foot_wall_impact=-2.0, ledge_push_power=100.0, ledge_knee_reach=30.0, stage_pose=30.0)
    return cfg


def step_up_cfg() -> ParkourEnvCfg:
    """The step-up specialist (2026-11-16, the user): Procedural's body, rules and speed levels on
    courses of one hurdle or one climb, so every episode steps up and nothing else is trained
    away; a good specialist then teaches Procedural by distillation, as Climb and CatLeap do.
    procedural_0.0.23 passed hurdles 8/20 and climbs 20/20 at level 0.94 / 0.93, its leading foot
    clipping the hurdle's top. Half the episodes start from a pose of the module's step-up sequence
    (``climb_starts.STEP_HURDLE`` / ``STEP_CLIMB``: the last stride's push, the step onto the top,
    over and down the hurdle or the drive on the climb), drawn by the stage curriculum from the
    last pose back; the rest run the whole module and move its level. Going from pose to pose pays
    30 a stage (``stage_pose``, Procedural's 10), each way: closing on the next pose pays and
    drawing back costs as much."""
    cfg = parkour_cfg()
    cfg.terrain.params = {
        **{key: value for key, value in cfg.terrain.params.items() if key != "trailing_skills"},
        "skills": ("hurdle", "climb"), "skill_weights": {"hurdle": 1.0, "climb": 1.0},
        "num_modules": 1, "num_modules_growth": 0,
    }
    cfg.terrain.skill_review_by_failure = ()
    # Levels and stages as step_up_0.0.1-0.0.5 moved them (Procedural promotes at 50% from
    # procedural_0.0.27).
    cfg.terrain.skill_promote_rate, cfg.terrain.skill_demote_rate = 0.75, 0.5
    cfg.terrain.skill_review_shares = {}
    # From Procedural's levels (procedural_0.0.23: hurdle 0.94, climb 0.93), not the task's 0.05: a
    # checkpoint's levels are restored only into the task it trained on, and step_up_0.0.1 began
    # relearning 0.20 m hurdles it passed 95% of the time.
    cfg.terrain.skill_difficulty = {"hurdle": 0.9, "climb": 0.9}
    # Never below 0.7 (0.36 m hurdles, 0.36 m climbs): step_up_0.0.2, failing unclean passes for its
    # levels too, sank both to 0 and lost the tall ones (hurdles 15/30 -> 5/20 at level 1).
    cfg.terrain.skill_level_floor = {"hurdle": 0.7, "climb": 0.7}
    # From step_up_0.0.2 (the user, 2026-11-16: a clean step up, not a stumble saved afterwards):
    # step_up_0.0.1 passed 15/30 top-level hurdles, 9 cleanly, a leg on the face in 17, and both its
    # levels rose on the saved stumbles. A module now passes only if no foot or shin touched its face
    # (clean_step_skills; from step_up_0.0.3 for the speed level alone); each touch costs 20
    # (step_face_touch; feet_stumble's -1 a step made a stumble cost ~2); a foot in the air with the
    # step ahead pays 2 (0.5) for its height up to 0.10 m over the top (0.05): lift it early and high.
    # From step_up_0.0.5 (the user, 2026-11-17) a touch costs 50: at 20 the goal's 200 outweighed a
    # stumble, which now costs about as much as a waypoint.
    # clean_step_skills is Procedural's own from procedural_0.0.25 (parkour_cfg).
    cfg.reward = replace(cfg.reward, stage_pose=30.0, step_face_touch=-50.0, feet_clearance=2.0,
                         feet_clearance_margin=0.10, **dict.fromkeys(CAT_LEAP_REWARDS, 0.0))
    # Trained where it steps cleanly (the user, 2026-11-17, from step_up_0.0.5): the speed levels
    # never below hurdle 2.2 and climb 1.8 m/s, and with them the fifth of modules run slower
    # (skill_speed_slow_share), drawn between the floor and the level. Procedural's own floors
    # from procedural_0.0.25 (parkour_cfg), so inherited here.
    cfg.episode_length_s = 20.0  # a pad, the 2-4 m module and the finish
    cfg.events = replace(cfg.events, stage_sets=("step_climb", "step_hurdle"), stage_set_weights={},
                         climb_stage_share=0.5, module_start_share=0.0, climb_start_share=0.0,
                         stage_motion_share=0.0)
    return cfg


def step_up_speed_cfg() -> ParkourEnvCfg:
    """StepUp speed specialist: train the clean hurdle and climb steps toward 5 m/s, on hurdles and
    climbs 15% taller than Procedural's."""
    cfg = step_up_cfg()
    cfg.terrain.params = {
        **cfg.terrain.params,
        "skill_height_scale": {"hurdle": 1.15, "climb": 1.15},
    }
    # Its speed rules (hurdle and climb caps 3.5 m/s, 0.25 m/s steps up at 75% and down under 50%
    # of a window passed at speed, attempts counted from 90% of the target, 5 m/s at most) are
    # Procedural's own from procedural_0.0.25 (parkour_cfg). At speed it stays stricter, as
    # step_up_0.0.5 trained: tracking 90% of the command within 0.5 m/s (Procedural's 70% within
    # 1.5 m/s from procedural_0.0.26).
    cfg.skill_speed_covered = 0.9
    cfg.skill_speed_gap = 0.5
    return cfg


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


def wall_run_cfg() -> ParkourEnvCfg:
    """The wall-run specialist (2026-11-19, the user): Procedural's body, rules and speed levels on
    courses of one wall run (``mod_wall_run``): a run-up, an open pit 1.2 m long at level 0 and 2 m
    at level 1, a wall along its left to run across on, and a landing platform. Its three waypoints
    are on the run-up's line before the pit, on the wall (reached only with a foot on its face), and
    0.8 m onto the landing. Half the episodes start from one of its stages (``climb_starts.
    WALL_RUN``: run-up, last stride, take-off, plant, stride, cross, push-off, landing), drawn by the stage curriculum
    from the landing back, each aimed at the next waypoint ahead of it and moving at the run's
    speed; the rest run the whole module from the start pad and move its level. Going from pose to
    pose pays 30 a stage (``stage_pose``), as StepUp's does. A good specialist then teaches
    Procedural by distillation, as Climb, CatLeap and StepUp do."""
    cfg = parkour_cfg()
    cfg.terrain.params = {
        **{key: value for key, value in cfg.terrain.params.items() if key != "trailing_skills"},
        "skills": ("wall_run",), "skill_weights": {"wall_run": 1.0}, "num_modules": 1, "num_modules_growth": 0,
    }
    cfg.terrain.skill_review_by_failure = ()
    cfg.terrain.skill_review_shares = {}
    # A specialist's levels and stages, as Climb's, CatLeap's and StepUp's move (Procedural's 50%
    # suits its student).
    cfg.terrain.skill_promote_rate, cfg.terrain.skill_demote_rate = 0.75, 0.5
    # Full noise to explore a move no checkpoint knows, as the cat leap's specialist trained (its
    # student then takes distill.TAUGHT_ACTION_NOISE).
    cfg.terrain.skill_action_noise = {**cfg.terrain.skill_action_noise, "wall_run": 1.0}
    # From 3 m/s up to 5 (the user, 2026-11-18: start around 3 m/s, growing; 2026-11-19: it needs
    # high speeds, probably 5 m/s): 1.5 x base_speed, its speed level's start and floor, rising
    # 0.25 m/s a step to the cap plus skill_speed_headroom, 3.5 + 1.5. Up to speed at the sprints'
    # 3.5 m/s² (2 -> 5 m/s in 3 m; 5.25 m at the 2 m/s² default, past the 4-5 m run-up).
    cfg.skill_speed_factor = {**cfg.skill_speed_factor, "wall_run": 1.5}
    cfg.skill_speed_cap = {**cfg.skill_speed_cap, "wall_run": 3.5}
    cfg.speed_accel_skills = {**cfg.speed_accel_skills, "wall_run": 3.5}
    # From wall_run_0.0.16 (2026-11-24, the user): after a start along the last stride's recorded
    # push, following its joints pays up to 3 a step (motion_tracking) until its last state, 3 steps
    # before the plant: ~0.97 a step for the push replayed, ~0.15-0.2 for wall_run_0.0.15, which
    # passed 0/16 from step 12 and before for 6 h. Up to 66 from the push's first state, ~36 from
    # the stomp (step 11): about a stage_pose stage.
    cfg.reward = replace(cfg.reward, stage_pose=30.0, motion_tracking=3.0, **dict.fromkeys(CAT_LEAP_REWARDS, 0.0))
    cfg.episode_length_s = 20.0  # a pad, the 4-5 m run-up, the pit, the landing and the finish
    # Stage starts neither turned nor moved sideways (Climb's 6 deg and 10 cm): against the wall
    # either sank a foot or hand into its face, or pulled them off it. Half the run-up's starts
    # along its recorded move into the take-off and onto the wall (``step_motions``; the user,
    # 2026-11-20: wall_run_0.0.3 never got from running to the take-off), the rest on its stretch.
    # Three in four episodes from a stage (2026-11-22; half until then): a course start is a whole
    # run-up, 0/20 through wall_run_0.0.8, and the stages that build it need the starts.
    cfg.events = replace(cfg.events, stage_sets=("wall_run",), stage_set_weights={}, climb_stage_share=0.75,
                         module_start_share=0.0, climb_start_share=0.0, stage_motion_share=0.5,
                         stage_velocity_noise=0.2, stage_yaw_range=0.0, stage_lateral_range=0.0)
    return cfg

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
    "Climb": climb_cfg,
    "CatLeap": cat_leap_cfg,
    "StepUp": step_up_cfg,
    "StepUpSpeed": step_up_speed_cfg,
    "WallRun": wall_run_cfg,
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
