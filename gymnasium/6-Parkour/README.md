## Train / play

```bash
cd gymnasium/6-Parkour
source ../.venv/bin/activate
```

One stage at a time:

```bash
1.
caffeinate -i python scripts/train.py Flat --hours 1 --run-name flat_0.0.1

2.
caffeinate -i python scripts/train.py Rough --hours 1 --run-name rough_0.0.1 --resume models/flat_0.0.1/final.zip

3.
caffeinate -i python scripts/train.py Procedural --hours 1 --run-name procedural_0.0.1 --resume models/rough_0.0.1/final.zip

4.
python scripts/play.py Flat                       # random actions
python scripts/play.py Procedural --checkpoint models/<run>/final.zip
python scripts/play.py Procedural --checkpoint models/<run>/final.zip --difficulty 0.3
```

Training options worth knowing:

- Keep Mac running in backpack: `sudo pmset -a disablesleep 1` before the run and `sudo pmset -a disablesleep 0` afterwards.
- Keep Mac running when plugged in: `caffeinate -ims`
- `--subproc` (on by default; `--no-subproc` turns it off, for debugging) steps the
  environments in parallel worker processes instead of one after another in the main process. Rough on an 8-core Mac: 919 → 2250 environment steps/s
- `--max-std` caps the learned action noise, also on a resumed policy before its first
  rollout. Actions are clipped to [−1, 1], so once the noise overshoots the limits nothing in
  the reward pulls it back while the entropy bonus pushes it up: `rough_0.0.2` drifted to a
  std of 2.32 with 66% of its training actions clipped, and reached 4/40 goals at `d` = 1
  with that noise against 10/40 without. Keep `--ent-coef` above 0 with a cap, so the std
  stays near it instead of shrinking. The default is now 0.35: `procedural_0.0.3` and `0.0.4`
  sat at a 0.5 cap for their whole runs, even with the entropy bonus halved.
- `--bounds-coef` (default 0.02, from `procedural_0.0.8`; 0 turns it off) weights an
  action-bounds loss: the squared amount by which each action's mean lies outside [−1, 1].
  The clip made such means free and noise-proof, and the policy had drifted there:
  `procedural_0.0.4`-`0.0.7` kept a median |mean| of 2.2, 88% of hip and knee means outside the
  bounds and the leg targets at the ±57° edge on ~90% of steps, bang-bang control on flat
  ground and at obstacles alike, which is why less noise did not help hurdles, climbs or the
  crumbling bridge. Pulling a mean back to the bound leaves the clipped action unchanged, so
  the noise reaches it again and graded control can be learned. Resuming `procedural_0.0.7`,
  25 updates took the loss from 78 to 78, 57 and 47 per sample at 0.001, 0.02 and 0.1, with
  the KL unchanged; at 0.1 it would outweigh the policy loss for a while. TensorBoard:
  `train/bounds_loss`, `train/mean_beyond_bounds`.

```bash
caffeinate -i python scripts/train.py Rough --run-name rough_0.0.3 \
  --resume models/rough_0.0.2/checkpoint_180958824_steps.zip \
  --max-std 0.5 --hours 8
```

Playback runs at fixed difficulty with the curriculum off. It uses `--difficulty` for every
module when given, otherwise the levels saved in the checkpoint's `.state.json` (for
Procedural, each skill's level averaged over the training workers, so courses look as they
did in training), otherwise the task's starting difficulty, and prints which one it picked. A
skill the checkpoint never trained, such as a newly added module, starts at the task's
starting difficulty (0.05 for Procedural).
Procedural playback courses draw from every module, experimental ones included, but the
trampoline, the wall runs, the vertical ramp and the recovery roll (`play.LEFT_OUT`; name one with
`--skills` to see it), each equally likely, so watching
or evaluating a model shows them all; `--training-mix` draws only
the training skills, also each equally likely, and `--skills <module> ...` names the modules.
Training and the evaluation it runs keep training's practice-weighted mix. Each playback session starts
from a random seed, which it prints (`--seed N` replays that session); until 2026-10-21 every
session started at seed 0, so the same few courses came first each time.

### Tensorflow monitoring:

```bash
python -m tensorboard.main --logdir logs --host 127.0.0.1 --port 6007
```

### Test a specific module skill

```bash
python scripts/play.py Procedural --checkpoint models/procedural_0.0.3/final.zip --skills water_tank
```

### Edit a Climb stage pose by hand

`scripts/edit_climb_pose.py` moves a stage pose (`CLIMB_STAGES` in `g1_parkour/climb_starts.py`)
into MuJoCo's viewer and back. The scene is generated at reset, so export it first:

```bash
python scripts/edit_climb_pose.py export jump --rise 1.0
# prints: python -m mujoco.viewer --mjcf=/tmp/.../edit_jump_1.0.xml  -> run it
```

In the viewer:

1. Press **Space** to pause, then **Simulation → Key 0 → Load key**. Optionally turn off
   **Physics → Disable flags → Gravity**.
2. Adjust joints with the **Joint** sliders (right panel, paused only). Double-click a body, then
   Ctrl + right-drag moves and Ctrl + left-drag rotates the whole robot.
3. Click **Copy pose** (**Copy state** in newer MuJoCo) to copy the `<key qpos=… qvel=…/>`.

Back in the terminal:

```bash
pbpaste | python scripts/edit_climb_pose.py import jump --rise 1.0
```

It prints a `_stage(...)` entry relative to the ledge to paste into `CLIMB_STAGES`, with how far
the pose drifts in 1 s held rigid and the three joints nearest their torque limit. Add
`--keep-velocity` for poses in motion (`run`); otherwise the velocities are zeroed. Use the same
`--rise` for export and import; per-height poses (`crouch`, `run`, `takeoff`) need one round trip
per height.

### Distil the Climb specialist into Procedural

The ledge is trained alone in the `Climb` task (`tasks.climb_cfg`; from 2026-10-27) and taught to
the main policy by distillation (from `procedural_0.0.16`, 2026-11-10):

```bash
caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.14/final.zip \
  --run-name procedural_0.0.16 --distill-from models/climb_0.0.21/final.zip --retain-coef 3.0 \
  --ent-coef 0.001 --hours 10
```

How it works (`g1_parkour/distill.py`, `symmetric_ppo.SymmetricPPO`):

- The student (the resumed Procedural policy) runs its own courses, with ledges in the mix
  (`parkour_cfg`: weight 2.0, starting at the task level 0.05 like any new skill, last in a course
  below level 0.5, reviewed by failure).
  Its PPO training is unchanged on every module, so the old skills stay in practice; a quarter of
  the episodes on a ledge course start from a Climb stage pose, so the student is labelled deep in
  the climb from the first rollouts (`EventCfg.climb_stage_share`).
- The teacher (`--distill-from`, a frozen Climb checkpoint) labels every rollout step on a ledge
  module (`info["module_skill"]`, the skills its `run_config.json` names) with its own action
  means, reading the raw observation through its own `.vecnormalize.pkl`. The states are the
  student's (DAgger: Ross et al. 2011), the labels the teacher's. `--distill-coef` (1.0) times the
  mean squared distance of the student's means from them, over the labelled steps, joins the PPO
  loss like the mirror loss, so the student keeps learning from the reward too (kickstarting:
  Schmitt et al. 2018). Robot Parkour Learning (Zhuang et al., CoRL 2023) built its generalist
  from per-obstacle specialists the same way.
- Both tasks apply the same ledge rules (`tasks.ledge_rules`): the scan rays 0.5 m higher, hands
  that grip the top, Climb's ledge rewards and endings. Checked before the first run: on
  Procedural courses of one ledge `climb_0.0.21` climbs 39/40 at 0.75 m and 37/40 at 1.45 m, as in
  Climb; `procedural_0.0.14` stalls on all 40. On its old courses the lifted scan changes 0.2% of
  `procedural_0.0.14`'s readings (a fallen or crouched torso near a wall) and no result (26/40
  goals with and without, the same modules passed).
- `--retain-coef` (0 by default) adds the same loss toward the resumed checkpoint's own means on
  the steps the teacher leaves (Progress & Compress, Schwarz et al. 2018). Nine-minute smoke runs
  before `procedural_0.0.16` (40 ledge-free courses at 0.0.14's levels, 26/40 for 0.0.14 itself):
  `--distill-coef 10` wrecked the old skills at once (2/40, 26 falls, runs 17/21) while closing the
  ledge gap three times faster; coefficient 1 alone dipped to 20/40 (stairs up 3/8) and with
  `--retain-coef 1.0` 19/40 with the modules themselves near their old rates (stairs up 7/8, runs
  30/32) and the ledge gap closing as fast (0.39 -> 0.20), the retention loss itself 0.01-0.025;
  the same nine minutes without a teacher held 25/40, so the dip is the teacher's doing. The first
  run (`procedural_0.0.16`, 2026-11-11) keeps coefficient 1 with the retention teacher at 3.0, a
  stiffer spring on the old skills; the retention sweep is its first gate.

`procedural_0.0.16` (2026-11-11, ~59M steps) kept its old skills (29/40 ledge-free courses against
0.0.14's 26/40) and climbed from the stage poses (jump 90%, push_up 64%), but never from a run-up
(0/40 at 0.55-1.45 m), and its speed levels sank (stairs up 1.34 -> 0.62 m/s, climb 1.11 -> 0.75,
the ledge's run-up to the 0.5 m/s floor). From `procedural_0.0.17`:

- The teacher labels a ledge only once its wall is within the scan's reach
  (`info["teacher_skill"]`); the run-in before it is left to the retention teacher.
- A quarter of the remaining ledge-course episodes start at the ledge's foot
  (`module_start_share`), and the ledge's run-up is held at 1.8 m/s (`skill_speed_fixed`).
- Speed levels move on their own rates, up at 70% of a window passed at speed and down under 40%
  (`skill_speed_promote_rate`, `skill_speed_demote_rate`), never below what the starting pace asks
  of a skill, nor below 1.0 / 1.5 / 1.0 m/s on climbs, hurdles and stairs up
  (`skill_speed_floors`): played on single modules at level 0.9, 0.0.14 passed 4/40 climbs asked
  for 0.6 m/s and 13/40 at 1.1, 14/40 hurdles at 0.8 and 20/40 at 2.15. The pace's floor is 2.0.
- `--retain-from` names the checkpoint to hold to when `--resume` has already drifted from it.

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.16/checkpoint_1093898536_steps.zip --run-name procedural_0.0.17 \
  --distill-from models/climb_0.0.21/final.zip --distill-coef 3 \
  --retain-coef 1 --retain-from models/procedural_0.0.14/final.zip --ent-coef 0.001 --hours 10
```

### The StepUp specialist: hurdles and climbs (2026-11-16)

`StepUp` (`tasks.step_up_cfg`) is Procedural on courses of one hurdle or one climb, to be distilled
in like Climb and CatLeap (`procedural_0.0.23` passed hurdles 8/20 at level 0.94). Each module has a
pose sequence (`climb_starts.STEP_CLIMB`: plant, step up, drive; `STEP_HURDLE`: plant, step up,
over, step down), made on the modules themselves with `scripts/make_climb_keyframes.py --poses
climb_plant climb_drive hurdle_plant hurdle_over hurdle_step_down`. Half the episodes start from one
of these poses, in stride at the module's speed (the plant with its foot on the floor), drawn by the
stage curriculum from the last pose back; the rest run the whole module and move its level. Going
from pose to pose pays 30 a stage (`stage_pose`, two-sided; Procedural keeps 10).

From `step_up_0.0.2` (2026-11-16): clean steps are pushed for. `step_up_0.0.1` passed 15/30 top-level
hurdles but only 9 cleanly, a foot or shin on the face in 17, and its levels and speeds rose on the
saved stumbles. Each touch of a hurdle's or climb's face costs 20 once (`step_face_touch`), and a
foot in the air with the step ahead pays 2 for its height up to 0.10 m over the top
(`feet_clearance`). A `lift` pose joined each sequence, the lead knee halfway up a stride before the
plant, and the plant's lead foot is now ~0.13 m over the top's height (0.01 m before).

`step_up_0.0.2` also failed unclean passes for the difficulty level and added a `hover` pose (the
foot 4 cm over the top): both levels sank to 0 within 2 h, where a shin still dragged over the
0.20 m hurdle's edge on 11/20 runs, and the tall steps were lost (hurdles 15/30 -> 5/20 at level 1),
while `hover`, 5-7 cm from the step-up, was a second reward for one place. From `step_up_0.0.3` a
clean pass is needed only for the speed level (`clean_step_skills`), the levels never fall below 0.7
(`skill_level_floor`), and `hover` is gone. The plant starts are states along recorded clean,
upright step-ups (`scripts/make_step_motions.py`, `g1_parkour/step_motions.py`; no leg on the face,
the torso within 35 deg of upright): the climb's from the plant to the drive on the top, the
hurdle's from the plant over the wall, joints moving as they were.

From `step_up_0.0.5` (2026-11-17): a touch of a face costs 50 (20 until then, outweighed by the
goal's 200), and the speed levels never go below hurdle 2.2 and climb 1.8 m/s (Procedural's 1.5 and
1.0), so the fifth of modules run slower stay near where it steps cleanly. The climb's plant starts
passed 0% in `step_up_0.0.4`: its recorded move, made for the old plant pose, ran on past the hover
and step-up poses added on 11-17, and the move's own reverse curriculum kept drawing its last state,
past the face and moving backward. It is gone; a climb plant start is the plant pose in stride, as
the lift's is (5/12 with `step_up_0.0.4`, against 1/12). The hurdle keeps its recorded move.

```bash
caffeinate -i python scripts/train.py StepUp --resume models/procedural_0.0.23/final.zip \
  --run-name step_up_0.0.1 --ent-coef 0.001 --max-std 0.35 --hours 6
```

### StepUp speed specialist

`StepUpSpeed` starts from StepUp's trained policy, with hurdle and climb height ranges scaled by
15%. It uses each skill's speed curriculum up to 5 m/s in 0.25 m/s increments. A promotion requires
75% of the 20 eligible module attempts to pass cleanly, with the speed profile reaching 90% of the
requested speed, at least 90% coverage, and mean shortfall no greater than 0.5 m/s. The inherited
velocity-tracking reward and speed-shortfall penalty pay for matching the command; the fifth of
modules sampled slower than their speed level do not count as speed attempts.

```bash
caffeinate -i python scripts/train.py StepUpSpeed \
  --resume models/step_up_0.0.4/final.zip \
  --run-name step_up_0.0.5 --timesteps 10000000000 --hours 5
```

### Distil the CatLeap specialist too (from `procedural_0.0.23`, 2026-11-15)

> `cat_leap_0.0.6` saved no `final.zip`; its last checkpoint (`checkpoint_2046450072_steps.*`) was
> renamed to `final.*` on 2026-12-07. The old names are links to it, so the commands below still run.

`--distill-from` takes several checkpoints (`distill.TeacherSet`): each labels the modules of the
skills its own run trained, Climb's the ledge and CatLeap's the cat leap; their skills may not
overlap. The cat leap is in Procedural's default mix (`parkour_cfg`: weight 2.0, last in its
course under level 0.5, half its reviews by failure, the specialist's fixed 2.6 m/s run-up, a stage
start set of its own) with the specialist's leap-only rewards (`tasks.CAT_LEAP_REWARDS`: reach,
arms, legs, knee drive, wall push and push power, all paying on a leap alone, so Climb's ledges
are untouched). Its teacher labels from the scan's reach before the take-off edge
(`info["teacher_skill"]`), where the jump is made; the run-in before it is the retention
teacher's. Checked first: the specialist passes the same episodes on Procedural's cat-leap courses
as on its own (8/10 at d = 0.5, 6/10 at d = 1, the 2.4 m gap).

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.21/final.zip --run-name procedural_0.0.23 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
  --distill-coef 3 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
  --retain-skip climb hurdle --ent-coef 0.001 --max-std 0.35 --hours 10
```

TensorBoard: `train/distill_share` (the share of rollout steps labelled), `train/distill_loss`
(the mean squared distance on them: ~0.2 to start, the student's arms nowhere near the
teacher's; it should fall within the first updates), `skill_difficulty/ledge`,
`skill_pass_rate/ledge`, `skill_speed/ledge` (and `/cat_leap`), and the other skills' pass rates for regressions.
Evaluate the student on ledges alone (`play.py Procedural --checkpoint ... --skills ledge
--difficulty 0.9 --viewer none --episodes 40 --seed 1000`, against the teacher's 37/40) and on the
other modules at its saved levels (`--training-mix`, or the scratch regression sweep against
`procedural_0.0.14`: 26/40 goals on 40 ledge-free courses at seed 1000).

### Three teachers, an equal mix and StepUpSpeed's speed rules (`procedural_0.0.25`, 2026-11-17)

- **Teachers:** Climb's for the ledge, CatLeap's for the cat leap and `step_up_0.0.5` (StepUpSpeed) for
  the hurdle and climb. The retention teacher, `procedural_0.0.14`, keeps the rest and skips the hurdle
  and climb. On courses of eight level-1 hurdles in Procedural (seed 1000, 20 courses) the step-up
  teacher reached the goal 10 times (73% completion) and `procedural_0.0.24` 0 times (17%); on climbs
  12 (84%) against 7 (60%).
- **An equal mix:** every skill weighs 1.0, the taught ones (hurdle, climb, ledge, cat leap) 1.1 and
  the gap 1.05, with no scaling by level (`skill_maintain_share` None): 4.1% of modules each, 4.5% for
  the taught ones. At `procedural_0.0.24`'s levels the old weights gave the gap (level 0) 26% of
  modules, the cat leap 16%, and 14 mastered modules about 1% each.
- **StepUpSpeed's speed rules for every skill:** an attempt counts once the speed profile asked 90% of
  the module's target, and is at speed when it passed tracking 90% of the command, within 0.5 m/s;
  a hurdle or climb only counts if no foot or shin touched its face (`clean_step_skills`). The hurdle
  and climb get StepUp's floors (2.2 and 1.8 m/s, where their teacher trained) and its 3.5 m/s caps.
  StepUpSpeed now inherits these settings from Procedural.

`procedural_0.0.24` stopped after 9.2 of its 10 hours without a `final.zip`, so this run resumes its
last checkpoint:

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.24/checkpoint_1427222808_steps.zip --run-name procedural_0.0.25 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
    models/step_up_0.0.5/final.zip \
  --distill-coef 3 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
  --retain-skip climb hurdle --ent-coef 0.001 --hours 9
```

`procedural_0.0.25` (stopped after 8.8 h when the Mac's login session ended; last checkpoint
`checkpoint_1478523088_steps`), played on single modules at its own levels and speeds against
`procedural_0.0.24` on the same courses and commands (40 each, seed 1000): hurdle 33 vs 29, climb 36
vs 33, rubble 35 vs 31, crumbling bridge 38 vs 34, the rest within a few, but the **cat leap 27 vs 33**.
The gap (level 0) and the cat leap (level 0) never promoted. Under the stricter rules most speed levels
fell (run 4.25 -> 3.53 m/s, rubble 3.69 -> 2.38), and the hurdle and climb sat on their floors: they
pass at speed only ~20% of the time.

### More teacher pull and more cat leaps (`procedural_0.0.26`, 2026-11-18)

- `--distill-coef` takes one value per `--distill-from` teacher, in its order: each teacher's rows
  weigh that much (`distill.Teacher.weight`). The loss is the mean over the labelled rows of weight
  times distance, so with one value, or 0/1 weights, it is as before; a heavier teacher pulls harder.
  The logged `distill_loss` includes the weights.
- Spawn weights: hurdle, climb, ledge and rubble 1.3 (~5% of modules each), the cat leap 2.0
  (~7.6%), the gap 1.05, the rest 1.0.
- A gentler speed rule: an attempt is at speed when it passed tracking 70% of the command (90% in
  `procedural_0.0.25`), within 1.5 m/s of it, 30% of the 5 m/s ceiling, so the 70% alone decides.
  Attempts still count only once the command reached 90% of the target, and hurdles and climbs only
  when clean. StepUpSpeed keeps its 90% within 0.5 m/s, as `step_up_0.0.5` trained.

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.25/checkpoint_1478523088_steps.zip --run-name procedural_0.0.26 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
    models/step_up_0.0.5/final.zip \
  --distill-coef 3 6 5 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
  --retain-skip climb hurdle --ent-coef 0.001 --hours 4
```

Halfway (1 h 50 min, ~10M steps), played back as `procedural_0.0.25` was: mixed courses 17/40 goals
(9/40), cat leap 32/40 (27), hurdle 35 (33), climb 35 (36), the rest within a few. Speed levels rose
on every module whose speed can change (run 3.53 -> 4.91 m/s), but the robot runs ~75-85% of those
commands. Hurdles still count as at speed only 3 times in 36 (a foot or shin on the face), so their
level stays at the 2.2 m/s floor. Cat leaps pass 32/40 noise-free but 21/40 at full noise (~41% in
training), under the 75% that moves a level. For the next run:

- Lower action noise where it breaks a learned module (40 each, noise-free vs at training's noise):
  the cat leap (32 vs 21), water tank (40 vs 13), spinning barrel (39 vs 24), rubble (35 vs 24) and
  air vent (40 vs 29) train at 0.6, the ledge (39 vs 26 already at 0.6) at 0.5. The other modules
  lost 0-6 of 40. The Climb and CatLeap specialists keep the 0.6 and 1.0 they trained at.
- A faster gap setting alone does not help: set to 3.0, 3.5, 4.0 or 4.5 m/s, the command on the
  approach averaged only 2.77-2.96 m/s (the speed profile's acceleration over a short run-up), the
  student ran 2.45 m/s every time and passed 21-22/40 (the rest fall into the pit). The gap needs a
  longer run-up and a policy that tracks it, or its own specialist.
- A module a teacher labels trains at `distill.TAUGHT_ACTION_NOISE` (0.5) when the task sets no
  scale for it (`distill.with_taught_action_noise`, applied by `train.py --distill-from`).
- Levels move up at 50% of training attempts passed and down under 30% (75% / 50% until now): the
  ~70% goal is for noise-free evaluation, and training's noisy attempts pass 10-40 points less
  often. The stage curricula follow; the speed levels keep 75% / 50%; the Climb, CatLeap and StepUp
  specialists keep 75% / 50%.
- `train.py` restores SIGINT (ignored in a run started in the background with `&`, so `kill -INT`
  did nothing to 0.0.26) and takes SIGTERM the same way: both save `interrupted.zip`.

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.26/final.zip --run-name procedural_0.0.27 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
    models/step_up_0.0.5/final.zip \
  --distill-coef 3 6 5 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
  --retain-skip climb hurdle --ent-coef 0.001 --hours 4
```

### No more pace, and one log line per module (2026-11-19)

- The pace, a course-wide speed curriculum (`pace`, `pace_range`, `pace_step`, `pace_window`,
  `pace_promote`, `pace_demote`, `pace_skills`), is gone: once every module had its own speed
  level it set only the start and finish pads and sat at its 2.0 m/s floor (2.05 in
  `procedural_0.0.27`). `base_speed` (2.0 m/s) keeps what it fixed: each module's speed level
  starts and bottoms out at `base_speed` times its factor (at most its cap), and the pads ask
  `base_speed` times `default_speed_factor`. A saved state's `"pace"` is dropped on restore.
- `train.py` prints the restored levels (the workers' mean) and the fixed-course evaluation's levels
  one line per module and measure (`train.format_levels`):

```text
air_vent d=1.00
air_vent s=4.40
```

### procedural_0.0.28: more cat leaps (2026-11-19)

- The cat leap's spawn weight goes 2.0 -> 3.0 (~7.6% -> ~11% of modules): `procedural_0.0.27`
  moved its level from 0 to 0.36 but passed only 14/40 there without noise.
- 2 hours from `procedural_0.0.27`, otherwise as 0.0.27 (no pace since this run).

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.27/final.zip --run-name procedural_0.0.28 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
    models/step_up_0.0.5/final.zip \
  --distill-coef 3 6 5 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
  --retain-skip climb hurdle --ent-coef 0.001 --hours 2
```

### procedural_0.0.29-0.0.30: the double wall run and the vertical ramp (2026-12-03/04)

- **`procedural_0.0.29`** (9 h from 0.0.28, 33M steps): both modules joined Procedural with their
  teachers (`wall_run_double_0.0.1`, `vertical_ramp_0.0.7`), at weight 1, action noise 1.0 and
  distill coefficient 1 each. Training passed neither once, so both levels sank to 0 and the ramp's
  speed sat at its 3.0 m/s floor. Old skills held: completion 0.44 vs 0.0.28's last five 0.47. The
  cat leap rose from level 0.55 to 0.75.
- **Played inside Procedural, level 0, 16 each:**

  | | Noise-free | At training's noise |
  |---|---|---|
  | `wall_run_double_0.0.1` (teacher), 4.5 m/s | 15 | 13 |
  | `procedural_0.0.29`, double wall run, 4.5 m/s | 0 | – |
  | `vertical_ramp_0.0.7` (teacher), 3.0 / 4.3 m/s | 16 / 13 | 11 (3.0) |
  | `procedural_0.0.29`, vertical ramp, 3.0 / 4.3 m/s | 5 / 12 | 0 (1.0), 1 (0.5) |

  The teachers pass in Procedural's environment, and the observations are identical. The student
  learned most of the ramp, but its noise (at the 0.35 cap on every joint) hid it from training, at
  the wrong speed. It never learned the double wall run.
- The vertical ramp's rules had raised `skill_speed_max` 5.0 -> 5.5 for every Procedural skill
  (run 5.3, icy slide 5.5 m/s in 0.0.29). It is back to 5.0; only the specialist has 5.5.
- **`procedural_0.0.30`** (8 h from 0.0.29, 2026-12-04 16:41):
  - weight 2 for each new module;
  - the taught noise 0.5 (`distill.TAUGHT_ACTION_NOISE`; the specialists keep 1.0);
  - speeds fixed at the teachers' final levels (`skill_speed_fixed`: double wall run 5.0, vertical ramp
    4.3), as the ledge and cat leap;
  - distill coefficients 6 and 5, as the cat leap and step-up.

  Judge it by noise-free play per module, not by the training pass rate.
- **`procedural_0.0.30` result** (final 2026-12-05 00:42, 37M steps; played inside Procedural, 16 each):
  - **Vertical ramp:** training pass 0.06 -> 0.37, level 0 -> 0.1. Noise-free 6/16 at 4.3 m/s, 9/16 at
    noise 0.5.
  - **Double wall run:** still 0/16, every one off the course. The student takes off at ~3.5 m/s and
    never puts a foot on the first wall; the teacher takes off at ~4.0-4.5 m/s and plants its left foot
    on it. Every stage start up to the first wall's plant passes 0%; every one after it passes.
  - **Ledge regressed:** at level 0.95, 1/16 vs 0.0.29's 8/16. Its training pass fell to 0.14 in the
    first quarter and was back to 0.40 by the end, its level at 0.66-0.72; its share of steps is
    unchanged. Cause unproven.
  - **Sprint held:** 16/16 at 5 m/s, as 0.0.29.
- **Why the students lag their teachers** (2026-12-07, `procedural_0.0.30`, noise-free in Procedural,
  20 each; teacher vs student):

  | Module (teacher) | At the student's level | At the teacher's level |
  |---|---|---|
  | hurdle, climb (`step_up_0.0.5`) | 20 vs 20, 20 vs 19 (1.0) | same |
  | vertical ramp | 17 vs 14 (0.1) | 20 vs 0 (1.0) |
  | cat leap | 17 vs 12 (0.75) | 13 vs 3 (1.0) |
  | ledge (`climb_0.0.21`) | 20 vs 13 (0.75) | 19 vs 4 (0.9) |
  | double wall run | 18 vs 0 (0) | 19 vs 0 (1.0) |

  1. **The updates are starved.** PPO's KL early stop (`target_kl` 0.02, stopping at 0.03) ends almost
     every update after ~11 of its 320 possible gradient steps (2048 steps × 8 envs / 256 × 5
     epochs). So ~80% of each rollout's teacher labels are never trained on. It is the same in every
     distillation run (0.0.29 13, crouch_start_0.0.3 12). Without a teacher, `vertical_ramp_0.0.7`
     (lr 1e-4) took 37 and `wall_run_double_0.0.1` (lr 2e-5) 288. The KL is measured under each
     row's scaled noise: taught modules train at 0.5-0.6, so moving their action means costs 3-4×
     the KL, and those are the rows the distill loss moves.
  2. **The student never trains at the teacher's levels.** A taught module's level rises only on the
     student's own noisy passes (50%), so it sees the ledge at 0.66-0.75, never at 0.9, though the
     teacher could label any level.
  3. **It never reaches the phase it must learn.** On the double wall run it never touches the first
     wall, so its only labels there come from stage starts that fail at once. Its actions differ
     from the teacher's by 0.30-0.42 (mean squared, per dimension) on the walls. The learned hurdle
     differs by 0.015-0.03; the ledge, cat leap and ramp by 0.04-0.13.
- **Fix for the starved updates** (2026-12-07; `symmetric_ppo.py`). One rollout of 0.0.30 (8 × 2048 steps)
  with its teachers, the same update replayed from the same weights; each teacher's action error after it:

  | | Steps | Vertical ramp | Double wall run | Cat leap | Ledge | Retention |
  |---|---|---|---|---|---|---|
  | before the update | – | 0.0771 | 0.1478 | 0.0551 | 0.0721 | 0.0091 |
  | as trained until now | 12 | 0.0768 | 0.1472 | 0.0548 | 0.0729 | 0.0091 |
  | KL stop on unlabelled steps | 27 | 0.0757 | 0.1466 | 0.0548 | 0.0735 | 0.0091 |
  | + 1 supervised pass | 55 + 64 | 0.0616 | 0.1292 | 0.0503 | 0.0672 | 0.0090 |
  | + 2 supervised passes | 34 + 128 | 0.0569 | 0.1171 | 0.0472 | 0.0638 | 0.0087 |

  - The early stop now goes by the KL of the steps no teacher labels (`--kl-taught` for the old rule);
    `train/approx_kl_taught` and `train/approx_kl_untaught` log both.
  - After PPO's update, `--distill-epochs` (default 1, only with teachers) passes over the rollout on the
    distillation losses alone, outside the KL stop, as Phasic Policy Gradient's auxiliary phase. The
    teachers' and the retention teacher's labels together: trained on the teachers' alone the retention
    error rose 0.0091 -> 0.0216 in 320 steps. Logged as `train/distill_phase_steps`,
    `train/distill_phase_loss` and `train/retain_phase_loss`.
  - The 256 × 256 policy can hold the teachers: 1280 supervised steps (lr 3e-4) on one rollout took the
    double wall run's error 0.148 -> 0.052, the ramp's 0.077 -> 0.031, the cat leap's 0.055 -> 0.025.
- **Procedural's learning rate 5e-5, two supervised passes** (`train.py` `TASK_DEFAULTS`, 2026-12-07). The
  same replayed update, PPO's part alone: at 1e-4 it stopped after 34 steps and left PPO's clipped
  objective lower than it started (-0.005 on the steps no teacher labels). A `target_kl` of 0.05 took
  all 320 steps and gained +0.037, at a KL of 0.031. 5e-5 took all 320, gained +0.036 and stayed at a KL
  of 0.017, so the KL limit stays at 0.02. With two passes at 5e-5 each teacher's error fell further
  than with one at 1e-4 (vertical ramp 0.0606 vs 0.0622, double wall run 0.125 vs 0.129). Every other
  task keeps 1e-4 and one pass (`--distill-epochs`, default 1 wherever there are teachers).
- **Each module pays its teacher's rewards** (`ParkourEnvCfg.skill_rewards`, 2026-12-07, the user). On a
  module of a taught skill the reward settings switch, at each step's start, to the teacher's run's
  where they differ (`env.reward_cfg`); everywhere else `cfg.reward` as before. `train.py` fills them from
  each `--distill-from` run's `run_config.json` (`distill.with_taught_rewards`; only terms the code still
  has, a task's own entries win) and prints them at the start. For 0.0.31's teachers:
  - double wall run: `wall_plant_speed` 40, `stage_pose` 30, `motion_tracking` 3, the ledge terms 0;
  - vertical ramp: `wall_plant_speed` 40 at 3.5-4.5 m/s, `touchdown_reach` 40, `ledge_foot`,
    `grip_arm_effort` -2, `stage_pose` 30, `stage_pose_skip` 4, `ledge_arms`/`ledge_legs` 0,
    `foot_wall_impact` -2, `get_up_time` 0;
  - cat leap: `foot_wall_impact` -2;
  - hurdle and climb (step-up): `feet_clearance` 2.0 (margin 0.1), `step_face_touch` -50, the ledge terms 0;
  - ledge (`climb_0.0.21`): nothing, its differing terms have all been renamed or retired since.
- **A shorter command** (2026-12-07). Procedural's teachers and their coefficients are `train.py`'s
  `PROCEDURAL_TEACHERS`, used unless `--distill-from` names others (`--no-teachers` for none). A new
  specialist joins with one line there, and its noise, rewards and supervised passes follow on their own.
  `--retain-coef 3` (when resuming) and `--ent-coef 0.001` are Procedural's defaults. `--retain-skip` is
  not needed for taught skills: the retention teacher already leaves every step a teacher labels. And
  `train.py` holds off idle sleep itself (`caffeinate -i -w` on its own process), so the prefix is
  optional:

  ```bash
  python scripts/train.py Procedural --resume models/procedural_0.0.30/final.zip --run-name procedural_0.0.31 \
    --retain-from models/procedural_0.0.29/final.zip --hours 8
  ```

- **`procedural_0.0.31`** (8 h from 0.0.30, 2026-12-07 11:17, started by the user with the full flags,
  the same settings): learning rate 5e-5, two supervised passes, the KL stop on unlabelled steps, each
  module paying its teacher's rewards. First updates: 25-150 PPO steps (0.0.30: ~11) plus 128
  supervised, KL 0.017-0.019 on the unlabelled steps.
  - **At 3.9 h** (checkpoint_1614115824, noise-free in Procedural, 20 each; 0.0.30 and the teacher in brackets):
    vertical ramp 18/20 at level 0.1 (14, teacher 17) and 19/20 at 0.4 (15); ledge 11/20 at 0.9 (4, teacher
    19); cat leap 12/20 at 0.75 (12) but 0/20 at 1.0 (3); hurdle 19/20, sprint 20/20 at 5 m/s; double wall
    run still 0/20 (every first-wall stage 0% in training too). Teacher error in training 0.37 -> 0.30.
    Its training evaluation fell (success 0.03 vs 0.11) as its levels moved (vertical ramp 0.06 -> 0.37,
    cat leap 0.72 -> 0.53); on the same 30 courses at 0.0.30's levels it reached 6 goals to 0.0.30's 5.
- **`procedural_0.0.32`** (8 h from 0.0.31, 2026-12-07, the user's plan): the double wall run's first wall.
  0.0.31 never reached it from the run-up, so its labels there came only from stage starts that fail at
  once. Two changes:
  - **more practice starts on the first wall**: `wall_run_double_a` is drawn 4x as often as the other
    stage sets for a stage start (`EventCfg.stage_set_weights`, `tasks.procedural_cfg`);
  - **the teacher drives part of the attempts** (`SymmetricPPO.teacher_drive`, new; DAgger with mixing,
    Ross et al. 2011): on a taught module, an attempt entered afresh is driven by the teacher at a share
    that starts at 0.5 (`train.TASK_DEFAULTS`, `--teacher-drive`) and falls linearly to 0 over 20M steps
    (`--teacher-drive-steps`); a driven attempt hands control back with probability 0.01 a step
    (`--teacher-handover`, ~2 s on average), so the student carries on from states along the teacher's
    way. Driven steps take the teacher's action means in place of the policy's; they are kept as labels
    for the distillation loss but left out of PPO's surrogate, clip fraction, advantage normalisation and
    the KL stop (off-policy). Logged as `train/teacher_drive_share` and `train/teacher_driven_steps`.
    Any future teacher benefits, not just this one.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.31/final.zip \
    --run-name procedural_0.0.32 \
    --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/final.zip models/step_up_0.0.5/final.zip \
      models/wall_run_double_0.0.1/final.zip models/vertical_ramp_0.0.7/final.zip \
    --distill-coef 3 6 5 6 5 --retain-coef 3 --retain-from models/procedural_0.0.29/final.zip \
    --retain-skip climb hurdle cat_leap step_up wall_run_double vertical_ramp --ent-coef 0.001 --hours 8
  ```
- **`procedural_0.0.32`, the result** (8 h of awake time over 21 h: the Mac slept all night with the lid
  shut; `--hours` goes by `time.monotonic`, which stops in sleep): the drive ran its schedule, 0.5 → 0
  over 20M steps, 3–6% of all steps driven while on. In training the double wall run's first-wall stages
  stayed at 0% and its pass rate 7%; the other skills held (cat leap 100%, hurdle 75%, vertical ramp 54%).
  **But played noise-free on a single double-wall-run course at d = 0, 0.0.32 plants on the first wall
  8/10 and finishes 2/10** (the teacher: 10/10 and 7/10; 0.0.31 never planted). The drive transferred the
  plant; what is missing is robustness at the mixed course's levels and under noise.
- **`procedural_0.0.33`** (the user, 2026-12-08): a longer, slower drive, and the module seen more often.
  - the share is **held at 0.5 for 10M steps, then falls to 0 over 40M** (`--teacher-drive-hold`, new);
  - **handover 0.005** (~4 s on average), so the student takes over at the wall rather than mid run-up;
  - `wall_run_double` at **weight 4** in the mix (was 2) while the first wall is learned;
  - the wall plants are now counted **by whose hand they came under** (`info["wall_plant"]`,
    `train/wall_plants_driven` and `train/wall_plants_own`): the direct check that driven attempts reach
    the plant and that the student's own plants rise as the drive fades.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.32/final.zip \
    --run-name procedural_0.0.33 \
    --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/final.zip models/step_up_0.0.5/final.zip \
      models/wall_run_double_0.0.1/final.zip models/vertical_ramp_0.0.7/final.zip \
    --distill-coef 3 6 5 6 5 --retain-coef 3 --retain-from models/procedural_0.0.29/final.zip \
    --retain-skip climb hurdle cat_leap step_up wall_run_double vertical_ramp --ent-coef 0.001 \
    --teacher-drive 0.5 --teacher-drive-hold 10000000 --teacher-drive-steps 40000000 --teacher-handover 0.005 --hours 8
  ```
- **Reward terms that differ from the teachers'** (Procedural vs each teacher's run; the rest match or are
  newer than the teacher): `wall_plant_speed` 0 vs 40 (double wall run, vertical ramp); `stage_pose` 10 vs
  30 (both); `motion_tracking` 0 vs 3 (double wall run); `touchdown_reach` 0 vs 40, `stage_pose_skip` 0 vs 4,
  `ledge_foot` off vs on, `ledge_arms`/`ledge_legs` 20 vs 0 (at the ramp's lip), `grip_arm_effort` 0 vs -2
  (vertical ramp); `foot_wall_impact` 0 vs -2 (cat leap, vertical ramp); `feet_clearance` 0.5 vs 2.0,
  `step_face_touch` 0 vs -50 (step-up, whose hurdle and climb were learned all the same).

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/procedural_0.0.29/final.zip --run-name procedural_0.0.30 \
  --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
    models/step_up_0.0.5/final.zip models/wall_run_double_0.0.1/final.zip models/vertical_ramp_0.0.7/final.zip \
  --distill-coef 3 6 5 6 5 --retain-coef 3 --retain-from models/procedural_0.0.29/final.zip \
  --retain-skip climb hurdle cat_leap step_up wall_run_double vertical_ramp --ent-coef 0.001 --hours 8
```

### Wall Run: the module, its poses and the WallRun task (2026-11-18/19)

A horizontal wall run (`terrain.parkour.mod_wall_run`, experimental, in no Procedural mix): a 4-5 m run-up,
an open pit 1.2 m long at d = 0 (0.5 m until wall_run_0.0.3) and 2.0 m at d = 1, a 2 m wall, 0.4 m thick (1 m for wall_run_0.0.2 and 0.0.3), along its left or right side (at random)
(`WALL_RUN_FACE` 0.8 m left of the centre line, from 1.5 m before the pit to 1 m past it: 3.0 m long at d = 0, 4.5 m at d = 1), and a
landing platform 2.8-3.2 m long. Waypoints: on the run-up 0.45 m off the wall 0.4 m before the pit
(`climb_starts.WALL_RUN_LINE`, the take-off's line; 0.3 m until 2026-11-20),
on the wall over the pit's middle 0.1 m off the face (so the run-up is pulled into the wall; 0.55 m for wall_run_0.0.4, 0.3 m before) and 0.9 m up (reached by a foot on the face alone, at any distance from it since 2026-11-20, at least 0.25 m
over the platform and past the pit's start, `ParkourEnv._foot_on_wall`, so the pit is not simply jumped), 0.8 m onto the landing,
and the landing platform's end (every module's last waypoint is its end, a metre past its last
hazard plus the waypoint radius).

Its seven stage poses (`climb_starts.WALL_RUN_STAGES`, the last first), from parkour coaching
([Wikibooks: Tic Tac / wall run](https://en.wikibooks.org/wiki/Parkour/Basic_Moves/Tic_Tac),
[WonderHowTo: wall run](https://parkour.wonderhowto.com/how-to/wall-run-parkour-freerunning-269617/)),
sketched as stick figures in `results/wall_run_poses/` (`sketch_wall_run_poses.py`), then set on
the G1 by `scripts/make_climb_keyframes.py --poses wall_last_stride wall_takeoff wall_plant wall_stride wall_cross
wall_push wall_land --render results/wall_run_poses/sim` against a 1.2 m pit (renders numbered in
run order, `1_wall_last_stride.png` to `7_wall_land.png`; the sketches have no last stride and start at the take-off):

| Stage | Pose | Touches | Start velocity (m/s) |
|---|---|---|---|
| `wall_last_stride` | the outside (right) foot touching down where the take-off pushes off it, hips 6 cm lower behind it, turned ~10 deg toward the wall 0.48 m off it, inside leg trailing, inside arm forward with the elbow tucked (2026-11-20) | right foot on the run-up | run's speed on, 0.5 into the wall, 0.3 down |
| `wall_takeoff` | last push off the outside (right) foot 0.5 m before the pit, hips 0.46 m from the face and turned ~10 deg (chest ~18 deg) toward it, inside knee driven at the wall, arms up | right foot on the run-up | run's speed on, 1.0 into the wall, 1.0 up |
| `wall_plant` | inside foot 0.46 m up the face, inside hand on the wall, elbow bent to take the impact, leaning away over the pit, right knee driven close beside the left | left foot, left hand | run's speed on, 0.8 in, 0.5 up |
| `wall_stride` | right foot planted ahead, body turned ~35 deg to the wall (square, the hips cannot cross a foot over), leaning away, left foot just off behind | right foot, left hand | run's speed on, 0.5 in, 0.4 up |
| `wall_cross` | second wall step: the left foot swung past the right leg onto the face 0.27 m past the right's plant, right foot trailing, left hand still on the wall, right arm forward | left foot, left hand | run's speed on, 0.25 in, 0.3 up |
| `wall_push` | last push off the face (off `wall_cross`'s foot), near-straight leg, arms thrown at the landing | left foot at 3 mm | run's speed on, 0.8 out, 0.3 up |
| `wall_land` | right foot on the ball under the knee 0.69 m past the pit, knees bent, arms forward | right foot on the landing | run's speed on, 0.3 out, 0.6 down |

`tests/test_wall_run.py` places each on a fresh course and checks those contacts.

The start velocities follow the user's rule (2026-11-19): a wall run works only with momentum into
the wall, upward and forward. The take-off runs into the wall hardest, each wall step turns some of
that outward, and the push turns all of it outward toward the landing. Until then the plant and the
stride started with nothing into the wall.

The wall is brick on every side (face, back, ends and top, `_brick_skin`) with a "WALL RUN" graffiti
piece on the face over the pit (runner, chevrons pointing the way), drawn by `scripts/make_wall_art.py`
into `assets/`. Both are decoration: planes 2 mm off the wall, in the scene and its textures loaded only when it renders (`scene.VISUAL_ASSETS`), so
training never sees or loads them. MuJoCo 3.3 draws a texture's transparent pixels in their
colour, so the piece sits on an opaque plaster panel.

The **WallRun** task (`tasks.wall_run_cfg`, 2026-11-19) trains it alone, like CatLeap and StepUp:

- One wall run per course, from level 0.05 (a 1.24 m pit); levels move at 75% / 50% of a window of
  20 whole runs passed, as the other specialists'.
- Half the episodes start from a pose (`climb_starts.WALL_RUN`), drawn by the stage curriculum
  from the landing back to a run-up start (`wall_run_up`: Climb's running stride on the floor 1.1-3 m
  before the pit, `StageSet.start_x`, 0.45 m off the face, a foot planted; or, half the time, a state
  along its recorded move, below), each moving at the run's commanded speed and aimed at the first waypoint
  ahead of it. The poses, made on a 1.2 m pit, are fitted to each pit (`StageSet.fit_to_pit`):
  the take-off as made, the plant, stride and cross spread with the pit's length, the push and
  landing kept as far past it as made. Made on a left wall, mirrored on a right one (`StepActor.
  mirror`), and never turned or moved sideways (that sank a foot or hand into the face).
- Going from pose to pose pays 30 a stage (`stage_pose`, StepUp's), measured from the wall's face
  (`StageSet.lateral`), so the body's distance from the wall counts: every other stage set's poses
  are scored from the robot's own line, where a sideways move changes nothing. The cat leap's
  rewards are off.
- `stage_pose` (and `stage_pose_two_sided`) was `ledge_pose` until 2026-11-19 (the user): it scores
  every specialist's stage poses, not only the ledge's. TensorBoard shows it as `stage_pose` from
  then on.
- Speed from 3 m/s (1.5 x `base_speed`, its floor) up to 5 m/s (cap 3.5 + headroom 1.5), the
  sprints' 3.5 m/s² ramp, so the 4-5 m run-up reaches it. Full exploration noise (1.0).
- procedural_0.0.28, never trained on it, at level 0.05: the take-off 3/16 runs, the plant 0/8, the
  stride 5/8, the cross, push and landing 8/8.
- wall_run_0.0.1 (2026-11-19, stopped after 1.6 h, ~5.5M steps): from the poses the take-off passed
  93%, plant 75%, the rest 100%, but from the course start 0/20 in every eval. It reached the
  run-up's waypoint and fell at the edge, first into the pit, then forward on the platform. Three
  causes, fixed for wall_run_0.0.2: the scan (0.4 m to either side) never saw the wall from 0.45 m
  off it; the wall waypoint, 0.2 m up, read like any floor waypoint across a gap (1.05 m under the
  pelvis, against 1.25 m); and nothing started between running and the take-off pose. The wall is
  now 1 m thick so the scan reads one wall, not a 0.2 m ridge with a drop behind it.
- Planted starts (`StageSet.planted`) settle their foot on the floor on any obstacle from
  2026-11-19; until then only a ledge's did, so the step-ups' and the wall run's kept their feet
  where the jitter left them.
- wall_run_0.0.2 (2026-11-19 18:17, 4 h, ~23M steps): the new start velocities worked: every pose
  from the take-off on passed 100%. The run-up start passed 0% and the course 0/20 (all
  bad_orientation). From the run-up it leaned and pitched forward from ~1.5 m out and dove. On a
  0.5 m pit the dive paid: one run's torso reached the landing's waypoint, another's foot brushed
  the wall 0.25 m before the edge, which counted as the wall waypoint. For wall_run_0.0.3 (8 h,
  resumed from 0.0.2): the pit is 1.2 m at d = 0, the poses' own; a wall foot counts only past the
  pit's start; and run-up starts are drawn 0.8-3 m before the pit (2-3 m before), down to a stride
  from the take-off.
- wall_run_0.0.3 (2026-11-19 22:14 to 11-20 06:14, ~47M steps): the take-off went from 0.5% to 95%,
  a real one-kick wall run (a tic-tac: one foot on the face past the edge for ~8 steps, then across
  the 1.2 m pit); plant to landing ~100%. The run-up stayed at 0% and the course at 0/20, so the
  level and speed never moved. From the run-up it never touched the wall: at the take-off's spot
  it ran 0.23-0.34 m off the face (the take-off 0.41), 10-18 cm low and falling, bent forward 18-25
  deg, its inside arm on the wall, and in 3 of 4 rollouts on the wrong foot. Both waypoints lay
  0.3 m off the face, closer than every pose, so it was told to run along the wall.
- For wall_run_0.0.4 (2026-11-20, the user): the run-up line and its waypoint at 0.45 m
  (`WALL_RUN_LINE`), the wall waypoint at 0.55 m; a last-stride pose (`wall_last_stride`) between the
  run-up and the take-off; and a move recorded from the run-up through the take-off onto the wall
  (`step_motions.STEP_MOTIONS["wall_run_up"]`, by `scripts/make_step_motions.py`, extended from
  StepUp's: a cross-entropy search over six open-loop action phases from 1.5 m before the pit,
  scored by the pose score to the plant). Half the run-up's starts are along it
  (`stage_motion_share` 0.5; the run-up is the one stage that is not target-only, so the rest start
  on its stretch). The plant counts in the search only once a foot has reached the face past the
  pit's start while the body still moves into the wall (`planted_moving_in`): scored on closeness
  alone, every seed "reached" the plant in mid-air, off the inside foot, no wall touched; with a
  wall foot alone the move drifted away from the wall the whole flight. The user picked that one,
  search 2 (wall foot only, seed 1 of 8, `results/wall_run_motions/`): it takes off the outside
  foot at the last stride's spot, keeps 2.4-2.6 m/s, turns ~28 deg to the wall and plants the left
  foot on it for two recorded states, 0.6 m off the face, though moving away from it (-0.1 to -0.8
  m/s). Search 3 (into the wall at the touch, `results/wall_run_motions_in/`) rose 2 m/s but slowed
  to 1.3-1.5 m/s and only brushed the wall; it is kept as the reference for a later gap-jump
  specialist in `results/Gap/`. `--video DIR` films the chosen move.
- wall_run_0.0.4 (2026-11-20 11:31, stopped after ~2 h): the wall waypoint, 0.55 m off the face,
  lay 0.1 m farther out than the run-up's line, so every course term (progress, heading, speed)
  said "run straight on": it jumped the pit beside the wall without touching it (78% of episodes
  into the pit; run-up and last-stride starts 0%, plant onward 100%, course 0). For wall_run_0.0.5
  the wall waypoint sits 0.1 m off the face (`WALL_RUN_ON_WALL_OFF`), pulling the run-up ~12-20 deg
  into the wall, still within the waypoint radius of the plant, stride and cross torsos.
- wall_run_0.0.5 (2026-11-20 13:40, stopped after ~1 h): on the run-up's line to the edge at 3 m/s,
  but no jump: from the last stride it ran off the edge leaning forward, 0% from the run-up and the
  last stride, 100% from the take-off pose, whose start already rises (1.0 m/s up, 1.0 into the wall).
  Search 2's states passed 0/6 each: they drift away from the wall, and their touch was 0.72 m from
  the moved waypoint. For wall_run_0.0.6 (the user): the wall waypoint is reached by a foot on the
  wall alone, at any distance; and the run-up's move is recorded to the take-off, not the plant,
  ending only on a step the body is within 0.15 m (RMS over the climb points) of the take-off pose
  while moving at least 0.9 m/s up, 0.6 into the wall and 2.4 along, no sole sunk past 1 cm
  (`make_step_motions.taking_off`, scored by its shortfall so the search can climb it). From the
  take-off pose with its start speeds changed, 0.0.5 passed 7/8 at 1.0 in / 1.0 up, 4/8 at 0.8 /
  0.8 and 1/8 at 0.64 / 0.6: the rise is what counts. Six searches: up 0.3 m/s ended at 0.6 up
  (passed 0); with no speed along, it slowed to 1.3 m/s; within the pose's own reach (0.34 m) the
  inside foot trailed 0.5 m behind, not swung up to the wall. The recorded move (seed 2 of 8) ends
  0.24 m before the edge at 2.5 / 0.8 / 1.4 m/s. 0.0.5 still passed 0/56 from its states, but from
  the last one it now plants (the wall waypoint counts within 3 steps); the foot lands low (0.16-0.22
  m up the face, the pose's 0.30-0.49), the body 9 cm low and 0.6 m/s slow, and it slides down. Search
  2 is kept in `results/wall_run_motions/search2_plant/`.
- wall_run_0.0.6 (2026-11-20 16:18 → 11-21 00:18): 0% from the run-up and the last stride all
  run, ~100% from the take-off on, course 0/20. The recorded move's last state never passed, so its
  reverse curriculum never moved back (0/56 at the end too): from it the wall foot lands before the
  edge, the body flies low and hits the landing's edge; it is slower than the take-off pose's start
  (2.5 m/s to ~3.1). From the run-up the policy ran the line at ~2.4 m/s, sank its hips from 0.5 m
  out and dove; from the last stride it turned in but sank without pushing. It used the push the
  take-off's start gave it and never made one. For wall_run_0.0.7 (the user): the take-off starts
  on a speed ladder (`StageSet.speed_ladder`): its pose's speed into the wall and up scaled by 0,
  0.2 … 1.0, forward kept, drawn by the recorded moves' reverse curriculum (full first, a rung lower
  once half its last 10 pass). 0.0.6 passed 16/16 at 1.0, 5/16 at 0.8, 0/16 below. The recorded
  run-up move is retired (`make_step_motions.RETIRED`; search 6 kept in
  `results/wall_run_motions/search6_takeoff/`).
- wall_run_0.0.7 (2026-11-21 01:17 → 09:17): the ladder worked. From the take-off with none of the
  push given 5/16, then 15, 16, 14, 14, 16 of 16 at 0.2 … 1.0 (0.0.6: 0 below 0.8). The take-off
  passed 30-66% all run, so it stayed the frontier with half the starts, and the last stride (~7%)
  and run-up stayed at 0 (0/8 each, no wall contact): from the last stride the hips sink from 1.19
  to 1.04 m and reach the take-off's place ~0.2 m low, falling 1.4 m/s (its bottom rung starts at
  1.25 m, level). Course 0/20. For wall_run_0.0.8 (the user): the starts focus on the stages not yet
  learnt (`WALL_RUN.focus`: take-off, last stride, run-up; 80% of stage starts, the last stride ~20%).
- wall_run_0.0.8 (2026-11-21 12:20 → 20:20): the take-off with none of the push given 5/16 → 12/16
  (15-16/16 above), its stage 55% → 70%; the last stride and run-up 0% all run, course 0/20. From
  the last stride it sits down: the right foot (planted at 0.53 m before the edge, the take-off's
  drive foot at 0.47: one stance) leaves the floor mid-stance unpushed, the body keeps a 20-25 deg
  lean and the hips sink 1.19 → 0.9 m by the edge. Its push was narrow: from a pose 80-95% of the
  way to the take-off (5 deg less turned, joints 0.3 rad off) 0/16, and with the take-off pose's
  start jittered more (0.05 rad, turned ±0.1) it fell to 5/16. For wall_run_0.0.9 (10 h; the user:
  more changes rather than fewer): the last stride starts on a pose ladder toward the take-off
  (`WALL_RUN.pose_ladder`: 0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0 of the way, its own speeds
  kept, the take-off end first; 0.0.8 3/16 at 1.0, 0 below); the run-up, last stride and take-off
  start jittered more (`WALL_RUN.jitter`: joints ±0.05 rad, turned ±0.1); and three in four
  episodes start from a stage (`climb_stage_share` 0.75, was 0.5).
- `wall_run_0.0.9` (stopped after 8.9 h, `interrupted.zip`): the take-off solved under the extra
  jitter (speed ladder 0 → 1.0: 14, 15, 16, 16, 16, 16 of 16; 0.0.8 5-14). The last stride's pose
  ladder climbs about one rung every 2-3 h: 15:20 1/3/11 of 16 at 0.9/0.95/1.0, 19:01 7/10/12
  (0.95 passed); 0.8 and below 0/16, course 0/20. Steady with no sign of stalling, so
  `wall_run_0.0.10` resumes it unchanged for 10 h (the ladder's rung records are not saved and
  re-promote from 1.0).
- `wall_run_0.0.10` (stopped after 4.5 h; it hung on SIGINT without writing `interrupted.zip`, so
  0.0.11 resumes its 23:33 checkpoint): the 0.8 rung first passed (4/16), but 0.9 and 0.95 sat at
  7/16 and the gain slowed. For `wall_run_0.0.11` (8 h, the user): the last stride tilted 10 deg
  back (`make_climb_keyframes` `tilt`: pelvis pitch 19.5 -> 9.7 deg, trunk 13 -> 3 deg, legs and
  plant kept; 0.0.10 on its ladder 0/0/0/0/0/1/5/12/15 of 16), and a ladder's rungs besides the
  frontier drawn by progress (`ClimbStages.by_progress`: 0.1 + 4 p (1 - p) of the failure rate,
  so rungs passing sometimes get the most starts, not the ones passing none). The viewer also
  fades a wall run's wall standing between the camera and the robot (`camera.WallFade`).

- `wall_run_0.0.11` (8 h): the last stride's ladder 0/0/0/0/0/6/13/14/16 of 16 (0.8 6, 0.9 5 →
  13), the take-off 13-16/16 on every rung, course 0/20. But it never took off: from the take-off
  with no push the root never rose, and the wall waypoint counted 3-5 steps in, the take-off pose's
  raised left foot (0.30 m up beside the face) tapped on it 5-14 cm past the edge; it then ran the
  wall low (feet near the platform's height, the root ~0.28 m under the plant pose's) to the goal.
  The last stride passed only from rungs that started with that foot by the wall. For
  `wall_run_0.0.12` (10 h, the user): a foot on the wall counts 0.40 m over the take-off platform
  (`WALL_FOOT_OVER`, was 0.25) and only with the root 1.35 m over it (`WALL_ROOT_OVER`; the
  take-off pose's is 1.25, the plant's 1.435; 0.0.11 peaked at 1.36-1.46 given the full push).
  0.0.11 under it: take-off rungs 0, 0, 0, 0, 1, 9 of 16, the last stride 0 everywhere.
- `wall_run_0.0.12` (stopped after 1.7 h): the waypoint rule worked, counting with the root at
  1.35-1.37 m and the foot 0.40-0.52 m up, and the take-off rungs rose to 0, 0, 0, 3, 6, 10 of 16.
  Several rungs, though, could not be passed at all. Searched open-loop actions peaked the root at
  1.298 m from the take-off given no push (straight-legged standing is 1.293): its stance leg
  ends the push straight. They peaked at 1.287 m from the last stride's 1.0 rung, the take-off's
  posture at the last stride's sinking speed; that rung was its frontier, half its starts. For
  `wall_run_0.0.13` (resumed from 0.0.12, 10 h): the take-off starts given its full push (its
  speed ladder retired), and the last stride's ladder blends the sideways and upward speed toward
  the take-off's too, its rungs 0, 0.2, 0.8, 0.9, 0.95, 1.0. Every one peaks over 1.35 (1.548 from
  the last stride itself); 0.4, 0.6 and 0.7 did not (1.324, 1.336, 1.354). 0.0.12 on it: 0, 0, 0,
  3, 6, 10 of 16.

- `wall_run_0.0.13` (10 h): the take-off with its full push passed 92-100%, and the last stride's
  ladder 0, 0, 14, 16, 16, 16 of 16 (rungs 0, 0.2, 0.8, 0.9, 0.95, 1.0); the course 0/20. From the
  0.2 rung and the pose itself it lifted the planted foot as the hip passed over it, unpushed, and
  ran off the edge into the pit, after ~5 h with 0.2 the frontier. For `wall_run_0.0.14` (8 h,
  the user): the last stride starts along a push recorded onto the wall
  (`scripts/make_step_motions.py --moves wall_last_stride`, `step_motions.STEP_MOTIONS`), its
  ladder retired. The search is scored to a plant that counts (`planting`: a foot on the face,
  the root 3 cm over 1.35 m); the push hops, stomps and lifts off at 1.4 m/s up, planting at step
  26 (root 1.387). It is recorded every 2nd step up to 3 steps before the plant: started on the
  plant itself, the foot pressed into the face was pushed off it and the plant never counted.
  The stomp's states (foot 1-1.8 cm into the floor) are not started from, so 10 of its 12 states
  are: steps 1-9 and 15-23. 0.0.13 from them, latest first: 5, 1, 1, 0, 0... of 16.
- `wall_run_0.0.14` (8 h): every state from the lift-off on (steps 15-23) passed 16/16 within 3 h;
  every one before it 0/16, the course 0/20. From step 9, just before the stomp and the frontier
  for ~5 h, it lifted the stance foot unpushed and ran into the pit, as 0.0.13 did. The stomp's
  states (steps 11 and 13, 0.45 and 1.3 m/s up) were not started from, their sole 1.1-1.8 cm into
  the platform past `STAGE_START_DEPTH`; lifted onto it, they lose the stomp's rebound and step 11
  no longer plants. Since 2026-11-24 a recorded move's sole may be `MOTION_START_DEPTH` (2 cm)
  under the floor it was made on (rise 0: the wall run's platform; hurdles keep 1 cm), so all 12
  states start. 0.0.14 on them, latest first: 16, 16, 16, 16, 16 (step 13), 0 (step 11), 0...
- `wall_run_0.0.15` (8 h): the push's states from step 13 on passed 15-16/16; steps 1-12 0/16 the
  whole run (step 12 already 1.0 m/s up), the course 0/20. From step 11-12 it lifted the stance
  foot and swung it forward instead of stomping. Not the action range (the push replayed within
  the policy's targets still plants) nor the shaping (over 25 steps from step 11 the push earned
  ~+34, the policy ~-33): `stage_pose` scores closing on the next stage's fixed pose, never the
  stomp's timing. For `wall_run_0.0.16` (8 h, the user): after a start along the push, following
  its joints pays up to 3 a step (`motion_tracking`, `exp(-(rms / 0.3 rad)^2)` against the push's
  joints as many steps on, `ClimbState.step`) until its last state, 3 steps before the plant;
  nothing on any other start. The push replayed scores ~0.97 a step, 0.0.15 ~0.15-0.2.
- `wall_run_0.0.16` (8 h): unchanged, steps 1-12 0/16, 13-23 15-16/16, the course 0/20; its
  tracking from step 11 rose 2.2 -> 2.5 of the push's ~12. The frontier's starts are 2-3% of a
  batch, and PPO stops nearly every update on its KL limit within the first epoch. Given the push's
  own actions to step 15 and its own after, 0.0.16 reached the goal 8/8 from step 11 and 4-6/8 from
  steps 1-9: it can run the wall, it only lacks the push. For `wall_run_0.0.17` (8 h, the user): the
  push's actions teach it, as a distillation teacher's would (`SymmetricPPO.motion_coef`, WallRun's
  default 2; `info["motion_action"]`, `step_motions.STEP_MOTION_ACTIONS`, kept to step 15 by
  `make_step_motions.TAUGHT_UNTIL`), on its starts along the push only. `motion_tracking` stays.
- `wall_run_0.0.17` (stopped at 5.8 h): the push learnt, steps 1-11 0/16 -> 3-15/16 (its actions
  within 0.04-0.06 of the labels, 0.9 before); the run-up and the course still 0/16, running off the
  edge at 3 m/s. The push started mid turn-in (14 deg toward the wall, 0.75 m/s into it, leaning 14
  deg forward) where the run-up ran square (-1 to 4 deg, 0.06-0.28 m/s, 4-7 deg back), its joints
  0.47 rad off; the push replayed from the run-up's own touchdowns on the same foot reached the wall
  0/9. For `wall_run_0.0.18` (8 h, the user): the last stride's pose is now 0.0.17's own run-up
  touchdown, the outside foot 0.49 m before the pit at its own 2.6 m/s (`StageSet.own_speed`), and
  the push is recorded again out of it: lift-off at step 7, a foot on the face at step 19 with the
  root 0.18 m before the pit; taught to step 16, its last state. Replayed open-loop from the
  run-up's touchdowns it plants 2/17 (the old push 0/9), but it plants moving away from the face and
  bounces off, so the plant is left to the policy. Asked to plant past the edge, still rising, the
  search peaked the root 4 cm short.
- `wall_run_0.0.18` (8 h): flat. It follows the new push's labels (0.03-0.05 off) and its plant
  counts 12/12 from the push's middle and last states, but the foot holds 2-4 steps and it falls
  ~1 m out from the face: 0/16 from every push state, the run-up 0/16, the course 0/20; from the
  take-off pose still 16/16. The push searched from the touchdown only to the take-off check
  (`make_step_motions.taking_off`) reaches it in minutes, tightened (within 0.08 of the pose, 1.0 m/s
  in, 2.8 along) too, but 0.0.18 finishes from none of those hand-offs (0/16 per side, 0/9 from
  real touchdowns): still turned ~3 deg to the pose's 21, 0.08 m nearer the face, joints 0.24 rad
  off. The policy finishes only near its trained starts (jitter 0.05 m, 0.1 rad).
- 2026-11-26, after 18 runs: the runs from 0.0.7 on all changed where episodes start (speed and
  pose ladders, a bigger share for the hard stages, recorded pushes), and each new start opened a
  new hand-off the policy could not cross. Two things never tried: starting from states the policy
  reached itself, and PPO's update. **Own arrivals** (`StageSet.arrivals`): the env keeps the
  policy's run-up touchdowns on the last stride's planted foot within 0.12 m of the pose's
  (`ParkourEnv.ARRIVAL_WINDOW`), and its plants the moment the wall waypoint counts, from episodes
  started before that stage, stored unmirrored per worker (`ClimbStarts`, failed ones drawn 3x,
  pit within 0.15 m). Half of the last stride's and the plant's starts come from them
  (`arrival_share`); a touchdown is taught the recorded push from its first action. The plant
  joins the focus and the focus takes 90% of the stage starts (`focus_share`, was 80%). Logged as
  `arrival_pass_rate/<stage>` and `arrivals_kept/<stage>`. 0.0.18 run in training for 150
  episodes: 15 touchdowns from 47 run-up and course starts (0/19 finished from them), 39 plants
  (8/10). **PPO's update**: `train/gradient_steps` and `train/first_kl` now log how far an update
  gets. The first minibatch's KL is 0 (no off-policy bug), but at learning rate 1e-4 an update
  stops after ~35 of its 320 minibatch steps (64 per epoch, 5 epochs), within epoch 0, clip fraction
  0.25: ~45% of each rollout, the rare hard starts among it, never reaches a gradient.
- 1 h A/B from 0.0.18 with the arrivals, run side by side (`wall_run_0.0.19a` at 1e-4,
  `wall_run_0.0.19b` at 3e-5): 26 vs 293 gradient steps an update, clip fraction 0.23 vs 0.14,
  explained variance 0.984 vs 0.988, the taught push's loss 0.14 vs 0.08 (last third), take-off
  pass rate 0.90 vs 0.95, 15% fewer env steps an hour at 3e-5. Both archives filled (256 plants,
  200-250 touchdowns a worker); starts from own plants passed 0.27 in both, from own touchdowns 0.
  3e-5 is WallRun's default from here (`TASK_DEFAULTS`). `wall_run_0.0.19` (12 h, 2026-11-27 00:14)
  resumes 0.0.19b.
- 0.0.19 checked at 10 h of wall clock (checkpoint 2,166,687,624), which was only ~3 h of
  training: the Mac slept from ~2.4 h to ~9.9 h (4.4 M steps), and `--hours` counts awake time,
  so the run ended at 19:28 after 56 M steps. Then: every pass rate flat, 0/16 from its own
  touchdowns, the taught push's actions replayed from them planting 1/16.
- 0.0.19 final: stage pass rates unchanged (plant 0.60, own plants 0.28 → 0.19, last stride and
  run-up 0, course 0/20), but from 16 of its own touchdowns **the policy now plants 12/16** (run-up
  starts 2/16, course 1/16) and falls after 1-5 wall steps. Its plants come early and turned:
  root 0.25 m before the edge, 0.68 m/s up, 2.71 forward, yawed 35° to the wall, leaning 16° back;
  from the take-off pose (16/16 finish) the plant is 0.20 m past the edge, 1.23 up, 3.26 forward,
  yaw 2°, 4° forward. That is the taught push's own plant (0.0.18: before the edge, moving off the
  face): the policy now matches the replayed labels step for step, so the labels hold it to it.
- Step 0, reward check (scratchpad `reward_audit.py`, 16 own touchdowns): running on into the pit
  +97, a push that fails −4 (speed shortfall −137 vs −92, progress +61 vs +101), a push that plants
  then falls +127, the take-off pose's finish +1013. A failed attempt does cost ~100 against
  running on; paying only the mantle terms from a stride out (−1.0 m) still leaves running on
  ahead (+126 vs +91), so no reward change was made: the policy takes off now anyway.
- `wall_run_0.0.20` (12 h, 2026-11-27 19:56) resumes 0.0.19 final with `--motion-coef 0`: no
  push labels, so PPO can move the plant later and higher. Watch: plants from own touchdowns
  holding (≥ 8/16), plant x moving past the edge, own-plant pass rate and the course above 0.
- 0.0.20 stopped at 04:05 after 8.15 h (40 M steps) by an interrupt (KeyboardInterrupt, then
  `EOFError` from the workers: no `interrupted.zip`); last checkpoint 2,247,193,488 (03:56). The
  run-up now ends in a plant: run-up starts 8/16 (0.0.19 2/16), course starts 10/16 (1/16), own
  touchdowns 16/16 (12/16), 24 touchdowns kept from 122 run-up starts (0.0.19: 324). Nothing
  finishes (course 0/20, completion 0.46); own-plant starts pass 0.18 → 0.11 over the run, the
  plant stage 0.59 → 0.56. Stochastic, from 96 own touchdowns: 85 plant, **1 finishes** (the
  first from its own last stride), at forward speed 3.39 m/s, root 0.02 m before the edge,
  11 wall-foot steps; the 84 that fall plant at 2.48 m/s, 0.25 m before the edge, 3.9 steps; the
  take-off pose's plants (16/16 finish) 3.30 m/s, 0.20 m past. The run-up brakes: 2.8 m/s until
  1.2 m before the edge, 2.1 m/s at 0.8 m before, touchdowns at 2.40 (the take-off pose starts at
  2.91). Raising its touchdowns' forward speed by 0.3-0.7 m/s doesn't help the checkpoint (still
  planting 21-22/24, falling, more of them low). PPO: the std fell 0.19 → 0.177 and updates are
  cut by the KL stop again (264 → 164 of 320 steps).
- 2026-11-28, a fast plant pays (`RewardCfg.wall_plant_speed`, a take-off state reward after Yin
  et al. 2021): as a wall waypoint counts, 0 at 2.4 m/s forward or slower to the full weight at
  3.3 m/s or faster, linear between, once (`ParkourEnv._plant_speed_score`); WallRun 40, twice
  the waypoint bonus, everywhere else 0. WallRun's defaults: no push labels (`--motion-coef`
  0) and learning rate 2e-5. `wall_run_0.0.21` (12 h, 2026-11-28 12:47) resumes 0.0.20's last
  checkpoint; its first updates ran all 320 steps. Watch: `wall_plant_speed` per plant rising
  toward 40, plants from the run-up holding (≥ 8/16), own-plant pass rate, the course above 0.
- 2026-11-28, `wall_run_0.0.21` at 8.5 h (checkpoint 2287296488, still running): the **first
  finishes from the run-up and the course**. Deterministic: run-up starts plant 10/16 (0.0.20:
  8/16) and finish 1/16; course starts plant 15/16, 5 get past the wall (0.0.20: none) and 1
  finishes; course evaluation 2/20 at the last check (0 at every earlier one). `wall_plant_speed`
  per episode 8.9 → 23.6 over the run while the waypoint bonus held at ~45, flat over the last
  3 h. Stochastic, from 96 own touchdowns: 95 plant at 3.15 m/s (0.0.20: 2.48), 2 finish at
  3.77; the plants still count 0.16 m before the edge, turned 30° to the wall. Where they're
  lost now (push-off = the last wall-foot contact): 60 drop into the pit, pushing off 0.04 m
  before the edge at 2.24 m/s; 31 cross and crash-land (`bad_height`, 1.8 m past the edge),
  pushing off 0.26 m past it at 2.80; the 2 that finish push off 0.45 m past it at 3.20 m/s,
  turned 14° away from the wall. Each plant loses ~0.9 m/s on the wall (finishers 0.57). Many
  plants already reach the reward's 3.3 m/s top, so it no longer separates the falls from the
  finishes. The KL stop cuts updates again (320 → ~209 of 320 steps).
- 2026-11-28, the fast-plant window moved up to 2.8-3.8 m/s (`RewardCfg.wall_plant_speed_range`,
  was 2.4-3.3): nothing for today's slow plants, all of it at the finishers' speed. 0.0.21
  stopped at 21:50 (`interrupted.zip`, 2289900344 steps); its course evaluation then: **7/20
  finish** (7 crash-land, 6 fall). `wall_run_0.0.22` (2026-11-28 21:51, until 10:00, 12.15 h)
  resumes it; `wall_plant_speed` per episode 23.6 → ~12 on the new window, as expected.
- 2026-11-29, `wall_run_0.0.22` (8.5 h; stopped at 06:20 when the Mac's console session logged
  out, as 0.0.20 did at 04:05; `interrupted.zip` saved without its `.state.json`): **the wall
  run is learned**. Its level went 0 → 1 (pit 1.2 → 2.0 m) and its speed level 3 → 5 m/s, both
  maxed by hour 7; training pass rate 0.43 → 0.76. Course evaluation (level 0) 7/20 → 18/20.
  Deterministic course starts: 15/16 at level 1 and 5 m/s, 15/16 at 0.5 and 4 m/s, 12/16 at 0
  and 5 m/s, 5/16 at level 1 and 3 m/s (too slow for a 2 m pit). Its run-up starts, 1-3 m
  before the pit already at the module's speed, 1/16 at level 1 (6/16 at 0.5): at 5 m/s it runs
  into the pit at standing height without taking off; their training pass rate fell 0.25 → 0.09
  as the speed level rose. Plants at level 1 come at ~3.9 m/s, past the fast-plant window's 3.8
  top: it is a flat plant bonus now. The finishers push off the wall 0.5-0.6 m past the edge
  at 3.6-3.9 m/s, turned 15-20° away from it.
- 2026-11-29, half the WallRun episodes from a stage (`climb_stage_share` 0.5, three in four
  since 2026-11-22, when a course start passed 0/20): whole runs now hold the move, and the
  run-up starts are shorter than any real approach (the module's run-up is 4-5 m).
  `wall_run_0.0.23` (12 h, 2026-11-29 10:41) resumes 0.0.22's last checkpoint with a curriculum
  state (06:10, level 1, 5 m/s); its course evaluation at level 1: 18/20.

```bash
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.12/interrupted.zip --run-name wall_run_0.0.13 --ent-coef 0.001 --hours 10
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.13/final.zip --run-name wall_run_0.0.14 --ent-coef 0.001 --hours 8
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.14/final.zip --run-name wall_run_0.0.15 --ent-coef 0.001 --hours 8
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.15/final.zip --run-name wall_run_0.0.16 --ent-coef 0.001 --hours 8
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.16/final.zip --run-name wall_run_0.0.17 --ent-coef 0.001 --hours 8
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.17/interrupted.zip --run-name wall_run_0.0.18 --ent-coef 0.001 --hours 8
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.18/final.zip --run-name wall_run_0.0.19a --ent-coef 0.001 --learning-rate 1e-4 --hours 1
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.18/final.zip --run-name wall_run_0.0.19b --ent-coef 0.001 --hours 1
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.19b/final.zip --run-name wall_run_0.0.19 --ent-coef 0.001 --hours 12
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.19/final.zip --run-name wall_run_0.0.20 --ent-coef 0.001 --motion-coef 0 --hours 12
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.20/checkpoint_2247193488_steps.zip --run-name wall_run_0.0.21 --ent-coef 0.001 --hours 12
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.21/interrupted.zip --run-name wall_run_0.0.22 --ent-coef 0.001 --hours 12.15
caffeinate -i python scripts/train.py WallRun \
  --resume models/wall_run_0.0.22/checkpoint_2331251840_steps.zip --run-name wall_run_0.0.23 --ent-coef 0.001 --hours 12
python scripts/play.py WallRun --checkpoint models/procedural_0.0.28/final.zip --climb-stage all --viewer none
```

Next: distillation into Procedural once it runs the wall.

### Double Wall Run: wall to wall (2026-11-29)

A module of its own (`mod_wall_run_double`, skill `wall_run_double`, label DOUBLE WALL), next to
the single wall run, which stays as it was, so the two can be compared and both later taught to
Procedural. Both are experimental (left out of Procedural's mix and of playback unless named).

- **Course:** a 4-5 m run-up, an open pit, wall A on one side (random) from 1.5 m before the pit,
  wall B on the other side, the two staggered, then a landing 0.2 m lower and its run-out.
  Take off, plant on A, kick across, plant on B, push off to the landing.

| | d = 0 | d = 1 |
|---|---|---|
| Corridor (face to face), drawn per module | 1.2 ± 0.1 m | 1.2 ± 0.1 m |
| Pit | 2.4 m | 3.4 m |
| Walls overlap along the run | 1.5 m | 1.0 m |
| Wall B's height rule lowered by | 0.3 m | 0.2 m |
| Landing (and wall B) under the run-up | 0.2 m | 0.2 m |
| Wall B's poses from (past the pit's start) | 0.7 m | 0.7 m |

- **Waypoints:** the run-up close to A, on A, on B, 0.8 m onto the landing, the module's end.
  Each wall's waypoint counts a foot on **its own wall's face** alone (`TerrainSpec.waypoint_wall_face`),
  at least 0.40 m up with the root at least 1.35 m up, measured from the take-off platform for A
  and from 0.3-0.2 m under it for B (`waypoint_wall_drop`), and only over the pit, before the
  landing starts (`waypoint_wall_end`): B runs on 1 m over the landing, where at d = 0 a hop off the
  landing could have kicked it (5/16 untrained runs jumped from A straight to the landing). The
  single wall run sets none of these: any face, from the platform, as before. Wall B's waypoint is over the middle of the pit past B's
  riser, as the single wall's is over its pit's middle.
- **Stages:** the single wall run's poses split at the plant. Wall A (`WALL_RUN_DOUBLE_A`): run-up,
  last stride, take-off, plant, as made, with their recorded run-up, focus and arrivals. Wall B
  (`WALL_RUN_DOUBLE_B`): plant, stride, cross, push-off, landing as `wall_b_*`, mirrored onto B's
  side, stretched over the pit left past B's riser, a level lower. No pose covers the kick across.
  Each wall keeps its own plants as arrivals (`ParkourEnv._save_arrival` now takes the active
  waypoint's wall, once per stage an episode).
- **Task `WallRunDouble`:** `wall_run_cfg` with the double module, both stage sets, its own speed
  level from 4.5 m/s (its floor) to 5, `wall_plant_speed` on either plant, learning rate 2e-5.
- The corridor was 1.3 m at d = 0 to 1.6 m at d = 1 the morning it was built; the user found that
  almost too wide and fixed it at 1.2 m with ±0.1 m drawn per module, so only the pit grows
  with the level. Wall B then counts from 0.7 m past the pit's start at every level (0.9-1.3 m
  for the wide corridor), where a short hop across reaches it.
- **Untrained** (wall_run_0.0.22's 06:10 checkpoint, deterministic, 16 course starts): at d = 0 it
  plants on A 16/16 (4.26 m/s) and on B 11/16 (3.53 m/s); 10 pass the landing's waypoint, then
  crash (`bad_height`), none finishing. At d = 1 A 12/16 (4.47 m/s), B 2/16 (3.84 m/s), and all
  16 fall into the pit. (In the 1.3-1.6 m corridor: B 5/16 at d = 0, 0 at d = 1.)
- 2026-11-29: `wall_run_0.0.23` stopped at 16:31 (2358872264 steps, 5.8 h, `interrupted.zip`);
  `wall_run_double_0.0.1` (12 h) started from it at 16:35. Its first start crashed in a worker:
  wall A's focus covers all four of its stages, and the curriculum's 10% off the focus drew
  from an empty list (`ClimbStages.sample` now keeps those draws on the focus). Restarted: level
  0.05, 4.5 m/s, startup course evaluation 2/20.
- `wall_run_double_0.0.1` at 6.8 h (23:21 checkpoint, 2390608080 steps): level 0.85, speed
  4.95 m/s, course evaluation 17/20 (from 2/20). Deterministic, 16 course runs: d = 0 14/16
  finish, d = 1 6/16, both walls counted 16/16 at both. Every d = 1 failure lands short: B's
  plant (3.9 m/s, about 2.2 m before the landing) has no upward push (vz ≈ −0.2), so the root
  crosses the landing's edge at standing height falling 3 m/s and the legs catch the lip. Wall A's
  stage starts (single-wall poses, ~25% of episodes) plant A but rarely reach B: 0.5-19% pass in
  training vs 100% from B's starts. They start 0.58 m from A's face with vz ≈ 0.4, while the
  course plants 0.4 m off it at vz 0.8-1.5 and pushes across.
- `wall_run_double_0.0.1` finished at 05:11 (2421044320 steps, `final.zip`): LEARNED. Level 1.0
  from about 8 h and 5 m/s; course evaluations at d = 1 held at 80-100% over the last 7 h.
  Deterministic `final.zip`: d = 1 at 5 m/s 39/40 finish, d = 0 at 4.5 m/s 36/40, both walls
  counted 40/40 at both. The short landings are gone (19/20 cross the landing's edge with the
  root over 1 m above it). The plants: A 4.47 m/s, B 3.92 m/s. Wall A's stage starts still fail
  (0-3/16 from run-up, last stride, take-off, plant); B's pass (b_plant 15/16, b_cross 11/16).

```bash
caffeinate -i python scripts/train.py WallRunDouble \
  --resume models/wall_run_0.0.23/interrupted.zip --run-name wall_run_double_0.0.1 --ent-coef 0.001 --hours 12
python scripts/play.py WallRunDouble --checkpoint models/wall_run_double_0.0.1/final.zip --skills wall_run_double
```

### Vertical Ramp: a warped wall (2026-11-30)

A new module, `vertical_ramp` (`mod_vertical_ramp`, experimental): a flat run-up into a curve
that turns from flat to vertical, a straight face above it to the lip, and a top to climb onto.
The robot runs up the curve, jumps the last part, catches the lip and climbs out. The lip is the
cat leap's (its `LedgeActor` with the edge catch: the same grip, climbing rules and top waypoint
reached only standing on the top), with the curve's foot as its take-off.

| | d = 0 | d = 1 |
|---|---|---|
| Lip over the run-up | 2.2 m | 3.2 m |
| Curve radius (also its foot's distance before the face) | 1.6 m | 2.0 m |
| Straight face over the curve | 0.6 m | 1.2 m |
| Run-up | 4-5 m | 4-5 m |

- Why these heights: the robot (~1.7 m, 42 kg) reaches ~2.0 m standing. At 5-5.5 m/s its speed is
  worth 1.3-1.5 m of rise at best; the hips may peak ~1 m over running height, and the hands
  reach ~0.75 m over the hips, so ~3.0-3.2 m is about its limit. A full-size 4.3 m wall is not
  reachable. The lip is never in reach from the floor: the curve's foot lies its radius before
  the face.
- Built from 12 flat slabs, 7.5 degrees each, run on 2 cm past their ends under their neighbours:
  rays from the curve's centre meet it within 0.4 cm of the radius at every angle, with no seam.
- Its poses (2026-11-30, `climb_starts.VERTICAL_RAMP`): four new ones up the curve, made by
  `scripts/make_climb_keyframes.py --ramp-module g1_parkour/vertical_ramp_poses.py` once per 0.05 of
  level (the curve and the lip grow with it), then the cat leap's `cat_reach` to `cat_press`, then
  Climb's `jump` to `squat`. Warped-wall technique: run onto the curve (no jump onto it), body
  upright, hips behind the feet, three steps, the last a step-up with a two-arm swing.

  | Pose | Planted foot on the curve (d = 0 / d = 1) | Starts at (d = 0 / d = 1) |
  |---|---|---|
  | `ramp_entry` | left, 22 / 22 deg | 4.4 / 5.3 m/s forward, 0.9 / 1.0 up |
  | `ramp_step` | right, 32 / 48 deg | 4.4 / 3.9 forward, 1.6 / 2.8 up |
  | `ramp_top_step` | left, 45 / 66 deg | 3.8 / 2.2 forward, 2.5 / 3.0 up |
  | `ramp_launch` | left, leg straight, same spot | 0.6 forward, 1.7 / 2.9 up |

  The speeds: the level's run (4.5 to 5.5 m/s) less what each pose's rise costs at 85% of the run's
  energy turned into height, along the curve; the launch's enough to carry the hips 0.9 m under
  the lip. The steps stop at 45 deg on the d = 0 curve: from 66 deg the hands were 0.6 m over its
  2.2 m lip. Every planted foot rests within 1 cm of the curve. No recorded moves yet: the first run
  shows which hand-off needs one, as the cat leap's flight and the wall run's push did.
- Task `VerticalRamp` (`tasks.vertical_ramp_cfg`): CatLeap's rules and rewards, its speed level from
  4.5 m/s up to 5.5. The first foot on the curve, on a run from the course, pays `wall_plant_speed`
  (40 at 4.5 m/s or faster, 0 at 3.5): the wall run's fast-plant reward, its trigger the curve
  (`ParkourEnv._curve_plant`). The height scan stays as it is: the top waypoint's command gives
  the lip's height, and a higher scan would change Procedural's observations too.
- `vertical_ramp_0.0.1` (5 h) started 2026-11-30 11:43 from the cat leap's teacher checkpoint.

```bash
caffeinate -i python scripts/train.py VerticalRamp \
  --resume models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip --run-name vertical_ramp_0.0.1 --hours 5
python scripts/play.py VerticalRamp --checkpoint models/vertical_ramp_0.0.1/final.zip --skills vertical_ramp
```

- `vertical_ramp_0.0.1` at 2.4 h (checkpoint `2057656184`, d = 0, 4.5 m/s): the course evaluation
  0/20, every run ending `bad_height`. Stage starts, 10 each: `ramp_top_step` 9, `cat_reach` 10,
  `cat_pull` 9, `cat_press`/`push_up`/`kneel`/`squat` 10, `cat_hang` 4 (6 tip over),
  `cat_transition` 1, and `ramp_launch`, `ramp_step`, `ramp_entry` 0 (all stall). In training,
  `ramp_top_step` went 0 → 0.13 → 0.40 → 0.52 per half hour from 1 h; the curve plant reward is
  ~0 (3.6e-5).
  - Runs from the pad never reach the curve: the cat leap's teacher ran at 2.6 m/s, and at
    4.3–4.7 m/s it pitches forward over the last 2–3 m and lands on its front at the curve's foot.
    With the speed floor lowered to 2.6 m/s for the test, it reaches the curve and plants at
    2.1–2.8 m/s.
  - On the curve, from below `ramp_top_step`, it runs into the steep part (x ≈ 1.1–1.3 m from
    the foot, about 45–55°) without turning upward, stops dead (4 → 0 m/s in about 4 steps),
    and slides down to stand on the curve until it stalls. `ramp_step` starts at 4.0 m/s and does
    the same.
  - `ramp_top_step` starts with 2.5 m/s up, keeps pushing up the face (3.3 m/s up at 1 m from
    the foot) and climbs out. `ramp_launch` starts slower than that (1.9 m/s up at the same
    place, its formula too low), peaks below where `ramp_top_step`'s own runs get, and slides
    back down.
- From 2026-11-30 (for 0.0.2), the curve's stages also start from the policy's own arrivals, as
  the wall run's do (`StageSet.arrivals`, half their starts once some are kept):
  - `ramp_entry`: a run's first foot on the curve (`_curve_plant`, the plant reward's trigger).
  - `ramp_step` and `ramp_top_step`: the robot's own touchdowns where those poses plant a foot.
  - Each pose names its planted foot (`StageSet.stance`), because on the curve the swing foot
    hangs lower than the standing one.
  - Since the ramp is started either way round, a touchdown on the other foot counts too, and is
    kept mirrored.
  - Observations are the same as Procedural's (116 values, no setting differs). What differs is
    only what training feeds the robot: one module, its speeds (up to 5.5 m/s, where Procedural
    tops out at 5.0), its stage starts, and 30 s episodes.
- `vertical_ramp_0.0.1` stopped 2026-11-30 15:20 at 3.6 h (the user). The stop signal hung: its
  workers sat idle and no `interrupted.zip` was written, so the run was killed.
  `vertical_ramp_0.0.2` (12 h) started 15:33 from 0.0.1's last checkpoint, with the arrivals:

```bash
caffeinate -i python scripts/train.py VerticalRamp \
  --resume models/vertical_ramp_0.0.1/checkpoint_2062497008_steps.zip --run-name vertical_ramp_0.0.2 --hours 12
```

- `vertical_ramp_0.0.2` at 6.1 h (2026-11-30 21:45) was flat:
  - `ramp_top_step` passed 0.29 → 0.40, below 0.0.1's ~0.5, since its arrivals now take starts.
  - `ramp_entry`, `ramp_step` and `ramp_launch` stayed at 0 the whole run.
  - The `ramp_step` and `ramp_top_step` archives filled (256 each) within 30 min, but
    `arrival_pass_rate` stayed 0 for both.
  - The course evaluation stayed 0/20, all `bad_height`, completing 0.21–0.27.
  - Traced at d = 0:
    - From `ramp_step` (4.4 m/s forward, 1.6 up), the policy keeps 4–5 m/s forward and only
      2.4 up, hits the face with its root 0.5 m under the lip, stops and slides down.
    - From `ramp_top_step`, it brakes to ~2 m/s forward, pushes 3.3–3.8 m/s up, and climbs.
    - The speed command (~3 m/s on the curve) and `velocity_tracking` (+7 an episode) are not
      the cause.
  - The two postures differ where the robot lands its own foot at `ramp_top_step`'s spot:

    | At `ramp_top_step`'s foot spot | Planted foot vs. hips | Lean | Hips vs. the pose's |
    |---|---|---|---|
    | The pose (its 4 curve poses put the foot 0.22–0.38 m ahead) | 0.38 m ahead | 11° | — |
    | The policy's own touchdown | 0.12 m ahead | 18° forward | 0.2 m on, 0.16 m higher |

    The policy's own touchdown is a sprint step, which drives on into the face. The pose's
    planted leg is a strut that turns the run upward.
  - The policy's own `ramp_step` touchdowns (from `ramp_entry`) come in flat:
    - vertical speed between −0.6 and +0.5 m/s;
    - the foot 0.1 m behind the hips;
    - the hips 0.43 m on from the pose's.
  - About 40% of the kept `ramp_top_step` arrivals are slides back down from the face (0 m/s,
    root 0.1 m from it), not runs up the curve.
- Built for 0.0.3 (2026-11-30, the user):
  - **Arrival filter.** A touchdown counts as an arrival only when the robot is moving on at half
    its pose's forward speed or more (`ParkourEnv._touchdown_at`, `ARRIVAL_SPEED_SHARE`). This
    drops the slides back down.
  - **`touchdown_reach` (40 in VerticalRamp).** It is paid once per stage, at the robot's own
    first landing where the `ramp_step` or `ramp_top_step` pose plants its foot.
    - It pays by how far ahead of the hips the foot lands: 0 at 0.1 m, the full 40 at the pose's
      own reach (0.30 / 0.38 m).
    - This is the `wall_plant_speed` pattern: a reward for the state at an event.
    - It uses the same landing test as the arrivals, so the archive and the reward can't disagree.
    - 0.0.2's policy earns 1.4 of the 40 from a `ramp_step` start.
- `vertical_ramp_0.0.2` was stopped 2026-11-30 21:58 at 6.4 h (the user). SIGINT saved
  `interrupted.zip` cleanly this time. `vertical_ramp_0.0.3` (12 h) started 21:59 from it:

```bash
caffeinate -i python scripts/train.py VerticalRamp \
  --resume models/vertical_ramp_0.0.2/interrupted.zip --run-name vertical_ramp_0.0.3 --hours 12
```

- `vertical_ramp_0.0.3` at 1.5 h (23:30): no stage pass rate has moved yet.
  - `ramp_top_step` passes 0.31–0.42; `ramp_entry`, `ramp_step` and `ramp_launch` are 0.
  - Kept arrivals pass 0, and the course evaluation is 0/20.
  - Traced from `ramp_step`, though, the run already goes higher:

    | From `ramp_step` (same seeds) | 0.0.2 at 6 h | 0.0.3 at 1.5 h |
    |---|---|---|
    | Root's highest point | 1.70–1.88 m | 2.01–2.16 m (lip 2.2) |
    | At the face | stopped, then slides down | still rising 2 m/s |
    | `touchdown_reach` per episode | 1.4 | 6.3 |

  - At `ramp_top_step`'s spot the foot still lands only 0.11–0.16 m ahead of the hips (the
    pose: 0.38), leaning 13–18° forward (0.0.2: 17–19°).
- `vertical_ramp_0.0.3` final (2026-12-01 ~10:00, 12 h): the curve is learned. Training pass
  rates went from 0 h to the last hour as follows (passes began at 2.5 h):

  | Stage | 0 h | Last hour |
  |---|---|---|
  | `ramp_entry` | 0 | 0.51 |
  | `ramp_step` | 0 | 0.71 |
  | `ramp_top_step` | 0.42 | 0.80 |

  - Starts from kept arrivals pass 0.84 at the top step, 0.55 at the step and 0.03 at the entry.
  - Deterministic, 4/4 reach the goal from both `ramp_entry` and `ramp_step`.
  - `ramp_launch` stayed at 0, as in every run so far. The robot climbs from the top step without
    it.
  - `cat_transition` dipped from 0.8–0.95 to 0.55–0.67 in the last hour.
  - It learned an upright body (lean 1–4°) rather than a longer reach: the foot still lands
    0.09–0.15 m ahead of the hips. `touchdown_reach` pays ~5 an episode from `ramp_step`.
  - The course evaluation is still 0/20 (`bad_height`). Every run from the pad reaches 4.5 m/s
    ~3.2 m before the curve and falls forward within ~0.3 s.
    - The speed command does not brake it: it peaks at 4.5 there and eases only to ~3.9.
    - With the speed floor lowered for the test, 8 runs each:

      | Run-up speed | Reach the curve | Then |
      |---|---|---|
      | 3.0 m/s | 7/8 | stall low on it (root ≤ 1.38 m) |
      | 3.5 m/s | 2/8 | — |
      | 4.0 m/s | 0/8 | — |

    - The speed level only rises on a pass at speed (`_at_speed`), and a run at 3.0 m/s cannot
      climb the lip. So a lower floor alone would not climb back up.
  - Full runs kept only ~3 entry arrivals per worker in 12 h.
- Built for `vertical_ramp_0.0.4` (2026-12-01, the user):
  - The run-up's speed level is judged at the curve plant (`skill_speed_at_plant`, 0.9). A run
    from the pad counts at speed when its first foot on the curve lands at 0.9 of the asked speed
    or faster, whether it then passes or not. It counts as not at speed if it never reaches the
    curve.
  - The level starts at 3.0 m/s (floor 3.0, factor 1.5) and moves 0.25 m/s a step up to 5.5. The
    stage starts keep their poses' own ~4.4 m/s up the curve.
  - Entry arrivals (plants) are kept only at 0.8 of the entry pose's forward speed or more
    (`StageSet.arrival_speed`, ~3.5 m/s at level 0). The touchdowns' 0.5 share now goes through
    the same check (`ParkourEnv._arrives_fast`).
  - `ramp_launch` is a pose to reach only (`never_started`), like Climb's `jump` and `leg_up`. As a
    start it passed 0% in every run: it began at 0.6 m/s forward and 1.7–2.9 m/s up, while the
    robot gets there itself at ~3.3 m/s up. It stays on `stage_pose`'s path between the top step
    and the reach, as 0.0.3 learned the curve with. (A first build removed it from the set
    entirely, which also changed that path; the user kept it as a target instead.)
  - New `train.py --speed-level SKILL=M/S` sets a speed level on resume, after the checkpoint's
    are restored (0.0.3 saved 4.5).
- `vertical_ramp_0.0.4` (7 h) started 2026-12-01 13:25 from 0.0.3's `final.zip`. Two earlier
  starts were stopped within minutes (the user): 12 h at 13:11, and 7 h at 13:17 with the launch
  removed instead of reach-only:

  ```bash
  caffeinate -i python scripts/train.py VerticalRamp --resume models/vertical_ramp_0.0.3/final.zip \
    --run-name vertical_ramp_0.0.4 --hours 7 --speed-level vertical_ramp=3.0
  ```

  Stage start pass rates in 0.0.3's last hour: entry 0.51, step 0.71, top step 0.78, launch 0,
  cat reach 0.99, hang 0.97, pull 0.98, transition 0.61, press 0.98, push-up 0.96, kneel and squat
  1.00. Only the launch was a dead start; the transition is the weakest one still learning.

  Check: `skill_speed` climbing above 3.0, `arrivals_kept/ramp_entry` growing, the curve stages'
  pass rates holding, and the course evaluation reaching the curve.
- `vertical_ramp_0.0.4` at 3.5 h (16:55): the first full-course passes. The evaluation went from
  0/20 to 14–20/20 within the first million steps, and the wall height level climbed from 0 to
  0.55 (lip 2.2 → 2.75 m). The run-up no longer falls.
  - The speed level is stuck at 3.0–3.1 m/s. The share of runs judged at speed sits at ~0.55,
    between the 0.5 demote and 0.75 promote rates. The robot slows to ~0.87–0.93 of its peak speed
    as its foot lands on the curve, and the asked speed is jittered ±15%, so a plant at 0.9 of
    the asked speed is a coin flip.
  - It is faster than its level. Deterministic runs from the pad, 10 each (checkpoint at 3.3 h):

    | Lip | Run-up speed | Goals | Plant speed |
    |---|---|---|---|
    | 2.75 m | 3.05 m/s | 7/10 | 2.7–3.2 m/s |
    | 2.75 m | 3.5 m/s | 9/10 | 3.0–3.6 m/s |
    | 2.75 m | 4.0 m/s | 9/10 | 3.4–3.7 m/s |
    | 2.75 m | 4.5 m/s | 4/10 | 3.4–3.9 m/s |
    | 3.0 m | 3.05 m/s | 4/10 | 2.8–3.2 m/s |
    | 3.0 m | 4.0 m/s | 8/10 | 3.4–3.8 m/s |

    Higher lips need the faster run-up, so the level will stall near 0.6 at 3 m/s.
  - Stage start pass rates fell over the run: `ramp_entry` 0.66 → 0.14 (its pose starts at
    4.4–5 m/s, far from the 3 m/s runs the policy now makes), `ramp_top_step` 0.76 → 0.59,
    `cat_transition` 0.70 → 0.20. The course stalls are hangs at the lip without climbing out.
    Arrival pass rates: entry 0.39, step 0.37, top step 0.59.
- 0.0.4 stopped at 18:03 (the user, SIGINT, `interrupted.zip`) at wall level 0.64, speed 3.0. For
  0.0.5 the run-up counts as at speed from 0.8 of the asked speed (`skill_speed_at_plant`, 0.9
  before). `vertical_ramp_0.0.5` (7 h) started 2026-12-01 18:04, keeping 0.0.4's levels:

  ```bash
  caffeinate -i python scripts/train.py VerticalRamp --resume models/vertical_ramp_0.0.4/interrupted.zip \
    --run-name vertical_ramp_0.0.5 --hours 7
  ```

- The stuck hang at the lip (0.0.4's `interrupted.zip`, lip 2.75 m, 3.05 m/s, 4 of 30 runs from the
  pad), averaged over its last 60 steps:
  - Both hands grip, the hips are 0–0.25 m above the top, and the feet hang ~1.0–1.2 m below it.
    The feet press the face (≥ 0.05 body weights) in only 25–42% of steps.
  - The arms work at 53–65% of their torque, with 12–42% of arm joints at the limit. The hip
    pitch and knees work at 13–19% and never reach it. It is pressing out with the arms alone.
  - `ledge_wall_push` and `ledge_push_power` pay nothing there (feet off the face, not rising).
  - `stage_pose` is stuck on `ramp_launch`: the robot arrives with its hips at the lip, skipping
    the cat leap's reach, hang and pull. It is nearest `cat_press` and `cat_transition` (0.25–0.3 m,
    2.3–2.8 times their reach), so the score's next target stays `cat_reach`.
- 0.0.5 final (2026-12-02 01:04, `models/vertical_ramp_0.0.5/final.zip`): **top wall reached**.
  Wall level 0.64 → 1.0 (lip 3.2 m), speed level 3.05 → 4.25–4.5 m/s. Eval 16–20/20 at level 1.0,
  training goal 0.65, stall 0.27.
  - From the pad (deterministic, lip 3.2 m, 4.3 m/s): 19/20, plants 3.3–4.3 m/s.
  - Stage starts (deterministic, 10 each): `ramp_step` 9/10, `ramp_top_step` 9/10, `ramp_entry`
    0/10. The hand-made entry starts at 5.4 m/s (made for the first plan's 4.5–5.5), skims the
    curve low into the vertical part at x ≈ 1.9 m, stops dead and slides back, every time. Its own
    entry arrivals pass 62%. Entry arrivals needed 0.8 of the pose's speed (4.24 m/s at 3.2 m), so
    few top-wall plants were kept (177 against 256).
  - The stalls left are the same arm-only hang: hips 0.1–0.25 m over the lip, feet 0.75–1.25 m
    under it, arms at 70–77% of their torque (46–52% of arm joints at the limit), hips and knees
    at 14–18%. `stage_pose` still on `ramp_launch`; nearest `cat_pull`/`cat_press`/`cat_transition`
    at 2.2–3.2 reaches.
- Built for 0.0.6 (2026-12-02, the user: climb with the legs as a person does):
  - `RewardCfg.ledge_foot` (VerticalRamp on): while both hands grip, each new best height of the
    higher foot pays `ledge_best`'s 100 a metre, from where the grip began up to the top; never
    charged; a new best restarts the height stall's clock. Logged as `foot_up/<start>`.
  - `RewardCfg.stage_pose_skip` (VerticalRamp 4.0): when a pose further on than the next is nearer
    than the next one, within 4 of its reaches, the pose score goes on from the pose before it (the
    skipped ones count passed). Other tasks keep 0.
  - `ramp_entry` starts only from the robot's own plants once some are kept (`StageSet.arrival_only`),
    and `arrival_speed` is now a share of the asked speed (`_module_speed`), not the pose's.
- `vertical_ramp_0.0.6` (4 h) started 2026-12-02 09:04 from 0.0.5's `final.zip`, keeping its levels.
  First log: `stage_pose` 171 an episode (0.0.5: ~47), `ledge_best` 311 (219).

  ```bash
  caffeinate -i python scripts/train.py VerticalRamp --resume models/vertical_ramp_0.0.5/final.zip \
    --run-name vertical_ramp_0.0.6 --hours 4
  ```
- 0.0.6 final (2026-12-02 13:36, `models/vertical_ramp_0.0.6/final.zip`): **30/30 from the pad**.
  - From the pad (deterministic, lip 3.2 m):
    - at 4.3 m/s, 30/30 (0.0.5: 24/30, 6 stalls); plants 3.85–4.16 m/s;
    - at 5.0 m/s, 29/30; plants 4.04–4.30 m/s.
  - Training: goal 68% → ~76%, stalls 24% → 10–12%.
  - Stage pass rates (training): entry 29% → 76%, step 69% → 75%, top step 83% → 81%.
    `cat_pull` fell 85% → 64% and `cat_transition` 34% → 0%. Deterministic, `cat_transition`
    passes 3/10; its stalls hang with the hips 0.2–0.5 m over the lip and one foot 0.12–0.19 m
    under it, short of getting it onto the top.
  - Speed level 4.29 → 4.4, ending at 4.15 m/s: plants land at ~0.83 of the asked speed and the
    ask is jittered ±15%, so the 0.8 share passes ~69% of windows, under the 75% that promotes.
  - The one stall left from the pad still hangs on the arms (71% of their torque, 46% of the arm
    joints at their limit), legs at 21% (0.0.5: 14–18%).
  - The hand-made entry start passes 0/10 deterministic. Since 0.0.6 the entry starts only from the
    robot's own plants once some are kept, which pass 72–78%.
  - The lift over the edge did not change: in 27–28 deterministic climbs from the pad each
    (lip 3.2 m, 4.3 m/s; first grip until the hips are 0.3 m over the top), 0.0.5 → 0.0.6: arms at
    74% → 79% of their torque (53–54% of joints at the limit), hips and knees 29% → 26%, foot force
    0.18 → 0.19 body weights, the higher foot 1.14 m under the top as the hips reach it in both.
    `foot_up` fell from 0.15 to 0.08 over training (`cat_transition` −0.37).
- Built for 0.0.7 (2026-12-02, the user):
  - `RewardCfg.grip_arm_effort` (VerticalRamp −2.0, others 0): while a hand grips a ledge, each step
    costs the shoulder and elbow motors' mean squared share of their torque limit. It is in
    `MANTLE_TERMS`, since the grip cannot be let go of. Replaying 0.0.6 at −1, a climb-out from
    the pad costs 37–74 of ~1150, a stall from the transition ~105.
  - `cat_transition` and `cat_pull` joined `VERTICAL_RAMP.focus`, with the transition first, so it
    is the frontier while it fails (40% of stage starts). Outside the focus they shared ~2% of the starts, and
    the transition fell from 70% → 26% over 0.0.4, ~48% in 0.0.5 and 18% → 2% in 0.0.6 (the pull
    90% → 56%).
- `vertical_ramp_0.0.7` (6 h) started 2026-12-02 17:02 from 0.0.6's `final.zip`. If it does not
  get the legs into the lift, the user accepts 0.0.5 and its rewards as the vertical ramp's result.

  ```bash
  caffeinate -i python scripts/train.py VerticalRamp --resume models/vertical_ramp_0.0.6/final.zip \
    --run-name vertical_ramp_0.0.7 --hours 6
  ```
- 0.0.7 final (`models/vertical_ramp_0.0.7/final.zip`; ~15M steps, as four runs shared the CPU
  for its first hours; 0.0.6 had ~21M):
  - From the pad (deterministic, lip 3.2 m, 4.3 m/s, 40 runs, knee action scale 1.4 as trained):
    0.0.5 37/40, 0.0.6 37/40, **0.0.7 40/40**. Run-up peak 4.31 / 4.36 / 4.36 m/s; goal at 7.05 /
    6.86 / 6.68 s.
  - The lift from the pad is unchanged: arms 74% / 79% / 78% of their torque, hips and knees
    29% / 26% / 24%. Only from `cat_transition` starts did the legs come in (training: pass
    0% → 75%, best foot 0.40 m under the top → 0.03 m over it, arm cost per gripping step
    0.59 → 0.39 by 2.7 h).
  - With the knee action scale at 2.0 (`parkour_cfg`, 2026-12-03 10:40, every task; old checkpoints'
    outputs rescaled on load, `checkpoints.match_action_scale`) and the full reach (`play.py
    --full-range`), the same runs pass 31/40 (0.0.5), 23/40 (0.0.6) and 32/40 (0.0.7), mostly
    falling at the curve's foot (`bad_height`, `bad_orientation`). The rescale keeps only unclipped
    targets. A knee output the old ±1 clip stopped at 1.4 now reaches further. With
    `load_policy`'s default trained reach (`checkpoints.TrainedRangePolicy`) they pass 37/40,
    39/40 and 40/40, as at 1.4. From ~11:00 the same day (the user) the knee scale is 1.4 again in
    `parkour_cfg`, VerticalRamp included; only Run uses 2.0 (`tasks.RUN_KNEE_SCALE`). The vertical
    ramp's checkpoints load and resume unchanged.

### Catastrophic Fall: getting up (2026-12-02)

A specialist that gets up from a fall (December plan item 4). Later, Procedural's fall rule will
hand a fall where none is expected to it, instead of ending the episode. The air vent's crawl,
climbs and low ceilings stay exempt as now. That hand-off comes by distillation, as the other
specialists' moves did.

**Where the robot falls.** Recorded with sampled actions at each policy's saved levels:
`procedural_0.0.28` (150 courses), `wall_run_0.0.23` (80) and `wall_run_double_0.0.1` (80).

| Ends | Count | Where most often |
| --- | --- | --- |
| Course falls | 127 | — |
| Pit falls | 31 | stay an ending |
| Face down | 82 (65%) | rubble, water tank, climbs, barrels, air vent, cat leap, wall-run landings |
| On the side | 21 | tilt passage, beam, balls, double wall run |
| Head down | 11 | stepping stones, cat leap |
| Sitting or kneeling | 9 | gap, climb, double wall run |
| On the back | 4 | stairs, double wall run |

- Falls start at ~4 m/s (median).
- Left limp, head-down and sitting falls collapse face down.
- On ice-slide-only courses, 17 of 76 falls end on the back, as the user saw.

**The module and the rule.**
- `fall_pad` (`terrain.parkour.mod_fall_pad`, experimental): a flat pad 2.5 m long and 6 m wide.
  It is wide so that rolling about does not drop the robot into the pit.
- The robot starts lying on its spot, 1 m onto the pad. The pad's `GetUpActor` places and scores
  the get-up poses there.
- The pad's one waypoint, at its end, counts once the robot has stood 1 s on its feet alone:
  - torso ≥ 0.85 of standing height;
  - up axis within ~26°;
  - nothing but the feet touching.
- The finish is 3.5 m from the spot, a walk-off back into running.

**The poses** (`climb_starts.GET_UP`, made by `scripts/make_climb_keyframes.py --get-up-module`
into `g1_parkour/get_up_poses.py`):
- Face down: `getup_prone` → `getup_push_up` (straight arms, knees down) → `getup_hands_knees` →
  `getup_half_kneel` → `getup_squat` → `getup_stand`.
- On its side: `getup_side` → face down (`getup_prone`).
- On its back: `getup_supine` → `getup_side`; `getup_roll` (knees tucked, rolling to the side) →
  `getup_side`.
- Sitting: `getup_sit` → `getup_supine` (it lies back and rolls over).
- Propped on an arm: `getup_side_prop` (on the right hip and straight arm) → hands and knees.
- Kneeling: `getup_kneel` (on the heels) → `getup_half_kneel`.
- From 2026-12-02 these follow the robot's own route. The first plan sent sitting into the squat
  and the back through the tucked roll and the prop. catastrophic_fall_0.0.1 rolled face down from
  every start instead, and `stage_pose` (two-sided, along the start's path only) then paid against
  its route. In deterministic play it stalled on hands and knees after sitting starts and rocked
  on its back after supine ones.
- Every pose but standing is started. The curriculum's frontier walks the face-down line back from
  the squat.

**Recorded starts** (`scripts/make_fall_starts.py` → `g1_parkour/fall_starts.npz`):
- 304 starts: 203 real falls (the survey's plus the ice-slide ones) and 101 limp drops.
- Each sits on the pad's floor, keeps its heading and speed, and is filed under the start pose its
  torso is nearest: 134 face down, 88 side, 72 back, 8 kneeling, 2 sitting.
- A start stage with recorded starts draws them 60% of the time (`StageSet.variants`).
- Hand-made starts are turned any way about the vertical, with joints 0.1 rad off. A start that the
  noise sinks into the floor is lifted clear of it.
- Poses are scored about the robot's own root and in whichever heading fits best
  (`StageSet.heading_free`).

**Task** (`CatastrophicFall`, `tasks.catastrophic_fall_cfg`): Procedural's body, observations,
domain randomisation and rules.
- No height or tilt ending. A 10 s episode; rolling into the pit still ends one.
- While down, only getting up counts (`mantle_climb_only`):
  - torso height (`vertical_progress`, two-sided);
  - `stage_pose`, 30 a stage, two-sided;
  - impacts, head on the floor and joint limits;
  - 0.2 a step while still down (`get_up_time`, ~13 a second).
- Assist (HoST's force curriculum): an upward pull on the torso of 0.5 of the robot's weight while
  down. It fades from 0.85 of standing height to standing, and is gone once stood.
  - Each worker takes 0.1 off once its last 20 get-ups pass 75%, and puts 0.1 back under 50%.
  - Logged as `progress/assist`, saved with the curriculum state.

- `catastrophic_fall_0.0.1` (8 h) from `procedural_0.0.28/final.zip`: flat ground, the twelve poses
  plus recorded starts, reverse curriculum, assist.
  - Next (0.0.2): module surfaces (rubble, water tank, slopes) and more randomisation, then
    distillation into Procedural with the hand-off.

  ```bash
  caffeinate -i python scripts/train.py CatastrophicFall --resume models/procedural_0.0.28/final.zip \
    --run-name catastrophic_fall_0.0.1 --hours 8
  ```

#### Getting up on a course (Procedural, 2026-12-03)

Procedural (`tasks.procedural_cfg`) now gets up after a fall instead of ending the episode
(`TerminationCfg.get_up`). The specialists built on `parkour_cfg` still end at a fall.

- **When:** a height or tilt ending becomes a get-up, except where lying low is part of the module
  or there is nothing to stand on: under a roof (tunnel, air vent), mid-climb on a ledge, on the
  modules in `tasks.GET_UP_EXEMPT_SKILLS`, or more than `get_up_pit_depth` (0.3 m) below the floor
  of the waypoints either side (`ParkourEnv._may_get_up`). The climb module (a block at most knee
  high, stepped up onto) gets up from falls since 2026-12-03 (the user); the ledge does not.
- **While down:** the height and tilt rules are off. Only the specialist's terms pay
  (`mantle_climb_only`, `get_up_time` −0.2 a step). `info["teacher_skill"]` is `fall_pad`, so a
  CatastrophicFall checkpoint passed to `--distill-from` labels these steps. The observation shows
  the pad's waypoints, 1.5 m and 3.5 m ahead toward the course (`GetUpActor.SEEN_WAYPOINTS`).
  With the course's own waypoints, 5–10 m on, the teacher lay still.
  A step's poses (the climb's, the hurdle's `stage_pose`) pay nothing while down and score afresh
  once it is up.
- **Back up:** after standing `get_up_hold` (0.5 s), the course's rules, rewards and the student's
  own moves take over again.
- **Still ends it:** the stall rule (its clock restarted at the fall, with 6 s to get up:
  `get_up_stall_steps`, `tasks.GET_UP_STALL_STEPS`), falling off the course, and the bounds.
- **Cost:** the fall penalty is charged when the robot falls, and the module it fell on counts as
  failed, so curriculum levels mean what they did.
- **Logs:** `progress/get_up_falls`, `progress/get_up_share` and `progress/get_up_seconds`.
- **Playback:** `play.py --until-fall` turns get-ups off, so a fall still ends the episode.
- **Evaluating a get-up teacher on Procedural's falls:** `--get-up-teacher` hands each fall to a
  CatastrophicFall checkpoint and prints get-ups per module (without it the student gets up on its own):

  ```
  python scripts/play.py Procedural --checkpoint models/procedural_0.0.28/final.zip --get-up-teacher models/catastrophic_fall_0.0.2/checkpoint_1549967912_steps.zip --training-mix --viewer none --episodes 100
  ```

#### CatastrophicFall on Procedural's falls (2026-12-03)

catastrophic_fall_0.0.2 learnt on the flat 6 m pad and got up from 1 of 14 of Procedural's real
falls: beside pits, on stairs and rubble, against hurdles, on courses 1–2 m wide. So from 0.0.3 six
in ten of its episodes start down at one of those falls, where it lay (`EventCfg.course_fall_share`):

- **Recorded:** `make_fall_starts.py --collect Procedural ...` runs Procedural as in training and keeps
  the state each fall hands to the get-up, with its module, the module's level, and the root's offset
  from the waypoint it was making for. `--course-falls` writes them to `g1_parkour/course_falls.npz`:

  ```
  python scripts/make_fall_starts.py --collect Procedural models/procedural_0.0.28/final.zip falls_course.npz --episodes 900
  python scripts/make_fall_starts.py --course-falls falls_course.npz
  ```
- **Replayed:** a course fall builds a course of one module of that skill at that level, sets the
  robot at its offset from the same waypoint and lifts it clear of the surface (the module is built
  anew, so its steps and edges sit a little elsewhere). A fall that would need over 0.1 m of lift
  gets another build of its module, up to 3 in all. Modules come as often as Procedural falls on
  them.
- **The recording (2026-12-03):** 900 episodes of procedural_0.0.28 handed 377 falls to a get-up:
  gap 63, water tank 62, rubble 40, climb 37, stairs up 34, ramp 27, hurdle 20, the rest under 20
  each. Placed on their rebuilt modules, the median lift was 7 mm and 20 needed over 0.1 m; 18
  (mostly at gaps, where the rebuilt pit lies under the robot) drop off the course within 0.6 s.
- **Baseline:** catastrophic_fall_0.0.2 (19:00 checkpoint) got up from 10 of 80 recorded falls
  (12%; gap 0/15, water tank 2/14, climb 2/10).
- **Rules:** Procedural's get-up: the pad's waypoints in the observation, only getting up pays, 6 s on
  the stall clock, the pit and the course's edges still end it. Standing 0.5 s is the goal (200).
  The module counts as practice (`course_fall`), so no curriculum level moves.
- **The pad:** the other four in ten, with its stage curriculum and assist, so the pad's skill holds.
- **Logs:** `progress/get_up_share` and `progress/get_up_seconds` are the course falls' alone.
- **Evaluation:** `play.py CatastrophicFall --checkpoint ... --course-falls` replays the recorded
  falls; `play.py Procedural --get-up-teacher ...` above meets new ones.

### Recovery Roll: a drop and a shoulder roll (2026-12-04)

A specialist that drops off a high platform onto a lower one and rolls out of the landing (the
user's four-frame figure of a roll: the crouch with the hands down, the shoulder down, across the
back, up onto the feet). Later Procedural takes it by distillation for its own drops, as the other
specialists' moves joined it.

**What a parkour roll is** (coaching guides and the kinematics study of parkour landings from
0.9–2.7 m): land on the balls of the feet with the knees and hips folding and the trunk hinged
forward; the hands come down ahead; the lead hand reaches across so the roll runs diagonally from
that shoulder to the opposite hip; the chin is tucked and the head and knees never touch the ground;
the body stays curled; the roll's end brings the far foot under and the robot stands without a
separate get-up. Of the four landings studied, roll landings keep the most forward speed and spread
the vertical deceleration over the longest time.

**The module and the rule.**
- `recovery_roll` (`terrain.parkour.mod_recovery_roll`, experimental): 2.5 m of platform ending at an
  edge, then a landing 4.5 m long and 4 m wide, 0.6 m lower at level 0 and 1.6 m at level 1
  (`climb_starts.ROLL_DROP_RANGE`); the course goes on at the landing's height, as after stairs down.
- The edge's `RollActor` places and scores the roll's poses from 1.5 m before the edge to the
  landing's end. Its one waypoint, the landing's end, counts only once the robot has **rolled** (the
  root within 0.45 m of the landing with the trunk's up axis past ~73° from vertical: on the
  shoulder or the back, not a crouch) and then **stood** 0.5 s on its feet alone (the get-up's
  standing test). A stiff landing that stays up never passes, nor a roll that ends lying down.

**The poses** (`climb_starts.RECOVERY_ROLL`, made by `scripts/make_climb_keyframes.py --roll-module`
into `g1_parkour/recovery_roll_poses.py`, the right shoulder leading; the score takes the mirror too):

| Stage | What | Starts |
| --- | --- | --- |
| `roll_edge` | crouched at the edge, knees ~70°, trunk forward, arms back | at rest, on the platform |
| `roll_drop` | in the air just before touchdown, knees bent, arms forward-down | **target only**; moving: falling as the drop has it by then, 2.5 m/s on |
| `roll_land` | the landing's absorption: a squat, trunk ~45° forward, hands reaching ahead off the floor | moving on at 1.5 m/s |
| `roll_reach` | frame 1: squat folded forward, both hands flat to the left of the head, the right across in front of the left knee, head tucked under | moving on at 1.2 m/s |
| `roll_shoulder` | frame 2: back of the right shoulder down between the hands and the body, hips driven up from legs still long, head tucked under | **target only**; moving from 0.0.5: 1.2 m/s on, turning 3 rad/s |
| `roll_over` | between 2 and 3: the hips over the top — the back pose with the legs folded and the trunk rounded as far as the abdomen goes (−75°), head tucked under, turned 35° about the lateral axis so the hips rise over the top and the legs tilt back over the head | **target only**; moving: turning 4 rad/s, 1.2 m/s on; from 0.0.7 a side entry onto the back, off the course's scored line |
| `roll_back` | frame 3: the entry rolled on a half turn, straight along the course — shoulder blades down, head behind and off the floor, **hips still high (0.52 m) and ahead**, legs folded and swinging over, hands coming forward (a transit, from 0.0.8); yawed 15° toward −y | **target only**; moving: turning 4 rad/s, 1.2 m/s on |
| `roll_sit` | between 3 and 4: down onto the seat, trunk tucked forward and curling up, both arms straight into the floor beside and behind the hips to push, left foot flat ahead, right leg folding to the side | **target only**; moving: turning 2.5 rad/s, 1.0 m/s on |
| `roll_exit` | frame 4: half kneel, right shin across the floor to the side, left foot planted, trunk forward | at rest |
| `roll_stand` | standing | the end only (`never_started`) |

- The roll's middle (the user, 2026-12-04): it starts on the shoulder and pushes with the legs, keeps
  that side down as the hips come over the top (`roll_over`) and the back goes into the ground straight
  along the course with the legs following behind, then comes down onto the seat (`roll_sit`) with the trunk tucked and the arms pushing, the
  legs already folding into the exit's shape. An inverted "cross" between the shoulder and the back,
  and a pose over the far hip, were tried and dropped (the user).
- Spacing (the user, 2026-12-04: achievable in succession): each pose is laid out by what stays put
  from the last — the feet where they landed through the reach and the shoulder entry, the hands
  planted at the reach through the entry, the upper back 0.3 m past the shoulder's contact, the seat
  where the hips came over, the exit over the foot the sit planted, a step to standing
  (`climb_starts.ROLL_ALONG`). Steps of the line in pose distance: land→reach 0.29, reach→shoulder
  0.18 (the set's reach floor is 0.1 m, not the get-up's 0.25), shoulder→over
  0.67 (the legs' swing from behind to overhead), over→back 0.57, back→sit 0.75, sit→exit 0.46,
  exit→stand 0.74.
- From 2026-12-04 (the user: look natural) the poses from the reach to the exit follow the coaching
  script (ADAPT's coaching database, London Parkour and Breaking Muscle via parkourchase.com, the
  Parkour Wiki, hbmag.com): both hands flat to the lead side of the head, the lead hand across in
  front of the opposite knee; chin tucked, looking back under the arm; the back of the lead shoulder
  takes the floor and the body rolls over it, rounded, on the diagonal to the **opposite** hip; knees
  bent, feet never slapping; out over that hip with the knees facing sideways, the lead shin across
  the floor and the other foot planted. The right shoulder leads, so the line drifts left.
- A limit of this body: it has no neck and its head sits 0.19 m past the shoulders, so the shoulder
  entry and the inverted cross keep the trunk ~60° from vertical and the hips ~0.5 m up; steeper, the
  head would take the floor before the back. The head grazes within ~5 cm in those two poses.
- Poses nothing can start from are targets only (the user): those plainly in motion are started
  moving, the shoulder pose has no start at all (its weight is on the shoulder and the hands with the
  hips going over: started still it would collapse, and a guessed push would teach that guess), so
  the roll from the reach is learned whole.
- Made once on a flat floor, laid out per drop (0.6–1.6 m by 0.1): the edge crouch on the platform,
  the drop pose short of where the feet land after a 2.5 m/s run-off (`roll_landing_x`), the floor
  poses in order from there, the stand ~2 m on.
- Pictures: `assets/recovery_roll/` (each pose in three views, and the line laid out on the module);
  remade with `python scripts/make_climb_keyframes.py --poses roll_edge roll_drop roll_land roll_reach
  roll_shoulder roll_cross roll_back roll_rise roll_exit roll_stand --render assets/recovery_roll`.

**Task** (`RecoveryRoll`, `tasks.recovery_roll_cfg`): Procedural's body, observations, domain
randomisation and rules on courses of one drop.
- Three in four episodes start from a stage (the curriculum's frontier walks back from the exit),
  the rest run off the edge from the course's start and move the drop's level. Full action noise.
- The run-off asks 2.5 m/s, fixed (`ROLL_RUN_SPEED`, no speed curriculum): the level is the drop.
- No height or tilt ending (the roll is upside down); a 12 s episode, the stall clock, or going off
  the landing into the pit end one.
- `stage_pose` 30 a stage along the line, going on from the nearest later pose when one is skipped
  (`stage_pose_skip` 4: a fast roll passes the shoulder pose in a step or two); the head on the
  floor costs 3 a step (`head_contact`, Procedural's 1: the chin's tuck is the coaches' first rule);
  impacts and joint limits as Procedural's.
- Tests: `tests/test_recovery_roll.py`.
- Waypoint rules (2026-12-05): see the 0.0.1 notes below.

- `recovery_roll_0.0.1` (8 h from `procedural_0.0.29`, 2026-12-05 00:17): **passed nothing**, two rule
  bugs. Starts from the exit stood up and ran on into `no_roll`, the roll never having been seen
  (`rolled` was only detected live), so the frontier never left the exit; starts on the back never
  stood within the 3.75 s stall clock (Procedural's policy cannot get up from its back). From 0.0.2 a
  start at or past `roll_over` counts as rolled (`RollActor.ROLLED_STAGES`), the stall holds while
  down after the roll as on the get-up's pad (`holds_stall`), and the run resumes from
  **CatastrophicFall** (`catastrophic_fall_0.0.3`), whose get-up is the roll's second half: played on
  the course before training it passed over/back 4/4, exit 3/4, sit 2/4 and 2/4 whole runs
  (landing, going down, getting up), where `procedural_0.0.29` passed 0/20 everywhere.
- A stiff landing run on past the landing's end ends the episode (`no_roll`, from 2026-12-05):
  `procedural_0.0.29` ran across the finish pad and off the end of the course.
- `recovery_roll_0.0.2a` (1.5 h from `catastrophic_fall_0.0.3`, 08:26, stopped): the second half came
  at once (over/back/sit/exit ~100%), but the frontier sat on the reach at 0% throughout, and the
  whole runs went from 8/20 goals to `no_roll` 20/20: landing stiff and sprinting the 4.5 m to that
  free ending (~13 of progress) beat going down. So from 0.0.2: `no_roll` is charged as a fall and
  the task's fall penalty is 40 (Procedural's 10); and the landing and the reach are started moving
  on at 1.5 / 1.2 m/s (`climb_starts.ROLL_TURNING`), the drop's forward speed kept, as a roll landing
  does (the kinematics study) — the dive from a reach at rest never happened once.

- `recovery_roll_0.0.2` (8 h from `catastrophic_fall_0.0.3`, 09:48): over/back/sit/exit 100% within the
  hour and held; the reach 0% for 8 h; whole runs `no_roll` 20/20 throughout, the −40 paid nearly
  every episode. Reward totals of its stiff sprint against the fall checkpoint's fall-and-get-up:
  the sprint earned **`stage_pose` 300** — `stage_pose` counts any later pose within reach, and a
  robot running upright through the landing's end is at `roll_stand`, the last pose (the skip of 4
  made it worse) — and ~380 of `velocity_tracking` at the landing's 2.5 m/s command, where the ~3 s
  down cost 300–440 of `speed_shortfall`. So from 0.0.3:
  - the line is a strict sequence: `stage_pose` may count only the next pose or the one after
    (`RewardCfg.stage_pose_max_leap` 1, new) and no skip — the sprint now scores 68;
  - the speed command is 0 from the edge until the robot is up again (`RollActor.holds_speed`, as a
    ledge holds it for a climb): the landing is scored by its poses and its waypoint, not by speed;
    `progress` still pays through it.
  Resumed from 0.0.2's final (its second half and landing kept), not the fall checkpoint.

- `recovery_roll_0.0.3` (8 h from 0.0.2, 17:49): every stage 100%, the frontier walked back to the
  edge, the level to 1.0 (the 1.6 m drop), **goal 20/20** from hour 4 — and **not a roll**. Played
  noise-free, every episode lands on its shins, hands and chest, head down, trunk never past
  horizontal, 0.6 s down, and pops up; the pose score credited nothing from the course
  (`stage_pose` ~20 of 300 an episode). Two causes: `rolled` was only "root low and trunk tilted",
  which a chest-down knee-slide satisfies; and `roll_land` was folded onto the hands 0.13 m from the
  reach, so its reach was the 0.1 m floor and no landing from a drop ever hit it — with
  `stage_pose_max_leap` 1 the score then never left the edge. From 0.0.4:
  - **rolled means the back on the floor**: a trunk geom or an upper arm (the shoulder) touching the
    terrain with the chest facing up (`RollActor.BACK_GEOMS`, `CHEST_UP`), besides low and tilted.
    0.0.3's knee-slide now ends `no_roll` 4/4, as does the fall checkpoint's face-down fall; the
    policy still finishes from `roll_over` 3/3, so the frontier is the dive from the reach;
  - `roll_land` is the absorbing squat, hands off the floor (the study's initial contact), 0.29 m
    from the reach, its reach 0.15 m.

- `recovery_roll_0.0.4` (8 h from 0.0.3, 01:53): under the honest criterion the frontier, the reach,
  stayed at 0% all 8 h (two blips of 2–3%); over/back/sit/exit 100%. Whole runs drifted from the
  sprint to standing still on the landing until the stall (`stall` 15 / `no_roll` 5 of 20 by the
  end: a stall carried no −40). From the reach in motion it belly-flops flat onto its chest within
  0.5 s and stands back up: the shoulder→over transition was the one piece of the line no start
  ever showed, and three runs never found it. From 0.0.5 (the user's choices, 2026-12-06):
  - the shoulder pose is **started in motion** too (1.2 m/s on, turning 3 rad/s; it was the one
    target with no start): 0.0.4 played from it goes over onto its back 8/8 and finishes 3/8 already;
  - a stall on the landing before the roll is charged like `no_roll` (`RollActor.stall_is_fall`);
  - the set's reach floor is 0.2 m (was 0.1): a dive is paid for passing the shoulder pose, at the
    cost of the reach and shoulder (0.18 m apart) sometimes counting together.

- `recovery_roll_0.0.5` (8 h from 0.0.4, lr 1e-4) and `recovery_roll_0.0.6` (the same from 0.0.4 at lr
  3e-5; both slept through most of the night with the lid shut, so ran ~16 h of wall clock): the same
  result. The second half 100%; the frontier never left the shoulder; noise-free 0/10 rolls from the
  course and the reach, and **0/10 from the shoulder start, where 0.0.4 finished 3/8**. Traced side by
  side, 0.0.4 goes over from the shoulder (trunk −0.6 → chest up, back down, rolled at 0.3 s); 0.0.5
  **flips back the way it came** (trunk −0.85 → +1.0 in 0.6 s, chest down throughout), stands and waits
  for the −40 stall. The policy unlearned the tumble because the poses paid against it: a real roll
  from the shoulder goes over sideways onto the hip and comes no nearer than 0.54 m to the over pose
  (reach 0.29) nor 0.81 to the back, so `stage_pose` (two-sided) paid −5 to −8 for rolling and +5 for
  flipping back, and under the strict sequence nothing after the over pose could be credited. From
  0.0.7 (the user, 2026-12-08):
  - **the roll itself pays**: 50 once, the step the back first takes the floor
    (`RollActor.milestone` through `ledge_milestone`'s slot); a genuine tumble from the shoulder now
    earns 723–907 against the flip-back's 15;
  - **the over pose is off the scored line** (`StageSet.entries`: a side entry onto the back, still
    a start): this body cannot stack its hips over its shoulders out of a real shoulder entry, and
    the pose blocked every one after it. The back, 0.25 m from 0.0.4's own tumble, is the next target;
  - resumed from **0.0.4** (0.0.5/0.0.6 spent 16 h learning not to tumble), lr 1e-4.

- `recovery_roll_0.0.7` (from 0.0.4, 2026-12-08 13:39), watched mid-run by the user: from the shoulder
  and the reach it **cheats** — dips one shoulder to the floor at 0.35 s with the trunk still head-down
  (up axis −0.4, chest 0.04), is called rolled, and stands up with the get-up it already knows; and
  where it does reach the back pose it turns onto its stomach and stands from there, never through
  the sit. Two findings behind that:
  - the roll test had a hole: the upper arms counted as "back" contact and `CHEST_UP` was 0, so a
    shoulder touched down while inverted passed. **No run had ever rolled**: 0.0.4's "tumble" from the
    shoulder, credited 3/8 above, lands on the shoulder and turns onto the stomach (chest −0.98).
    From 0.0.8 the chest must plainly face up (`CHEST_UP` 0.5, cos 60°) with a trunk geom or upper
    arm on the floor; 0.0.7's trick and 0.0.4's turn both read `no_roll`, the back pose still counts;
  - **a sit-up from flat on the back is beyond this body**: a PD push toward the sit pose tops out at
    ~55° of trunk and falls back, the abdomen forced open (100 Nm), with or without the roll's spin.
    Only the roll's own momentum carried through brings the trunk up. So (the user's choice):
    **A.** `roll_back` is a transit, not a stop — hips 0.52 m up and 0.06 m further on, legs folded
    and swinging over, hands coming forward (the moment a continuous roll passes a beat before the
    seat touches), instead of lying flat at 0.40 m where the policy landed and stopped;
    **B.** `roll_turn` (new): down after the roll, the trunk's forward turn about the course's lateral
    axis pays 0.5 a step per rad/s up to 4 — carrying through pays, turning onto the stomach does not.

  0.0.7 was stopped at 2.7 h (its rest would have trained the trick); 0.0.8 resumes from **0.0.4**,
  the last checkpoint that never saw the shoulder dip pay.

  ```bash
  caffeinate -i python scripts/train.py RecoveryRoll --resume models/recovery_roll_0.0.4/final.zip \
    --run-name recovery_roll_0.0.8 --hours 8
  python scripts/play.py RecoveryRoll --checkpoint models/recovery_roll_0.0.8/final.zip --climb-stage roll_back
  ```

- `recovery_roll_0.0.8` (8 h from 0.0.4, ended 2026-12-09 01:03): drop level 0 -> 1.0 by 4.5 h, whole
  runs 20/20 from then on, every stage start ~0.97 — and **still no roll**. Deterministic, 36/36 runs at
  levels 0/0.5/1 fall forward, twist onto the back (~0.3 s), turn onto the stomach and push up: the
  trunk's forward turn about the course's lateral axis 1.5-3.3 rad (a roll's is 2π), about its long
  axis 3.3-4.7. From the over, back, sit and even the exit starts it lies down on its stomach too and
  stands facing back up the course. So from 0.0.9 (the user, 2026-12-09: the goal only by rolling):
  - **the head must go over** (`RollActor.turn`, `OVER_TURN` π): the trunk's up axis's angle in the
    course's vertical plane (`head_angle`; along the poses edge 0.6, reach 1.9, shoulder 2.6, over 4.1,
    back 4.4, standing 2π), summed by `forward_turn_rate` (0 while the up axis points sideways, so a
    twist, a log roll across the course or a cartwheel turns nothing), must be past head-down when the
    back takes the floor (`rolled`, the milestone) and when the robot stands. `roll_turn` pays the same
    rate (in the course's plane it equals the old lateral rate);
  - **no lying on the stomach after the roll** (`prone`, `on_front`: trunk over, chest down, a trunk
    geom on the floor);
  - down on the landing and standing 0.5 s without both ends the episode **`no_roll`** (charged as a
    fall, −40). Under these rules 0.0.8 passes nothing, from any start; 0.0.6 (interrupted) passes the
    sit 4/4 and the back 2/4, 0.0.4 and 0.0.7 only the exit.

  ```bash
  python scripts/train.py RecoveryRoll --resume models/recovery_roll_0.0.6/interrupted.zip --run-name recovery_roll_0.0.9 --hours 8
  ```

- `recovery_roll_0.0.9` (from 0.0.6, 2026-12-09 12:09, stopped by the user after ~4 h): the new rules held
  and the policy found no roll. Whole runs 0/20 (`no_roll`); the over, back, sit and exit starts
  0.75-0.98 (the sit slid 0.97 -> ~0.5); the edge, drop, land, reach and shoulder 0%. It dives onto
  its stomach and pushes up; from the shoulder it pushes back down, its turn 2.6 -> 0.3. Open-loop
  holds of the poses (shoulder or reach, then back, sit, exit) stall head-down at a turn of ~3.1:
  no run from 0.0.2 has got the head over. So from 0.0.10 (the user, 2026-12-09), **imitation**,
  DeepMimic's way (Peng et al. 2018): start along a reference and pay for tracking it.
  - **a reference clip** (`keyframe_clip.py`, `StageSet.clip`): the line's poses from the drop to
    standing, timed by each step's root travel at the poses' own speeds (at least 1 m/s) and head
    turn at their own rates (at least 3 rad/s), ~3.1 s for every drop. The root and the head angle
    follow cubic Hermite curves at the poses' velocities, the rest of the trunk's turn slerps, the
    joints run straight; velocities are the clip's own differences. The head angle runs 0.35 -> past
    π -> 7.5 (the sit's lean) -> 2π standing;
  - **starts along it** (`stage_motion_share` 0.8; always for the target-only drop, shoulder, back
    and sit): each stage's stretch, a state every 4 steps, drawn last-first by the start curriculum,
    lifted clear of the floor (`_lift_clear`). A start counts the turn the clip has made so far
    (`ClimbState.turn`);
  - **tracking it to its end** after such a start: the joints (`motion_tracking` 1, σ 0.3 rad) and,
    new, the trunk's orientation (`motion_tracking_root` 2, σ 0.5 rad), both kept while rolling
    (`MANTLE_TERMS`), up to ~600 over the whole clip.

  Commanding the clip's joints open-loop still stalls head-down from the drop, land and reach (turn
  2.75-3.3), but from the shoulder's stretch on it goes over and rolls (4/4, turn ~6): the back half
  is reachable, and the start curriculum works back from there.

  ```bash
  python scripts/train.py RecoveryRoll --resume models/recovery_roll_0.0.6/interrupted.zip --run-name recovery_roll_0.0.10 --hours 8
  ```

- `recovery_roll_0.0.10` (from 0.0.6, 2026-12-09 19:33 -> 12-10 03:33): **learned the roll**, the first
  run to pass under the head-over and no-prone rules. Eval 0/20 (`no_roll`) for its first ~18M steps, first
  goals at ~21M, level 1.0 at ~33M, then 18-20/20. Evaluated 2026-12-10 noise-free, whole runs from
  the platform: 20/20 at d=0 and 20/20 at d=1, all rolled, none prone; every earlier run (0.0.1-0.0.9)
  0/20 at d=0 under the same rules. From the stage starts 35/36 (one `no_roll` from the shoulder).
  Frames: it dives off the edge onto its hands and chest (~0.8 s face down), pikes the hips up, tucks
  the head and goes over one shoulder onto its back (rolled ~1.3 s after the edge; the trunk ~55 deg
  sideways, a diagonal shoulder roll), but ends lying on its side and gets up over hands and knees:
  ~2 s from rolled to up. Left to improve: landing straight into the roll (no prone pause) and coming
  up out of it in one move. `RollActor.turn` over-counts while the trunk lies near sideways (the
  1/p² term of `head_turn_rate` just inside `SIDEWAYS_PLANE`): runs end standing at 8-10 rad, not
  ~2π; the frames show the head really going over, but a sideways wriggle could add turn.

  **From 0.0.11 (2026-12-10, the user): a running long jump off a tower.** "Run fast, jump far, land
  on the feet and go straight into the roll", dramatic to watch; forward momentum makes the roll
  easier.
  - **the course** (`mod_recovery_roll`): 12 m of run-up at 4.5 m/s (`ROLL_RUN_SPEED`), a pit 3 m
    long at level 0 to 5 m at level 1 (`ROLL_GAP_RANGE`), the landing 7 m to 11 m below
    (`ROLL_DROP_RANGE`, 0.5 m steps); short of the landing is `fell_off_course`. Before building it,
    0.0.10 was started just before touchdown falling as from 5, 7, 9 and 11 m at 4.5-5 m/s: it rolled
    and stood 11/12 untrained, peak contact 30-85 body weights, the simulation stable;
  - **the line** (`RECOVERY_ROLL`): the edge crouch is gone; the cat leap's one-footed take-off at
    the edge (4.5 m/s on, 1 m/s up), the drop pose on the flight's arc just before touchdown, then
    the roll as before, the landing and reach keeping more of the run's speed (3.0 and 2.5 m/s);
  - **the clip** runs from the take-off (4.4-4.7 s): `keyframe_clip` times a step between two moving
    poses by the time their mean velocity carries the root across (`_carried`), so the flight follows
    its ballistic arc in its own time (1.3-1.6 s);
  - **new rules** (`RollActor`, each charged as a fall): `bad_landing`, the touchdown not on the feet
    (the shins may fold down with them: at 11-15 m/s the body falls ~0.2 m a control step);
    `no_roll`, lying on the stomach 0.2 s (`PRONE_HOLD`, before the roll too) or no roll 1.5 s after
    the touchdown (`ROLL_WINDOW`; the clip takes ~1.1 s); `slow_get_up`, not up 2.5 s after the roll
    (`UP_WINDOW`; the clip ~1.9 s and the 0.5 s hold); `turned_around`, standing up facing more than
    45 deg off the course;
  - **a recorded get-up** from the seat (`make_step_motions.py --moves roll_sit`): a search for a
    physical sit-to-stand facing on, scored by the poses to standing and gated by `standing_up`;
    recorded every step, it replaces the clip's tail from the sit (`ParkourEnv._spliced`,
    `StageSet.clip_recorded_at`). 8/8 seeds stood (40 iterations, 48 a generation); kept, seed 0:
    from the seat, carried by the roll's 1.5 m/s and 2.5 rad/s, it rocks onto its feet, swings the
    arms forward and stands facing on in 0.35 s (23 steps), no hands down, no turn; filmstrip and GIF
    in results/roll_get_up.

  0.0.10 on the new course: whole runs stop at the edge (`stall`; it has never jumped off a tower);
  from the take-off at level 1 it lands, rolls and stands 5/6; from the drop pose 0/6 (`no_roll`);
  from the landing it rolls but crawls up (`slow_get_up` 5/6). Next, from 0.0.10:

  ```bash
  python scripts/train.py RecoveryRoll --resume models/recovery_roll_0.0.10/final.zip --run-name recovery_roll_0.0.11 --hours 8
  ```

  `recovery_roll_0.0.11` (8 h from 0.0.10, 2026-12-10 10:36): jumps off the tower and lands on its
  feet; whole runs 60-75% in training at level 0 by 4.5 h. **But it never gets up from the seat
  forward**: from the seat (and from the clip's last frames, already nearly up) it sits down, turns
  face down propped on its hands, spins round, pushes up and turns back on its feet. `roll_turn`
  paid that: diving from the seat onto the chest, and pushing up after the spin, both turn the head
  forward. From 0.0.12: `roll_turn` pays only up to the seat's head angle (`RollActor.PAID_TURN`),
  and face down after the roll (chest down, trunk within ~9° of level or head down, whatever touches)
  ends the episode `turned_over`. The clip never comes near it (at the seat: up 0.44, chest -0.9).
  0.0.11 under these rules: back and over starts 0/6, sit 3/6, exit 6/6, whole runs 0/8.

  `recovery_roll_0.0.12` (from 0.0.11's last checkpoint, 2026-12-11 09:47, stopped after ~1 h): under
  the new rules 57-81% of its episodes still ended `turned_over`, goals 13-34% and no trend.

  **The get-up from the seat rebuilt (2026-12-11, the user: up by pressing the hands into the floor
  behind, onto both feet).** The exit over the far hip onto one knee (`roll_exit`) is gone from the
  line; in its place `roll_push` (the seat just lifting on straight arms behind, both feet flat
  ahead, the trunk a little back) and `roll_squat` (the hips over both feet, the arms swinging
  forward): sit, push, squat, stand. A first push with the hips low between hands and feet rolled
  onto its back when made: with the hips at 110° at most and a 0.40 m thigh, the robot cannot fold
  that far, nor reach the floor behind with the trunk forward. The seat's recorded get-up
  (`make_step_motions.py --moves roll_sit`, spliced into the clip) was searched again through the
  new poses from the seat at half the clip's speed (0.75 m/s; 0.0.11's own seats came at 0.5-1.9),
  and counts only once both hands have pushed on the floor behind the hips (`pushing_up`): 7/8
  seeds stood; the kept one pushes off the right hand behind (0.27-0.34 m behind the trunk,
  ~0.15 s), taps the left, and stands in 0.68 s facing on, nothing but the feet down, never face
  down. Pictures in `results/roll_get_up_poses/`, the move in `results/roll_get_up_hands/`; the old
  recording and poses are kept in `results/roll_get_up/`.

  **The push made a tuck (2026-12-12, the user: feet in toward the butt).** The push above had the
  feet 0.53 m ahead of the seat and the centre of mass 0.48 m behind them; the policy's own seats
  (0.0.12, the user's picture) sit the same way, legs out. Getting up means bringing the centre of
  mass over the feet, so the feet come in: `roll_push` is now the knees fully bent (155°), the feet
  0.17 m ahead of the seat and a little apart, the trunk leaning forward, both straight arms (elbow
  -90° is straight, reach 0.615 m) pressing into the floor 0.15 m behind the hips, the seat just
  lifting; the centre of mass 0.12 m behind the feet. Made 2.8 cm from its targets at worst, resting
  on hands and feet. Spreading the legs wide gains little on this robot (a scratch study: the deepest
  squat balanced on the feet has the butt 9.5 cm up with the knees together, 7 cm at the widest the
  hips allow): its thin limbs never meet the trunk, so the hips' 110°, the abdomen's 75° and the
  knees' 160° set the limit; the chest comes down onto the knees only with the butt ~0.1 m up. The
  squat and standing are laid out over the tucked feet (`ROLL_ALONG` 1.42 / 1.45, were 1.77 / 1.80).
  The recorded get-up (`STEP_MOTIONS["roll_sit"]`, tracked by `motion_tracking`) was not searched
  again: it keeps the feet 0.14-0.30 m ahead of the butt and the centre of mass behind them. Old
  push in `results/roll_get_up/`.

- `recovery_roll_0.0.13` (8 h from 0.0.12's interrupted.zip, 2026-12-11 13:46): the seat get-up's push
  and squat poses and the `turned_over` rule; the Mac slept 16:43-20:48 (the clock paused), stopped
  2026-12-12 01:08 after ~7.2 h of training for the tuck. `recovery_roll_0.0.14` (7 h from 0.0.13's
  interrupted.zip, 2026-12-12 01:10): the tuck.

- `recovery_roll_0.0.14` (7 h, ended 2026-12-12 ~08:15): fixed course 3 goals in 37 evaluations, nearly
  all `slow_get_up`. Noise-free: **from the tuck it stands 8/8**, but in whole runs (0/10) it rolls onto
  its seat with the legs out (feet 0.49-0.65 m ahead of the butt, knees 65-75°, the centre of mass
  0.40-0.46 m behind the feet; at most ~106° of knee bend while down) and bounces on hands and feet
  until `slow_get_up`. It arrives on the seat at a median 1.3 m/s, turning forward 3.4 rad/s, still
  leaning back. **Fixed (2026-12-12, the user):** (A) `roll_sit` is the seat it really reaches, the
  get-up's `getup_sit` (upright, hands behind, legs out, feet 0.64 m ahead of the hips), and the clip
  is kinematic from it (the recorded get-up from the old seat no longer joins it; `clip_recorded_at`
  dropped), so the seat's starts run along the clip from the legs-out seat into the tuck; (B)
  `roll_tuck` (100 a metre, `RollActor.tuck_gain`): down after the roll with a foot on the floor, each
  new closest the feet come in toward the hips, from 0.65 m in to the tuck's 0.18 (~47 in all).
  `PAID_TURN` 2π + 0.9 (was + 1.2, past the old seat's lean), just past the squat's, the furthest the
  clip now leans. `recovery_roll_0.0.15` (6 h from 0.0.14's final.zip, 2026-12-12).

- `recovery_roll_0.0.15` (final 2026-12-12 15:52): 0/20, all `slow_get_up`. Seated, knees 87-90°, feet
  0.55-0.57 m ahead of the butt (0.0.14: 83°, 0.52); it rises a little leaning forward, arms thrown out,
  and sinks back with its weight behind the feet. **The action range, not the joints, stopped the tuck**:
  the deepest targets were knee 110°, hip 93°, waist 57° (default plus 1.4 / 1.3 / 1.0 rad), where
  `roll_push` asks for 152°, 103°, 63°, so `roll_tuck` and the clip's tracking asked for what it could not
  command. RecoveryRoll alone now widens them (`tasks.ROLL_ACTION_SCALE`: knee 2.2, hip_y 1.6,
  abdomen_y 1.1, reaching 156°, 110°, 63°; the user, 2026-12-12; Procedural and the other specialists
  keep theirs). `recovery_roll_0.0.16` (6 h from 0.0.15's final.zip, rescaled on load, 2026-12-12 18:47).
  At 4.4 h the fixed course passed 18-20/20 at difficulty 1.0; noise-free whole runs 5/8, all rolled,
  knees to 140-146° down, seated feet 0.38-0.47 m ahead.

- RecoveryRoll's start pad waypoint (WP 1 in the viewer) asks 5 m/s from the spawn
  (`ParkourEnvCfg.start_speed` = `SPRINT_SPEED`; the user, 2026-12-12), easing to the roll's own
  run-up speed (4.5 m/s ± 15% jitter) by WP 1. Procedural's start pad keeps its speed. From the run
  after 0.0.16.

- `recovery_roll_0.0.16` stopped 2026-12-12 23:26 (`interrupted.zip`); its `final.zip` is
  `checkpoint_1903727648_steps` (~2.6 h, level 0.7-0.85), the user's pick: the run style and the roll
  as wanted.
- From 2026-12-12 (the user: way more varied) each course draws its drop at random, any of
  3-11 m in 0.5 m steps up to the level's highest (`climb_starts.roll_drop_draw`; 3 m at level 0,
  11 m at level 1). Until then the level alone set it (7 m at level 0 to 11 m at level 1), so at
  level 1 every course was 11 m over a 5 m pit. The pit stays tied to the drop: 3 m up to 7 m drops,
  growing to 5 m at 11 m (`ROLL_GAP_DROPS`); from 3 m the jump lands 4.2 m out, 1.2 m past it. The
  start and finish ask 5 m/s within 10% (`ParkourEnvCfg.sprint_jitter` 0.1; the run-up's 4.5 within
  `speed_jitter`'s 15% as before).
- From 2026-12-13 (the user) the tower's top and the landing are slabs as thin as the start pad
  (`PLATFORM_THICKNESS`, 0.4 m), not a tower solid to the ground and a 3 m deep landing block.
  `recovery_roll_0.0.17`'s final.zip on them from the course start: 12/12 goals at drops of 3-9.5 m,
  peak contact up to 69 body weights, no body more than 4 cm into the slab.

- **Climb on a full-range body** (the user, 2026-12-13, after the body survey in
  [results/body_limits](results/body_limits/README.md)): the policy's deepest targets reach the joints'
  own limits, knee 160° of bend, hip flexion 110°, trunk flexion 75°, hip rotation 60°
  (`tasks.HUMAN_RANGE_ACTION_SCALE`: 2.3 / 1.6 / 1.31 / 1.05, from 1.4 / 1.3 / 1.0 / 1.0), and the arm goes
  straight overhead: shoulder1's stop moves from -85° to -130° (mirrored on the left;
  `tasks.HUMAN_RANGE_JOINTS` through the new `ParkourEnvCfg.joint_range`), lifting the upper arm's
  highest elevation from ~140° to 179°, forward and sideways to 180°, with shoulder1's action scale
  2.1 -> 2.8 to reach the new stop plus its 0.5 rad past it. Climb alone (`climb_cfg`); CatLeap, built
  on Climb's settings, keeps the body it trained with (`climb_cfg(full_range=False)`). The other
  specialists and Procedural follow as each retrains. `climb_0.0.22` (4 h from 0.0.21's final.zip,
  rescaled on load, 2026-12-13 13:59): its first evaluation passed 3/20 at level 0.9 (12 stalls), where
  0.0.21 ended at 17-20/20.
  At 1.85 h it had recovered: 19/20 at level 0.95 (evaluations from 2 h on 15-19/20).
- From climb_0.0.23 (the user, 2026-12-13), Climb's courses:
  - **every target 2-5 m/s**, each waypoint drawn on its own each episode (`ParkourEnvCfg.course_speed_range`,
    `tasks.CLIMB_SPEED_RANGE`), the start pad's and the finish's too, in place of the run-up's 1.8 m/s
    within 15%, the pads' 1.2 and the 5 m/s module exit and finish. The speed profile still eases between
    targets at 2 m/s², so a short stretch may not reach its own before the next; the climb asks 0 at the
    wall as before;
  - **ledges to 1.75 m at level 1** (`tasks.CLIMB_LEDGE_TOP`, `make_parkour`'s new `ledge_top`), 0.06 m a
    level from 0.55 m; Procedural's stay `LEDGE_HEIGHT`'s 0.55-1.55 m. A resumed level now builds taller
    ledges (0.95: 1.69 m, was 1.50). Over 1.55 m the stage starts take the 1.55 m poses, so the poses
    standing on the floor start up to 0.2 m above it, as the crouch's (made to 1.35 m) did on 1.55 m.
- `climb_0.0.22` stopped 2026-12-13 16:28 (`interrupted.zip`, 1,868M steps, ~2.5 h), its workers at ledge
  level 0.95-1.0 (1.50-1.55 m then). `climb_0.0.23` (4 h from it, 16:31) trains on the 2-5 m/s targets and
  ledges to 1.75 m; its first evaluation, at level 1.0 (now 1.75 m), passed 0/20 (16 stalls).
- `climb_0.0.23` final (2026-12-13 ~20:30, 1,889M steps): the level fell to 0.65-0.8 in the first half hour and
  stayed there (workers at 0.7-0.8 at the end, 1.39-1.51 m); evaluations 15-20/20 there from the second hour.
  Noise-free play of final.zip, 20 course starts per height (seed 5000, 2-5 m/s targets): 0.55 m 17,
  0.75 m 17, 1.0 m 20, 1.35 m 20, 1.55 m 15, 1.65 m 4 (11 stalls), 1.75 m 0 (18 `bad_height`, ending
  ~2 m short of the riser). Up to 1.55 m about climb_0.0.21's rates (34/39/40/40/33 of 40) at the new speeds;
  the 0.2 m added on top not learned in 4 h.
- The taller ledges are gone again (the user, 2026-12-14: happy with 0.55-1.55 m). At 1.75 m climb_0.0.23
  reached up with its arms from the floor before jumping and never caught the lip. Climb's ledges are
  `LEDGE_HEIGHT`'s, as Procedural's; `make_parkour`'s `ledge_top` is removed. The 2-5 m/s targets stay.
  climb_0.0.23's saved levels (0.7-0.8) now build 1.25-1.35 m ledges, not 1.39-1.51 m.
- **CatLeap on the full-range body** (the user, 2026-12-14): `cat_leap_cfg` builds on `climb_cfg`, which now
  always applies `human_range`; the `full_range` switch is gone. CatLeap keeps its own 2.6 m/s run-up
  (`course_speed_range` None): from 2026-12-13 it had inherited Climb's 2-5 m/s draw by mistake, unused
  until now. VerticalRamp, built on `cat_leap_cfg`, keeps the body vertical_ramp_0.0.1-0.0.7 trained with
  (Procedural's scales and joint ranges) until its own retrain. `cat_leap_0.0.7` (3 h from
  cat_leap_0.0.6's final.zip, rescaled on load, 2026-12-14 09:45): first evaluation 4/20 at level 1.0
  (8 stalls, 6 falls into the pit), where 0.0.6 ended at 17-18/20.
- `cat_leap_0.0.7` stopped 2026-12-14 10:33 (`interrupted.zip`, ~45 min): recovered at once, 17/20 at
  0.9 and 0.85 in its first half hour, then 20/20 at 0.85; workers at level 0.8-0.95.
- **Speed draw per module** (the user, 2026-12-14: a 6 m/s target followed by a 3 m/s one made the run
  strange): `course_speed_range` now draws one speed per module, the start pad taking the first module's
  and the finish the last's, then each waypoint within `course_speed_jitter` (10%) of it, clipped to
  the range (`ParkourEnv._course_speed_draw`). Climb's 2-5 m/s works so too from its next run.
  CatLeap draws from **3-6 m/s** (`tasks.CAT_LEAP_SPEED_RANGE`) in place of its 2.6 m/s run-up;
  VerticalRamp keeps its own speed level. `cat_leap_0.0.8` (3 h from 0.0.7's interrupted.zip, 10:33):
  first evaluation 9/20 at level 0.85 (5 tip-overs, 4 `bad_height`).
  Back to 20/20 at 0.85 within ~4M steps; stopped by the user at 12:48 (2.2 h, 2,061.8M steps), the
  last checkpoint saved as `models/cat_leap_0.0.8/final.zip`. Last evaluations 20/18/19 of 20 at level
  0.95 (workers 0.95-1.0); in training 69% goals, review levels 86%; weakest stage starts take-off 36%,
  transition 50%; speed tracking error ~1.15 m/s.

- **StepUp on the full-range body** (the user, 2026-12-14): `step_up_cfg` ends in `tasks.human_range`, so
  StepUp and StepUpSpeed move like Climb and CatLeap (knee 160, hip 110, trunk 75 deg, arm straight
  overhead). Its toe clipped the hurdle's and climb's top by ~2 cm; a deeper knee and hip fold should
  lift it clear. Speeds stay its own levels (no `course_speed_range`). `step_up_0.0.6` (StepUpSpeed,
  2 h from step_up_0.0.5's final.zip). RecoveryRoll (knee 2.2, trunk 1.1, no shoulder change) and
  Run (knee 2.0) still have their own partial bodies; Procedural and the other specialists the old one.

- **StepUp targets as CatLeap's** (the user, 2026-12-14): 3-6 m/s, one speed per module, each waypoint
  within 10% of it, in place of its speed levels (`skill_speed_curriculum` off, as Climb and CatLeap).
  **Stage starts now move at that drawn speed**: each module's speed is drawn before the stage start is
  placed (`ParkourEnv._course_module_speeds`, read by `_module_speed`). Until now a stage start under
  `course_speed_range` moved at `base_speed` times the module's factor, at most its cap: cat_leap_0.0.8's
  take-off and flight starts began at 2.6 m/s while their targets asked 3-6 (its take-off stage passed
  36%). `step_up_0.0.6` stopped; `step_up_0.0.7` resumes from it.

- **One body, defined once** (the user, 2026-12-14): `parkour_cfg` itself now has the full-range body
  (`HUMAN_RANGE_ACTION_SCALE`, `HUMAN_RANGE_JOINTS`), so Procedural and every specialist share it. The
  per-task copies are gone: `human_range`, RecoveryRoll's `ROLL_ACTION_SCALE` (knee 2.2, trunk 1.1),
  Run's `RUN_KNEE_SCALE` (2.0) and VerticalRamp's reset to the old body; each reach of theirs lies
  inside the one body. Only Flat and Rough keep the model's. A test checks that every parkour task's
  body is the same. Tasks not yet retrained load their checkpoints rescaled (targets unchanged) and
  should dip at first, as Climb, CatLeap and StepUp did.

- `step_up_0.0.7` (StepUpSpeed, 2 h from step_up_0.0.6's interrupted.zip, 13:15): 3-6 m/s targets; first
  evaluation 1/20 at level 1.0 (17 `bad_height`), training success ~0.5 falling to ~0.4 in its first
  10 min. `catastrophic_fall_0.0.4` (1 h from catastrophic_fall_0.0.3's final.zip, 13:27, the user):
  the get-up on the one full-range body, sharing the CPU with step_up_0.0.7.

- **The one body gains three more human ranges** (the user, 2026-12-14), every parkour task's:
  - **Hip abduction 45 deg**: hip_x stop -25 -> -47 (the thigh 23.6 -> 45.6 deg out to the side, measured on
    the bodies), for straddling a hurdle and wide landings. Adduction stays 6 deg.
  - **A straight elbow**: elbow stop -90 -> -110 (19.5 -> 0.5 deg bent), elbow action scale 2.1 -> 2.42 so its
    deepest target is still 0.5 rad past the stop (a locked press or push-up).
  - **A stronger trunk**: abdomen torque ceilings 2x (40-43 -> ~80-86 Nm, ~2 Nm/kg, a human's trunk flexion;
    `tasks.HUMAN_TORQUE_SCALE` through the new `ParkourEnvCfg.joint_torque_scale`, after the gains like the
    legs' and arms'), and its springs halved (10/20/10 -> 5/10/5 Nm/rad, `tasks.HUMAN_JOINT_STIFFNESS`
    through `ParkourEnvCfg.joint_stiffness`): 6.5 Nm at full flexion, 8% of its torque, was a third.
  step_up_0.0.7 and catastrophic_fall_0.0.4, already running, train without these.
- `catastrophic_fall_0.0.4` final (1 h, ~3.1M steps sharing the CPU): evaluations 11 -> 11 -> 14 -> 15 -> 13
  of 20 (0.0.3 ended 11/20); the misses are slides off the pad and stalls. Trained on the full-range body
  before the hip/elbow/trunk additions.
- **CatastrophicFall's get-up stall clock halved** (the user, 2026-12-14): down after a fall, 3 s (200 steps,
  `tasks.FALL_STALL_STEPS`) to get up before the episode ends as a stall, from 6 s; Procedural keeps 6 s
  (`GET_UP_STALL_STEPS`). The clock runs on the course falls (60% of episodes); on the fall pad's own
  starts it is held while down (`GetUpActor.holds_stall`), so there only the 10 s episode limits a get-up.
  `catastrophic_fall_0.0.5` (2 h from 0.0.4's final.zip): also the first run with the hip, elbow and
  trunk additions.
- `step_up_0.0.7` final (2 h, ~7.5M steps sharing the CPU, `models/step_up_0.0.7/final.zip`): at 3-6 m/s,
  evaluations at level 1.0 went 1 -> 9 -> 11 -> 15 -> 10 -> 12 -> 13 -> 18 -> 14 of 20 (`bad_height` the
  main miss), speed error 2.3 -> 2.0 m/s; training passes climb 0.90, hurdle 0.94, both at level 1.0.
  Trained before the hip, elbow and trunk additions.
- **VerticalRamp on the one body, at 4-7 m/s** (the user, 2026-12-14): its reset to the old body went
  with the one-body change; now its speed level goes too (`skill_speed_curriculum` off): one target per
  module from 4-7 m/s (`tasks.VERTICAL_RAMP_SPEED_RANGE`), each waypoint within 10% of it, stage starts
  moving at it; entry starts are kept from plants at 0.8 of that drawn speed. 0.0.7's level sat at
  ~4.2-4.4 m/s. `wall_plant_speed` still pays its full 40 from 4.5 m/s. Procedural's ramp keeps the speed
  level (`vertical_ramp_rules`). `vertical_ramp_0.0.8` (3 h from 0.0.7's final.zip).
- `catastrophic_fall_0.0.5` stopped by the user at 15:41 (~37 min, 2M steps, sharing the CPU) to give
  VerticalRamp the compute; evaluations 12/20 and 12/20; the last checkpoint saved as
  `models/catastrophic_fall_0.0.5/final.zip`.
- `vertical_ramp_0.0.8` stopped by the user at 17:30 (~2 h, 7M steps): mastered on the one body at
  4-7 m/s. Evaluations 2, 15, 16, 19, 17, 18, 19 of 20; the last at level 1.0 (the first dropped it
  to 0.85). Speed error ~2.1 m/s (the plant reward saturates at 4.5). Saved as
  `models/vertical_ramp_0.0.8/final.zip`.
- WallRunDouble on 4-6 m/s (the user, 2026-12-14): `WALL_RUN_DOUBLE_SPEED_RANGE`, one speed per
  module, each waypoint within 10% of it, stage starts moving at it, no speed level (0.0.1's sat at its
  5 m/s ceiling). Procedural keeps `wall_run_double_rules`' 4.5-5 m/s level. `wall_plant_speed` still
  pays its full 40 from 3.8 m/s. `wall_run_double_0.0.2` (4 h from 0.0.1's final.zip, the first on
  the one body).
- `wall_run_double_0.0.2` stopped by the user at 19:20 (~1.7 h, 9M steps): evaluations 0, 11, 18, 19, 15,
  18, 15, 16, 19 of 20, the level back to 1.0 from the fourth on; speed error 2.4 -> 1.5 m/s. Saved as
  `models/wall_run_double_0.0.2/final.zip`.
- **`procedural_0.0.33`** (the user, 2026-12-14, 8 h from procedural_0.0.32's final.zip): the one full-range
  body (its checkpoint rescaled on load) and every teacher retrained on it: `PROCEDURAL_TEACHERS` now
  climb_0.0.23, cat_leap_0.0.8, step_up_0.0.7, wall_run_double_0.0.2 and vertical_ramp_0.0.8, at the same
  coefficients. Otherwise the task's defaults (lr 5e-5, two supervised passes, retention 3 from the
  resumed checkpoint, teacher drive 0.5). The 2026-12-08 plan above for 0.0.33 (drive hold, handover
  0.005) was never run. Procedural keeps its speed levels; the double wall run and the ramp stay
  fixed at 5.0 and 4.3 m/s, inside the new teachers' 4-6 and 4-7.

  ```bash
  python scripts/train.py Procedural --resume models/procedural_0.0.32/final.zip --run-name procedural_0.0.33 --hours 8
  ```
- The scene's two lights raised 20%, 8 -> 9.6 m (`scene.LIGHT_HEIGHT`; the user, 2026-12-14: the robot came
  up into them). MuJoCo's spot lights have no distance falloff, so it is no dimmer below, and brighter
  off the axis.
- `procedural_0.0.33` stopped by the user at ~21:58 (2.5 h; evaluations 0-3/20, completion 0.26 -> ~0.44),
  checkpoint `models/procedural_0.0.33/interrupted.zip`, for two changes:
  - **CatastrophicFall teaches the get-up** (`catastrophic_fall_0.0.5/final.zip` at weight 5 in
    `PROCEDURAL_TEACHERS`). While down after a fall, `info["teacher_skill"]` is `fall_pad`, so it labels
    those steps, and `--teacher-drive` draws each fall as a fresh attempt for it to drive. Before, only
    retention labelled them, and 0.0.32/0.0.33 got up from none of their falls (`progress/get_up_share` 0).
    The `GET_UP_EXEMPT_SKILLS` modules still end at a fall.
  - **One speed a module** (the user: no module asking 5 m/s and 2 m/s at once): no `module_exit_speed`.
    The 5 m/s exit sprint asked 2x the rest of the module or more in 77% of modules, median 3.4x. Each
    waypoint is now within 10% of its module's speed (`PROCEDURAL_SPEED_JITTER`, was 15%), median 1.08x,
    at most 1.2x. The finish still asks 5 m/s.
- **`procedural_0.0.34`** (8 h from procedural_0.0.32's final.zip, the defaults with both changes):

  ```bash
  python scripts/train.py Procedural --resume models/procedural_0.0.32/final.zip --run-name procedural_0.0.34 --hours 8
  ```
- **Procedural's speeds drawn as the specialists'** (the user, 2026-12-14: 0.0.34's waypoints still varied
  within a module): `PROCEDURAL_SPEED_RANGE` (3, 6) as `course_speed_range`, one speed per module, each
  waypoint within 10% of it. The per-skill speed levels, their slow modules and fixed speeds (double
  wall run 5.0, ramp 4.3) are off. The finish's 5 m/s sprint is applied after the draw (`_sprint_exits`
  now runs after `_course_speed_draw`; no specialist with a draw has a sprint, so theirs are unchanged).
  procedural_0.0.34 trains without this.
- `procedural_0.0.34` stopped at 23:03 (~1 h; checkpoint `models/procedural_0.0.34/interrupted.zip`) for:
  - **Get-ups on most modules** (the user): the ledge, cat leap, vertical ramp and both wall runs left
    `GET_UP_EXEMPT_SKILLS` (now roofs and footholds over pits only). A fall on the climb itself
    (`_climbing`, an actor's `mantling`/`relaxes_posture`) or into a pit (`get_up_pit_depth`) still ends.
    In 30 episodes of procedural_0.0.33's policy, 10 of 13 falls now become get-ups (3 of 10 before;
    6 of the 7 bad_height endings had been on the double wall run).
  - **The recovery roll in Procedural** (the user): `recovery_roll_0.0.17/final.zip` at weight 5 in
    `PROCEDURAL_TEACHERS`, the module at weight 2 with its stage starts. Its run-up draws 4-5 m/s
    (`ROLL_SPEED_RANGE` via the new `course_skill_speed_ranges`): from 11 m, 3 m/s lands ~4.5 m out, short
    of the 5 m pit. The height and tilt endings are off for the roll itself (the new
    `StepActor.suspends_fall_rules`, `RollActor`'s from the edge until up; RecoveryRoll has them off
    everywhere); its own endings stay. Its teacher runs Procedural's roll course 12/12 at level 1.
- **`procedural_0.0.35`** (the user, 2026-12-14 23:04, 8 h overnight under caffeinate, from
  procedural_0.0.32's final.zip): the one full-range body, 3-6 m/s per module, retention, and eight
  teachers (climb_0.0.23, cat_leap_0.0.8, step_up_0.0.7, wall_run_double_0.0.2, vertical_ramp_0.0.8,
  catastrophic_fall_0.0.5, recovery_roll_0.0.17). Log: `logs/procedural_0.0.35.log`.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.32/final.zip --run-name procedural_0.0.35 --hours 8
  ```
- `play.py`'s `LEFT_OUT` now only the trampoline and the single wall run (the user never saw a roll in
  playback): the double wall run, vertical ramp and recovery roll are in Procedural and play by default.
- **The gap half as hard** (the user, 2026-12-14, until a Gap specialist teaches it): `GAP_EASE` 0.5 on
  its length (0.6 m +-10%, was 1.2) and its landing's height offset (at most 0.175 m down). Built
  after procedural_0.0.35 started, so that run trains on the 1.2 m gap.
- **`procedural_0.0.35` final** (2026-12-15 07:03, `models/procedural_0.0.35/final.zip`): a step back but
  for the get-up. Evals 0-2/20 (1/20 at the end), completion 0.17 -> 0.30 while the level fell 0.705 ->
  0.596 (0.0.33 had 0.44-0.53 at 0.75-0.81). Get-ups now happen (`progress/get_up_share` ~0.2, 0 in
  0.0.32/0.0.33); cat leap 0.40 -> 0.57 and the vertical ramp 0.61 -> 0.71, but the careful modules fell
  (tilt passage 1.0 -> 0.48, stepping stones 0.76 -> 0.51, beam 0.90 -> 0.66, water tank 0.96 -> 0.61,
  stairs up 0.98 -> 0.66, ledge 0.84 -> 0.32, run 0.84 -> 0.28); gap, double wall run and roll at 0.
- **Why it stalls lying down where it could get up** (the user's picture, 2026-12-15): the fall teacher
  does too. Down, the observation's speed command is the module's: Procedural shows 3-6 m/s,
  catastrophic_fall_0.0.5 got up seeing ~1.5 (0.5-2.3). On the same 40 courses the student got up from
  1 of 10 falls, the teacher driving 2 of 10, the teacher with 1.5 shown 7 of 14 (the rest mostly rolled
  off the 1-2 m course). Student and teacher actions while down differ by RMS 0.15: it copied a teacher
  that lay still. On its own task the teacher passes 12/20.
- **Slower careful modules** (the user, 2026-12-15): `CAREFUL_SKILLS` (beam, stepping stones, water tank,
  ball balance, stairs up, ledge) draw 2.5-5 m/s (`CAREFUL_SPEED_RANGE`), the tilt passage 2-4
  (`TILT_PASSAGE_SPEED_RANGE`), via `course_skill_speed_ranges`; the rest 3-6, the roll 4-5.
- **CatastrophicFall for 0.0.6** (the user, 2026-12-15): courses at 2-6 m/s (`FALL_SPEED_RANGE`), covering
  every speed Procedural shows while down, and 8 in 10 episodes on recorded course falls
  (`FALL_COURSE_SHARE`, was 0.6). New course falls recorded with procedural_0.0.35 at the new speeds: 40
  courses of each of the 21 modules allowing a get-up, and 200 whole courses
  (`results/fall_starts/falls_procedural_0.0.35_*.npz`); the old file kept as
  `results/fall_starts/course_falls_procedural_0.0.28.npz`. 793 falls handed to a get-up: 130 on the
  start pad (the sprint start; built as the pad and a plain run, `ParkourEnv.COURSE_FALL_PAD_MODULE`),
  15-48 on each module but the ledge (1: its runs stall, rarely fall).
- **`catastrophic_fall_0.0.6`** (the user, 2026-12-15, 3 h from 0.0.5's final.zip). Log:
  `logs/catastrophic_fall_0.0.6.log`.

  ```bash
  caffeinate -i python scripts/train.py CatastrophicFall --resume models/catastrophic_fall_0.0.5/final.zip --run-name catastrophic_fall_0.0.6 --hours 3
  ```
- **`catastrophic_fall_0.0.6` final** (2026-12-15 14:54): its own evals 0.40 at the start (0.0.5 on the new
  falls and speeds) -> 0.6-0.85, 0.75 at the end. On 200 Procedural courses of procedural_0.0.35, the fall
  teacher driving while down: 0.0.6 got up from 34 of 64 falls, 0.0.5 from 16 of 53. Procedural's fall
  teacher from procedural_0.0.36 (`PROCEDURAL_TEACHERS`).
- **4 s to get up in Procedural** (the user, 2026-12-15): `GET_UP_STALL_STEPS` 267, was 400 (6 s).
  CatastrophicFall's own stays 3 s (`FALL_STALL_STEPS` 200, now a number of its own).
- **Why the roll teacher fails in Procedural** (2026-12-15): the observation's second waypoint. Aiming at
  the landing's end, RecoveryRoll shows its finish 2 m on, Procedural the next module's end (22 m on and
  3 m down on roll-only courses). Teacher from spawn at level 0, 10 runs: in Procedural 0/10 through (8
  sat and never stood, run-up top speed 5.1-7.2 m/s), 10/10 with the second waypoint moved 2 m past the
  landing's end (4.5-5.2 m/s); on its own task 9/10, 2/10 with Procedural's second waypoint.
- **The roll's fix** (the user, 2026-12-15): two waypoints, the stood-up one `ROLL_STOOD_LEAD` 2 m short
  of the landing's end, then the end (`mod_recovery_roll`). The roll teacher, unchanged: 10/10 through on
  Procedural roll-only courses at level 0 (8/10 at level 1), 10/10 on its own task. The 21 recorded roll
  falls in `course_falls.npz` now name the roll's second waypoint (the end they were recorded from).
- **procedural_0.0.35 beats 0.0.32 on today's courses** (60 courses each, noise-free): goals 25 vs 14,
  completion 0.67 vs 0.54, stalls 17 vs 31, modules 169/204 vs 128/169, cat leap 17/22 vs 7/16; speed
  held vs asked 0.79 vs 0.78. Its falling levels in training were harder draws, not unlearning.
- **`procedural_0.0.36`** (the user, 2026-12-15, 8 h from procedural_0.0.35): the slower careful
  modules, the eased gap, catastrophic_fall_0.0.6, 4 s to get up and the roll's two waypoints. A first
  start from procedural_0.0.32 without the roll fix was stopped after ~15 min
  (`models/procedural_0.0.36_aborted_from_0.0.32`). Log: `logs/procedural_0.0.36.log`.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.35/final.zip --run-name procedural_0.0.36 --hours 8
  ```
- **Speed bands** (2026-12-16): one module a course at procedural_0.0.35's level, 10 courses at each fixed
  speed of 2/3/4/5/6 m/s, noise-free. Specialists: the ledge's 10/9/7/1/0 (it stalls at the wall above
  4), the double wall run's 0/3/8/10/9 and the vertical ramp's 1/5/10/10/9 (short of the wall below 4),
  the roll's 0/9/9/10/5; the cat leap's, hurdle's and climb's 7-10 at every speed. Student only: the
  tunnel 10/10/9/4/0, water tank 10/10/10/9/2, air vent 10/10/10/8/4, ramp 10/10/9/9/5; the rest 8-10
  throughout. At a 6 m/s command the student runs 55-70% of it (3.3-4.2 m/s), at 2 m/s about all of it.
  procedural_0.0.36 at 1.70 B steps: the climb 10/10/10/9/6 (0.0.35 10/10/7/4/2), the roll still 0 at
  every speed.
- **Procedural's speeds from procedural_0.0.37** (the user, 2026-12-16): the specialists' modules where
  they pass (`SPECIALIST_SPEED_RANGES`): the ledge 2-3.5, the double wall run 4.5-6, the vertical ramp
  4-6, the roll 4-5; the run and wind turbine 4-6.5 (`FAST_SPEED_RANGE`); CatastrophicFall's courses
  2-6.5 to match (`FALL_SPEED_RANGE`).
- **The ball balance and the air vent out for now** (the user, 2026-12-16; `tasks.PAUSED_SKILLS`): not on
  Procedural's courses from procedural_0.0.37, nor in playback (`play.py` `LEFT_OUT`), unless named with
  `--skills`. Both modules stay built with their settings; a resumed checkpoint's levels for them are
  ignored.
- **A tilt in the tunnel is a fall to get up from** (the user, 2026-12-16; `GET_UP_TILT_ONLY_SKILLS`,
  `TerminationCfg.get_up_tilt_only_skills`): past `recovery_grace_steps` (0.3 s), a torso tipped past the
  tilt limit hands over to the get-up, under the roof too; too low while upright (a height ending) still
  ends the episode, as a healthy crouch under the bar is that low. Low and tipped at once counts as the
  tilt. Lying flat on the front the pelvis reads ~0.5-0.6 up, inside the limit: that still ends.
  procedural_0.0.35's tunnel failures at 6 m/s were 7 tilt and 3 height endings of 10.
- **procedural_0.0.36 stopped** 2026-12-16 ~11:50 at 1.70 B steps (`models/procedural_0.0.36/interrupted.zip`):
  evals 0-3/20, completion 0.24-0.42; levels up on the cat leap 0.56 -> 0.68, vertical ramp 0.70 -> 0.83,
  gap 0 -> 0.44, stairs up, water tank, beam; down on the run 0.26 -> 0 and the ledge 0.32 -> 0.16; the
  roll and the double wall run at 0. Get-ups 0.42 -> 0.47 of falls.
- **The fall teacher per module** (catastrophic_fall_0.0.6, 20 of each module's recorded course falls,
  noise-free): 204/440 got up. Lies still (stall) most on the tilt passage 3/20, water tank 3/20, hurdle
  5/20, stairs down 6/20, stairs up 8/20; rolls off narrow ones: lateral shift 4/20 (13 off), crumbling
  bridge 7/20 (11 off), ramp 6/20, seesaw 6/20; best on the vertical ramp, climb, cat leap, wind turbine
  14-15/20. Falls are drawn evenly, so the hard ones get no more practice than the rest.
- **`procedural_0.0.37`** (the user, 2026-12-16, 8 h from procedural_0.0.36's interrupted.zip): the
  specialists' speed bands, the run and wind turbine at 4-6.5, the ball balance and air vent out, the
  tunnel's tilt get-up; fall teacher still catastrophic_fall_0.0.6. Log: `logs/procedural_0.0.37.log`.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.36/interrupted.zip --run-name procedural_0.0.37 --hours 8
  ```
- **Course falls drawn by failure** (the user, 2026-12-16; `EventCfg.course_fall_by_failure`, CatastrophicFall's):
  a module weighs `REVIEW_FLOOR` plus the failure rate of its last `skill_window` (20) course falls
  (`failure_rate`, as the ledge review), then one of its falls at random. Evaluation still draws evenly
  (`train.py`), so its success compares with catastrophic_fall_0.0.6's.
- **`catastrophic_fall_0.0.7`** (the user, 2026-12-16, 8 h from 0.0.6, beside procedural_0.0.37): new course
  falls recorded with procedural_0.0.36's interrupted.zip (40 courses of each of 22 modules, the tunnel
  new, and 200 whole courses), `course_falls.npz` rebuilt from the 0.0.35 and 0.0.36 recordings (the
  previous file kept as `results/fall_starts/course_falls_procedural_0.0.35.npz`), falls drawn by failure,
  courses at 2-6.5 m/s. Logs: `logs/fall_pipeline_0.0.7.log`, `logs/catastrophic_fall_0.0.7.log`.

  ```bash
  caffeinate -i python scripts/train.py CatastrophicFall --resume models/catastrophic_fall_0.0.6/final.zip --run-name catastrophic_fall_0.0.7 --hours 8
  ```
- **Queued after procedural_0.0.36, cancelled** before it began (2026-12-16 ~11:50, for the restart as
  procedural_0.0.37; the user: the fall teacher lies still in falls it does
  not know; get up from 80% of Procedural's falls, under 50% now): record procedural_0.0.36's falls (40
  courses of each module allowing a get-up, 200 whole courses), rebuild `course_falls.npz` from the
  0.0.35 and 0.0.36 recordings (the roll's 0.0.35 falls re-pointed to its second waypoint), train
  `catastrophic_fall_0.0.7` 6 h from 0.0.6, then the get-up gate on procedural_0.0.36's falls. Log:
  `logs/fall_queue_0.0.7.log`.

  ```bash
  caffeinate -i python scripts/train.py CatastrophicFall --resume models/catastrophic_fall_0.0.6/final.zip --run-name catastrophic_fall_0.0.7 --hours 6
  ```
- **The student fell over on the ROLL marking** (procedural_0.0.37, 2026-12-16): the previous module's
  last waypoint is the tower's start, so 0.7 m before it, on the painted ROLL, the target switched to the
  landing's waypoints, ~20 m ahead and 3-11 m down. The student's observation normaliser (all modules:
  first waypoint 1.8 +- 1.1 m ahead, 1.0 +- 0.7 m down) read that at +17 and -10 standard deviations,
  clipped at 10; the roll teacher's own (+6.8, -5.7) had seen it every episode. Roll-only courses,
  noise-free, 10 each: the student fell at the tower's start 8/10 at levels 0 and 1; with the waypoint
  shown at most 4 m away (direction kept) 1/10 and 0/10, and it ran the tower and jumped.
- **Waypoints along the roll tower** (the user, 2026-12-16; `ROLL_TOWER_STEP` 3 m): at 3 m, 6 m and the
  edge, at the tower's height, before the landing's stood and end waypoints (the roll actor's, with its
  stood rule, unchanged). Pre-check, noise-free, 10 roll-only courses each at levels 0 / 1:

  | Who | Layout | Passed | Rolled, not up in time | Bad landing | Fell at the tower start |
  |---|---|---|---|---|---|
  | student (0.0.37) | before | 0 / 0 | – | – | 8 / 8 |
  | student (0.0.37) | tower waypoints | 2 / 0 | 7 / 6 | 0 / 3 | 0 / 0 |
  | roll teacher (0.0.17) | before | 10 / 8 | | | |
  | roll teacher (0.0.17) | tower waypoints | 10 / 9 | | | |

  A further waypoint at the touchdown, 1.5 m onto the landing, made the student jump short into the pit
  (9/10 at level 0) and the teacher pass 6 / 8: not used. The roll teacher is not retrained. The 42
  recorded roll course falls (all on the tower's start, level 0) re-pointed to the first tower waypoint
  (`course_falls.npz`; before: `results/fall_starts/course_falls_before_roll_tower_waypoints.npz`).
- **`procedural_0.0.37` stopped** 2026-12-16 14:17 at 1.71 B steps (`models/procedural_0.0.37/interrupted.zip`)
  for the tower waypoints.
- **`procedural_0.0.38`** (the user, 2026-12-16, 8 h from procedural_0.0.37's interrupted.zip): the roll
  tower's waypoints; everything else as 0.0.37. Log: `logs/procedural_0.0.38.log`.

  ```bash
  caffeinate -i python scripts/train.py Procedural --resume models/procedural_0.0.37/interrupted.zip --run-name procedural_0.0.38 --hours 8
  ```
- **`catastrophic_fall_0.0.7` result** (ended 2026-12-16 20:54, 8 h): on 20 of each module's recorded course
  falls (22 modules and the start pad, noise-free, today's `course_falls.npz`) it got up 265/440 (60%),
  catastrophic_fall_0.0.6 211/440 (48%). Up most: the ledge 11 -> 20, climb 9 -> 18, water tank 8 -> 16,
  ramp 9 -> 13, gap 6 -> 9, double wall run 7 -> 10, sliding elevator 8 -> 11, seesaw 3 -> 6. Down: the tilt
  passage 8 -> 6 (still lies still, 14 stalls), cat leap 13 -> 11. Still weakest: off the narrow ones into
  the pit (crumbling bridge 14/20 off, lateral shift 12/20 off, seesaw 8/20 off). Driving the get-ups of
  procedural_0.0.38's falls (160 courses): 15/25 stood, 0.0.6 13/25. Short of the 80% target.
- **`procedural_0.0.38` result** (ended 2026-12-16 23:00, 1.74 B steps, `final.zip`): the roll's training pass
  rate 0.02 (0.0.37's last 15%) -> 0.18, up within the first two hours, then flat; its level stayed 0. Stage
  starts: push 0.95, squat 0.95+, take-off 0.46, roll-over 0.44, land 0.14, so the landing and the roll into
  the sit are still the gap. Also up: ramp 0.28 -> 0.40, tunnel 0.23 -> 0.36, gap 0.58 -> 0.68. Down: ledge
  0.31 -> 0.20, vertical ramp 0.47 -> 0.37, double wall run 0.10 -> 0.06, stepping stones 0.46 -> 0.38. Fixed
  courses 0-0.10 success (completion 0.25-0.39), as 0.0.37.
- **`procedural_0.0.38` per module** (2026-12-17; one module a course, noise-free, 20 each at levels 0.5 / 1.0,
  speeds from each module's band): 777/1000 passed (0.0.37 753). Up: cat leap 9 -> 20 / 2 -> 8 (teacher
  16 / 13), vertical ramp 18 -> 16 / 4 -> 14, beam 1.0 9 -> 15, double wall run 10 -> 14 / 3 -> 4 (teacher
  19 / 20). Down: stairs up 1.0 12 -> 5, wind turbine 1.0 20 -> 12, stepping stones 0.5 18 -> 14. None
  passed: the ledge 0/40 (teacher 39/40), the roll 0/40 (teacher 36/40), the tilt passage at 1.0 (stalls
  at its first waypoint). The run passes 16/20 but 11 of them after a fall and a get-up.
  - Double wall run: the student plants on both walls but its push off B lands 3.5-4.2 m past the edge
    (teacher 5.5-5.8 m), short of the landing. At training's noise (0.5 of its std, which sits at the 0.35
    cap; the teacher's is 0.15) it passes 6/20 at level 0 and 1/20 at 0.5 (noise-free 13 and 14); the
    teacher 19 and 17. Its training pass rate (0.12 -> 0.05) followed the teacher drive's share down.
  - Ledge: lost in procedural_0.0.35, the first run at course speeds 3-6 m/s (it had been a fixed 1.8);
    its pass rate fell 0.35-0.43 -> 0.16 from the run's start and its level 0.80 -> 0.35 overnight.
    procedural_0.0.32 on today's body still climbs at 1.8 m/s (level 0.5 18/20, 1.0 3/20) but not at
    2-3.5 (1/20, 0/20); 0.0.38 0/20 at either. Noise-free it catches every time, then stays at the lip
    with hips ~0.68 m over a 0.61 m top and knees under it until the stall ending; on 1.55 m half never
    catch. From the teacher's stage poses it still finishes (leg up 0.97, push up 0.93, press 0.97).
- **For `procedural_0.0.39`** (the user, 2026-12-17; Procedural only; started 10:27, 8 h, log `logs/procedural_0.0.39.log`):
  - The ledge learnt again: weight 3 (`tasks.LEDGE_WEIGHT`, was 1.3), its teacher's coefficient 6 (was 3),
    its level held at 1.0 (`skill_level_floor`, now applied at the start and on a resumed checkpoint's
    lower level too, not only on demotion) with half its ledges drawn lower by failure (its review), at
    1.8-2.5 m/s (`tasks.LEDGE_RELEARN_SPEED_RANGE`; back to 2-3.5 once it climbs again).
  - A held teacher drive (`--teacher-drive-held`, Procedural 0.3) on the ledge, the double wall run and the
    roll: that share of attempts is driven the whole run (the old `--teacher-drive` still fades out on the
    rest), handing back within 0.5 s of a point along the move (`env.DRIVE_POINTS`: the ledge's catch and a
    knee over its top; the double wall run's walls A and B; the roll's take-off, touchdown and roll). Each
    starts at its last point and moves a point earlier once 60% of a window of 20 hand-backs pass the
    module (later under 20%); before the first, no drive. Logged as `drive_handback/<skill>` and
    `drive_handback_pass/<skill>`, saved in the checkpoint's `.state.json` (`drive_handbacks`).
  - The double wall run at action noise 0.2 (was 0.5).
  - 2 s tipped past the tilt limit allowed while climbing a ledge, cat leap or vertical ramp
    (`TerminationCfg.climb_tilt_grace`, was 0.3 s); it still ends there after it (no hand-over yet).
  - Fall teacher `catastrophic_fall_0.0.7` (was 0.0.6).
  - Not yet trained on by the fall teacher: of the 1645 recorded course falls, the ledge has 1 (on its
    run-in), the cat leap 32 and the vertical ramp 42, all before the wall (none on the lip or upside down
    over the hands); the roll's 42 all on its tower. Climbing falls end the episode, so none were recorded.

  ```bash
  python scripts/train.py Procedural --resume models/procedural_0.0.38/final.zip --run-name procedural_0.0.39 --hours 8
  ```

- `recovery_roll_0.0.5` (8 h from 0.0.4, 2026-12-07 10:29), at 4.7 h: **unlearned the roll**. Noise-free from
  the moving shoulder start it rolled 1/16 (0.0.4: 16/16, 7 goals); whole runs 0/16 for both. In training the
  shoulder start passed 0.11 in its first hour, then ~0.01; the mean episode reward fell 225 -> 204; each
  update took ~47 of its 320 gradient steps before the KL stop (learning rate 1e-4). The reward still
  favoured rolling: from the shoulder, 0.0.4's rolls earned ~+280 an episode (+25 until up, +254 after,
  the goal's +75), 0.0.5's stand-offs ~+70. But until the robot was up again, the standing terms charged
  the roll for being one: `upright`, `heading`, `base_height_low` and `angular_velocity`, about -70 of a
  rolled episode. So from 0.0.6 (the user, 2026-12-07):
  - **the roll counts as a climb** from the edge until up again (`RollActor.mantling`, `holds_speed`'s
    span). Under `mantle_climb_only` (RecoveryRoll's, as Procedural's) only the move's own terms pay
    there, as on a ledge climb or the get-up's pad: the pose line, progress, the waypoint, falls, impacts
    and the head. The run-off to the edge keeps the running terms;
  - **learning rate 3e-5** (`train.py` `TASK_DEFAULTS`, as WallRun's 2e-5).

- `recovery_roll_0.0.6` (8 h from **0.0.4**, not 0.0.5, 2026-12-07 16:24):

  ```bash
  python scripts/train.py RecoveryRoll --resume models/recovery_roll_0.0.4/final.zip --run-name recovery_roll_0.0.6 --hours 8
  ```

### Crouched start: a sprinter's set (2026-12-02)

`play.py --start-pose any` (or a named pose) starts each episode on the course's start in a
sprinter's "set", as in the user's block-start figure.
- **The pose:** hands on the line on straight arms, the shoulders ahead of them, the back about
  level. The front knee is bent ~90° and the rear ~125° inside, both knees clear of the floor.
  - The hips only reach shoulder height, not above as in the figure: with the front knee at 90°,
    the front hip is at its 110° flexion limit.
  - The poses were solved within the joint limits, then settled with the puppet
    (`make_climb_keyframes.py --poses sprint_set sprint_set_deep sprint_set_long sprint_set_short
    --start-module g1_parkour/start_poses.py`).
  - The user turned down two earlier tries: hips high and pitched over, then an "on your marks"
    crouch with the rear shin on the floor.
- **Variety (domain randomization):** each crouch start varies.
  - One of four variants: knees 90/55, 100/65 or 85/45 degrees bent, and feet 0.22-0.38 m apart.
  - Mirrored half the time, and the joints jittered by ±0.05 rad.
  - Turned by up to ±0.25 rad and moved ±0.1 m across (`EventCfg.start_pose_*`).
  - The usual mass and motor randomization applies, and CrouchStart adds friction 0.9-1.1.
- **Grace:** the height and tilt rules wait `EventCfg.start_pose_grace` (1 s) for the rise.
- **Teachers:** until the robot first stands, steps are labelled `start_pose`, so the retention
  teacher (`--retain-skip start_pose`) doesn't pull the rise back toward its own actions.
- **Logged:** `progress/start_risen`, `progress/start_rise_time` and `progress/start_x_1s` (metres
  covered in the first second).
- **`procedural_0.0.28` can't rise from it:** 0 of 30 from the sets, and 0 of 60 from the earlier
  crouch. It lunges or slumps and its torso never passes ~0.8 m.

```bash
python scripts/play.py Procedural --checkpoint models/<run>/final.zip --start-pose any
python scripts/play.py Procedural --checkpoint models/<run>/final.zip --start-pose any --seconds 3  # one start after another
```

- **`crouch_start_0.0.1`** (1 h) from `procedural_0.0.28`: the CrouchStart task.
  - Procedural with half its plain starts in a set, the levels restored from 0.0.28
    (`tasks.CURRICULUM_TASK`).
  - The teachers and retention as 0.0.28's, plus `start_pose` skipped.

  ```bash
  caffeinate -i python scripts/train.py CrouchStart \
    --resume models/procedural_0.0.28/final.zip --run-name crouch_start_0.0.1 \
    --distill-from models/climb_0.0.21/final.zip models/cat_leap_0.0.6/checkpoint_2046450072_steps.zip \
      models/step_up_0.0.5/final.zip \
    --distill-coef 3 6 5 --retain-coef 3 --retain-from models/procedural_0.0.14/final.zip \
    --retain-skip climb hurdle start_pose --ent-coef 0.001 --hours 1
  ```

  - **Result** (final 18:21, ~2M steps at ~840 steps/s, sharing the CPU with catastrophic_fall_0.0.1).
    From the sets on Procedural courses, 30 episodes each:
    - Deterministic: 17 of 30 stood up, at a median 0.54 s (0.0.28: 0). 12 were still going at
      3 s.
    - Sampled: 10 of 30 stood up.
    - Most failures never rise (ended by the height rule at 1.3 s). The rest rise, then stumble
      within 1-2 s.
    - Standing starts are unchanged: 30 of 30, 5.4 m in 3 s.
    - In training, `start_risen` climbed from 0.02 to 0.25-0.40. The evaluation's success rate went
      from 0.05 to 0.15, with crouch starts in its mix.
- **The shuffle out of the set** (the user: "shuffles its legs, feet and knees too much").
  - crouch_start_0.0.1 rose in ~0.5 s, then pattered on with Procedural's own run: ~7.5
    touchdowns a second in its first 2 s, 0.25-0.45 m a step (a standing start: ~9.5, 0.22 m, 17%
    landing behind).
  - The retention teacher labelled every step after the rise as that run.
  - So a set start's first up to 2.5 s on the start pad is its **drive**
    (`EventCfg.start_pose_drive`):
    - Its steps are paid by the time they take, as the Run task's
      (`RewardCfg.feet_step_ahead_start_period`, 0.25 s: full pay at 4 steps a second and slower).
    - The teachers stay off it (`teacher_skill` "start_pose", as during the rise). A first module's
      teacher takes over at its first waypoint.
    - Logged: `progress/start_step_length` and `progress/start_step_rate`, the drive's counted
      steps. At the start of 0.0.2 they were 0.20 m and 2.7 a second, rise included.
  - The standing start's patter is the Run task's to fix.
- **`crouch_start_0.0.2`** (4 h, 2026-12-02 19:51) from `crouch_start_0.0.1`: the same flags with
  `--resume models/crouch_start_0.0.1/final.zip --run-name crouch_start_0.0.2 --hours 4`, sharing
  the CPU with three other runs.
  - **Hung at 21:49**, about 2 h in (4.4M steps). A worker raised `KeyError: 'cat_hang'` in
    `_grip_spread`: a climb's ledge was held while the cat leap was in play, and the cat leap's
    catch was looked up in the climb's poses. The main process waited on that worker until it was
    stopped the next day, so there is no final. Fixed: the grip spread pays only for a ledge of
    the obstacle in play.
  - **Its last checkpoint** (`checkpoint_1538504608_steps`, 21:41) against 0.0.1, from the sets,
    30 episodes, deterministic:
    - Still going at 2 s: 23 of 30 (0.0.1: 18).
    - The patter is unchanged: 15.6 touchdowns in 2 s (0.0.1: 15.7), median step 0.29 m (0.30).
    - In training, `start_step_length` went 0.215 to 0.246 m and `start_risen` 0.37 to 0.41;
      `start_step_rate` stayed ~2.7-2.9.
    - 4.4M steps is too little to judge the drive's reward.
- **Starting blocks** (2026-12-03, the user: "it always slips on flat floor right now").
  - Measured on 0.0.2's last checkpoint, first 0.8 s from the sets: the feet used 61-74% of the
    friction cone, 15-21% of their contacts at its edge, and slid back 7-8 cm. The starts that never
    rose pressed hardest against it.
  - A block's sloped face takes the push as a shove, not on friction. So 80% of set starts get
    two blocks (`EventCfg.start_block_share`, `scene.START_BLOCKS`), the rest the flat floor:
    - Each block's face is behind its own foot, along the set's heading (feet to hands), sloped back
      45 deg for the front foot and 60 for the rear, as on a track.
    - Each block is 6 cm thick and 10 cm wide (each foot its own lane; 14 cm caught a short set's
      rear foot). It stands ~11-14 cm off the floor.
    - Randomized: angle ±5 deg, 0-2 cm behind the foot, ±2 cm across, ±0.05 rad turned.
    - A set where a block would cut into anything but its own foot gets none.
    - Every scene carries both blocks, parked out of the way, so the model is the same for every task.
      Each sits on its own mocap body, which the environment moves (`data.mocap_pos`/`mocap_quat`).
      They only meet the robot (`<exclude body1="world">`, as for jointed terrain parts). Mass
      randomization skips them, so every other draw is the same as before.
    - The stumble rule skips them: the rear face at 60 deg would count as a trip.
    - Episode info `start_blocks` says whether a start had them.
  - Untrained, 0.0.2's checkpoint rose from 24 of 30 sets with blocks, against 20 of 30 without.
  - Only CrouchStart places them; to watch:

  ```bash
  python scripts/play.py CrouchStart --checkpoint models/<run>/final.zip --start-pose any --seconds 3
  ```

- **`crouch_start_0.0.3`** (4 h, 2026-12-03 14:13) from
  `models/crouch_start_0.0.2/checkpoint_1538504608_steps.zip`, with the blocks, 0.0.1's flags and
  `--run-name crouch_start_0.0.3 --hours 4`.
  - The feet slipped through the blocks (the user, 2026-12-03). The blocks were first world geoms moved
    with `model.geom_pos`. MuJoCo builds the world body's collision tree once, at compile, with
    them parked at (-50, 0, -50). So it culled some foot-block contacts: one set out of six had
    none, and its foot's sphere ended 1 cm inside the block. 0.0.3 trained on this. Fixed for
    the next run: the blocks are mocap bodies (above), and a test pushes each foot into its block
    and checks they collide. The previous set's blocks are also parked at the start of each reset,
    so they can't get in the way of the next start's pose.
  - Result (final.zip, ended 20:23; 30 sets each on the fixed blocks, deterministic):

    | | rose | survived 2 s | x at 1 s | x at 2 s | drive step |
    |---|---|---|---|---|---|
    | 0.0.3, blocks | 30 | 30 | 1.82 m | 4.04 m | 0.31 m |
    | 0.0.3, flat | 28 | 28 | 1.41 m | 3.60 m | 0.26 m |
    | 0.0.2, blocks | 30 | 27 | 2.08 m | 4.53 m | 0.29 m |
    | 0.0.2, flat | 25 | 25 | 1.62 m | 4.11 m | 0.28 m |

    Sturdier than 0.0.2 (no falls with blocks, 28 vs 25 flat) but about 0.5 m behind it at 2 s.
    The blocks help both (+0.4 m at 2 s).

### Run: a running gait (2026-12-02)

A specialist for a better running gait, the arms above all, and longer strides (December plan
item 2), after the user's gait-analysis figure (initial contact, mid stance, toe-off, the float).

**Before** (`scripts/gait_report.py models/procedural_0.0.28/final.zip`, noise-free, flat runs):

| asked | ran | steps/min | feet m | flight | arms | legs | hip flex..ext | hand swing | arm-leg | lean |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 m/s | 3.06 | 496 | 0.30 | 0.56 | 0.10 | 0.17 | -67..-33° | 22 cm | 0.57 | -6° |
| 5 m/s | 3.95 | 525 | 0.28 | 0.54 | 0.19 | 0.15 | -67..-28° | 14 cm | 0.09 | -5° |
| 6 m/s | 4.31 | 517 | 0.29 | 0.54 | 0.18 | 0.15 | -68..-21° | 14 cm | 0.05 | -4° |

- A shuffle at 8-9 steps a second. The thighs stay ahead of the torso (the hip never extends past
  -20°), and the torso leans back.
- The arms swing little, and at speed no longer with the legs (arm-leg 1.0 would be a textbook swing).
- **Why:** `feet_step_ahead` paid per step and saturated at 0.15 s of the command, so above ~4.7 Hz a
  quicker step cost nothing, and below it a slower, longer one earned less. At equal speed an 8 Hz
  shuffle earned as much as a 4 Hz stride (`tests/test_run.py`).

**The stride's poses** (`climb_starts.STRIDE_POSES`, `g1_parkour/run_poses.py`): contact, mid stance,
toe-off, float, the right foot's half (the left's is its mirror).
- Thighs 25° ahead at contact, 22° behind at toe-off; the swing knee folds to 135° (heel under the hips; 120° until 2026-12-03), the other knee driven to 60°.
- Torso 8° forward (sprinters lean ~5-10° at top speed, more accelerating; 12° on 2026-12-02, back to 8° on 2026-12-03 after run_0.0.2 still ran 0-5° back). Each arm swings against its own thigh, elbow ~90°, the back arm to ~35° (its stop).
- Set from joint angles with arm IK (`make_climb_keyframes.py`, `kinematic`), not settled by the
  puppet: a stride is no rest. Joint speeds are the poses' differences at a 4 Hz step.

```bash
python scripts/make_climb_keyframes.py --poses run_contact run_midstance run_toeoff run_flight \
  --run-module g1_parkour/run_poses.py --render /tmp/stride
```

**Task** (`Run`, `tasks.run_cfg`): Procedural's body, observations and rules on two run modules
(12-40 m).
- **Gait-phase poses:** `run_arm_pose` (1.0 a step; 3.0 from run_0.0.2) and `run_leg_pose` (0.5;
  2.0, the hips' pitch, the knees and the lean) pay `exp(-(rms / 0.35 rad)^2)` (0.6 rad from
  run_0.0.2) against the stride's pose at the gait's phase.
  - The phase is read from the feet: how far through a stance (contact → lift-off) or float
    (lift-off → next contact) the robot is, against the last ones' durations. So the poses follow
    the robot's own step rate (`ParkourEnv._stride_reference`).
  - Nothing with both feet down, under 2 m/s, or out of a healthy pose.
- **Step reward paid by time:** `feet_step_ahead` (8) pays each step times its duration over
  0.25 s (`feet_step_ahead_period`), and saturates at 0.25 s of the command. Full pay needs a 4 Hz
  step reaching 1.25 m at 5 m/s; a faster, shorter one earns less in proportion.
- **Starts:** 40% in stride from one of the poses at the run's speed level (mirrored, jittered),
  the start pad asking as much (`ParkourEnv._start_in_stride`); the rest standing. The crouched
  start is CrouchStart's.
- **Speed level (the user: 5-8 m/s, faster than ever):** from 4.5 m/s, never below, +0.25 per window,
  up to 8. A run is at speed only within 20% and 1 m/s of the command (Procedural: 30% and 1.5); a
  fifth of the runs go slower. Progress pays up to 8.5 m/s (`clip_progress`, Procedural's 6).
- **Logged:** `gait/cadence`, `gait/step_length`, `gait/flight_share`, `gait/arm_pose`, `gait/leg_pose`.

```bash
python scripts/play.py Run --checkpoint models/<run>/final.zip --start-pose run_contact
python scripts/gait_report.py models/<run>/final.zip --speeds 3 4 5 6
caffeinate -i python scripts/train.py Run --resume models/procedural_0.0.28/final.zip \
  --run-name run_0.0.1 --ent-coef 0.001 --hours 8
```

**run_0.0.1** (stopped at 2.5 h): faster than ever, but by lengthening the shuffle.

| asked | ran | steps/min | m/step | arms | legs | hip flex..ext | arm-leg | lean |
|---|---|---|---|---|---|---|---|---|
| 5 m/s | 4.04 | 457 | 0.53 | 0.10 | 0.13 | -73..-27° | 0.39 | -8° |
| 8 m/s | 5.03 | 458 | 0.66 | 0.12 | 0.13 | -75..-13° | 0.45 | -5° |

- The arms now swing with the legs, and speed comes from longer steps at a fixed ~460 steps/min.
- Against the poses at 5 m/s: elbows ~50° more bent, knees 33° more bent (never straighter than
  -58°), the thigh never behind the body, the torso 19° short of the lean. Steps take 0.06 s on
  the ground; a human with this 0.82 m leg takes ~1.6 m steps at ~185/min at 5 m/s.
- **Why:** the poses paid 0.19 a step and the stride 0.15, against progress's 3.5. At ~0.6 rad
  from the poses the 0.35 rad kernel scored ~0.1, so coming closer paid next to nothing. Scores
  fell over the run (arms 0.17 → 0.14, legs 0.18 → 0.12).

**From run_0.0.2:** kernel 0.6 rad (`run_pose_sigma`), `run_arm_pose` 3.0, `run_leg_pose` 2.0, the
lean three joints' weight in the legs' score (`run_pose_lean_weight`), the poses paid only at 75% of
the command or faster (`run_pose_min_speed_share`, so posing slowly earns nothing), `feet_step_ahead`
16. Its first log: poses 0.75 + 0.73 a step, the stride 0.34 (scores 0.37 / 0.53 on the wider kernel,
not comparable with 0.0.1's).

```bash
caffeinate -i python scripts/train.py Run --resume models/run_0.0.1/interrupted.zip \
  --run-name run_0.0.2 --ent-coef 0.001 --hours 8
```

**run_0.0.2** (8 h): the stride, but no faster.

| asked | ran | steps/min | m/step | arms | legs | hip flex..ext | hand swing | arm-leg | lean |
|---|---|---|---|---|---|---|---|---|---|
| 5 m/s | 3.94 | 316 | 0.75 | 0.61 | 0.64 | -61..11° | 79 cm | 0.65 | -5° |
| 8 m/s | 4.87 | 316 | 0.92 | 0.60 | 0.63 | -72..13° | 80 cm | 0.67 | 0° |

- Steps a third longer at a third fewer a minute, the thigh now behind the body at toe-off, the
  arms with the legs. The hands over-swing (elbows snap straight), the torso is still 18° short.
- Plateaued from ~5 h; the speed level wandered 4.6-5.4 m/s.
- **The knee's reach:** at 7-8 m/s the knee's action sat at -1 on 43-45% of steps, its target
  then 110° bent (default 30° + 80°), jogging's swing; the knee's torque was at its ceiling 4%.
  Sprinters fold ~125-145° (from memory; Bolt's stance knee bends ~35°, Čoh et al. 2018). The
  stride's own mid-stance pose asked 120°.

**From run_0.0.3** (2026-12-03, the user):
- **Knee action scale 1.4 → 2.0 in the Run task only** (`tasks.RUN_KNEE_SCALE`): the knee reaches
  145° (the joint stops at 160°). Procedural and every specialist keep 1.4, so their checkpoints
  load untouched (the user: don't disturb them; Procedural widens when the run is distilled in).
  For an hour on 2026-12-03 it was every task's; a rescaled VerticalRamp then climbed 23-32/40 at
  the full reach instead of 37-40/40.
- A checkpoint loaded at another scale is rescaled (`checkpoints.match_action_scale`), its
  last-action inputs' normaliser follows (`checkpoints.match_last_action_inputs`), and playback and
  teachers keep a widened action to its trained reach (`checkpoints.trained_action_range`;
  `--full-range` on play.py / gait_report.py lifts it). A training resume gets the full reach.
  `play.load_obs_normalizer` now needs the env, so the input rescale cannot be skipped.
- run_0.0.2 as trained: 4.86 m/s at 8 asked; with the knee's full reach (`--full-range`): 5.12.
- The stride's swing folds to 135° and leans 8° (above); the pose kernel narrows 0.6 → 0.5 rad.

```bash
caffeinate -i python scripts/train.py Run --resume models/run_0.0.2/final.zip \
  --run-name run_0.0.3 --ent-coef 0.001 --hours 8
```

**run_0.0.3** (stopped at 2.7 h): 3.70 m/s at 5 asked, 4.78 at 8. Not closing in on the command:
- **The gait rewards paid it to take longer.** A run ends at its goal and progress pays by distance,
  so a per-second reward is earned for longer by running slower. The pose and stride rewards paid
  ~2.3 a step (run_0.0.1's ~0.4); finishing 30 m at 5 instead of 4.5 m/s gained only ~+125.
- The hip's PD damping takes 86 Nm (95th percentile 133) of its 240 Nm at 7 m/s, against the drive
  90% of the time; the foot leaves the ground 0.26 m behind the pelvis with the thigh still 14°
  forward (not changed yet: halving the legs' damping is the next idea).

**From run_0.0.4:** the pose and stride rewards pay per metre (`gait_per_metre_cap` 1.25: each
step's times speed run ÷ commanded speed, capped), so a run's gait pays the same at any speed and
running slower no longer earns more.

```bash
caffeinate -i python scripts/train.py Run --resume models/run_0.0.3/interrupted.zip \
  --run-name run_0.0.4 --ent-coef 0.001 --hours 8
python scripts/gait_report.py $(ls -t models/run_0.0.*/*.zip | head -1) --speeds 5 6 7 8
```

**run_0.0.4** (stopped at 7 h). Its best checkpoint was at 3.2 h; after that it got worse. Same
seeds, 6 runs a speed, noise-free:

| checkpoint | ran at 5 / 8 asked | falls at 8 | steps/min | m/step at 8 | hand swing | lean at 8 |
|---|---|---|---|---|---|---|
| run_0.0.2 final | 3.94 / 4.86 | 0/6 | 316 | 0.92 | 80 cm | 0° |
| run_0.0.4 at 3.2 h (`checkpoint_1603321008`) | 4.06 / 5.03 | 0/6 | 350 | 0.88 | 55 cm | +2° |
| run_0.0.4 at 6 h | 3.85 / 4.84 | 4/6 | 285 | 1.00 | 90 cm | +14° |

- **The start:** it rocks back first (two steps that go nowhere), runs upright (~0° lean, where
  accelerating at 3.5 m/s² needs ~20°) in slow 0.22–0.30 s steps, and stalls ~0.5 s at 2.2 m/s
  while the command rises to 3.3.
- **Unstable:** the torso twists ±11° a step (0.0.2 ±7°), rolls ±6–8°, and the feet land 0.03–0.5 m
  apart. At 8 m/s it doubles before each fall forward.
- **Causes:** the step reward paid only steps lasting 0.25 s and covering 0.25 s × the command
  (1.25 m at 5 m/s) from the first one, so quick drive steps were paid little. Nothing shaped the
  drive (the poses pay from 75% of the command). Action noise 0.315 under a 0.35 ceiling (~18° of
  knee target noise a step): it trained one gait (300 steps/min, 0.57 m) and played another
  (285, 0.82 m).

**From run_0.0.5** (the user, 2026-12-03):
- `feet_step_ahead_own_speed`: a step's full-pay length is 0.18 s × the robot's **own** speed, not
  the command's. A step is ~speed × its time, so this is a step-rate target: full pay at 0.18 s
  a step (333/min) at any speed, less for slower or quicker ones. Short, quick steps pay in full
  while accelerating; the stride lengthens as the speed comes (0.9 m at 5 m/s, 1.4 m at 8).
- `run_drive_lean` 20°: below 75% of the command the legs' pose reward pays a forward lean instead,
  20° from a standstill, easing to the stride's 8° at 75%.
- Run's noise ceiling 0.2 (`train.py` `TASK_DEFAULTS`).

```bash
caffeinate -i python scripts/train.py Run --resume models/run_0.0.4/checkpoint_1603321008_steps.zip \
  --run-name run_0.0.5 --hours 8
python scripts/gait_report.py $(ls -t models/run_0.0.*/*.zip | head -1) --speeds 5 6 7 8
```

### NOTE:

```bash
V0 trained using all_curriculum & below timesteps, result = walking:
A)
Flat --timesteps 5_000_000
B)
Rough --timesteps 10_000_000
C)
Procedural --timesteps 30_000_000
```

**Evaluating models trained with weaker legs** (everything up to `procedural_0.0.5`).
Their observations and actions are unchanged, so they load and run, but their robot was weaker:

| Model | Leg strength (`torque_ceiling_scale`) | Arm strength | Procedural speed commands (`command_speed_range`) |
|---|---|---|---|
| `rough_*`, `procedural_0.0.1`-`0.0.3` | 1.0 | 1.0 | 0.75-1.5 m/s |
| `procedural_0.0.4` | 1.0 | 1.0 | 1.0-1.75 m/s |
| `procedural_0.0.5` | 1.25 | 1.0 | 1.0-1.75 m/s |
| `procedural_0.0.6` | 2.0 | 1.0 | 1.0-1.75 m/s |
| `procedural_0.0.7`-`0.0.11` | 2.0 | 1.5 | 1.0-1.75 m/s, then the pace (from `0.0.9`) |
| `procedural_0.0.12` onwards | 2.0 | 2.0, then 3.0 | the pace |

To see an old model as it trained, set its strength back before playing or evaluating it, and
restore the current value afterwards:

1. In `g1_parkour/robots.py`, set the four leg `torque_ceiling_scale` values of `HUMANOID`
   (`hip_x`, `hip_y`, `hip_z`, `knee`) and the three arm ones (`shoulder1`, `shoulder2`,
   `elbow`) to the model's values from the table. With 1.25x, `procedural_0.0.4` scored 56% instead of 60% on
   full `d` = 0.65 courses, and 31% at 2x: its full-effort moves overshoot.
2. For `procedural_0.0.3` and older, also set `command_speed_range=(0.75, 1.5)` in
   `parkour_cfg()` (`g1_parkour/tasks.py`), the speeds they trained with.

In a script instead, before creating the environment:

```python
from g1_parkour import robots
robots.HUMANOID.torque_ceiling_scale.update(hip_x=1.0, hip_y=1.0, hip_z=1.0, knee=1.0)  # 1.25 for procedural_0.0.5
```

Changes that make courses easier or harder but leave the robot alone apply to old models too:
lower gap landings, denser rubble, the 1.25 m tunnel cap and the relaxed height check under
ceilings. The `feet_clearance` reward changes the reward an evaluation reports, not behaviour.

### Optional (all three at once):

```bash
# flat -> rough -> procedural, each stage resuming the previous checkpoint
caffeinate -i ./scripts/all_curriculum.sh 8
```

### Versioning

`Example: flat_0.0.1, rough_0.0.1, procedural_0.0.1`

- x.y.z:
- x is major breaking changes,
- y is minor breaking changes (different obs dim),
- z is patch / iteration (same observation dimensions).

All models with identical x and y versions share observational dim.

Cameras: `side_view`, `chase_view`, `front_view` and `egocentric`, in that order when TAB cycles
the viewer's cameras. `egocentric` is a first-person view that moves with the body like a head
(`g1_parkour/camera.py`, render-only): a model camera on a mocap mount (no geoms, no joints)
that the environment moves to the eye every frame it renders, whichever camera is shown, so TAB
finds it in place. It replaced a camera fixed to the torso; `--camera egocentric_stable` still
works as an alias. The eye sits 2 cm ahead of and 10 cm below the torso's centre, at the chest;
the body never shows, as MuJoCo draws nothing nearer a camera than about 0.6 m here (1% of the
scene's size), which also hides an obstacle closer than that. It looks along the course (from
the previous waypoint to the first one 3 m beyond it) turned 18% of the way towards where the
torso faces, 30° down plus 48% of the torso's pitch, and tilts with 48% of its sideways lean. It
follows forward motion exactly and the torso's height almost directly, with the bounce
exaggerated to 1.56x against the torso's slow height so each footstep and landing reads as
up-and-down; sideways it keeps about 88% of the sway. On flat ground (the scanned ground
within 5 cm of level, nothing clipped, no ceiling) it glances 10-15° up every 3-8 s for 0.5-2 s,
and a glance once started runs to its end before anything else turns the view. It looks 15°
down while the ground scan has a magenta (clipped) reading, from about 1.9 m before a gap, or
sees ground more than 0.3 m above its floor (a hurdle, climb or flight of stairs, from about
1.5 m before); and 35° up while the upward scan sees a ceiling, from about 0.4 m before a tunnel
roof (the upward rays reach 0.4 m ahead) until it no longer sees one, which wins over looking
down. Every shift eases
in and out over 0.3 s. Glances draw on the camera's own random generator, so watching a run
never changes it. It never
leaves the head by more than 0.15 m up or down or 0.25 m sideways. Walking on flat ground the
course 2 m ahead moves 29 cm/s across the view, 22 of it up and down. A camera fixed to the
torso made it 616 cm/s, nearly all from turning with the torso's ±9° twist every stride; the
steadiest version (no twist, 30% of the bob) made it 2.6.

# 6-Parkour — procedural parkour skill sequencing (MuJoCo)

A second attempt at parkour after [5-HumanoidParkour](../5-HumanoidParkour), this time
with **procedurally generated courses** instead of one hand-authored track, and with a
config-driven MDP so every design choice can be ablated.

The structure mirrors [sjtumrgx/unitree_rl_mjlab](https://github.com/sjtumrgx/unitree_rl_mjlab)
(`Flat` / `Rough` / `Parkour` task lanes, `mdp/` term modules, `train` → `play` scripts),
but it runs on plain **MuJoCo + Gymnasium + Stable-Baselines3** so it works on macOS.
`mjlab` itself needs CUDA + `mujoco-warp` and is Linux/NVIDIA only.

The robot is the same textured humanoid as `5-HumanoidParkour/parkour.xml` — identical
body tree, joint ranges, tendons, actuators and the `assets/` textures (copied over), so
the two projects are visually and dynamically comparable. Two joint values are equalised so
the robot is exactly left/right symmetric, which the mirror symmetry training relies on: the
right `hip_y` armature is 0.01 like the left (0.008 in project 5), and the left knee has no
spring, like the right (stiffness 1 in project 5).

## Layout

```
g1_parkour/
  robots.py          # RobotSpec: humanoid (default) + optional Unitree G1 via Menagerie
  terrain/
    core.py          # Box / HeightField / TerrainSpec primitives
    flat.py          # flat plane lane
    rough.py         # fractal-noise heightfield + discrete obstacle blocks
    parkour.py       # 12 parkour skill modules chained into a random course
  mdp/
    observations.py  # obs terms, height scan, noise/latency
    rewards.py       # weighted reward terms
    terminations.py  # termination terms
    events.py        # domain randomisation + pushes
  scene.py           # composes robot + terrain into a compilable MJCF
  env_cfg.py         # TerrainCfg / ParkourEnvCfg dataclasses
  env.py             # ParkourEnv (gymnasium.Env)
  symmetry.py        # left/right mirror maps for observations and actions
  symmetric_ppo.py   # PPO with a mirror loss and/or mirrored minibatches
  tasks.py           # task + ablation registry
scripts/             # list_envs.py, train.py, play.py, ablate.py, repair_state.py, all_curriculum.sh
tests/               # smoke + invariant tests
```

## Tasks

```bash
python scripts/list_envs.py
python scripts/list_envs.py --keyword ablation
```

| Task                    | Terrain                    | Notes                                                   |
| ----------------------- | -------------------------- | ------------------------------------------------------- |
| `Flat`                  | flat plane                 | curriculum: faster commands, wider turns, longer routes |
| `Rough`                 | noise heightfield + blocks | speed commands, curriculum, friction/mass randomisation |
| `Procedural`            | random skill chain         | curriculum, friction/mass/gear randomisation, no pushes |
| `Parkour-Ablation-*-v0` | random skill chain         | one MDP change each, see below                          |

All three regular presets enable 45 ground-scan debug dots. Press `2` in the
viewer to hide/show them; `4` toggles waypoint labels and the live agent speed.
Debug dots do not add policy inputs. `Flat` and `Rough` have 113 observation
values because of their speed commands; legacy 112-input checkpoints are not
directly compatible with those presets.

`Procedural` also includes three upward terrain rays at forward offsets of
0, 0.2 and 0.4 m, starting 0.5 m above the floor estimated near the feet.
Their distances are capped at 2 m (also the no-hit value) and follow the
configured observation delay. The spacing is below the 0.24 m thickness of the tunnel bar,
so the bar is always seen from 0.52 m ahead until it is 0.12 m behind the torso. The earlier
0 / 0.5 / 1 m layout looked further ahead but missed the bar entirely while its centre was
0.13-0.38 m or 0.63-0.88 m ahead. A ray that starts inside a terrain box (stairs rising more than 0.5 m within the ray's
reach; hurdles and climbs now stop at 0.5 and 0.45 m) reads as a miss
instead of reporting the box's top face as a low ceiling. That false ceiling also lowered the
`base_height` target, asking the robot to crouch before climbs. The layout keeps three
readings, so the observation size is unchanged, but a Procedural policy trained on the old
offsets sees different values and needs to adapt. Flat and Rough have no ceilings or
obstacles taller than 0.5 m, so their readings stay at 2 m either way. Cyan dots show current overhead hits; misses
are hidden, and key `2` toggles both scan marker sets. These three policy
inputs make the Procedural observation size 115 instead of 112, so existing
112-input checkpoints require an explicit adapter or a new policy. Set
`ObservationCfg(overhead_scan=False)` to retain the previous layout.
Playback with `scripts/play.py` includes the upward readings by default, matching
the 115-input Procedural training preset. Pass `--no-overhead-observation` for
an older 112-input checkpoint: cyan dots remain active but the three overhead
readings are excluded from the policy inputs. Training presets are unchanged
by this playback option.

### Procedural parkour modules

`run`, `gap`, `stepping_stones`, `hurdle`, `stairs_up`, `stairs_down`, `ramp`, `beam`,
`tunnel` (duck under), `climb`, `lateral_shift` (turn), `rubble`.

**Per-skill difficulty** (`TerrainCfg.per_skill_difficulty`, Procedural): every skill has its
own level, and every module on a course is built at its skill's level, the same from the
first module to the last. A module is passed when the robot reaches its last waypoint and
failed when the episode ends (a fall, stall or timeout) short of it. Clearing a tunnel and then
falling at the next gap is a pass for the tunnel and a failure for the gap. Every module ends
in a flat run-out of at least 1.8 m (`EXIT_RUNOUT`) with its last waypoint at the end, so with
the 0.7 m waypoint radius it counts as passed only 1.1 m past its last hazard: a fall while
recovering, such as standing up after a tunnel roof, counts against that module.
The tunnel's run-out is 0.4 m longer still (1.5 m to the pass after the roof): its old
run-out passed d = 1 roofs 0.55 m past the end, and rubble counted as passed while the robot
was still in the blocks. `tests/test_skill_curriculum.py` checks the margin for every module. Each worker keeps each
skill's last 20 attempts at its level (`skill_window`): 75% passed or more promotes that skill
by 0.05, under 50% demotes it by 0.05, and the window clears on every change. The lines were
85% and 60% until `procedural_0.0.6`, but levels are judged on noisy training attempts, which
pass 16-28 points less often than the noise-free policy (hurdle at 0.6: 97% vs 69%; climb at
0.7: 100% vs 75%), so they held every skill a step or two below what it could do.

**Practice around the levels** (training only, as the curriculum runs): a fifth of modules
are built at a random easier level (`skill_review_share` 0.2, uniform below the skill's) and a
tenth up to 0.1 above it (`skill_preview_share`, `skill_preview_range`); the rest are at the
level. `TerrainSpec.module_kinds` records which, and only modules at the level count toward
promotion. Review keeps easy instances from being forgotten: training only at its level,
`procedural_0.0.6` dropped d = 0.5 gaps from 16 to 12 of 16 while its d = 0.9 gaps went from 5
to 15. Preview shows what promotion brings, such as hurdles up to 0.04 m taller. Evaluation,
playback and fixed-difficulty sweeps (curriculum off) build every module exactly at its level. The course length
(4 modules, up to 8) follows the skills' mean level, weighted as the course samples them.
Before, one level for the whole course was promoted on 80% of whole courses finished, and
courses ramped from 0.35 × that level at the start to the level at the end (since the first
commit). So only the last module was at the stated level, and the weakest skill held back
all the others: `procedural_0.0.5` at course level 0.70 ran clean at `d` = 0.9 on ramps,
rubble and lateral shifts, while its hurdles stopped at 0.31 m because no taller ones
appeared. Expect lower whole-course success than before: most skills now sit where they pass
50-75% of the time. Judge a run by its `skill_difficulty/` curves instead.
Practice follows the levels (`skill_maintain_share` = 0.25): each skill's weight is scaled by
`1 - 0.75 × level`, so a skill at level 1 gets a quarter of the modules it would at 0 and is
kept up rather than drilled. With `procedural_0.0.6`'s final levels that moves stepping
stones (0.38) from 9% of modules to 16% and hurdles (0.61) from 14% to 18%, and run, ramp,
rubble, stairs down and lateral shifts (all about 1.0) from 2-7% each to 1-4%. The mean level
that sets the course length uses the unscaled weights. `skill_share/` in TensorBoard shows
each skill's share of module attempts.

**Action noise per module** (`TerrainCfg.skill_action_noise`, Procedural
`{"stepping_stones": 0.6}`): while the active waypoint belongs to a listed skill's module,
training samples actions with the policy's std times that scale (0.35 → 0.21 on stones). The
environment reports it as `info["action_noise_scale"]`; `SymmetricPPO.collect_rollouts` samples
with it and stores it with the step, and the update evaluates log-probabilities and entropy
(mirrored copies included) under the same scaled distribution, so the PPO ratio stays exact.
With every scale 1, training runs stable-baselines3's own code; checkpoints load as before.
`train/noise_scaled_share` is the share of steps sampled at a reduced scale. Evaluation and
`play.py` use the noise-free action. Why stones: `procedural_0.0.6` passed d = 0.5 stones 84%
noise-free but 66% with its sampled noise, so their level sank from 0.58 to 0.38 against the
60% demotion line. The noise costs every skill about as much at its trained level, though
(32 tries each, noise-free → sampled): climb 0.7 100% → 75%, hurdle 0.6 97% → 69%, gap 0.85
97% → 69%, stairs up 0.65 94% → 78%, beam 0.9 94% → 78%. Less noise on one module trades its
practice at recovering from disturbances for cleaner crossings; check it after a run by
testing stones noise-free under pushes or full noise.
`procedural_0.0.5` and older checkpoints saved one level per worker; resuming one starts
every skill at that worker's level (0.70-0.75), and the windows sort them out within minutes.

- **Climb**: a step up of 0.15 + 0.28 `d`² m (`CLIMB_RISE`: 0.15 m at `d` = 0, 0.22 m at 0.5, 0.43 m at 1, the rise
  `procedural_0.0.13` had reached, since 2026-10-21; it was 0.45 m at 1), rising straight from the end
  of the floor so the robot can stand against the riser before stepping up. The block reaches
  down to the floor's underside, so no slot opens under a riser taller than the 0.4 m platform
  thickness. The humanoid's knee is 0.43 m and its hip 0.79 m above the floor and it has no
  hands; the earlier 0.3-0.75 m rise after a 0.2-0.6 m gap topped out at 95% of hip height, and
  a 0.1-0.3 m gap before the riser remained until now.
- **Tunnel bar**: marked `Box(ceiling=True)`. Downward ground rays continue below it, so a
  standing robot's ground scan reads the tunnel floor; before, from `d` = 0.25 up, the bar
  spanned the rays' start height (0.1 m above the torso) and up to five rays read it as a
  1.3 m wall. The upward overhead scan still sees it. Its covered stretch grows from a 0.24 m bar at
  `d` = 0 to a 1 m roof at `d` = 1 along the course, which has to be crouch-walked. Clearance is 1.45 m at `d` = 0 to 1.25 m
  at `d` = 1, a 0.28 m duck below the standing head top (1.53 m); it went down to 1.05 m, then
  1.2 m, where `procedural_0.0.3` cleared none of 16 bars at `d` = 0.9. While the upward rays see
  a ceiling, and for 60 steps (0.9 s) after, the height termination and the progress reward's
  support gate allow the torso down to 0.475 m above the floor instead of 0.665 m
  (`TerminationCfg.ceiling_bad_height_scale` = 0.5; Procedural only). With that, the same policy
  passed 15/16 bars at `d` = 0.6 (11/16 before) and 4/16 at 0.9 (0/16); most remaining failures
  are falls 1.6-3.5 m past the bar, standing back up from a crouch it never got to practise.
  The upward rays stay at 0, 0.2 and 0.4 m ahead: shifting them 0.2 m forward would see the
  bar 0.2 m earlier but lose it while it is still over the head, and the crouch target in
  `base_height` comes from the same rays. `ceiling_clearance` (−6 per metre per step, −3 until
  `procedural_0.0.5`) charges for every metre the robot's top is above the lowest ceiling those
  rays see, less 5 cm: −1.98 per step standing upright before a `d` = 1 roof, where the
  quadratic `base_height` target charged −0.072. Under the roof the robot's top can be no
  higher than the roof, so `ceiling_contact` (−1 per step) charges for any part of the robot
  touching it: `procedural_0.0.5` scraped every `d` = 0.9 roof with torso and arms, wedged at
  the front edge on 3 of 12 and pitched over past the end on 6, for about −7 per episode. The
  pillars holding the roof are 0.12 m thick and at most 0.175 m long (`TUNNEL_POST_WIDTH`,
  `TUNNEL_POST_LENGTH`), standing on the floor's edges (they used to hang half over the pit
  beside it), not side walls as long as the roof. A tunnel bar touched from below no longer counts as the ground
  the robot stands on, which had read the floor at bar height and asked it to stand up.
- **Hurdle**: 0.2 + 0.22 `d`² m (`HURDLE_HEIGHT`: 0.2 m at `d` = 0, 0.26 m at 0.5, 0.42 m at 1, the height
  `procedural_0.0.13` had reached at level 0.85, since 2026-10-21; it was 0.5 m at 1, 63% of hip height);
  it went to 0.65 m. Hurdle and climb grow with `d`² because `procedural_0.0.2` stepped over or
  onto 0.20 m every time and failed from 0.24 m: linear growth put every obstacle at
  `d` = 0.38 past that line, so it practised only obstacles it always failed.
- **Swing-foot clearance** (`feet_clearance` 0.5, every stage): while the ground scan shows
  terrain at least 0.1 m above the floor the robot stands on, from 0.2 m behind to 0.6 m ahead
  and within 0.2 m to either side, each foot in the air earns its height above that floor as a
  share of the obstacle plus 5 cm (at most 1). Nothing on flat ground, for a planted foot, or
  without forward motion (0.2 m/s), so it never pays for high-stepping in general or for lifting
  a foot in place in front of a hurdle. `procedural_0.0.2`-`0.0.4` stalled at hurdles and climbs
  of 0.24, 0.30 and 0.33 m. On `procedural_0.0.4`'s own runs it would have been 1.6-4.5% of the
  return on climb, hurdle and rubble modules and nothing on a flat run.
- **Posture and step-ups** (from `procedural_0.0.8`, every stage):
  - `base_height_low` (1.0) charges, every step, each metre the torso is below standing
    height (1.25 m over the ground holding it up, lowered under a roof) beyond 3 cm.
    `procedural_0.0.7` walked flat ground crouched, its torso at 1.15 m (the default stance
    is 1.27 m, straight legs 1.30 m) and its knees at a median −83° of the −87° the actions
    reach, leaving no bend for a step-up; the quadratic `base_height` charged that 0.004 a
    step, this about 0.04-0.07. Crouching under tunnel and vent roofs costs nothing.
  - `vertical_progress` (1.0) is `progress`'s vertical twin: it pays per m/s the torso closes
    its gap to standing height over the active waypoint, measured against the same target
    across a step. `base_height` measures against the ground under the torso, so with a foot
    on a climb's top and the torso still over the floor it asked for nothing more, where
    `procedural_0.0.6`-`0.0.7` failed their climbs. A 0.15 m deadband keeps gait bobbing and
    a low posture out of it. It is a potential, the change of one height measure with rises
    and drops alike, so any crouch, stumble or jump and its recovery nets zero; an ending
    repays the drops charged and not climbed back, so a fall costs nothing extra; and the gap
    a higher waypoint opens is never charged, so a failed climb keeps only what it rose.
    Replaying `procedural_0.0.7` without training on it: flat runs, gaps, hurdles and stairs
    down net 0.0; d = 0.6 climbs +13; d = 0.8 climbs +17 passed and +13 failed; d = 0.8
    stairs up +61 and +47; d = 0.9 tunnels +7, for standing back up after the roof. Paying
    rises only with a foot down had netted −9 to −17 on every module (each running stride's
    landing charged), and repaying the whole open gap at an ending had paid failed climbs as
    passed ones.
- **Leg strength** (`RobotSpec.torque_ceiling_scale`, humanoid): hip and knee torque ceilings
  are 2x (hip 240 Nm forward/back and 80 Nm sideways and twist, knee 160 Nm): 1.25x for
  `procedural_0.0.5`, then 2x from `procedural_0.0.6`, skipping the planned 1.5x step. They apply to the robot everywhere, every stage
  and every module, set after the position-control gains are taken from the old limits, so the
  joints are exactly as stiff and push the same up to the old limit. As modelled (2.9 Nm/kg at the hip, 1.9 at the knee, no ankles)
  its best standing jump rose 7 cm, against 30-40 cm for an untrained adult; through the
  position controller it rises 20 cm at 2x. `procedural_0.0.4` was at its hip and knee limits on a
  quarter of its steps even on flat ground, so its maximum-effort moves now overshoot: on full
  `d` = 0.65 courses it scored 60% at 1x, 56% at 1.25x, 42% at 1.5x and 31% at 2x (hurdles at
  `d` = 0.6: 11, 13, 8 and 2 of 16). Resuming it needs relearning at 2x; stepping 1.25 -> 1.5 -> 2
  over successive runs keeps most of its performance. `procedural_0.0.5` (trained at 1.25x)
  scored 65%, 60% and 48% at 1.25x, 1.5x and 2x on the same courses, so `procedural_0.0.6`
  starts with that dip to relearn.
- **Arm strength** (same mechanism, `shoulder1`, `shoulder2`, `elbow`): 1.5x (15 Nm) from
  `procedural_0.0.7`, 2x from `procedural_0.0.12` (0.0.11 finished 14/24 courses at 1.5x and
  16/24 at 2x), then 3x. The arms were 10 Nm per
  joint on a 42 kg robot: on hands and knees about 165 N rests on the hands, which with bent
  arms needs ~20 Nm at each elbow; a push up off the ground or the air vent's hand support
  needs more. `procedural_0.0.6` had an arm at its limit on 96% of steps, swinging them at full
  force, so stronger arms make the same swings overshoot: on full `d` = 0.6 courses it scored
  58% at 1x, 46% at 1.5x, 27% at 2x and 29% at 3x.
- **Speed curriculum** (from `procedural_0.0.9`, Procedural): every waypoint's speed command is
  the pace times its module's factor (`skill_speed_factor`: run 1.0, lateral shift 0.8, gap
  0.75, ramp and wind 0.7, down to 0.3-0.4 for water, stairs, hurdles and climbs), within ±15%,
  capped per slow skill (`skill_speed_cap`: climbs and water 0.8 m/s, stairs 1.0, hurdles 1.2,
  ...) so obstacles stay slow however high the pace climbs. Each worker's pace starts at 2.0 m/s
  and rises 0.1 m/s whenever its last 20 episodes covered 80% of the commanded speed
  (command-weighted, each step's speed toward its waypoint capped at its command), falling
  under 60%, up to 5 m/s (7 m/s from `procedural_0.0.12`: 0.0.11 reached 5.0 after 37M steps and
  ran runs at 3.65 m/s there); it is saved with the checkpoint's levels (`"pace"`) and logged as
  `progress/pace` and `progress/speed_covered`. This replaces `command_speed_range`'s sampling
  and the run's boost. `procedural_0.0.8` ran 1.2-1.4 m/s whatever it was asked (1.33 at a 2 m/s
  command, 1.41 at 3) and fell at every 4 m/s one, so the commands have to rise with it.
  Rewards for speed: the velocity-tracking kernel widens to 30% of the command
  (`velocity_tracking_sigma_rel`; 1.1 m/s short of a 2.4 m/s sprint now earns ~10% of the term,
  0.8% before), each m/s short of the command costs 0.5 a step (`speed_shortfall`, 1.0 from `procedural_0.0.10`), and
  `clip_progress` is 6 m/s. A larger progress weight would not help: over a fixed distance
  progress totals the same at any speed. The run clock was on as a backstop (`RUN_CLOCK_SHARE`
  0.45-0.6) until 2026-10-20, when it was switched off. Hurdles, climbs, stairs up and the crumbling bridge join stepping stones at 0.6x
  action noise, now that the bounds loss has brought the actions inside their range.
  For a run's gait: flight phases (both feet off the ground) count as `feet_air_time` from a
  2 m/s command (`feet_air_time_flight_speed`; it paid single stance only, favouring a walk),
  `feet_step_ahead` saturates at the larger of 0.3 m and 0.15 s of the command (0.75 m at 5 m/s;
  `feet_step_ahead_margin_time`), runs and lateral shifts get 1.2x action noise to explore, and
  gaps and rubble are capped at 3.0 and 2.5 m/s (the height scan's 1.4 m is 0.47 s at 3 m/s).
  On every resume `train.py` widens the observation normaliser for the speed inputs
  (`widen_inputs`, `SPEED_INPUT_STD`): procedural_0.0.8's forward velocity (std 0.51) and speed
  command (0.53) would have read 8 and 7 std at 5 m/s, its lateral and vertical velocity past the
  ±10 clip; now 1.5, 0.75, 0.75 and 1.3, with the first-layer weights scaled by the same factors
  so the actor and critic give exactly the same outputs.
  From `procedural_0.0.10`, three changes after `procedural_0.0.9`'s pace rose 2.0 → 2.9 while
  it still ran 1.37 m/s at a 2.9 m/s command: the pace is judged on the fast, open modules alone
  (`pace_skills`: run, lateral shift, gap, ramp, wind turbine, stepping stones), since the slow
  modules' easily met commands had carried it; those six are weighted 3.0 (`SPRINT_SKILLS`;
  wind turbines 2.0, stepping stones 0.5) and every other skill 0.5, so at 0.0.9's levels the
  pace modules are ~54% of modules, up from ~20% (runs were ~1.3%), and runs are 6-20 m long with
  white distance lines every 5 m, each with a "<d>m" label on the top just before its line along
  the robot's right-hand edge (the side `side_view` looks from), reading along the course, and
  "Run" along the same edge at the module's start; every other module has its name painted the
  same way on the flat just before it (`MODULE_LABELS`, e.g. "STEPPING STONES", one word a line); a
  shortfall costs 1.0 a step per m/s instead of 0.5 (played at pace 2.9, 0.0.9 earned 2.2-2.8 a
  step on slow modules, whose commands are easily met, but 1.1-1.5 on sprints run at half their
  command, so its velocity tracking came from slow obstacles; going 1.45 -> 1.8 m/s on a 9 m run
  now gains ~240 instead of ~125) and the crumbling bridge is capped at 1.5 m/s; and the hip pitch and knee
  targets reach 1.15x and 1.2x further (`joint_action_scale`; the knee reached −87°, a sprint's
  swing bends ~110-130°). Played at its levels and pace, `procedural_0.0.9` passed 16% of
  courses at 1x, 25% at 1.15x / 1.2x and 0% at 1.3x / 1.4x, so the range widens a step per run.
  From `procedural_0.0.11`, a speed profile (`speed_accel`, `speed_decel`, 2 m/s² each) ramps
  the command across waypoint boundaries instead of jumping: a stretch before a slower one starts
  slowing early enough to reach its speed by the waypoint switch, 0.7 m short of the boundary
  (slow into a precise module), and before a faster one a module's flat run-out
  (`ModuleOutput.exit_flat`, less 0.6 m to recover past its last hazard, `speed_up_recovery`)
  already speeds up for it (fast out); the next stretch carries on from there at the same rate.
  A climb's 0.8 m/s used to jump to a run's 2.9 m/s, charging a second of shortfall no robot
  could avoid, while a run asked 2.9 m/s until 0.24 s before a climb's riser. `procedural_0.0.9`
  gained only 0.6 m/s in the second after a command rise and lost 0.1 m/s after a drop. The
  profile lives in `command_speed`, so the observation, the rewards and the pace all read it.
  A run's clock is set from the time this profile itself takes over the run
  (`ParkourEnv._command_time`), braking for a slower module ahead included. Until 2026-10-20 it
  timed each stretch at its waypoint's full sprint, so a run braking for a tilt passage or a
  hurdle as the profile asked ran out of time: `procedural_0.0.12` (pace ~6) ended 7 of 12
  run-and-tilt-passage courses and 2 of 12 run-and-hurdle courses `too_slow`; with the fix, 0,
  and it finished 10 and 8 of them instead of 3 and 4.
  Also from `procedural_0.0.11`: speed caps that rise with a skill's level, a (level 0, level 1)
  pair in `skill_speed_cap` (stones and tunnel 1.2-2.5 m/s, beam and icy slide 1.2-3.0, seesaw
  1.0-3.0, stairs down 0.8-1.6, rubble 2.0-3.5), so promotion speeds a skill up and demotion
  slows it back down; higher fixed caps on modules whose cap, not the robot, had set their speed
  (crumbling bridge, air vent, spinning barrel, ball balance and sliding elevator 3.0 m/s, tilt
  passage and water tank 1.5, gap 3.5; hurdle, climb and stairs up held at 1.2, 0.8 and 1.0).
  Played at its levels and pace 3.65, `procedural_0.0.10` already went faster than the old caps
  on most of them and still earned 1.9-3.0 a step at the new commands; it finished 8/16
  crumbling-bridge courses at the new cap against 3/16 at the old 1.5 m/s, its planks dropping
  after each touch; stepping stones' action noise 0.6 -> 0.8, to find one step a
  stone at speed; and the start and finish pads (and modules without a factor) at the full
  pace (`default_speed_factor` 1.0, was 0.6); and the hip pitch and knee range one step wider,
  1.22x and 1.3x (`procedural_0.0.10` played at its levels and pace passed 11/24 courses at
  1.15 / 1.2, 16/24 at 1.22 / 1.3 and 7/24 at 1.3 / 1.4). From `procedural_0.0.12`, 1.3x and 1.4x
  with 2x arms (0.0.11 at pace 5: 9/24 at 1.22 / 1.3, 14/24 at 1.3 / 1.4, 16/24 with 2x arms too).
  Also from `procedural_0.0.12`, a speed curriculum per skill (`skill_speed_curriculum`): every
  capped skill's command is its own speed level, starting where the pace and its cap put it
  (0.8 m/s for climbs to 3.5 for gaps at pace 5) and moved by its module attempts like its
  level: 0.25 m/s up once 75% of a window of 20 passed *at speed* (passed, covering 75% of the
  command on the module, `skill_speed_covered`), down below 50%, between 0.5 m/s and its cap plus
  1.5 m/s (`skill_speed_headroom`). A pass alone does not count, or the level would rise without
  the robot speeding up. From `procedural_0.0.14` the uncapped sprints (run, lateral shift, ramp,
  wind turbine) have speed levels too, with no ceiling, since 0.0.13's pace reached its 7 m/s
  ceiling and held them there; the pace now sets only the start and finish pads and is judged on
  them alone. That ceiling was not real speed: judged on all six sprint modules together, gap
  and stones (on their own, lower speed levels, covered 81% and 96%) carried it over 80% while
  0.0.13's runs averaged 4.77 m/s against 6.78 asked (70%) and lateral shifts 2.80 against 5.38
  (56%). An attempt now counts as at speed only if the robot also averaged within 1.0 m/s of the
  command (`skill_speed_gap`), the binding rule above 4 m/s, where 75% let a sprint's command
  run up to 1.75 m/s ahead of the robot. Also from
  0.0.14, higher caps where 0.0.13 reached its ceiling: icy slide 1.2-5.0 m/s (was 1.2-3.0),
  stairs down 0.8-3.5 (0.8-1.6), water tank 3.5 (1.5). Speed levels are saved with the skills' as `"speed:<skill>"`,
  logged as `skill_speed/<skill>` and `skill_speed_pass_rate/<skill>`; checkpoints without them
  start each skill from the pace and its cap. 0.0.11 at pace 5 asked their cap of ten skills and
  passed the mastered ones 74-95% of the time, so the caps, not the robot, had set their speed.
  From `procedural_0.0.24` (2026-11-16) the speed levels are reworked: `procedural_0.0.23`'s run
  level reached 17.5 m/s while the robot ran ~3 m/s, because an attempt was judged against the
  speed profile's ramped command, which on most modules never got near the level. Now an attempt
  counts only once the profile asked at least 85% of the module's target (`skill_speed_reach`);
  it is at speed when it passed tracking 85% of the command, within 15% (`skill_speed_covered`).
  A level rises 0.25 m/s at 75% of a window at speed and falls below 50%; every level, and the
  pace, stops at 5 m/s (`skill_speed_max`). A fifth of a skill's modules run at a random speed
  between its floor and its level (`skill_speed_slow_share`) and never count for its speed, to keep
  the skill stable at any pace. The gap's run-up is held at 3 m/s (`skill_speed_fixed`). The
  profile now also looks past the next stretch when slowing down: a short stretch before a slower
  one is entered slow enough to keep slowing, so the command never jumps.
  `procedural_0.0.10` ended at pace 3.65 and ran
  runs at 2.85 m/s (p90 3.07, max 3.37) against 1.37 for `procedural_0.0.9`, but crossed
  stones at 1.26 m/s against their 1.5 m/s cap, two steps a stone.
- **Ground under the course**: the track-and-field ground lies `pit_depth` (4 m) below the
  course's lowest waypoint (from 2026-10-20; it was fixed 4 m below the start). Stairs down, gap
  drops and slides add up: 12% of full-difficulty courses went below −2 m and 0.8% into the
  ground (to −5.7 m), where a robot falling short could land and walk on, too shallow for
  `fell_off_course` (1 m under the lowest waypoint). Level courses keep the ground at −4 m.
- **Run** (a sprint): its waypoints ask for the course's sampled speed plus 0.5 m/s at `d` = 0
  to 1.0 m/s at `d` = 1 (`ModuleOutput.speed_boost`, added at reset), so 1.5-2.25 m/s at `d` = 0
  and 2.0-2.75 m/s at `d` = 1 on Procedural's 1.0-1.75 m/s commands. The policy sees it through
  its speed-command input as the run's waypoint becomes active, and the existing terms pay for
  it: velocity tracking against the higher command, and a progress cap raised to it. Its
  normaliser's spread for that input (mean 1.22, std 0.60 in `procedural_0.0.4`) puts even
  2.75 m/s only 2.5 std out, so the boosted commands need no rescaling.
  A clock is built but off from 2026-10-20 (`RUN_CLOCK_SHARE` = None; it was (0.45, 0.6) for
  `procedural_0.0.9`-`0.0.12`, and setting that back turns it on): with it, from entering the
  module the robot has the time its speed command takes (braking for a slower module ahead
  included), divided by 45% (`d` = 0) to 60% (`d` = 1),
  plus 0.3 s to speed up, or the episode ends `too_slow` (no fall
  penalty; for the curriculum, a failed run). `procedural_0.0.6` averaged 64%, 59% and 55% of
  the command at `d` = 0, 0.5 and 1 (1.20-1.32 m/s against 1.90-2.41 m/s), whatever the boost,
  so the clock turns the run's level into a speed curriculum: it settles where the robot keeps
  up and rises as it gets faster. Zero-command episodes have no clock. When rendering, a black
  box 2.2 m over the middle of the module shows the remaining seconds in red seven-segment
  digits on all four sides. The rewards themselves barely pay for speed: progress pays the
  robot's speed each step, which over a fixed distance totals the same at any speed; the
  per-step terms pay a slower crossing slightly more; and velocity tracking
  (`exp(-error² / 0.5²)`) gives about 1% of its maximum at a 1.1 m/s shortfall.
- **Rubble**: 8 blocks at `d` = 0 to 24 at `d` = 1 over the module's 3 m × 2 m field (4 to 12
  before, which `procedural_0.0.4` crossed 16/16 at `d` = 0.6), up to 0.2 m high. Back at weight
  1.0 with `ramp`, after both slipped at weight 0.5 (16 -> 13 and 16 -> 12 of 16 at `d` = 0.9).
- **Gap**: 0.3 m at `d` = 0 to 0.8 m at `d` = 1, ±10%, up to the humanoid's ~0.9 m longest
  stride with each foot 5 cm off the edges. It went from 0.45 m to 1.5 m ±15%, up to a 1.73 m
  running long jump for a walker stepping 0.3-0.45 m. The landing is never higher than the
  take-off once the gap is long: up to 0.15 `d` higher below `d` = 0.5 (tapering to level at
  0.5), and from there the longer the gap the lower, 0.20-0.35 m down at `d` = 1. Stepping off
  with no upward speed, 0.3 m of drop is 0.25 s more in the air, about 0.3 m more reach at a
  1.3 m/s take-off. It stops at 0.35 m, above the ground scan's −0.5 m clip (0.4 m below the
  floor), so a landing never reads like falling off the course. It was ±0.15 `d` at every
  level, so a `d` = 1 gap could land 15 cm up; the humanoid's best standing jump rose 7 cm.
- **Beam**: 1.0 m wide at `d` = 0 to 0.28 m at `d` = 1. At 1.0 m every ray of Procedural's
  ±0.4 m ground scan lands on it, so it starts out reading like a walkway; the outer rays hang
  over the pit from about `d` = 0.3. It started at 0.6 m, with 18 of 45 rays over the pit.
- **Stepping stones**: 3-6 stones from 0.8 m to 0.5 m square, with one edge-to-edge gap
  before the first, between stones and after the last: 0.1 m at `d` = 0 to 0.3 m at `d` = 1,
  so the longest step needed is 0.4 m. Neighbours sit at most 0.4 m apart sideways and
  overlap by at least 0.1 m. Stone centres used to be evenly spaced from the previous section
  with the landing reaching 0.6 m back, so at `d` = 1 the first gap was a 1.07 m jump and at
  `d` = 0 the last stone overlapped the landing.
- **Speed commands and rewards**: Procedural samples Rough's `[0.3, 1.2]` m/s with no
  difficulty shift. It used `[0.5 + d, 2.0 + d]`, up to 3 m/s against a ~1 m/s walker. Its
  posture and smoothness weights (`alive` 0.05, `action_rate` and `angular_velocity` −0.01)
  and tracking sigma (0.35) now come from `LOCOMOTION_REWARDS` like Flat's and Rough's.
- **Resuming from another stage** (`--resume` a Rough checkpoint into Procedural) starts at
  the new task's initial difficulty; the saved curriculum level is only restored within a task.
- **Viewer**: rebuilding the course keeps the viewer window and points it at the new model.
  Closing it on every rebuild (every Procedural reset) terminated GLFW, which could leave the
  screen black after a reset.

- **Water tank** (`water_tank`, in the Procedural mix since `procedural_0.0.7`; watch it with
  `python scripts/play.py Procedural --skills water_tank --difficulty 1`). Its difficulty is
  eased (`WATER_TANK_EASE`): since 2026-10-17 `d` = 0.9 builds what `d` = 0.3 did, every value a
  third as far along, so `d` = 1 is the old 0.33 (a 0.35 m drop, banks to 0.12 m);
  `procedural_0.0.7`-`0.0.8` had reached only levels 0.22-0.3 and passed 5 of 16 at `d` = 0.3.
  The ranges below are the uneased ones. An 0.8 m deck of its
  own (one block down to the tank's base, so nothing overlaps the previous module and its end
  is the riser), then a 0.3-0.45 m drop into water standing 0.1 m below the rim, over a soft sand floor with 2-4 sand banks
  0.05-0.25 m high, out by a 20° sand ramp back to rim height. The drop stops at 0.45 m so
  the floor stays above the ground scan's −0.5 m clip. Same 116 observations and 17 actions.
  - _Sand_: `Box.solref`/`solimp` (0.05, 1.5) / (0.3, 0.95, 0.05): a standing foot sinks
    ~3.5 cm (0.06 cm on concrete) and nothing bounces. Terrain priority makes the terrain's
    values decide the contact. Geoms without them write no attributes, so other courses are
    unchanged.
  - _Sand banks_ are wide cylinders lying across the tank, buried so only the crest shows and
    the flanks meet the floor at 35°, below what `feet_edge` counts as a drop. A heightfield
    averaged 12-17 contacts on the robot against 1.7 on boxes and ran 3× slower; the upward
    rays also treat a ray starting inside a cylinder as a miss, as they do for boxes.
  - _Water_ (`WaterVolume`) has no collision geom, so contacts and the ground scan read the
    floor under it. `WaterPhysics` applies, once per control step through `xfrc_applied`,
    buoyancy (ρ g × the submerged part of each robot geom's volume) and quadratic drag
    (½ ρ C<sub>d</sub> A |v| v on the submerged part), so a foot swung through the water is
    slowed and one lifted clear of it is not. The humanoid's geoms are as dense as water.
    It is skipped while the robot is more than 1.5 m from every tank, and off with
    `ParkourEnvCfg.water_physics = False`.
  - _Rendering_: the water body (see-through, reflective) exists only when the env renders,
    and `WaterEffects` adds wave crests, ripples around wading legs and splashes from fast
    entries as viewer markers. Crests appear at random (about two at a time in a 5 m tank),
    each with its own length, slant, speed and bob, and rise out of and sink back into the
    surface over 2.5-5 s. The water body is drawn 1 cm inside the walls and above the floor,
    and the sand banks end inside the walls, so no two faces coincide and flicker. Training
    builds neither.
  - _Throughput_: see the table under the experimental modules below. The tank's cost is the
    soft sand, not the water: it runs as fast with water physics off.

### Moving and special modules

Same 116 observations and 17 actions. From `procedural_0.0.7` (2026-10-17) these are in the
Procedural mix (`INTRODUCED_SKILLS`), at weight 0.3 each: `water_tank`, `icy_slide`,
`spinning_barrel`, `wind_turbine`, `crumbling_bridge`, `sliding_elevator` and `seesaw`, joined
later by `tilt_passage` and `ball_balance`; `trampoline` went back out (level 0.11 after
`procedural_0.0.8`), leaving it and `air_vent` in `EXPERIMENTAL_SKILLS`. Each starts at level 0.05, where level-scaled practice gives it nearly its full
weight while mastered skills get a quarter of theirs, so together they take about 21% of
modules at first (at 0.5 it was 30%, with hurdles down from 18% to 13%), shrinking as they
level up.
Known gap: the sliding elevator's command keeps asking for walking speed while the robot
should wait at the boarding edge (only the stall clock pauses there).
Watch one with `python scripts/play.py Procedural --skills <module> --difficulty 1`; every
module of the course is then at exactly that difficulty.

- **`spinning_barrel`**: 1-3 barrels (0.35 m radius; 2 from `d` = 0.25, 3 from 0.75) across a
  pit on free axles. A foot on
  a barrel's side turns it, so the robot has to step onto the crest and off. They get
  narrower (2.0 to 1.2 m) and spin more freely (axle damping 25 to 4) with `d`.
- **`icy_slide`**: an icy decline (6° to 9°, friction 0.30 to 0.22) onto a run-out with a
  snowman (carrot nose, top hat) in a random corner, off the robot's line and drawn only
  when rendering. Friction is the main lever, as it limits every step's grip; the decline
  went from 15° with 0.12 friction (no grip even on the flat, 3.1 m/s at the bottom) to 12°
  with 0.18, and now 9° with friction never below 0.22. At every level the friction is well
  above the decline's tangent, so the ice is slippery underfoot but holds still (a crate
  settles 3 cm in 2 s at `d` = 1).
  The ice gets glassier as friction drops: five materials `MatIceSlide0`-`4`, reflectance
  0.1 to 0.5, picked from the friction. Ice is invisible to the scans; the robot only feels it.
- **`seesaw`**: a plank on a damped hinge (8° to 14° each way), resting near end down at the
  deck, with its pivot past the plank's middle. With a 42 kg load it tips from 0.52 m past the
  pivot in 0.94 s at `d` = 0, and from 0.16 m in 0.49 s at `d` = 1 (a lighter plank, a 0.12 to
  0.07 m pivot offset, damping 800 to 190), setting its far end at the exit.
- **`trampoline`**: drop 0.25-0.35 m onto a 1 m bed tilted 5° down towards a full-width open
  slot (0.2 m at `d` = 0 to 0.25 m at `d` = 1), and bounce over it onto a landing that ramps
  10° back up. The landing's near edge is 0.1 m (`d` = 0) to 0.4 m (`d` = 1) above the bed's
  low end, and it rises another 0.14 m over 0.8 m. This V with a pit at the bottom is the
  trampoline's signature in the height scan, found in no other module. Flat, mid-bed it read
  like a climb. The slot is at least one 0.2 m scan row wide, so a ray always lands in it, and
  narrower than the shortest `gap` (1.08 m). The bed is a 10 kg body on a spring (5000 N/m, a
  slide joint along the bed's normal), not a soft contact: soft contacts either barely gave
  or, underdamped, launched the robot (one test throw reached 11 m). The spring alone returned
  about half a landing's energy, so `TrampolineActor` launches the robot: a landing faster than
  1.5 m/s along the normal arms the bed, and its rebound gives the base 1.4 × the landing speed
  along the normal, at most 3.5 m/s. The tilt turns about 0.3 m/s of that into forward speed.
  Dropped from the deck while just holding its pose, the robot clears the slot and lifts its
  feet 0.32 m (`d` = 0) to 0.20 m (`d` = 1) above the landing's near edge on the first
  bounce. A bounce that falls short of the slot lands on the bed and is launched again; one
  that reaches the slot can drop into it. Settling onto the bed does not arm it. The net is
  drawn on the bed and moves with it.
- **`wind_turbine`**: a walkway past a cannon on the left or right that, only while the robot
  is on the walkway, fires a ball every 1.6 to 0.8 s kicking its base sideways by up to 0.3 to
  0.8 m/s (Rough's strongest random push is 0.75), and blows a steady crosswind of 0 to 10 N
  (2.4% of the humanoid's weight) away from the cannon. At `d` = 1 that deals about 1.0 m/s
  of sideways velocity per second; 0.6 s shots of up to 1.0 m/s with a 30 N wind (2.0 m/s per
  second) were far too much. Painted arrows show the wind; blades
  spin in the cannon's mouth when rendering.
- **`sliding_elevator`**: a platform shuttling 0.5-0.875 m across a pit at an average
  0.375-0.44 m/s (peaking at π/2 times that mid-crossing) with a 1.5-1.35 s stop at each end;
  it shrinks from 1.4 × 1.6 m to 1.3 × 1.45 m. A full cycle takes 5.7-6.7 s. The top end is
  capped at what used to be `d` = 0.5 (it went to 1.25 m of travel at 0.5 m/s), so every value
  changes half as fast along the curriculum. Eased again since 2026-10-17
  (`SLIDING_ELEVATOR_EASE`): `d` = 0.9 builds what `d` = 0.5 did, so `d` = 1 is the old 0.56
  (`procedural_0.0.8` had reached only 0.34); the ranges given are the uneased ones. It is a 2000 kg body on a slide joint whose
  position and velocity are set every control step, so friction carries a rider. It runs only
  while the robot is within 3 m of the module, from a random point of its cycle. Waiting at the
  boarding edge with the platform away pauses stall termination.
- **`crumbling_bridge`**: a sagging rope bridge of 0.3 m planks with 4-15 cm gaps over a pit;
  each plank drops 1 s (`d` = 0) to 0.5 s (`d` = 1) after the robot first touches it, drifting
  and tumbling its own random way. Planks are mocap bodies (no joints).
- **`tilt_passage`**: a corridor between two walls that fill the floor to its edges,
  narrowing from 0.8 m (`d` = 0) to 0.35 m (`d` = 1) over 1.5-3 m while
  the walls rise from 0.3 m to 1 m (`TILT_PASSAGE_WALL_HEIGHT`, from 2026-10-18). At 1 m from the
  start, `procedural_0.0.9` passed none in 33M steps, even at `d` = 0: nothing it had trained on
  rose above the 0.45 m climbs, so the walls read 4.6-7.4 std on its settled normaliser and it
  lurched into them with its arms and waist. Noise-free at `d` = 0 it passed 10/10 between
  0.3 m walls, 9/10 at 0.45 m, 3/10 at 0.6 m and 1/10 at 0.8 m. The narrowest, 0.35 m, just
  fits the humanoid facing forward (standing, it touches a wall below 0.34 m), its forearms on
  the 1 m wall tops like parallel bars: the skill `procedural_0.0.13` learnt, shoulders half
  turned (~30°), legs straight down the corridor. Until 2026-10-21 it narrowed to 0.28 m to make
  it turn sideways, which it never learnt: 10/12 passed at 0.33 m, 0/12 at 0.28 m (9 wedged in,
  stalled), and walking sideways would fight the heading, lateral-velocity and stride terms
  every module shares. The walls sit below the shoulders (arms out to 0.7 m at 1.2-1.3 m pass over
  them) and are `Box.wall`: a ground ray that starts inside one, from a crouching robot, now
  reads it as a wall, where `mj_ray` skipped it and read the floor beside it. Turned sideways
  the scan sees only 0.4 m along the corridor, so it is flat and empty. The heading and
  lateral-speed terms cost a sideways walk at most 0.3 and about 0.1 per step, well under
  what progress pays. Before it trains, its scan readings (a wall reads up to +1.5 m, 8-12
  standard deviations out on the current normalisation) want the normaliser's scan statistics
  widened without changing the policy, a generalisation of `adopt_constant_inputs`.
- **`ball_balance`**: a row of fixed balls over a pit, their crests level with the deck: step
  crest to crest, balancing on a curved patch each time. Two big balls (0.675 m radius) at
  `d` = 0 to four smaller ones (0.4 m) at `d` = 1, their crests 0.6 m to 0.8 m apart: big balls
  overlap into a bumpy walkway with 0.07 m dips and the smallest just touch, with a sideways
  jitter up to 0.12 m. The crests stay a stride apart however big the balls; the 0.2 m scan
  puts two to four rays on every ball.
- **`air_vent`**: a low, narrow duct to crawl up through, then stand up, step off and walk on.
  It is 0.88 m wide inside at every level (`AIR_VENT_WIDTH`, from 2026-10-18; it used to fill
  the 2.4 m floor): standing with its arms out the robot is 0.78 m across, so it is closed in on
  every side. The level lengthens it instead of narrowing or lowering it. The
  duct opens in a wall across the floor, so the only way on is through it. Its roof funnels
  down from 1.45 m over 1 m to 1.32 m at every level (`AIR_VENT_CLEARANCE`, a duck-walk; until
  2026-10-18 it fell from 1.2 m at `d` = 0 to 0.95 m at `d` = 1, hands and knees). That is above
  the 1.22 m crawl clearance, so the duct is a low tunnel under the tunnel's rules. The roof
  then bends round (`AIR_VENT_BEND_RADIUS` 1.2 m, six chords) into the ramp's roof over the
  floor's change from flat to ramp, where the two used to meet in a sharp edge. From the end of
  that inlet the floor climbs 15° (`AIR_VENT_RAMP_ANGLE`; 5-6° until
  2026-10-18), 0.67 m over 2.5 m (`d` = 0) to 1.07 m over 4 m (`d` = 1), then runs flat for up to
  2 m (`AIR_VENT_TOP`, 0 at `d` = 0), the roof following it at the same height above the floor,
  and the
  duct opens where the ramp ends. Outside, a 2.5 m ledge at the outlet's height (`AIR_VENT_LEDGE`;
  1 m put the hands at the drop with the knees still at the outlet, the robot being ~1 m long on
  all fours) is room to stand up, over an updraft through a grate in its floor (`AirLiftActor`):
  while the base is over the ledge and below standing height it is pushed up by up to 80%
  (`d` = 0) to half (`d` = 1) of the robot's weight (`AIR_VENT_LIFT_SHARE`), all of it on hands and knees and fading to nothing standing, so it helps the
  robot up but never floats it. When rendering, air streaks rise from the grate and fade: faint,
  drifting at 0.8 m/s while idle, rushing up at 6 m/s, brighter and stretched like motion blur at
  full lift, easing between the two. Then the floor drops the ramp's rise back to the inlet's level onto an
  `EXIT_RUNOUT` landing, so the module ends at the height it began (from 2026-10-18; before, a
  run-out 0.6 m longer than `EXIT_RUNOUT` stayed at the raised height). Under
  a ceiling at most 1.22 m above the floor (`TerminationCfg.crawl_ceiling_clearance`; tunnel
  roofs are 1.25 m or more, so nothing else changes) and for 60 steps after, the height check
  allows the torso down to 0.24 m (`crawl_bad_height_scale` 0.25) and the tilt check up to
  110° (`crawl_orientation_limit` −0.35), for the progress reward's support gate too. The
  deepest kneeling pose the actions reach (hips at 76° and knees at 87°, the most the ±1 rad
  action range allows; shins and forearms on the floor) holds at 0.31 m and an upright of
  −0.16, which the earlier 0.285 m and −0.17 left no room to rock in. The arms
  are being strengthened a step per run (see Arm strength) for the hand support a crawl needs.
  It looks like a film's air duct (from 2026-10-18): galvanised panels (`DuctMetal`) with a seam
  flange every ~0.6 m, 14 cm door frames round the inlet and the outlet, and the outlet's
  louvred grille cover, closed at the start, which swings up on its top hinge over 0.6 s once
  the robot is within 1 m of it (`GrilleActor`, `AIR_VENT_GRILLE_TRIGGER`), to 10° past upright
  for headroom right outside. It is a mocap body: decoration plus an invisible panel nothing
  collides with, a ceiling the upward scan sees and the ground scan reads through, so its foot,
  at the duct's height, reads as the roof going on a little past the outlet. The right-hand walls are glass in a metal frame
  (`AIR_VENT_GLASS_RGBA`), so a side camera sees the crawl. The duct's walls, the glass and the
  walls across the floor collide but are not `Box.scanned`: in the decoration's geom group,
  every ray passes through them, so the scan reads floor under a roof instead of walls 1-1.7 m
  tall beside the robot, far past anything it trained on. The cover, flanges, frames and rims
  are decoration only.

How moving terrain fits in without changing the observation:

- **Robot-only joints.** The observation, its left/right mirror, reset noise and the
  joint-limit penalty use the robot's own joints, found from its kinematic tree, instead of
  `qpos[7:]`. Terrain bodies are written after the robot so its free joint keeps
  `qpos[0:7]`. On Flat, Rough and Procedural the observations, rewards, terminations and
  mirror are bit-identical to before, checked over fixed-seed rollouts.
- **`TerrainBody`**: a hinge or slide joint for physics to drive (barrel, seesaw, trampoline,
  elevator) or a mocap body an actor places (bridge planks). Jointed bodies have their
  contacts with the static terrain excluded, so they only meet the robot; a trampoline bed
  rubbing on its deck jammed.
- **Actors** (`terrain/actors.py`): per-module runtime behaviour, called at bind, reset, once
  per control step and when rendering. Each returns at once while the robot is away.
- **Decoration** (`Box(visual=True)`: ropes, nets, arrows, barrel staves) has no contacts or
  mass and is left out of the scene unless it renders, like the drawn water.

Throughput (`python scripts/benchmark_modules.py --render`, one env, random actions, robot
placed on the module after every reset; physics at `d` = 0.5):

| Course | steps/s | vs Procedural | frames/s (640×360) |
|---|---|---|---|
| Procedural | 939 | | 70-77 |
| `water_tank` (water physics off) | 810 (785) | −14% (−16%) | 60 |
| `spinning_barrel` | 959 | +2% | 69 |
| `icy_slide` | 851 | −9% | 70 |
| `seesaw` | 941 | 0% | 78 |
| `trampoline` | 966 | +3% | 75 |
| `wind_turbine` | 960 | +2% | 77 |
| `sliding_elevator` | 965 | +3% | 80 |
| `crumbling_bridge` | 929 | −1% | 62 |
| `tilt_passage` | 721 vs 712 | +1% | |
| `ball_balance` | 743 vs 712 | +4% | |
| `air_vent` | 689 vs 712 | −3% | |

Run renders one per process: on macOS, offscreen renderers made after the first in a process
can return black frames.

MuJoCo draws a reflection on only one surface per scene, the first reflective one, which was
a 2 mm lane line. Lane lines, the finish checker, metal ramps (now brushed grey) and Rough's
icy rubble are not reflective, so only the icy slide's ice or the water tank's surface gets it
(whichever comes first on a course). A metal ramp coming first had mirrored the scene in white.

Procedural-only settings (same 116-value observation, so Rough checkpoints still resume):

- **Ground scan at 0.2 m**: the 9 × 5 rays span 0.2 m behind to 1.4 m ahead and ±0.4 m, so
  any gap or crack 0.2 m or wider is always under a ray (0.2 m stone cracks were missed 22%
  of the time at 0.25 m) and edges are placed to within ±0.1 m. Cracks narrower than the
  spacing still flicker; at 0.1 m no foot fits in them.
- **Off-course rays read −0.5**, not −1.0. Normalised on Rough's scale (std ~0.12 m), −1.0
  was −7 std and saturated ~30% of the first tanh layer on beams, stones and gaps (12-26% at
  −0.5). `procedural_0.0.1` failed every beam (0/20) and passed 4/20 with misses at −0.5 and
  14/20 at −0.3; −0.5 keeps pits clearly apart from steps down. Readings are taken from the
  torso (1.25 m minus the drop from 0.1 m above it), so flat ground under a robot at its
  nominal height reads −0.1 and the −0.5 clip sits 0.4 m below the floor it stands on
  (0.55 m when crouched to 1.1 m). In the viewer, a clipped ray's dot stops at that reading
  and turns magenta instead of falling into the pit.
- **Extra practice where the last run failed** (`skill_weights`): hurdle, climb and stepping
  stones 3×, gap 1.5×, the rest 1× (~16% of modules each for the weighted three, ~5% for the
  rest). `procedural_0.0.1` failed beam, stones and gap at `d` = 0, which capped full-course
  success near 22%; 3× practice on those let `procedural_0.0.2` climb to `d` = 0.38 with beams
  at 0% and gaps at 6-20% failure, leaving hurdles (100%), climbs (36-71%) and stones (22-55%).

A course is `start_pad → N random modules → finish_pad`, N growing from 4 at `d` = 0 to 8
at `d` = 1 (`num_modules` + `num_modules_growth`), with the per-module difficulty
ramping up along the course. `difficulty ∈ [0, 1]` scales gap widths, step heights, beam
narrowness, overhead clearance and terrain noise amplitude. Each module also emits the
route waypoints that the reward and the `waypoint_command` observation follow, so the
policy is trained to _sequence_ skills rather than to memorise one track.

Terrain is regenerated on reset (`TerrainCfg.resample_every_n_resets`) and each skill's
difficulty is auto-adjusted from how often its modules are passed (`TerrainCfg.curriculum`,
`per_skill_difficulty`; see Per-skill difficulty above).

## MDP ablations

Each entry is a registered task and a `--ablations` value for `scripts/ablate.py`:

| Ablation                 | What changes                                                    |
| ------------------------ | --------------------------------------------------------------- |
| `blind`                  | remove the height scan (proprioception only)                    |
| `no-waypoints`           | remove the route command — reward-only guidance                 |
| `no-privileged-velocity` | remove base linear velocity + base height from the obs          |
| `noisy-obs`              | sensor noise, 2-step exteroceptive latency, 1-step action delay |
| `obs-history`            | stack 5 control steps                                           |
| `sparse-reward`          | waypoint/goal bonuses only, no shaping                          |
| `no-style-costs`         | drop action-rate / torque / joint-limit / lateral penalties     |
| `energy-penalty`         | add a torque-power penalty                                      |
| `no-early-termination`   | keep episodes alive after falls                                 |
| `no-domain-rand`         | no friction/mass/gear randomisation, no pushes                  |
| `reset-along-course`     | spawn at a random waypoint instead of the start                 |
| `fixed-course`           | one fixed course for the whole run                              |
| `no-curriculum`          | max difficulty from step 0                                      |

```bash
# score one checkpoint under every ablation env -> results/*.csv
python scripts/ablate.py eval --checkpoint models/<run>/final.zip --episodes 20

# train a sweep with a shared budget/seed -> results/*.csv
caffeinate -i python scripts/ablate.py train --ablations blind noisy-obs sparse-reward \
    --timesteps 2_000_000 --num-envs 8
```

### Flat walking with turns and speed changes

#### Control, gait and normalisation (v0.1 — breaks old checkpoints)

Diagnosis of `flat_0.0.4/0.0.5`: 100 % `bad_height` endings after ~2 s, ~85 % of the
return from `velocity_tracking` earned while leaning forward on one foot. The fixes:

- **Joint-position PD control** (`ParkourEnvCfg.control_mode="position"`, default). Actions
  are target offsets (`position_action_scale` rad) around a standing pose
  (`RobotSpec.default_joint_pos`, hips −18.5°, knees −30°, CoM over the feet). A per-substep
  PD loop (`kp = 2 × torque limit`, `kd = 0.05 kp`) converts them to motor commands clipped
  at the gear limits, so the zero action means "stand" instead of "no torque". Resets use
  that pose and drop the robot until the lowest foot is 1 cm above the terrain.
  `control_mode="torque"` restores the old mapping.
- **Gait rewards**: `feet_air_time` (biped single-stance time, capped at 0.4 s, only when a
  speed is commanded), `feet_step_ahead` (touchdown reward for alternating steps that land
  ahead of the stance foot along the direction to the waypoint, negative when landing behind,
  nothing for a repeated hop on one foot; a skip that always leads with the same leg nets zero
  per stride), `feet_step_symmetry` (penalty per metre of difference between consecutive left
  and right step lengths, so a gallop or limp pays on every step), `feet_slide` (planar
  speed of feet in contact) and `feet_stumble` (−1 per step on which a foot or shin presses
  on a terrain face steeper than 60°, such as a rubble block's side; never on flat ground)
  and `feet_edge` (−0.5 per foot per step whose support centre, the mean of its ground
  contacts, is within 5 cm of a drop deeper than 5 cm: a block-top edge, stair nose, gap or
  beam side; found by sampling the ground at eight points around that centre, so a step up
  beside the foot or a seam between flush platforms does not count). On the shallowest
  Procedural stairs (0.32 m treads) that is the 16% of each tread before its drop; a flat
  sole is judged by its middle, so a toe resting on a stair nose is not penalised.
  Steps used to be measured on the torso heading, and `flat_0.0.9`
  learned to exploit that: it galloped with the left foot leading 0.56 m and the right foot
  catching up 0.19 m behind, torso turned 33° so the catch-up step projected to about zero.
  `flat_0.0.10` (resumed from 0.0.9 with the travel-direction steps and the mirror loss)
  narrowed that to a skip: left steps 0.30 m ahead, right steps land level (−0.02 m). With
  `feet_step_ahead` saturating at a 0.15 m step and `feet_step_symmetry` at −5, that skip
  still netted about +1.1 per stride. The shared weights now saturate at 0.3 m
  (`feet_step_ahead_margin`) and charge −10 per metre of asymmetry, so the skip nets −1.7, the
  0.0.9 gallop −13.2 and an even 0.3 m walk +10 per stride.
- **Support gating** (`RewardCfg.gate_on_support`): `progress` and `velocity_tracking` pay
  nothing while height or tilt is outside the termination band, so a slow fall earns nothing.
- **Zero-command episodes** (`zero_command_prob`, Flat 0.2, Rough 0.1): all waypoint speeds
  are 0, standing still is the task, stall termination is suspended and the episode does not
  affect the curriculum.
- **Recovery window** on Flat/Rough: `bad_height_scale=0.75` (torso ≥ 0.71 m) and
  `recovery_grace_steps=20`, matching Procedural.
- **Training defaults**: `VecNormalize` on observations and rewards (`--no-normalize` to
  disable; stats saved as `<checkpoint>.vecnormalize.pkl` and restored on `--resume`, used
  automatically by `play.py`/`ablate.py eval`), fresh policies get `256 256` layers and
  `--log-std-init -1`, `--ent-coef` defaults to 0.002, and PPO trains with a left/right
  mirror loss plus mirrored minibatches (`--symmetry both`, see
  [Left/right mirror symmetry](#leftright-mirror-symmetry)).

Action semantics changed, so every stage needs a **fresh** policy; do not `--resume` the
`flat_0.0.x` torque-control checkpoints. Suggested first run:

```bash
caffeinate -i python scripts/train.py Flat --run-name flat_0.1.0 --hours 3 --gamma 0.99
```

Watch `reward_terms_per_step/feet_air_time`, `termination/bad_height` and
`rollout/ep_len_mean`; stepping has started when air-time reward rises while episode
length grows beyond ~150 steps.

`Flat` samples a new route each episode. Difficulty `d` in [0, 1] sets the
course length to `12 + 6*d` metres and lateral offsets within
`+/- (1.25 + 1.25*d)` metres. Waypoints remain approximately 3 m apart along x.
Each waypoint requests a speed sampled independently from
`[0.5 + 1.0*d, 1.5 + 1.0*d]` m/s: a fixed 1 m/s window, from [0.5, 1.5]
at difficulty 0 to [1.5, 2.5] at difficulty 1. Episodes allow 40 seconds.
Routes and speeds reproduce under the same reset seed and difficulty. Resets
reuse the physics model at the same difficulty; level changes rebuild the track.

Flat reward weights are balanced so no single term dominates: at a good 1 m/s walk the
per-step budget is roughly `progress` 1, `velocity_tracking` 1, gait (`feet_air_time` +
`feet_step_ahead` + `feet_step_symmetry`) 0.5 and posture (`alive`, `upright`, `heading`)
0.8, with 20 per waypoint and 200 for the goal on top. `heading` 0.3 and `lateral_velocity`
-0.2 make walking sideways cost about 0.17 per step.

Rough and Procedural use the same progress, bonus, fall, gait and heading weights
(`LOCOMOTION_REWARDS` in `tasks.py`); only tracking, posture and smoothness weights differ
per stage. Keeping one reward scale matters for `--resume` across stages: the restored
`VecNormalize` return statistics are a cumulative average over every step so far, so after
tens of millions of Flat steps they would take about as long again to adapt to a stage paying
5x more per step, and the value function would start 5x off. Before this, Rough and
Procedural paid `progress` 5, which at 1.1 m/s is about 5.5 per step against a gallop-vs-walk
difference of about 0.45 per step from the gait terms.

Flat also applies randomised pushes (`push_robot`): a planar velocity kick in a uniform
direction every 100-300 control steps, with magnitude drawn from 0.5-1x a maximum that
ramps with difficulty (`push_velocity` 0.25 + `push_velocity_difficulty_shift` 0.35·d):
0.12-0.25 m/s at difficulty 0 up to 0.3-0.6 m/s at difficulty 1. In the viewer a red ball
flies toward the torso during the 20 steps before the kick and an arrow labelled with the
kick speed shows its direction for 20 steps afterwards.

Difficulty starts at 0. Both curriculum decisions use the same 15-episode window per worker
and the same 80 % threshold: promote by 0.05 when at least 80 % of the window are
full-course successes, demote by 0.05 when at least 80 % end with completion of 25 % or
less. A single early fall no longer resets a level; a mixed window holds the level. The
window clears on every level change. Promotion measures completion, not speed-tracking
accuracy.

The policy observes the current requested speed and the existing two-waypoint
lookahead. A planar velocity-tracking reward favors the requested speed toward
the active waypoint, with small progress/waypoint bonuses and posture/action
regularization. The first stage has no obstacles or dynamics randomization; only mild
initial pose/yaw noise plus the randomised pushes above. Height/tilt checks retain a 0.15 s
recovery window.

All three presets use `velocity_tracking=1.5` as the maximum tracking reward,
not a desired speed. The reward is `weight * exp(-velocity_error_squared / sigma^2)`,
with `velocity_tracking_sigma=0.35` m/s. It measures planar velocity toward the
waypoint, so both speed and direction matter. Each action is scored against the
waypoint, speed and direction active before that action, even when a waypoint is
crossed. Progress saturates at that command, with a 4 m/s safety cap.
There is no separate excess-speed penalty or `preferred_speed` fallback. Setting
`command_speed_range=None` disables the tracking reward.

All three presets enable soft base-height shaping. It applies only with supporting
ground contact, allowing airborne motion without a height cost. Upward rays lower
the target under overhead obstacles, allowing necessary crouching with a 0.05 m
clearance margin. This is shaping, not a change to fall-termination thresholds.

The observation layout is unchanged, so current Flat checkpoints can resume with
this curriculum. Legacy 112-input checkpoints are incompatible with this task's
116 observations (including three overhead distances). Angular velocity now uses
the correct torso-local frame; policies trained with the old rotation need
adaptation even though input size is unchanged. A running training process keeps
its already-loaded settings; restart or resume to apply these changes.

```bash
caffeinate -i python scripts/train.py Flat \
  --run-name flat_locomotion --num-envs 8 --timesteps 10000000 \
  --policy-hidden-sizes 256 256 --ent-coef 0.0 --eval-every 250000

python scripts/play.py Flat \
  --checkpoint models/flat_locomotion/final.zip \
  --no-soft-termination --no-until-fall --episodes 5
```

Use `--hours` for a bounded pilot. TensorBoard and seeded evaluation report
`velocity_tracking_error`: mean planar velocity error in m/s over each episode,
alongside survival, completion and success. Reward improvement alone is not proof
of stable walking. Test held-out route seeds before proceeding to rough terrain.
`--policy-hidden-sizes` applies only to fresh PPO policies; `--ent-coef` also applies
on resume. Training saves checkpoints every ten minutes, plus `final.zip` or
`interrupted.zip` when it stops.

### Left/right mirror symmetry

Without a symmetry prior, RL policies usually settle on one-sided gaits: `flat_0.0.9`
galloped with the left foot always leading. `train.py` therefore trains PPO through
`SymmetricPPO`, which uses mirror maps of the observation and action
(`ParkourEnv.observation_mirror()` / `action_mirror()`). The mirror reflects the world in the
vertical plane along the robot's heading, so lateral components flip, roll and yaw rates flip,
left and right joints swap with the sign their axes imply, and the height scan swaps its
lateral columns.

| `--symmetry`              | What it does                                                                                                                                                                                              | Evidence                                                                                                                                          |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `loss`                    | Adds `--symmetry-coef` (1.0) x MSE between the policy mean at each mirrored state and the mirrored mean at the original state                                                                             | Yu, Turk & Liu 2018 (asymmetric gaits without it); Abdolhosseini et al. 2019 (the most consistent of four methods); van Marum et al. 2024 (Digit) |
| `augment`                 | Trains every minibatch on its mirrored copy too, with the original advantages, returns and old log-probabilities, and averages each action's log std with its mirror partner's after every optimizer step | Mittal et al. 2024 (fastest PPO convergence, from a near-symmetric policy)                                                                        |
| `both` (default) / `none` | Both mechanisms, or plain PPO                                                                                                                                                                             |                                                                                                                                                   |

The mirror loss works from any policy, including an asymmetric one being resumed.
Augmentation only teaches much once the policy is close to symmetric: a mirrored sample counts
inside the PPO clip range only if the policy would have taken the mirrored action about as
likely as the original. On the `flat_0.0.9` gallop (mirror loss about 2.8) the median ratio of a
mirrored sample is about 1e-33 and only 0.2% fall inside the clip range. `flat_0.0.10` ended at
a mirror loss of about 0.03, yet only 8% fall inside (median ratio 0.30), for two reasons:

- The ratio multiplies over all 17 actions, so a median mean mismatch of 0.23 std per joint
  adds up to a log-ratio of about −1.5 ± 2.3. A low mirror loss is not enough; judge by
  `train/mirrored_clip_fraction`.
- The action std is one learned value per action, the same in every state, and the mirror loss
  only matches means, so left and right std drift apart (up to 0.055). That alone keeps 60%
  of mirrored samples outside the clip range. Augmentation therefore averages each action's log
  std with its mirror partner's after every optimizer step.

`both` is the default: the mirror loss keeps pulling the means together, and augmentation
learns faster as they converge, at little cost when it cannot help yet. Augmentation adds
about 17% to a PPO update, about 4% of total training time at 1450 steps/s. The flag is not
saved with the checkpoint; pass `--symmetry loss` to any `train.py` run, including `--resume`,
to train without augmentation. KL early stopping uses the original samples only. The mirror is applied in raw observation units (un-normalise, mirror,
normalise again), so asymmetric `VecNormalize` statistics do not break it. Checkpoints still
load with plain `PPO.load`.

Watch `train/symmetry_loss` (it should fall toward 0) and, with augmentation,
`train/mirrored_clip_fraction`. A symmetric policy can still produce an asymmetric gait cycle,
because a gallop that leads with either foot is itself mirror-symmetric. The reward's
`feet_step_symmetry` term handles that case. Reset noise keeps the robot from starting in an
exactly symmetric pose, which a symmetric policy could never break out of. The humanoid is
exactly mirror-symmetric, so a mirrored transition is one the simulator itself produces
(`tests/test_symmetry.py` checks this to machine precision).

### Rough terrain curriculum and speed commands

Difficulty `d` in [0, 1] changes the Rough course like this (means over 20 seeds, measured
along the route):

| `d` | Course | Hills / pits | Mean / p95 slope | Bumps per 10 m | Rubble on route per 10 m | Tallest block step |
| --- | ------ | ------------ | ---------------- | -------------- | ------------------------ | ------------------ |
| 0   | 16 m   | ±0.03 m      | 1° / 2°          | 3.8            | 0                        | —                  |
| 0.5 | 20 m   | ±0.07 m      | 4° / 7°          | 4.6            | 2.2                      | 0.23 m             |
| 1   | 25 m   | ±0.11 m      | 8° / 16°         | 5.7            | 4.9                      | 0.44 m             |

- **Length**: `course_length` 16 m plus `course_length_growth` 9 m × `d`, the same pattern
  as Flat. Waypoints stay 2.5 m apart; lateral offsets of up to ±`d` m make the walked path
  about 5% longer than the course at `d` = 1.
- **Hills and pits**: the fractal heightfield is centred on the spawn height, so the ground
  rises above and dips below the start level. The total relief is 0.35 m × (0.25 + 0.75 `d`).
- **Bumpiness**: the coarsest noise feature shrinks from 3.0 m to 1.5 m
  (`base_wavelength`, `base_wavelength_growth`), so bumps come more often as well as higher.
- **Rubble**: `rubble_per_metre` 0.5 × `d` blocks per metre of course, placed within 1 m of
  the route (`rubble_corridor`), 0.3-0.8 m wide and 0.05 to 0.05 + 0.25 `d` m above the
  highest ground under them. Before this, blocks were scattered over the full 12 m width with
  their base at z = 0: at `d` = 1 only 2.5 of 12 were on the route, and about 8 sat partly or
  fully inside hills.

A curriculum level change rebuilds the course at the next reset, even between the
5-reset resample interval.

`Rough` samples independent waypoint speed commands from `[0.3, 1.2]` m/s on each reset,
whatever the difficulty, and tracks them with `velocity_tracking_sigma=0.5`. `rough_0.0.1`
sampled `[0.5 + d, 1.25 + d]` with sigma 1: every command was faster than the ~0.9 m/s it
could walk, so it learned to ignore the command and walked 0.85-0.95 m/s whether told 0.5 or
1.75. The current command is included in the
policy observation and a planar velocity-tracking reward trains speed and direction matching.
Progress rewards are capped and velocity tracking favors matching the command; neither
physically clamps actual velocity. The episode limit is 60 seconds, enough for the 16 m
starting course at the lowest requested speed. Friction/mass randomization remains enabled.
Every terrain geom has contact `priority="1"` above the robot's 0, so a contact's friction
comes from the terrain alone. With equal priorities MuJoCo takes the larger of the two, and
the feet's 1.0 hid every slippery ground draw, ice section and 0.6 metal ramp below it.
This preset has 116 observation values, matching the current `Flat` preset;
legacy 112-input rough checkpoints cannot be resumed directly.

```bash
python scripts/train.py Rough --run-name rough_speed --num-envs 8 --timesteps 10000000
```

### Controlled progression training

The procedural task starts at difficulty 0.05 with a 60-second time limit.
A goal means reaching the final route waypoint with adequate clearance above the
finish platform and upright posture, not merely advancing to it or passing below
it. Completion counts reached waypoints, including the final one;
for mid-course resets it measures the remaining route.

With curriculum enabled on Flat and Rough (Procedural moves each skill instead; see
Per-skill difficulty), each training worker promotes difficulty by 0.05 only
after collecting 15 episodes at that level with at least 80% successful full-course
finishes. Falls, timeouts, and mid-course starts do not count as successes.
Success history survives normal resets and terrain regeneration, but clears after
a difficulty change. New terrain uses the updated difficulty on the next reset.
The range is [0.0, 1.0]. Demotion mirrors promotion: difficulty drops by 0.05 only when at
least 80% of a full 20-episode window end with 25% completion or less, so a single early
fall does not undo a promotion. Evaluation disables curriculum and pins its difficulty.

Progress rewards metres travelled toward the active waypoint rather than giving
a progress-rate reward every step. The procedural configuration uses 20 reward per metre
(progress capped at the waypoint's command), 20 per intermediate waypoint, and 200 for completion.
Commands range from `[1.0 + 1.5*d, 2.5 + 1.5*d]` m/s, at most 4 m/s.
The tracking reward encourages matching them, rewarding deviations above and below
the command less without an additional excess-speed penalty. Survival/style weights are
smaller so standing still or rushing is not the intended objective. These weights
are experimental; judge them using completion and success, not old reward totals.

Height and tilt violations have a 20-step (0.3-second) recovery window. Torso
clearance may drop to 0.71 m for the humanoid (0.95 m × `bad_height_scale` 0.75) before
the height counter starts. Hands on a 0.45 m climb or 0.5 m hurdle need the torso at
about 1.0 m (shoulder 0.06 m above the torso, arm reach ~0.59 m), and the `d` = 1 tunnel
crouch target is about 0.87 m, so none of them forces the torso below that line.
Pit and boundary checks remain active. This is not a fully contact-aware climbing
detector: prolonged low climbing/crouching poses can still terminate. Timeouts now
also update curriculum difficulty, and stall detection uses `stall_distance`.

PPO training defaults to learning rate `1e-4`, `gamma=0.999`, batch size 256,
5 update epochs, and `target_kl=0.02`. The discount horizon is roughly 15 seconds
at this task's control timestep. These options also override checkpoint settings
on resume; CLI flags can change them without editing the script.

```bash
caffeinate -i python scripts/train.py Procedural \
  --resume models/<previous-run>/final.zip \
  --run-name procedural_progression --timesteps 20000000 \
  --eval-every 1000000
```

For a wall-clock budget, add `--hours 10` and use a sufficiently large step ceiling
(for example `--timesteps 1000000000`). The first limit reached stops training.
The timer includes initial and periodic evaluation; an in-progress PPO update or
evaluation can finish after the deadline, followed by final evaluation and saving.
Normal deadline completion writes `final.zip` and `final.state.json`. Ctrl+C writes
`interrupted.zip` with its `.state.json` too: the worker processes ignore it, and the main
process collects the step they were answering before asking for their levels (before, the
workers died with it, and `procedural_0.0.5` and `0.0.8` lost their curriculum state).
Training also saves `checkpoint_<timesteps>_steps.zip` every ten minutes of
wall-clock time, with matching `.state.json` curriculum-state files. Saves happen
at the next training step after the interval, so a long evaluation or update can
delay them. Completion (`final.zip`) and Ctrl+C (`interrupted.zip`) saves remain.
No best-model checkpoints are saved; `--save-every` is not supported. Restart an
already-running training process to pick up this checkpoint behavior.

Each run must use a new folder name. Initial, periodic, and final evaluations use 20 fixed seeded
courses at the workers' mean training difficulty, snapped to the 0.05 grid; results go into
`evaluations.jsonl` with the `difficulty` used.
The evaluation keeps training termination rules, not play overrides.

### TensorBoard and persistent logs

TensorBoard is the monitoring dashboard; the policies still train with PyTorch.
TensorFlow itself is not required. From this project's directory, start it in a
separate terminal:

```bash
../.venv/bin/python -m tensorboard.main --logdir logs --host 127.0.0.1 --port 6006
```

Open http://localhost:6006. Existing event files are readable too; a running
training process does not need restarting just to view its existing metrics.
If the port is occupied, choose another, such as `--port 6007`.

New training runs write into `logs/<run-name>/`: TensorBoard event files,
`progress.csv`, and `progress.json` (one JSON object per logged update).
Use `--log-dir /path/to/logs` to change the parent directory. Each resumed run
uses its new run name and retains the checkpoint's timestep counter, so curves
can be compared without appending to the original run. Older SB3 log folders
with numbered suffixes remain visible under the same parent directory.

In the Scalars tab, monitor these groups:

| Group                    | Meaning                                                                             |
| ------------------------ | ----------------------------------------------------------------------------------- |
| `rollout/`               | Episode return, length and success rate                                             |
| `progress/`              | Completion, success, curriculum difficulty and velocity error in m/s                |
| `skill_difficulty/`      | Procedural: each skill's level (mean over workers) and `mean`, the course's level   |
| `skill_pass_rate/`       | Procedural: the share of each skill's modules passed in the latest 100 episodes    |
| `skill_share/`           | Procedural: each skill's share of the module attempts in the latest 100 episodes   |
| `skill_review_pass_rate/`, `skill_preview_pass_rate/` | Procedural: pass rates of the easier and harder practice modules (not counted for promotion) |
| `termination/`           | Fraction ending for each reason                                                     |
| `reward_terms/`          | Mean accumulated reward contribution per episode                                    |
| `reward_terms_per_step/` | Mean of each episode's reward contribution divided by its length                    |
| `eval/`                  | Deterministic fixed-seed evaluation, independent of training episode averages       |
| `train/`                 | PPO KL, clipping, losses, explained variance, entropy and policy standard deviation |
| `time/`                  | Training throughput and timesteps                                                   |

Custom training summaries use the latest 100 completed episodes. Per-step reward
summaries help distinguish a stronger reward from merely a longer episode.
`progress/avg_speed` averages each episode's mean planar torso speed in m/s;
`progress/avg_height` averages each episode's mean torso height above terrain in
metres, excluding missing terrain-ray hits. These metrics are telemetry only:
observation/action dimensions and reward values are unchanged, so checkpoints
compatible before this logging change remain compatible.
Use TensorBoard's run selector to compare experiments; inspect curves with
smoothing at zero before relying on smoothed trends. Initial/final evaluations
are explicitly flushed; Ctrl+C also flushes pending metrics and closes writers.
New logging options and normalized metrics require restarting/resuming training.

Checkpoints have matching `.state.json` files that preserve each training worker's
difficulty (for Procedural, each skill's level per worker). Keep these alongside their `.zip` files when resuming; the worker count
must match. Older checkpoints lack this state and start at the configured initial
difficulty. These files do not preserve the full physics state or RNG streams.
`play.py` also reads them to pick its default playback difficulty.

Runs resumed before the restore fix never applied the saved difficulty, and every
state file they wrote repeats the restored value instead of the workers' real level.
Rewrite those from the training log, which was always correct:

```bash
python scripts/repair_state.py <run> --dry-run
python scripts/repair_state.py <run>
```

`run_config.json` records the task configuration and CLI settings for comparison.

For follow-up experiments, first compare completion on the fixed evaluation set.
Then test single-obstacle courses (steps, gaps, beams), mix start-of-course and
mid-course practice, and add contact-aware fall detection for prolonged climbing.
Do not interpret a short validation rollout as evidence of learned improvement.

## Using the Unitree G1 instead

`robots.py` also ships a `g1` spec. It needs the MuJoCo Menagerie model (meshes are not
vendored here):

```bash
git clone https://github.com/google-deepmind/mujoco_menagerie
export MENAGERIE_PATH=$PWD/mujoco_menagerie
```

Then set `ParkourEnvCfg.robot = "g1"`. The terrain, MDP terms, curriculum and ablations
are robot-agnostic; only the spawn height, healthy height range and foot bodies differ.
The reward/termination limits were tuned for the humanoid, so expect to retune
`nominal_base_height` and `RewardCfg` for G1.

## Tests

```bash
source ../.venv/bin/activate
pip install pytest && python -m pytest tests -q
```

## Reumse training on procedural

```
python scripts/train.py Parkour-Procedural-v0 \
  --num-envs 8 \
  --timesteps 20000000 \
  --run-name procedural_extended \
  --resume models/curriculum_20260930_142501_Parkour-Procedural-v0/final.zip
```
