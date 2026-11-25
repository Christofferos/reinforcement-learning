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
trampoline (`play.LEFT_OUT`; name it with `--skills` to see it), each equally likely, so watching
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
python scripts/play.py WallRun --checkpoint models/procedural_0.0.28/final.zip --climb-stage all --viewer none
```

Next: distillation into Procedural once it runs the wall.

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
