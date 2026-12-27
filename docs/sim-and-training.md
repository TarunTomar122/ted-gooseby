# Simulation and training

Ted learns to walk in a physics simulation first, and the trained network will then run on the real robot. It's like a flight simulator: crashing a thousand virtual robots costs nothing, while crashing the real one breaks parts.

## The twin

`cad/export_sim.py` turns the CAD into a MuJoCo model, `sim/biped.xml`. The twin uses the exact meshes of the printed parts for looks, and simple boxes and capsules for collisions, which keeps the physics fast. The masses come from the real parts: printed PLA, servos, battery and boards, about 1062 g in total.

Hobby servos are the hard part to simulate. Every small-robot project we read says the servo model matters more than anything else, so the twin copies Open Duck Mini's measured STS3215 values: stiffness 17, damping 0.62, friction 0.052, armature 0.026, force limit 3.5 N·m and a 5.2 rad/s speed limit. `sim/biped_backlash.xml` also adds ±0.5° of slop in every joint, because real gears wiggle. The policy is trained on that version.

To look at the twin yourself:

```bash
pip install -r requirements.txt
python -m mujoco.viewer --mjcf=sim/biped.xml      # on a Mac use mjpython instead of python
```

## Why Ted rocks when he walks

Ted's legs have five joints each: hip yaw, hip roll, hip pitch, knee and ankle pitch. There's **no ankle roll**, which means a flat foot can't tilt sideways. To get his weight over one foot, Ted has to tip his whole body over that hip, the way a penguin waddles. We found this while building the gaits. It's also why the early policies rocked their heads ±21° from side to side.

## The reference gait

The policy doesn't learn walking from nothing. `sim/gait_grid.py` first computes a library of "textbook" steps, one for each combination of forward speed and turn rate: 0.225 s per step, 20 mm foot lift, solved with whole-body inverse kinematics so the feet stay flat. The policy is rewarded for following this library loosely while it keeps its balance and obeys the joystick. Disney's BDX and Open Duck work the same way.

`sim/gait_grid_hybrid.npz` is the table the best policy used. Its straight-walking steps come from a calm version that sways less, and its turning steps come from the full-sway version, because only the full-sway steps actually turn.

## Training

Training uses Brax PPO on MJX (MuJoCo on the GPU). 4096 copies of Ted train at once, and 150 million steps take **81 minutes on one RTX 2080 Ti**. The policy sees what the real robot will see: the gyro, gravity direction, joystick command, joint angles and speeds, its last three actions and a gait clock. It never sees foot contacts, because Ted has no foot switches.

Randomisation keeps the policy from relying on the twin being perfect. Every episode changes the floor and foot friction, the part masses, the servo strength and friction, the sensor noise and delays and the joint calibration offsets, and random shoves knock Ted around.

### What changed between rounds

| Round | What we changed | Result |
|---|---|---|
| 1 | Open Duck's recipe, with its randomisation bugs fixed | Walks, but rocks ±21° and walks a bit slow |
| 2 | Scored speed more strictly | Speed fixed, but turning broke |
| 3 | Hybrid gait table, speed scored over a whole stride | Turns again, rock ±10° |
| 4 | Penalised the head swaying sideways | Rock ±6.5°, head sway 40 mm |
| 5–8 | Higher steps, real servo ramps, standing still, motor faults | Nice in the twin, but on the floor he drifted and tipped |
| 9 | Contact solver fixed, every error of the real Ted, half a second of memory, left = right, heading hold | **Best in the twin: goes where he is told about 90 % of the time, the round 4 walk about 72 %** |

### Round 9: an exam instead of a nice average

`tools/robust_exam.py` gives every policy the same key presses (forward, a tap, back, left, right, stop) on many different wrong Teds, and asks what a person would ask: did he tip over, and did he do what I said? With `--like` it uses 60 simulated Teds that behaved most like two recordings of the real one. `tools/surface_exam.py` changes one thing at a time: slippery floor, carpet, uneven tiles, small edges, a slope, a slow motor, a weak battery.

The three new styles are in `policies/r9_steady`, `policies/r9_quick` and `policies/r9_stepper`. Training has to run with `solver=4:8`. The model file's 2 rounds blow him over on a grip below about 0.35 while he only stands.

The round 4 policy is in [`policies/walk_r4b/`](../policies/walk_r4b/). On the current twin it walks forward at 0.105 m/s when asked for 0.10, backward at 0.074 m/s when asked for 0.08 and turns at 0.83 rad/s when asked for 0.80. Its biggest tilt is 11°, and it never falls.

## Running the training yourself

The training code is a fork of Open Duck Playground. Clone it into `train/` inside this repo, because it looks for `sim/` two folders up:

```bash
git clone -b ted-gooseby https://github.com/TarunTomar122/Open_Duck_Playground train/Open_Duck_Playground
cd train/Open_Duck_Playground
python -m venv ../.venv && ../.venv/bin/pip install -e . "jax[cuda12]==0.5.3" mujoco==3.3.2 playground==0.0.4 brax==0.12.3
```

A quick CPU smoke test (about 10–15 minutes) checks that everything is wired up:

```bash
JAX_PLATFORMS=cpu ../.venv/bin/python -m playground.biped.runner --smoke --output_dir runs/smoke
```

The command for the round 4 policy on a GPU:

```bash
../.venv/bin/python -m playground.biped.runner --num_timesteps 150000000 --num_envs 4096 \
  --gait_table ../../sim/gait_grid_hybrid.npz --output_dir runs/walk_r4b \
  --set reward_config.vel_filter_tau=0.45 reward_config.tracking_sigma_lin=0.0025 reward_config.tracking_sigma=0.05 \
        reward_config.scales.tracking_lin_vel=4.0 reward_config.scales.torso_roll=-20 reward_config.scales.head_sway=-50
```

To watch a policy drive a fixed route (stand, forward, turn, backward):

```bash
JAX_PLATFORMS=cpu ../.venv/bin/python -m playground.biped.render_progress runs/walk_r4b ckpts=../../policies/walk_r4b/params.pkl walk.mp4
```

## Ted V2: the walk, the tricks and the get-up

V2 does not use the fork above. Its training is a small set of scripts in [`train/ted2/`](https://github.com/TarunTomar122/ted-gooseby/tree/main/train/ted2), and its twin is [`cad/ted_v2/microduck_v2_closed/sim/`](https://github.com/TarunTomar122/ted-gooseby/tree/main/cad/ted_v2/microduck_v2_closed/sim).

| Script | What it does |
|---|---|
| `env.py`, `run.py` | The walk: MJX and PPO. The network adds to a searched stepping pattern and is mirrored left to right. |
| `gsearch.py`, `lunge.py`, `explore.py`, `pick.py` | The way up: find the kneel, search a path through it, pick the one that survives changed bodies best |
| `getup_track.py`, `run_track.py` | Train a network to follow that path and correct it |
| `export.py`, `package.py` | Turn a checkpoint into the files Ted runs, including the scripted tricks |
| `exam.py`, `tough.py`, `mash.py`, `getup_exam.py` | The exams, in a second simulator with the fitted servo model |

The virtual bodies are drawn around the ones that reproduce two recorded walks of the real V2. `reports/v2walk_1226/posterior.py` found them and `posterior.json` keeps them.

To repeat the walk exam, build the servo model once, then run it:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd reports/v2walk_1219
MJ=$(../../.venv/bin/python -c "import mujoco, os; print(os.path.dirname(mujoco.__file__))")
cc -O3 -shared -fPIC -undefined dynamic_lookup -I"$MJ/include" -o servo.dylib servo.c      # Mac; on Linux leave out "-undefined dynamic_lookup"
../../.venv/bin/python variants.py make
cd ../../train/ted2
../../.venv/bin/python exam.py ../../policies/v2_walk/policy.npz 40
../../.venv/bin/python getup_exam.py ../../tools/getup/getup_v2.npz 160
```

`go.sbatch` is the Slurm job for a cluster with four RTX 2080 Ti cards. Checkpoints go to `runs/`, which is not in the repo.

| Exam | Result |
|---|---|
| Walk, 40 bodies per command | 0 falls. 6.6 cm/s forward, 4.5 cm/s back, 34° a second turning, heading off by 1 to 2°, feet lifted 16 mm |
| Walk with random button mashing and shoves | 2 falls in 60 |
| Get-up, 40 falls each | Front 39, back 40, left 38, right 36 |
| Get-up with weak motors | 43 of 60 |

The walk and nine tricks have run on the real V2. The get-up has not yet.

## Before it walks for real

1. Measure the real servos' response and update the twin if they differ from Open Duck's numbers.
2. Retrain on the final model once the robot is assembled and weighed.
3. Export the policy to run on the Pi at 50 Hz, then try it on a tether first.

The research behind this recipe, with sources, is in [research/walk-policy-recipe.md](research/walk-policy-recipe.md).
