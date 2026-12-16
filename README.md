# Corrupted offline data, clean online fine-tuning

Experiments with corrupted offline data and clean online interaction on D4RL
HalfCheetah, Hopper, and Walker2d medium/medium-replay. The current training code
lives in `o2o/`; the previous `robust_o2o/` framework remains in Git history.
Datasets, checkpoints, results, machine-specific queues, and archives are excluded.

| Included component | Entry point / status |
| --- | --- |
| Deterministic IQL / RIQL → SAC / TD3 | Official offline wrappers and online runners below. |
| RPEX, PEX, UWMSG, TRACER | `train.py`; method-specific settings described below. |
| RORL, RO2O | Upstream computation and configuration snapshots under `baselines/native_rorl/` and `baselines/native_ro2o/`; not connected to the current runner. |

## Setup

Use Linux, Python 3.10, MuJoCo 2.1 installed at `~/.mujoco/mujoco210`, and the
original D4RL/mujoco-py backend. Install the system libraries required by
mujoco-py, then:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_FORCE_CPU=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd o2o
```

The root `requirements.txt` is the single installation file for the supported
runtime. It pins NumPy 1.23.5, PyTorch 2.3.1, h5py 3.16.0, Gym 0.23.1,
mujoco-py 2.1.2.14, and the D4RL source revision used in recorded runs. Archived
runs used PyTorch 2.3.1+cu121 and either h5py 3.11.0 or 3.16.0; consult each run's
environment record for exact reproduction. `Cython<3` is a build constraint,
and transitive packages are not fully locked. Choose a GPU-compatible PyTorch
2.3.1 build. `MUJOCO_PY_FORCE_CPU` selects the simulator build; the learner uses CUDA.

### What “legacy” means here

- `--backend legacy` selects the original D4RL/Gym/mujoco-py environment used by
  the current experiments. The identifier is retained in saved configurations.
  Gymnasium/Minari support is a separate simulator port and is not installed by
  these requirements; changing to it is an experiment change.
- `--allow-legacy-checkpoint` enables explicit import of archived RIQL/RPEX
  offline checkpoints. It preserves checkpoint reuse and validates their metadata.
- `algorithms/iql.py` contains the Gaussian RIQL/RPEX implementation and shared
  networks still used by supported learners. It is active source, not dead code.
- `baselines/native_rorl/` and `native_ro2o/` are source snapshots, as described
  below. `reference/rpex/` and `reference/td3/` support parity tests.

The old `legacy_harness/`, dated queues, and archived environments are excluded
from `main`. The redundant `requirements-legacy.txt` and RORL's obsolete upstream
installer have also been removed; install from the repository root.

## IQL / RIQL → SAC / TD3

Run from `o2o/`. Each output run name must be new.

```bash
# IQL, observation corruption, seed 0: recorded 1M comparison settings.
python train_iql_official_deterministic.py \
  --method iql --phase offline --dataset halfcheetah-medium-replay-v2 \
  --corruption observations --corruption-rate 0.3 --epsilon 1 \
  --seed 0 --corruption-seed 0 --offline-steps 1000000 \
  --set normalize_states=true --backend legacy --device cuda \
  --cache data --output results --run-name iql_obs_s0

# Clean online-only SAC, reusing that checkpoint.
python run_official_iql_online.py \
  --offline-algorithm iql --online-algorithm sac \
  --dataset halfcheetah-medium-replay-v2 --condition observations --seed 0 \
  --checkpoint results/iql_obs_s0/offline.pt --mode wsrl \
  --online-steps 500000 --warmup-steps 5000 --device cuda \
  --cache data --output results --run-name iql_sac_online_only_obs_s0
```

For RIQL, use `train_riql_official.py --method riql_direct` offline and
`run_official_riql_online.py --offline-algorithm riql` online, with matching run
names/checkpoint. For TD3, use `--online-algorithm td3`.
Keep the original `config.json` next to `offline.pt`. A checkpoint starts a new
online run; it does not restore an interrupted run's replay buffer.
The official offline wrappers above are the main entry points. `train.py` also
retains shared compatibility code for earlier Gaussian learners.

### Replay modes

| CLI | Behavior |
| --- | --- |
| `--mode retained` | One buffer containing all offline and collected online data; uniform sampling. |
| `--mode wsrl` | Offline replay discarded; 5k clean collection steps before updates. WSRL-style warmup, not full WSRL. |
| `--mode oracle_mask` | Selected corrupted offline rows removed; remaining offline rows retained. |
| `--mode linear` | Separate buffers; offline fraction `0.5 * max(0, 1 - t / T_online)`. |
| `--mode arb` | SAC actor-likelihood priorities; ARB-inspired, SAC only. |
| `--mode balanced` | Learned state-action density-ratio priorities; PQE-inspired replay without its Q-ensemble. |
| `--mode balanced --oracle-filter` | Oracle filtering followed by balanced replay. |
| `--mode arb --oracle-filter` | Oracle filtering followed by actor-likelihood replay, SAC only. |

BR starts with 75% online sampling mass; its later offline:online ratio depends
on priorities. Oracle filtering changes replay, not pretrained weights or saved
normalization.

### Experiment settings

- Seeds 0, 1, 2; clean/observation/action/reward/dynamics conditions. For clean,
  use `--corruption none --corruption-rate 0` offline and `--condition clean` online.
- Each offline row is selected independently with probability 0.3. State/action/
  next-state noise is uniform `[-1,1]` times clean coordinate standard deviations.
  Reward is replaced by `Uniform[-30,30]`. Dynamics means stored next-state noise.
  Online interaction and evaluation remain clean.
- Offline steps are gradient updates with 256 samples drawn with replacement.
  Online steps are environment transitions, including warmup.
- The recorded 1M cohort uses deterministic IQL/RIQL with normalization ON.
  The separate 3M cohort uses IQL OFF and RIQL ON: set `--offline-steps 3000000`
  and `--set normalize_states=false` for IQL, or `true` for RIQL. Start from scratch
  with the selected cosine horizon; extending a completed 1M checkpoint differs.
- Online: 500k interactions, first 5k without actor/critic/temperature updates,
  then UTD 1. TD3 updates its actor every second critic update.
- Handoff preserves the deterministic evaluation action. Collection is exploratory:
  SAC starts with pre-tanh Gaussian std 1; TD3 adds std 0.1 noise. Frozen warmup
  means fixed parameters, not deterministic actions. Warmup matches across replay
  branches for the same checkpoint, online algorithm, and seed.
- Evaluation: 10 episodes every 10k steps, deterministic actions, D4RL normalized
  scores. There is no default 5k evaluation. Outputs record settings, hashes,
  raw evaluation returns, and checkpoints; checkpoints omit replay.
- Current official learners use the reference Polyak arithmetic order. Earlier
  1M runs used mathematically equivalent `lerp_`; source hashes distinguish versions.
  The 3M and earlier 1M cohorts are not a budget-only ablation.

## RPEX, TRACER, PEX, UWMSG

These existing learners use the same dataset/corruption loader but retain their
own update and replay conventions. For example, from `o2o/`:

```bash
python train.py --method rpex --phase both \
  --dataset halfcheetah-medium-replay-v2 --backend legacy \
  --corruption observations --corruption-rate 0.3 --epsilon 1 \
  --seed 0 --corruption-seed 0 \
  --offline-steps 1000000 --online-steps 500000 --warmup-steps 5000 \
  --device cuda --output results --run-name rpex_obs_s0
```

Change `--method` and `--run-name` for the other learners. Add `--dry-run` to
inspect settings without loading data or starting training. Separate offline and
online phases use `--phase offline`, then `--phase online --checkpoint .../offline.pt`.

| Method | Offline learner and online behavior |
| --- | --- |
| `rpex` | RPEX's Gaussian RIQL pretraining; normalization ON; policy expansion with online-only replay. |
| `pex` | PEX's own Gaussian IQL pretraining; normalization OFF; policy expansion with 50:50 offline/online batches. |
| `tracer_retained` | TRACER pretraining; normalization ON; offline+online data in one uniformly sampled buffer. This is the project's retained **direct** variant. |
| `tracer_direct` | Historical CLI name for TRACER with offline replay discarded and clean warmup. Use this for the **online-only / WSRL-style** variant. |
| `uwmsg` | Uncertainty weighting on critic TD losses; normalization OFF; retained replay. Online continuation is a project extension. |

RPEX, PEX, and TRACER collect 5k warmup steps. Their historical update-before-
collection loop makes its first update at interaction 5002 (494,999 updates in
a 500k run). UWMSG starts updates at the first online transition; `--warmup-steps`
does not delay this method. PEX/RPEX retain stochastic expansion at evaluation
(`epsilon=0.1`). UWMSG uses code defaults (10 critics, LCB 4, uncertainty ratio
0.3), not a claim of task-tuned paper reproduction. These conventions differ
from the SAC/TD3 comparison protocol above.

## RORL and RO2O source snapshots

`baselines/native_rorl/` preserves the upstream trainer, networks, policies,
configuration, and their internal dependencies. `baselines/native_ro2o/`
preserves upstream offline/online learner modules and task profiles. Neither
has a supported launch command in this release. Incomplete old production
adapters, obsolete framework ports, and RORL's conflicting historical installer
are excluded. Snapshot-only dependencies are not installed by the root
requirements; consult the pinned upstream revisions before integrating these learners.

## Checks and sources

From `o2o/`, run `python -m unittest discover -s tests` on the published subset.
Checks cover policy handoff, TD3/RPEX reference parity, corruption/replay,
linear/likelihood priorities, balanced replay, and the supported learner
lifecycles; they do not establish full paper reproduction. Small pinned reference
files are retained for parity tests. See [source notices](THIRD_PARTY_NOTICES.md).
