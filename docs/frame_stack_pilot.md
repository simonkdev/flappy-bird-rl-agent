# Frame-stack pilot

This instrument compares temporal observation history in the existing PPO. It does not run an architecture sweep, tune conditions, or make scientific conclusions. The full pilot is **not** automatically launched during validation.

## Configuration and execution

Use the repository's development environment (`devenv shell`), with TensorFlow, NumPy and tqdm already available. Python 3.11+ is required for standard-library TOML parsing. No plotting dependency is needed. Build the existing C++ servers as described in the main README.

```bash
python -m train.pilot configs/frame_stack_dry_run.toml --plan
python -m train.pilot configs/frame_stack_dry_run.toml
python -m train.pilot configs/frame_stack_pilot.toml --plan
python -m train.pilot configs/frame_stack_pilot.toml
# Regenerate all aggregate data, summaries and plots without training:
python -m train.pilot configs/frame_stack_pilot.toml --analyze
```

On this workspace, Python is also available as `.devenv/state/venv/bin/python`. The C++ environment uses EGL even when no visible window is requested. This host's inherited graphics-library path did not resolve Mesa correctly. For this host, the validated execution settings are:

```toml
[runtime]
deterministic_ops = true
threads = 1
device = "cpu"
environment = { LD_LIBRARY_PATH = "/usr/lib64", EGL_PLATFORM = "surfaceless", LIBGL_ALWAYS_SOFTWARE = "1", __EGL_VENDOR_LIBRARY_FILENAMES = "/usr/share/glvnd/egl_vendor.d/50_mesa.json" }
```

These are host-specific execution settings, not a backend substitution. Set them in a copy of the configuration before planning. Other machines should use their working graphics setup and the default empty environment table. An existing manifest refuses changed configuration or source/binary hashes; use a new experiment name for a corrected protocol. Never edit a manifest to bypass this protection.

The full example plans 20 fresh runs: stacks 1, 3, 5, 8 × training seeds 101, 202, 303, 404, 505. Each receives exactly 655,360 environment transitions (320 updates of 2,048 total transitions, across 32 environments). This is a configurable starting budget, not a claim that it is sufficient. The dry configuration uses the same four stacks, two seeds, two environments, and 128 transitions per run. Its short episode caps are for implementation checks only.

Edit TOML to set:

- `conditions.frame_stacks` and `training.seeds` (the only per-run scientific differences).
- `training.total_steps` and `checkpoint_every_updates`.
- `agent`: every existing model, reward, simulation, optimizer and PPO configuration constant. Optimizer family is explicitly Adam; this pilot does not add algorithms or optimizer sweeps.
- `evaluation`: held-out world seeds, episodes per world seed, frequency in PPO updates (0 means final only), step/score caps, deterministic action selection and action seed.
- `output.directory`, `experiment.name`, repository expectations/label, deterministic operations, thread count/device/graphics environment, plot enablement and dimensions.

Total steps must be a whole number of rollouts, and rollout size must be divisible by environment count. No automatic rounding or condition-specific budget changes occur. The existing PPO chooses the subprocess backend for a single environment; the pilot requires that backend to be named explicitly in that case. Unknown or missing configuration keys are rejected.

## Protocol and evaluation

Each run starts a new Python process. Identical settings are applied before model construction and TensorFlow tracing. The three CNN layers and fully connected sizes stay fixed. Frame stacking necessarily changes the **input channels and first convolution's parameter count**, for both actor and critic. Reset padding repeats the initial image; subsequent observations contain the most recent frames in chronological order. Time per action, rewards, observations' spatial dimensions, optimizer, GAE and PPO update logic are shared.

Evaluation calls the existing policy evaluation machinery using separate environments, the same reward function and the exact listed held-out world seeds. Seeds must lie outside the training environment seed range and must differ from training run seeds. The evaluation backend is always the configured training backend; no automatic fallback is allowed. Every seed is evaluated once per configured repetition. With deterministic actions, multiple repetitions of the same world seed are duplicates; use one repetition (the default), or intentionally select stochastic evaluation. In stochastic mode, each repetition gets the fixed `action_seed + repetition_index`, shared across worlds, conditions and checkpoints. Evaluation uses a temporary RNG and restores the training action RNG.

Final comparison uses the last budget checkpoint, not a best checkpoint selected on held-out seeds. Intermediate evaluations cannot change training parameters. Returns, pipe score, lengths and termination flags are logged independently. A nonterminated evaluation stopped at its step/score cap; both caps and final score are recorded. No confidence intervals or significance tests are reported: episode samples are clustered within trained policies and are not independent training replicates. Sample standard deviations use n−1 (reported as 0 for one sample).

## Outputs and recovery

```text
experiments/<name>/
  experiment_config.toml, manifest.json, README.md, source.patch, source/
  runs/frame_stack_<k>/seed_<s>/attempt_001/
    config.json, metadata.json, worker.log
    training_metrics.jsonl, training_episodes.jsonl, training_seeds.jsonl
    evaluation_raw.jsonl, partial_episodes.json, result.json
    checkpoints/latest/...
    failure.json                         # if an error occurred
  failures/                              # durable copies of failure records
  aggregated/
    training_runs.csv, training_summary.csv
    evaluation_final.csv, evaluation_seed_summary.csv, evaluation_summary.csv
  plots/training_returns.svg, evaluation_distribution.svg
  analysis/summary.json, summary.md
```

The manifest enumerates every condition/seed before execution, tracks current status and all attempt paths, and embeds the entire protocol. A process lock prevents two launchers using the same output directory. Completed runs are skipped on rerun. Failed/interrupted runs restart **from their original training seed and full budget** into a new numbered attempt; previous files are never overwritten. There is no automatic retry in one invocation. A failure does not prevent attempting the other planned runs. The command exits nonzero if any runs fail.

This intentionally does not restore training midway: existing checkpoints include model/optimizer/RNG state, but not the live environment state, frame buffers or unfinished episodes. Restarting the incomplete run avoids pretending that checkpoint continuation is identical. Abrupt termination may leave a trailing partial JSONL line; analysis ignores that unreadable line and preserves the source file. A later invocation reconciles interrupted manifest entries. Corrections to implementation require a new experiment directory and a documented correction, not selective replacement of condition results.

Raw records include actual completed/capped episode returns and lengths across rollout boundaries; all available update-level policy/value/entropy/KL/clip/explained-variance metrics; actor and critic learning rates; rollout-fragment statistics explicitly labeled as fragments; exact environment reset seeds in reset order; steps, UTC timestamps and wall time; all episode-level evaluation data; and every scheduled/final checkpoint with optimizer and RNG state. Final unfinished training episodes are saved separately. Logging is flushed after each record; a crash during an update can preserve completed episodes even when the update itself has no metrics. TensorFlow errors and native-process failures go into worker logs and failure records. Metadata is written after successful model initialization; even earlier failures retain full configuration, source identity and traceback.

Training SVG plots show individual seed curves, an equal-run mean and across-run SD at each rollout boundary, using episodes completed in that rollout. Missing-episode bins are omitted; contributors/sample counts are exported. Partial runs are explicitly included in training CSVs, but final evaluation aggregates contain only completed runs. Evaluation plots show every individual final return and independent training-seed means. Axes include zero and are shared across conditions; horizontal jitter never changes returns. SVG is a standalone image usable in browsers and documents, and all inputs are CSV/JSONL.

## Reproducibility and limitations

Recorded metadata includes experiment/condition IDs, all settings, seeds/RNG assignments, UTC time, exact worker command, git commit/status/submodules, source/binary digest, snapshots of Python/C++ sources, headers, renderer assets, build/dependency files and executables, plus the tracked diff, Python/TensorFlow/NumPy versions, layer and optimizer configurations, parameter counts, observation shape, runtime graphics variables, physical devices, CPU count and platform. The repository lockfile and commit pin the existing dependency setup; retain the recorded source artifacts for dirty working trees. No credentials or full environment dump are collected.

TensorFlow deterministic operations and CPU/thread settings are configurable. Bitwise portability across TensorFlow versions, hardware and graphics drivers is not guaranteed; OpenGL pixel rendering can differ. Python, NumPy, TensorFlow initialization, training world selection, action sampling and shuffling are seeded. Different input dimensions necessarily consume model-initialization randomness differently; equal seeds do not mean identical weight tensors across stacks. Training worlds are sampled from the same range, but differing episode endings change reset schedules; exact realized seeds are preserved.

All checkpoints are retained, so a full pilot can consume substantial disk space. Runs execute sequentially; this is intentionally a small pilot runner. It supports Linux process locking and the repository's existing TensorFlow implementation, not a generalized experiment service.

## Validation

```bash
python -m test.test_pilot
python -m test.test_validation_batching
python -m test.test_checkpoint_rng
python -m test.test_actor_kl_stop
python -m test.test_rewards
```

`test_pilot` checks actual frame contents/ordering for all four stacks, unrelated configuration invariance, accumulated evaluation rewards, failed-attempt retention, restarting/skipping runs, and refusal of changed protocol. End-to-end validation uses the tiny C++ configuration and checks saved artifacts and same-seed reproduction. See `docs/frame_stack_validation.md` for the local validation record. Tiny-run returns are not scientific evidence.
