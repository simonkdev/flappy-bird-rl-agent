# Local implementation validation — 2026-09-24

The full scientific pilot was not executed. Its 20-run manifest was generated with `--plan` only.

The final implementation was exercised on the real `cpp_vector` backend with stacks **1, 3, 5, 8**, training seeds **101, 202**, held-out environment seeds **3000000000, 3000000100**, two environments, two 64-transition updates, and 128 training transitions per run. Evaluation and checkpointing ran after each update. The short caps (training 24, evaluation 32 steps) are exclusively smoke-test settings.

Eight of eight runs completed in each of two fresh experiments:

- `experiments/frame_stack_dry_run_final/`
- `experiments/frame_stack_dry_run_final_repeat/`

Each directory contains its complete `experiment_config.toml`, including the host-specific Mesa execution settings, source snapshots, manifest and machine/human-readable summary. These output directories are retained locally and ignored by Git. A fresh reproduction requires a new experiment name; invoking an existing configuration again correctly skips its completed runs.

Commands using this workspace's Python:

```bash
.devenv/state/venv/bin/python -m train.pilot experiments/frame_stack_dry_run_final/experiment_config.toml
.devenv/state/venv/bin/python -m train.pilot experiments/frame_stack_dry_run_final/experiment_config.toml --analyze
.devenv/state/venv/bin/python -m test.verify_pilot_outputs experiments/frame_stack_dry_run_final --reproduction experiments/frame_stack_dry_run_final_repeat
.devenv/state/venv/bin/python -m test.test_pilot
```

The artifact audit verified:

- Exact observation shapes `[1, 42, 42, k]`, training RNG seeds and identical shared scientific configuration across runs.
- Parameter-count differences equal exactly the first convolution's added input-channel weights in actor and critic (512 parameters per added grayscale history frame). Other configured layers and mechanisms remain fixed.
- Exactly 64 and 128 transitions at the two updates, episode-level training data, available PPO metrics and environment reset-seed records.
- The exact evaluation seed/repetition/update Cartesian product, final-evaluation flags, and two checkpoints per run.
- Valid generated SVG images and complete summaries; the SVGs were also rendered locally for visual inspection.
- An existing completed experiment creates no new attempts on rerun; analysis needs only saved data and does not import TensorFlow.
- **Exact equality** between both experiments for all training episode records, PPO metrics, reset seeds and evaluation records after excluding timestamps/wall time. Final model, optimizer and RNG tensors also matched exactly.

This is evidence of same-host reproducibility for this tiny protocol, not a guarantee across platforms or evidence about learning performance.

Tests passed:

- New `test.test_pilot`: actual frame content/order for every stack, unchanged unrelated configuration, evaluation reward accumulation, durable failed attempts, restart/skip behavior, stale interrupted-entry recovery, immutable protocol checks.
- New `test.verify_pilot_outputs`: saved artifact audit and cross-experiment metric/checkpoint comparison.
- All ten existing test modules: rewards, gamma scheduling, memory guard, checkpoint RNG, actor KL stopping, environment interface, vector results, vector seed independence, playback microsteps and validation batching.
- Additional configuration rejection checks: train/evaluation seed overlap, partial rollout budgets, duplicate conditions, and rollout sizes not divisible by environment count.
- Python compilation and `git diff --check`.

Corrections and retained failures:

1. `frame_stack_dry_run` preserves failed graphics-initialization attempts. The inherited library path did not resolve EGL/Mesa correctly. A fresh validation configuration explicitly selected the host's Mesa libraries and surfaceless software rendering; the C++ simulation backend was retained.
2. `frame_stack_dry_run_verified` preserves the initialization failure caused by attempting `Actor.to_json()` on the existing subclassed Keras model. The recorder was corrected consistently to serialize constituent layer configurations. That validation was explicitly interrupted; its last interrupted attempt was marked failed with a validation-interruption record, and unstarted runs remain pending. No results were reused.
3. `frame_stack_dry_run_validated` and `frame_stack_dry_run_reproduced` completed an earlier eight-run validation and exact reproduction. The final versions above repeat that validation after expanding source/asset/build snapshots and improving the human summary. Scientific settings were unchanged.

All corrections were applied globally and validated in new experiment directories. No training condition received extra scientific budget, special hyperparameters, selected seeds or favorable checkpoint selection. Existing user modifications to `devenv.nix` and `devenv.lock` were left untouched.
