# README held-out winner checkpoint

This TensorFlow checkpoint is copied from:

`checkpoints/spatial-cnn-fixed-observation-stable-long-horizon-from-290/best/ckpt-540`

The repository README identifies epoch 540 as the held-out evaluation winner: it beat epoch 290 on a separate 100-seed evaluation. The accompanying `best_validation.json` is the run's stored 20-seed best-checkpoint record (average score 58.55, maximum 93). The `.data` shard contains the checkpointed actor, critic, optimizer, entropy, and RNG state; `.index` describes the saved variables.

Use the prefix `artifacts/models/readme-heldout-winner/ckpt-540` with checkpoint tools. The checkpoint state file also lets tools accept this directory directly.
