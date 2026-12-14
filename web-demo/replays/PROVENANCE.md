# Trained replay provenance

These are two deterministic replays of the held-out winner, TensorFlow checkpoint `ckpt-540`, from `simonkdev/flappy-bird-rl-agent` master commit `5432ecba1eab768e12079a487c1388f5095de1af`. The actor and critic ran offline. The browser build contains no checkpoint files and performs no inference.

The original C++ renderer was captured at its native 640 × 360 resolution at 60 fps. Frame zero is reset and frame j is at j/60 seconds. Each color frame corresponds to the grayscale observation captured at that tick. The trained policy uses the exact five-frame grayscale stack at its four-tick decision cadence, choosing the greater action probability. Recorded probabilities and critic estimates come from the restored checkpoint; score, reward and alive state come from the native engine. The grayscale view holds the latest frame actually supplied to the model until the next decision.

Seed 12 reaches 4 at the 12-second clip limit (721 frames including reset). Seed 13 reaches 10 at the 20-second clip limit (1201 frames including reset). The bird is still alive at both clip endpoints. These are replay scores at the cut, not full-episode or benchmark scores.

Original native game and engine: TS Code Studios (base game by TP-xx, engine by FRBFStudios). See the main repository README and bundled engine license. Video is silent fast-start H.264/YUV420p.
