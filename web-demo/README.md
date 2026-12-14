# FLAP-1 Replay Watcher prototype

Static browser prototype modeled on the Tkinter desktop watcher. It presents a full-color recording of the native C++ game window and synchronized grayscale observations, the five-frame policy-format stack, and real per-decision telemetry. Replay playback does not run inference or the C++ engine in the browser.

The seven bundled samples are full deterministic replays of the trained `ckpt-540` policy in the original FLAP-1 C++ environment, including five five-digit seeds chosen before recording. All runs start at reset and end on collision. The watcher defaults to the recording with the highest final score. The native footage is 640 × 360 at 60 Hz. The grayscale frames are 42 × 42, and the five-frame stack, action probabilities, critic value and resulting telemetry are recorded at each decision. No model weights are bundled. See [replay provenance](replays/PROVENANCE.md).

The native video and grayscale views have equal-sized panels and keep their original aspect ratios. The current grayscale view shows the most recent decision input (the newest frame in Agent Input), so it holds steady between decisions while the color video plays at 60 fps. Play/pause, stop, speed, step forward/back, and scrub share one timeline. Telemetry can be collapsed and is open by default. Opening a clip loads only its frames from the same origin. The frame file contains concatenated uint8 grayscale frames compressed with gzip; the manifest provides dimensions, provenance, decisions and stack indices.

Serve this directory over HTTP (for example `python3 -m http.server 4173`). There are no package installs, compile-time dependencies, model downloads, uploads, or server functions. When deployed on Vercel, keep Preview access protected until a public release is agreed.

Upstream native game and engine: [TS-Code-Studios/flappy-bird](https://github.com/TS-Code-Studios/flappy-bird) (base game by TP-xx, engine by FRBFStudios). See the main project README for details.

The page follows the light/dark preference reported by the browser at load and whenever that preference changes. The sun/moon switch overrides the theme for the current page only; reloading returns to the browser preference.
