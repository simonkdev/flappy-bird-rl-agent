"""Isolated, immutable frame-history pilot. Run with python -m train.pilot."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tomllib
import traceback
from datetime import datetime, timezone
from pathlib import Path

from numpy._core.numerictypes import str_

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    _ = temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    _ = temp.replace(path)


def append(path: Path, data: str):
    with path.open("a") as stream:
        _ = stream.write(json.dumps(data, allow_nan=False) + "\n")
        stream.flush()


def read_rows(path: Path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A killed process can leave a final partial line; retain the file.
            pass
    return rows


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def source_files():
    # Include renderer inputs and build/dependency configuration, not only Python.
    directories = (
        "src",
        "train",
        "lib/flappy-bird-env/python",
        "lib/flappy-bird-env/src",
        "lib/flappy-bird-env/include",
        "lib/flappy-bird-env/resources",
        "lib/flappy-bird-env/caffeine-gl/src",
        "lib/flappy-bird-env/caffeine-gl/include",
    )
    paths = set()
    for directory in directories:
        paths.update(
            path
            for path in (ROOT / directory).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )
    for name in (
        "pyproject.toml",
        "devenv.nix",
        "devenv.lock",
        "devenv.yaml",
        "lib/flappy-bird-env/CMakeLists.txt",
        "lib/flappy-bird-env/caffeine-gl/CMakeLists.txt",
        "lib/flappy-bird-env/build/flappy_env_server",
        "lib/flappy-bird-env/build/flappy_env_vector_server",
    ):
        path = ROOT / name
        if path.exists():
            paths.add(path)
    return sorted(paths)


def source_hash():
    digest = hashlib.sha256()
    for path in source_files():
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_config(path):
    with path.open("rb") as stream:
        cfg = tomllib.load(stream)
    from src import config

    defaults = {k: v for k, v in vars(config).items() if k.isupper()}
    required = {
        "experiment",
        "conditions",
        "training",
        "evaluation",
        "output",
        "runtime",
        "plotting",
        "repository",
        "agent",
    }
    if set(cfg) != required:
        raise ValueError(f"Expected configuration sections: {sorted(required)}")
    # Explicitly specify every existing constant except condition/run/evaluation keys.
    derived = {
        "FRAME_STACK",
        "TRAINING_SEED",
        "VALIDATION_EPISODES",
        "VALIDATION_MAX_STEPS",
        "VALIDATION_TARGET_SCORE",
        "VALIDATION_SEED_START",
    }
    if set(cfg["agent"]) != set(defaults) - derived:
        raise ValueError(
            f"agent must specify exactly {sorted(set(defaults) - derived)}"
        )
    schemas = {
        "experiment": {"name"},
        "conditions": {"frame_stacks"},
        "training": {"seeds", "total_steps", "checkpoint_every_updates"},
        "evaluation": {
            "seeds",
            "episodes_per_seed",
            "every_updates",
            "max_steps",
            "target_score",
            "deterministic",
            "action_seed",
        },
        "output": {"directory"},
        "runtime": {"deterministic_ops", "threads", "device", "environment"},
        "plotting": {"enabled", "width", "height"},
        "repository": {"label", "expected_commit", "require_clean"},
    }
    for section, keys in schemas.items():
        if set(cfg[section]) != keys:
            raise ValueError(f"{section} must specify exactly {sorted(keys)}")
    a, t, e = cfg["agent"], cfg["training"], cfg["evaluation"]

    def positive(value):
        return type(value) is int and value > 0

    for section, key in [
        ("conditions", "frame_stacks"),
        ("training", "seeds"),
        ("evaluation", "seeds"),
    ]:
        values = cfg[section][key]
        if (
            not values
            or len(values) != len(set(values))
            or any(type(v) is not int or v < 0 for v in values)
        ):
            raise ValueError(f"{section}.{key} needs unique nonnegative integers")
    if 0 in cfg["conditions"]["frame_stacks"]:
        raise ValueError("Frame stacks must be positive")
    for value in [
        t["total_steps"],
        t["checkpoint_every_updates"],
        e["episodes_per_seed"],
        e["max_steps"],
        e["target_score"],
        a["NUM_ENVS"],
        a["PPO_ROLLOUT_STEPS"],
        a["PPO_MINIBATCH_SIZE"],
        a["MAX_NUM_STEPS"],
        a["PPO_EPOCHS"],
        a["CRITIC_PPO_EPOCHS"],
        cfg["runtime"]["threads"],
        cfg["plotting"]["width"],
        cfg["plotting"]["height"],
    ]:
        if not positive(value):
            raise ValueError(
                "Budgets, intervals, dimensions and batch sizes must be positive integers"
            )
    if type(e["every_updates"]) is not int or e["every_updates"] < 0:
        raise ValueError(
            "evaluation.every_updates must be a nonnegative integer (0 = final only)"
        )
    if (
        a["PPO_ROLLOUT_STEPS"] % a["NUM_ENVS"]
        or t["total_steps"] % a["PPO_ROLLOUT_STEPS"]
    ):
        raise ValueError(
            "Use whole vector rollouts: rollout_steps divisible by num_envs; total_steps divisible by rollout_steps"
        )
    if a["TRAIN_ENV_BACKEND"] not in ("cpp_vector", "fast", "subprocess"):
        raise ValueError("Unknown backend")
    if a["NUM_ENVS"] == 1 and a["TRAIN_ENV_BACKEND"] != "subprocess":
        raise ValueError(
            "Existing PPO uses subprocess for num_envs=1; specify subprocess explicitly"
        )
    if not 0 <= a["TRAIN_SEED_MIN"] <= a["TRAIN_SEED_MAX"] < 2**32:
        raise ValueError("Invalid training environment seed range")
    if any(s >= 2**32 for s in t["seeds"] + e["seeds"]):
        raise ValueError("Seeds must fit uint32")
    if set(t["seeds"]) & set(e["seeds"]) or any(
        a["TRAIN_SEED_MIN"] <= s <= a["TRAIN_SEED_MAX"] for s in e["seeds"]
    ):
        raise ValueError(
            "Evaluation seeds must be held out from training RNG seeds and environment seed range"
        )
    if not 0 < a["GAMMA"] <= 1 or not 0 <= a["GAE_LAMBDA"] <= 1:
        raise ValueError("Invalid gamma/GAE lambda")
    if any(
        a[k] <= 0
        for k in (
            "LEARNING_RATE",
            "CRITIC_LEARNING_RATE",
            "PPO_CLIP_EPSILON",
            "PPO_TARGET_KL",
            "PIXEL_SCALE",
        )
    ):
        raise ValueError(
            "Learning rates, clipping, target KL and pixel scale must be positive"
        )
    if a["OPTIMIZER"] != "Adam":
        raise ValueError("This pilot preserves the existing Adam optimizer")
    if (
        not 0 <= a["ADAM_BETA_1"] < 1
        or not 0 <= a["ADAM_BETA_2"] < 1
        or a["ADAM_EPSILON"] <= 0
    ):
        raise ValueError("Invalid Adam parameters")
    if a["OBS_CHANNELS"] != 1 or a["NUM_ACTIONS"] != 2:
        raise ValueError(
            "Existing environment requires grayscale observations and two actions"
        )
    if not positive(a["ENV_TICKS_PER_STEP"]) or a["ENV_DT"] <= 0:
        raise ValueError("Simulation step sizes must be positive")
    allowed_env = {
        "LD_LIBRARY_PATH",
        "EGL_PLATFORM",
        "LIBGL_ALWAYS_SOFTWARE",
        "__EGL_VENDOR_LIBRARY_FILENAMES",
    }
    if not set(cfg["runtime"]["environment"]) <= allowed_env or not all(
        isinstance(v, str) for v in cfg["runtime"]["environment"].values()
    ):
        raise ValueError(
            "runtime.environment only accepts graphics loader variables as strings"
        )
    if cfg["runtime"]["device"] not in ("cpu", "auto"):
        raise ValueError("runtime.device must be cpu or auto")
    name = cfg["experiment"]["name"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Experiment name must be a single directory name")
    return cfg


def run_worker(run_dir):
    spec = json.loads((run_dir / "config.json").read_text())
    cfg, stack, seed = (
        spec["experiment_config"],
        spec["frame_stack"],
        spec["training_seed"],
    )
    stage, ppo = "initialization", None
    started = time.perf_counter()
    try:
        os.environ.update(cfg["runtime"]["environment"])
        if cfg["runtime"]["device"] == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import numpy as np
        import tensorflow as tf

        from src import config

        for key, value in cfg["agent"].items():
            setattr(config, key, value)
        config.FRAME_STACK, config.TRAINING_SEED = stack, seed
        from src.ppo import PPO
        from train.training import (
            create_checkpoint_managers,
            entropy_coefficient_for_epoch,
        )

        tf.config.threading.set_intra_op_parallelism_threads(cfg["runtime"]["threads"])
        tf.config.threading.set_inter_op_parallelism_threads(cfg["runtime"]["threads"])
        tf.keras.utils.set_random_seed(seed)
        if cfg["runtime"]["deterministic_ops"]:
            tf.config.experimental.enable_op_determinism()
        ppo = PPO(env_backend=config.TRAIN_ENV_BACKEND)
        state = tf.zeros(
            (1, config.OBS_HEIGHT, config.OBS_WIDTH, config.OBS_CHANNELS * stack),
            tf.uint8,
        )
        ppo.actor(state)
        ppo.critic(state)
        write_json(
            run_dir / "metadata.json",
            spec
            | {
                "timestamp": now(),
                "python": sys.version,
                "tensorflow": tf.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "runtime_environment": {
                    k: os.environ.get(k)
                    for k in (
                        "LD_LIBRARY_PATH",
                        "EGL_PLATFORM",
                        "LIBGL_ALWAYS_SOFTWARE",
                        "__EGL_VENDOR_LIBRARY_FILENAMES",
                        "CUDA_VISIBLE_DEVICES",
                    )
                },
                "devices": [str(d) for d in tf.config.list_physical_devices()],
                "observation_shape": list(state.shape),
                "actor_parameters": ppo.actor.count_params(),
                "critic_parameters": ppo.critic.count_params(),
                "actor_layers": [
                    tf.keras.layers.serialize(layer) for layer in ppo.actor.layers
                ],
                "critic_layers": [
                    tf.keras.layers.serialize(layer) for layer in ppo.critic.layers
                ],
                "actor_optimizer": tf.keras.optimizers.serialize(ppo.actor.optimizer),
                "critic_optimizer": tf.keras.optimizers.serialize(ppo.critic.optimizer),
                "rng": {
                    "python_numpy_tensorflow": seed,
                    "training_environment_seed_rng": seed,
                    "action_rng": seed + 1,
                    "shuffle_rng": seed + 2,
                    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                },
            },
        )
        checkpoint, managers = create_checkpoint_managers(
            ppo, run_dir / "checkpoints", None
        )
        count = 0
        rewards = [0.0] * config.NUM_ENVS
        lengths = [0] * config.NUM_ENVS

        def observe(index, reward, terminated, capped):
            nonlocal count
            count += 1
            rewards[index] += reward
            lengths[index] += 1
            if terminated or capped:
                append(
                    run_dir / "training_episodes.jsonl",
                    {
                        "step": count,
                        "timestamp": now(),
                        "environment": index,
                        "return": rewards[index],
                        "length": lengths[index],
                        "terminated": bool(terminated),
                        "truncated": bool(capped and not terminated),
                    },
                )
                rewards[index], lengths[index] = 0.0, 0

        ppo.transition_observer = observe
        # Persist sampled environment seeds in exact reset order, without altering RNG use.
        sample_seed = ppo.sample_training_seed

        def logged_seed():
            value = sample_seed()
            append(
                run_dir / "training_seeds.jsonl",
                {"step": count, "seed": value, "timestamp": now()},
            )
            return value

        ppo.sample_training_seed = logged_seed
        updates = cfg["training"]["total_steps"] // config.PPO_ROLLOUT_STEPS
        e = cfg["evaluation"]
        for update in range(1, updates + 1):
            stage = "training"
            ppo.set_entropy_coefficient(entropy_coefficient_for_epoch(update))
            batch = ppo.training_epoch()
            assert len(batch) == config.PPO_ROLLOUT_STEPS
            append(
                run_dir / "training_metrics.jsonl",
                ppo.last_training_metrics
                | {
                    "update": update,
                    "step": count,
                    "timestamp": now(),
                    "wall_seconds": time.perf_counter() - started,
                    "learning_rate": float(ppo.actor.optimizer.learning_rate.numpy()),
                    "critic_learning_rate": float(
                        ppo.critic.optimizer.learning_rate.numpy()
                    ),
                    "entropy_coefficient": float(ppo.entropy_coefficient.numpy()),
                    "gamma": config.GAMMA,
                    "rollout_steps": len(batch),
                    "trajectory_fragments": ppo.last_trajectory_stats,
                },
            )
            del batch
            if (
                update % cfg["training"]["checkpoint_every_updates"] == 0
                or update == updates
            ):
                stage = "checkpoint"
                checkpoint.epoch.assign(update)
                managers["latest"].save(checkpoint_number=update)
            if update == updates or (
                e["every_updates"] and update % e["every_updates"] == 0
            ):
                stage = "evaluation"
                original_rng = ppo.action_rng
                try:
                    for eval_seed in e["seeds"]:
                        for episode in range(e["episodes_per_seed"]):
                            # Repeat a world seed with separately fixed action RNG, isolated from training.
                            action_seed = e["action_seed"] + episode
                            ppo.action_rng = tf.random.Generator.from_seed(action_seed)
                            stats = ppo.evaluate_policy(
                                episodes=1,
                                max_steps=e["max_steps"],
                                env_backend=config.TRAIN_ENV_BACKEND,
                                deterministic=e["deterministic"],
                                target_score=e["target_score"],
                                seed_start=eval_seed,
                                batch_size=1,
                            )
                            append(
                                run_dir / "evaluation_raw.jsonl",
                                {
                                    "update": update,
                                    "step": count,
                                    "final": update == updates,
                                    "evaluation_seed": eval_seed,
                                    "episode": episode,
                                    "action_seed": action_seed,
                                    "return": stats["returns"][0],
                                    "length": stats["steps"][0],
                                    "score": stats["scores"][0],
                                    "terminated": bool(stats["terminated"][0]),
                                    "timestamp": now(),
                                },
                            )
                finally:
                    ppo.action_rng = original_rng
        write_json(
            run_dir / "partial_episodes.json",
            [
                {
                    "environment": i,
                    "return": rewards[i],
                    "length": lengths[i],
                    "step": count,
                }
                for i in range(config.NUM_ENVS)
                if lengths[i]
            ],
        )
        write_json(
            run_dir / "result.json",
            {"status": "completed", "step": count, "timestamp": now()},
        )
    except BaseException:
        write_json(
            run_dir / "failure.json",
            {"stage": stage, "timestamp": now(), "traceback": traceback.format_exc()},
        )
        raise
    finally:
        if ppo is not None:
            ppo.close()


def stats(values):
    return (
        {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "minimum": min(values),
            "maximum": max(values),
            "n": len(values),
        }
        if values
        else {
            "mean": None,
            "median": None,
            "std": None,
            "minimum": None,
            "maximum": None,
            "n": 0,
        }
    )


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, manifest):
    from train.pilot_plots import plot

    cfg = manifest["config"]
    final, curves, seed_means = [], [], []
    for run in manifest["runs"]:
        if not run["attempts"]:
            continue
        directory = root / run["attempts"][-1]["path"]
        episodes = read_rows(directory / "training_episodes.jsonl")
        for metric in read_rows(directory / "training_metrics.jsonl"):
            end = metric["step"]
            start = end - cfg["agent"]["PPO_ROLLOUT_STEPS"]
            values = [r["return"] for r in episodes if start < r["step"] <= end]
            if values:
                curves.append(
                    {
                        "frame_stack": run["frame_stack"],
                        "seed": run["training_seed"],
                        "step": end,
                        "mean": statistics.mean(values),
                        "episodes": len(values),
                        "status": run["status"],
                    }
                )
        if run["status"] == "completed":
            rows = [
                r for r in read_rows(directory / "evaluation_raw.jsonl") if r["final"]
            ]
            for row in rows:
                final.append(
                    {
                        "frame_stack": run["frame_stack"],
                        "training_seed": run["training_seed"],
                        **row,
                    }
                )
            if rows:
                seed_means.append(
                    {
                        "frame_stack": run["frame_stack"],
                        "training_seed": run["training_seed"],
                        **stats([r["return"] for r in rows]),
                    }
                )
    by_condition = []
    training_summary = []
    for stack in cfg["conditions"]["frame_stacks"]:
        by_condition.append(
            {
                "frame_stack": stack,
                **stats([r["return"] for r in final if r["frame_stack"] == stack]),
                "independent_training_runs": sum(
                    r["frame_stack"] == stack for r in seed_means
                ),
                "std_training_seed_means": stats(
                    [r["mean"] for r in seed_means if r["frame_stack"] == stack]
                )["std"],
            }
        )
        for step in sorted({r["step"] for r in curves if r["frame_stack"] == stack}):
            training_summary.append(
                {
                    "frame_stack": stack,
                    "step": step,
                    **stats(
                        [
                            r["mean"]
                            for r in curves
                            if r["frame_stack"] == stack and r["step"] == step
                        ]
                    ),
                }
            )
    agg = root / "aggregated"
    save_csv(
        agg / "training_runs.csv",
        curves,
        ["frame_stack", "seed", "step", "mean", "episodes", "status"],
    )
    save_csv(
        agg / "training_summary.csv",
        training_summary,
        ["frame_stack", "step", "mean", "median", "std", "minimum", "maximum", "n"],
    )
    save_csv(agg / "evaluation_summary.csv", by_condition, list(by_condition[0]))
    save_csv(
        agg / "evaluation_seed_summary.csv",
        seed_means,
        [
            "frame_stack",
            "training_seed",
            "mean",
            "median",
            "std",
            "minimum",
            "maximum",
            "n",
        ],
    )
    save_csv(
        agg / "evaluation_final.csv",
        final,
        [
            "frame_stack",
            "training_seed",
            "update",
            "step",
            "final",
            "evaluation_seed",
            "episode",
            "action_seed",
            "return",
            "length",
            "score",
            "terminated",
            "timestamp",
        ],
    )
    if cfg["plotting"]["enabled"]:
        plot(root, cfg, curves, training_summary, final, seed_means)
    summary = {
        "experiment_id": manifest["experiment_id"],
        "planned": len(manifest["runs"]),
        **{
            s: sum(r["status"] == s for r in manifest["runs"])
            for s in ("completed", "failed", "pending", "running")
        },
        "failed_attempts": sum(
            a["status"] == "failed" for r in manifest["runs"] for a in r["attempts"]
        ),
        "conditions": by_condition,
        "training_budget_per_run": cfg["training"]["total_steps"],
        "training_seeds": cfg["training"]["seeds"],
        "evaluation": cfg["evaluation"],
        "raw_data": str(root / "runs"),
        "plots": str(root / "plots"),
        "note": "Episode samples are clustered within training runs; no significance claims or confidence intervals. Incomplete runs excluded from final evaluation.",
    }
    write_json(root / "analysis/summary.json", summary)
    lines = [
        "# Pilot observations",
        "",
        f"Planned: {summary['planned']}; completed: {summary['completed']}; failed: {summary['failed']}; pending: {summary['pending']}; running: {summary['running']}.",
        f"Failed attempts retained: {summary['failed_attempts']}. Budget: {summary['training_budget_per_run']:,} transitions per run.",
        "",
        "| Frames | Mean return | Median | SD | Min | Max | Episodes | Training runs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in by_condition:

        def display(value):
            return "—" if value is None else f"{value:.6g}"

        cells = [
            row["frame_stack"],
            *[display(row[k]) for k in ("mean", "median", "std", "minimum", "maximum")],
            row["n"],
            row["independent_training_runs"],
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += [
        "",
        f"Training seeds: {summary['training_seeds']}.",
        f"Evaluation world seeds: {cfg['evaluation']['seeds']}; repetitions per seed: {cfg['evaluation']['episodes_per_seed']}.",
        "",
        "Raw data: `../runs/`. Plots: `../plots/`. Plot source data: `../aggregated/`.",
        "",
        summary["note"],
        "",
    ]
    (root / "analysis/summary.md").write_text("\n".join(lines))


def execute(cfg, source, root, plan_only=False, analyze_only=False):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "manifest.json"
        fingerprint = source_hash()
        if path.exists():
            manifest = json.loads(path.read_text())
            if cfg != manifest["config"]:
                raise ValueError(
                    "Configuration differs from immutable manifest; use a new experiment name"
                )
            if not analyze_only and fingerprint != manifest["source_sha256"]:
                raise ValueError(
                    "Source/binary changed; use a new experiment name and document the correction"
                )
        else:
            if analyze_only:
                raise ValueError("No manifest to analyze")
            commit, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
            repo = cfg["repository"]
            if repo["expected_commit"] and repo["expected_commit"] != commit:
                raise ValueError("Repository commit does not match expected_commit")
            if repo["require_clean"] and dirty:
                raise ValueError("Repository is dirty")
            manifest = {
                "experiment_id": cfg["experiment"]["name"] + "-" + now(),
                "created": now(),
                "config": cfg,
                "source_sha256": fingerprint,
                "repository": {
                    "commit": commit,
                    "status": dirty,
                    "submodules": git("submodule", "status"),
                    "label": repo["label"],
                },
                "command": sys.argv,
                "runs": [],
            }
            for stack in cfg["conditions"]["frame_stacks"]:
                for seed in cfg["training"]["seeds"]:
                    manifest["runs"].append(
                        {
                            "condition_id": f"frame_stack_{stack}",
                            "frame_stack": stack,
                            "training_seed": seed,
                            "status": "pending",
                            "attempts": [],
                        }
                    )
            (root / "experiment_config.toml").write_bytes(source.read_bytes())
            (root / "source.patch").write_text(
                git("diff", "HEAD", "--", "src", "train", "lib") or ""
            )
            # Snapshot all fingerprinted inputs, including dirty/untracked files and binaries.
            import shutil

            for file in source_files():
                target = root / "source" / file.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, target)
            (root / "README.md").write_text(
                "Immutable frame-history pilot. See analysis/summary.md and experiment_config.toml.\n"
                "Runs contain numbered attempts; restart incomplete runs from their original seed, retaining all attempts.\n"
                "Final evaluation uses the last budget checkpoint, never the best held-out result.\n"
            )
            write_json(path, manifest)
        if plan_only:
            print(path)
            return
        if not analyze_only:
            for run in manifest["runs"]:
                if run["status"] == "completed":
                    continue
                if run["attempts"] and run["attempts"][-1]["status"] == "running":
                    old = run["attempts"][-1]
                    old_dir = root / old["path"]
                    if (old_dir / "result.json").exists():
                        old["status"] = run["status"] = "completed"
                        write_json(path, manifest)
                        continue
                    old["status"] = "failed"
                    failure = {
                        "stage": "interrupted_worker",
                        "timestamp": now(),
                        "error": "Previous execution did not finish",
                    }
                    if not (old_dir / "failure.json").exists():
                        write_json(old_dir / "failure.json", failure)
                    write_json(
                        root / "failures" / (old["path"].replace("/", "_") + ".json"),
                        json.loads((old_dir / "failure.json").read_text()),
                    )
                relative = f"runs/{run['condition_id']}/seed_{run['training_seed']}/attempt_{len(run['attempts']) + 1:03d}"
                directory = root / relative
                directory.mkdir(parents=True)
                attempt = {"path": relative, "status": "running", "started": now()}
                run["attempts"].append(attempt)
                run["status"] = "running"
                write_json(
                    directory / "config.json",
                    {
                        "experiment_id": manifest["experiment_id"],
                        "condition_id": run["condition_id"],
                        "frame_stack": run["frame_stack"],
                        "training_seed": run["training_seed"],
                        "experiment_config": cfg,
                        "repository": manifest["repository"],
                        "source_sha256": fingerprint,
                        "command": [
                            sys.executable,
                            "-m",
                            "train.pilot",
                            "--worker",
                            str(directory),
                        ],
                    },
                )
                write_json(path, manifest)
                print(f"Running {relative}", flush=True)
                try:
                    with (directory / "worker.log").open("w") as log:
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "train.pilot",
                                "--worker",
                                str(directory),
                            ],
                            cwd=ROOT,
                            env=dict(
                                os.environ, PYTHONHASHSEED=str(run["training_seed"])
                            ),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=False
                        )
                    status = (
                        "completed"
                        if result.returncode == 0
                        and (directory / "result.json").exists()
                        else "failed"
                    )
                except BaseException:
                    status = "failed"
                    write_json(
                        directory / "failure.json",
                        {
                            "stage": "launcher",
                            "timestamp": now(),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    raise
                finally:
                    attempt["status"] = run["status"] = status
                    attempt["finished"] = now()
                    if status == "failed":
                        if not (directory / "failure.json").exists():
                            write_json(
                                directory / "failure.json",
                                {
                                    "stage": "worker_exit",
                                    "timestamp": now(),
                                    "error": "Worker exited without success; see worker.log",
                                },
                            )
                        write_json(
                            root / "failures" / (relative.replace("/", "_") + ".json"),
                            json.loads((directory / "failure.json").read_text()),
                        )
                    write_json(path, manifest)
                    analyze(root, manifest)
        analyze(root, manifest)
        print(root / "analysis/summary.md")
        if (
            any(r["status"] != "completed" for r in manifest["runs"])
            and not analyze_only
        ):
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker)
        return
    if args.config is None or (args.plan and args.analyze):
        parser.error("Provide a TOML config and at most one of --plan / --analyze")
    cfg = load_config(args.config)
    root = (
        Path(cfg["output"]["directory"]).expanduser().resolve()
        / cfg["experiment"]["name"]
    )
    execute(cfg, args.config, root, args.plan, args.analyze)


if __name__ == "__main__":
    main()
