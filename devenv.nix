{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

{
  languages.python = {
    enable = true;
    version = "3.13";
    venv.enable = true;
    venv.requirements = ''
      tqdm
    '';
  };

  packages = with pkgs; [
    cmake
    wayland
    wayland-scanner
    libxkbcommon
    libffi
    libglvnd
    glfw
    mesa
    waylandpp
    gcc
    python313Packages.tensorflow
    python313Packages.numpy
    python313Packages.keras
    python313Packages.tkinter
    python313Packages.tqdm
  ];

  languages.cplusplus.enable = true;

  env.LD_LIBRARY_PATH = "${pkgs.wayland}/lib:${pkgs.libxkbcommon}/lib:${pkgs.libglvnd}/lib:${pkgs.mesa}/lib";
  env.__EGL_VENDOR_LIBRARY_FILENAMES = "${pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json";

  tasks = {
    "flappyrl:libdemo".exec =
      "python3 lib/flappy-bird-env/demo.py --show-game-window --debug-window --infinite --real-time";

    "flappyrl:demo".exec = "python3 -m train.watch_gui";

    "flappyrl:train".exec = ''
      cmake -S lib/flappy-bird-env -B lib/flappy-bird-env/build
      cmake --build lib/flappy-bird-env/build --target flappy_env_server flappy_env_vector_server
      python3 -u -m train.training \
        --epochs 260 \
        --env-backend cpp_vector \
        --rollout-steps 16384 \
        --num-envs 32 \
        --ppo-epochs 4 \
        --critic-ppo-epochs 8 \
        --minibatch-size 512 \
        --learning-rate 0.00005 \
        --critic-learning-rate 0.00025 \
        --target-kl 0.006 \
        --gamma 0.997 \
        --gae-lambda 0.97 \
        --entropy-start 0.004 \
        --entropy-end 0.004 \
        --entropy-decay-epochs 1 \
        --seed 20260912 \
        --train-seed-min 0 \
        --train-seed-max 2000000000 \
        --validate-every 10 \
        --validation-episodes 100 \
        --validation-batch-size 20 \
        --validation-max-steps 10000 \
        --validation-target-score 500 \
        --validation-seed-start 3000000000 \
        --checkpoint-dir checkpoints/spatial-cnn-fixed-observation-stable-long-horizon-from-540-higher-actor-lr-batched-validation \
        --checkpoint-every 5 \
        --checkpoint-keep 10 \
        --resume-from checkpoints/spatial-cnn-fixed-observation-stable-long-horizon-from-540-higher-actor-lr-batched-validation/latest/ckpt-700 \
        --min-available-memory-mib 2048 \
        --oom-score-adj 500
    '';
  };

  enterTest = ''
    cmake -S lib/flappy-bird-env -B lib/flappy-bird-env/build
    cmake --build lib/flappy-bird-env/build --target flappy_env_server flappy_env_vector_server
    python3 -m test.test_rewards
    python3 -m test.test_gamma_schedule
    python3 -m test.test_memory_guard
    python3 -m test.test_checkpoint_rng
    python3 -m test.test_actor_kl_stop
    python3 -m test.test_flappy_env_interface
    python3 -m test.test_vector_results
    python3 -m test.test_vector_seed_independence
    python3 -m test.test_playback_microsteps
    python3 -m test.test_validation_batching
  '';

}
