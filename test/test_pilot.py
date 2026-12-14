"""Pilot protocol checks, including a fake execution for failure/restart handling."""
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from src import config
from src.ppo import PPO
from train import pilot


def main():
    cfg = pilot.load_config(Path('configs/frame_stack_dry_run.toml'))
    original = config.FRAME_STACK
    pixels = np.zeros((config.OBS_HEIGHT, config.OBS_WIDTH, config.OBS_CHANNELS), np.uint8)
    snapshot = {k: v for k, v in vars(config).items() if k.isupper() and k != 'FRAME_STACK'}
    try:
        for stack in cfg['conditions']['frame_stacks']:
            config.FRAME_STACK = stack
            buffer = []
            for step in range(10):
                state = PPO.stack_frame_with_buffer(None, (pixels + step).tobytes(), step, buffer)
                assert state.shape == (config.OBS_HEIGHT, config.OBS_WIDTH, stack)
                assert state[0, 0].tolist() == [max(0, t) for t in range(step-stack+1, step+1)]
            assert snapshot == {k: v for k, v in vars(config).items() if k.isupper() and k != 'FRAME_STACK'}
    finally:
        config.FRAME_STACK = original

    # Exercise real evaluation loops with a deterministic synthetic transition stream.
    from types import SimpleNamespace
    class Env:
        def reset_all(self, seeds):
            assert seeds == [3000000000]
            self.step = 0
            return [SimpleNamespace(observation=pixels.tobytes())]
        def step_batch(self, actions):
            self.step += 1
            return [SimpleNamespace(observation=pixels.tobytes(), terminated=self.step == 3,
                                    passed_pipe=self.step == 2, score=int(self.step >= 2))]
        def close(self):
            pass
    class Policy:
        stack_frame_with_buffer = PPO.stack_frame_with_buffer
        reward_from_transition = staticmethod(PPO.reward_from_transition)
        _summarize_evaluation = staticmethod(PPO._summarize_evaluation)
        def decide_batch_deterministic(self, states):
            return [0]
    result = PPO._evaluate_vector_policy(Policy(), Env(), 1, 10, True, 500, 3000000000)
    assert abs(result['returns'][0] - (config.REWARD_STD + config.REWARD_PASSED_PIPE + config.REWARD_DIE)) < 1e-10
    assert result['terminated'] == [True] and result['steps'] == [3]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'pilot'
        protocol = copy.deepcopy(cfg)
        protocol['conditions']['frame_stacks'] = [1]
        protocol['training']['seeds'] = [101]
        protocol['plotting']['enabled'] = False
        source = Path('configs/frame_stack_dry_run.toml')
        with patch.object(pilot, 'source_hash', return_value='fixed'):
            pilot.execute(protocol, source, root, plan_only=True)
            def fail(*args, **kwargs):
                return SimpleNamespace(returncode=1)
            with patch.object(pilot.subprocess, 'run', side_effect=fail):
                try:
                    pilot.execute(protocol, source, root)
                except SystemExit as error:
                    assert error.code == 1
            manifest = json.loads((root / 'manifest.json').read_text())
            assert manifest['runs'][0]['status'] == 'failed'
            first = root / manifest['runs'][0]['attempts'][0]['path']
            assert (first / 'failure.json').exists()
            def succeed(command, **kwargs):
                directory = Path(command[-1])
                pilot.write_json(directory / 'result.json', {'status': 'completed'})
                return SimpleNamespace(returncode=0)
            with patch.object(pilot.subprocess, 'run', side_effect=succeed):
                pilot.execute(protocol, source, root)
            with patch.object(pilot.subprocess, 'run', side_effect=AssertionError('Completed run was repeated')):
                pilot.execute(protocol, source, root)
            manifest = json.loads((root / 'manifest.json').read_text())
            assert len(manifest['runs'][0]['attempts']) == 2
            assert manifest['runs'][0]['status'] == 'completed'
            assert (first / 'failure.json').exists()
            # Simulate an abrupt launcher death leaving a stale running entry.
            run = manifest['runs'][0]
            old = {'path': 'runs/frame_stack_1/seed_101/attempt_003', 'status': 'running'}
            run['attempts'].append(old)
            run['status'] = 'running'
            (root / old['path']).mkdir()
            pilot.write_json(root / 'manifest.json', manifest)
            with patch.object(pilot.subprocess, 'run', side_effect=succeed):
                pilot.execute(protocol, source, root)
            manifest = json.loads((root / 'manifest.json').read_text())
            assert manifest['runs'][0]['attempts'][2]['status'] == 'failed'
            assert json.loads((root / old['path'] / 'failure.json').read_text())['stage'] == 'interrupted_worker'
            assert manifest['runs'][0]['status'] == 'completed'
            changed = copy.deepcopy(protocol)
            changed['agent']['GAMMA'] = .9
            try:
                pilot.execute(changed, source, root)
            except ValueError:
                pass
            else:
                raise AssertionError('Protocol mutation accepted')
    print('Pilot protocol tests passed')


if __name__ == '__main__':
    main()
