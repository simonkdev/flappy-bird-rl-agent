"""Audit a completed pilot; optionally compare a same-protocol reproduction."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(root, reproduction=None):
    manifest = load(root / 'manifest.json')
    cfg = manifest['config']
    scientific = None
    baseline_parameters = None
    for run in manifest['runs']:
        assert run['status'] == 'completed', run
        directory = root / run['attempts'][-1]['path']
        metadata = load(directory / 'metadata.json')
        assert metadata['frame_stack'] == run['frame_stack']
        assert metadata['observation_shape'] == [1, cfg['agent']['OBS_HEIGHT'], cfg['agent']['OBS_WIDTH'], run['frame_stack']]
        assert metadata['rng']['python_numpy_tensorflow'] == run['training_seed']
        if scientific is None:
            scientific = metadata['experiment_config']
            baseline_parameters = (run['frame_stack'], metadata['actor_parameters'], metadata['critic_parameters'])
        assert scientific == metadata['experiment_config']
        delta = (run['frame_stack'] - baseline_parameters[0]) * cfg['agent']['CNN_FILTERS'][0] * cfg['agent']['CNN_KERNEL_SIZES'][0] ** 2
        assert metadata['actor_parameters'] == baseline_parameters[1] + delta
        assert metadata['critic_parameters'] == baseline_parameters[2] + delta
        metrics = rows(directory / 'training_metrics.jsonl')
        rollout = cfg['agent']['PPO_ROLLOUT_STEPS']
        updates = cfg['training']['total_steps'] // rollout
        assert [r['step'] for r in metrics] == list(range(rollout, cfg['training']['total_steps'] + 1, rollout))
        evaluations = rows(directory / 'evaluation_raw.jsonl')
        expected_rounds = {updates} | {u for u in range(1, updates + 1) if cfg['evaluation']['every_updates'] and u % cfg['evaluation']['every_updates'] == 0}
        expected = {(u, s, ep) for u in expected_rounds for s in cfg['evaluation']['seeds'] for ep in range(cfg['evaluation']['episodes_per_seed'])}
        assert {(r['update'], r['evaluation_seed'], r['episode']) for r in evaluations} == expected
        assert len(evaluations) == len(expected)
        assert all(r['final'] == (r['update'] == updates) for r in evaluations)
        reset_seeds = rows(directory / 'training_seeds.jsonl')
        assert all(cfg['agent']['TRAIN_SEED_MIN'] <= r['seed'] <= cfg['agent']['TRAIN_SEED_MAX'] for r in reset_seeds)
        expected_checkpoints = {updates} | {u for u in range(1, updates + 1) if u % cfg['training']['checkpoint_every_updates'] == 0}
        assert {int(p.stem.split('-')[-1]) for p in (directory / 'checkpoints/latest').glob('*.index')} == expected_checkpoints
        assert load(directory / 'result.json')['step'] == cfg['training']['total_steps']
        if reproduction:
            other_manifest = load(reproduction / 'manifest.json')
            other_run = next(r for r in other_manifest['runs'] if r['frame_stack'] == run['frame_stack'] and r['training_seed'] == run['training_seed'])
            other = reproduction / other_run['attempts'][-1]['path']
            assert other_run['status'] == 'completed'
            for filename in ('training_episodes.jsonl', 'training_metrics.jsonl', 'training_seeds.jsonl', 'evaluation_raw.jsonl'):
                def strip(records):
                    return [{k: v for k, v in r.items() if k not in ('timestamp', 'wall_seconds')} for r in records]
                assert strip(rows(directory / filename)) == strip(rows(other / filename)), (run, filename)
            # Serialized checkpoint tensors include model, optimizers and all RNG states.
            import tensorflow as tf
            first = tf.train.load_checkpoint(str(directory / f'checkpoints/latest/ckpt-{updates}'))
            second = tf.train.load_checkpoint(str(other / f'checkpoints/latest/ckpt-{updates}'))
            import numpy as np
            assert first.get_variable_to_shape_map() == second.get_variable_to_shape_map()
            for key in first.get_variable_to_shape_map():
                if key != '_CHECKPOINTABLE_OBJECT_GRAPH':
                    np.testing.assert_array_equal(first.get_tensor(key), second.get_tensor(key), err_msg=key)
    if cfg['plotting']['enabled']:
        import xml.etree.ElementTree as ET
        for name in ('training_returns.svg', 'evaluation_distribution.svg'):
            ET.parse(root / 'plots' / name)
    assert load(root / 'analysis/summary.json')['completed'] == len(manifest['runs'])
    print(f"Verified {len(manifest['runs'])} runs" + ('; metrics and checkpoint tensors reproduce exactly' if reproduction else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--reproduction', type=Path)
    args = parser.parse_args()
    verify(args.root, args.reproduction)
