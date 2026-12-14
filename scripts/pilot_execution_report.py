"""Finalize a fixed pilot from raw artifacts, without training or selecting a winner."""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from train.pilot import analyze, read_rows, save_csv, stats, write_json, now


def report(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    if any(r['status'] in ('pending', 'running') for r in manifest['runs']):
        raise RuntimeError('Planned execution is incomplete; refusing to label interim data as final')
    analyze(root, manifest)
    cfg = manifest['config']
    comparisons, paths, seed_means = [], [], []
    starts, finishes = [], []
    for run in manifest['runs']:
        attempt = run['attempts'][-1]
        directory = root / attempt['path']
        for item in run['attempts']:
            starts.append(datetime.fromisoformat(item['started']))
            if item.get('finished'):
                finishes.append(datetime.fromisoformat(item['finished']))
        paths.append({'frame_stack': run['frame_stack'], 'training_seed': run['training_seed'],
                      'status': run['status'], 'directory': str(directory),
                      'configuration': str(directory / 'config.json'),
                      'metadata': str(directory / 'metadata.json'),
                      'training_metrics': str(directory / 'training_metrics.jsonl'),
                      'training_episodes': str(directory / 'training_episodes.jsonl'),
                      'evaluation': str(directory / 'evaluation_raw.jsonl'),
                      'checkpoints': str(directory / 'checkpoints/latest'), 'log': str(directory / 'worker.log')})
        if run['status'] == 'completed':
            assert json.loads((directory / 'config.json').read_text())['experiment_config'] == cfg
            assert json.loads((directory / 'result.json').read_text())['step'] == cfg['training']['total_steps']
            rows = [r for r in read_rows(directory / 'evaluation_raw.jsonl') if r['final']]
            expected = {(seed, ep) for seed in cfg['evaluation']['seeds'] for ep in range(cfg['evaluation']['episodes_per_seed'])}
            assert {(r['evaluation_seed'], r['episode']) for r in rows} == expected
            assert len(rows) == len(expected)
            seed_means.append({'frame_stack': run['frame_stack'], 'training_seed': run['training_seed'],
                               'mean': stats([r['return'] for r in rows])['mean']})
    final = list(csv.DictReader((root / 'aggregated/evaluation_final.csv').open()))
    for stack in cfg['conditions']['frame_stacks']:
        runs = [r for r in manifest['runs'] if r['frame_stack'] == stack]
        values = [float(r['return']) for r in final if int(r['frame_stack']) == stack]
        summary = stats(values)
        comparisons.append({'frame_stack': stack, 'planned_training_runs': len(runs),
                            'attempted_training_runs': sum(bool(r['attempts']) for r in runs),
                            'successful_runs': sum(r['status'] == 'completed' for r in runs),
                            'failed_runs': sum(r['status'] == 'failed' for r in runs),
                            'evaluation_samples': summary.pop('n'), **summary})
    save_csv(root / 'aggregated/pilot_results.csv', comparisons, list(comparisons[0]))
    save_csv(root / 'analysis/artifact_index.csv', paths, list(paths[0]))
    observations = []
    for index, left in enumerate(comparisons):
        for right in comparisons[index+1:]:
            if left['mean'] is None or right['mean'] is None:
                continue
            overlaps = max(left['minimum'], right['minimum']) <= min(left['maximum'], right['maximum'])
            observations.append({'frame_stacks': [left['frame_stack'], right['frame_stack']],
                                 'observed_return_ranges_overlap': overlaps,
                                 'mean_difference_second_minus_first': right['mean'] - left['mean']})
    elapsed = (max(finishes) - min(starts)).total_seconds() if starts and finishes else None
    result = {'experiment_id': manifest['experiment_id'], 'generated_at': now(),
              'config': cfg, 'repository': manifest['repository'], 'source_sha256': manifest['source_sha256'],
              'planned_runs': len(manifest['runs']),
              'completed_runs': sum(r['status'] == 'completed' for r in manifest['runs']),
              'failed_runs': sum(r['status'] == 'failed' for r in manifest['runs']),
              'failed_attempts': sum(a['status'] == 'failed' for r in manifest['runs'] for a in r['attempts']),
              'execution_wall_seconds': elapsed, 'results': comparisons, 'factual_comparisons': observations,
              'paths': {'root': str(root), 'raw_data': str(root / 'runs'), 'aggregated_data': str(root / 'aggregated'),
                        'plots': str(root / 'plots'), 'configuration': str(root / 'experiment_config.toml'),
                        'manifest': str(root / 'manifest.json'), 'launcher_log': str(root / 'launcher.log'),
                        'per_run_checkpoints_and_logs': str(root / 'analysis/artifact_index.csv')},
              'limitations': ['Evaluation samples are clustered within independently trained policies.',
                             'No predefined convergence threshold, significance test, ranking, or winner selection.',
                             'No protocol changes based on observed performance.']}
    write_json(root / 'analysis/execution_report.json', result)
    lines = ['# Fixed-protocol pilot execution report', '',
             f"Planned runs: {result['planned_runs']}; completed: {result['completed_runs']}; failed: {result['failed_runs']}; failed attempts retained: {result['failed_attempts']}.",
             f"Elapsed execution: {elapsed / 3600:.3f} hours." if elapsed is not None else 'Elapsed execution unavailable.', '',
             f"Frame stacks: {cfg['conditions']['frame_stacks']}. Training seeds: {cfg['training']['seeds']}.",
             f"Held-out evaluation seeds: {cfg['evaluation']['seeds']}.",
             f"Budget: {cfg['training']['total_steps']:,} transitions per run; fixed configuration: `../experiment_config.toml`.", '',
             '| Frames | Planned runs | Successful runs | Failed runs | Eval samples | Mean | Median | SD | Min | Max |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in comparisons:
        keys = ('frame_stack', 'planned_training_runs', 'successful_runs', 'failed_runs', 'evaluation_samples', 'mean', 'median', 'std', 'minimum', 'maximum')
        cells = ['—' if row[k] is None else f'{row[k]:.6g}' for k in keys]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'Returns use the existing reward function. SD is sample SD across final evaluation episodes; these samples are clustered within training runs. Per-training-seed means are retained in `../aggregated/evaluation_seed_summary.csv`.', '',
              'Observed range comparisons (range overlap alone does not establish distributional equivalence):', '']
    for item in observations:
        left, right = item['frame_stacks']
        lines.append(f"- {left} and {right} frames: observed return ranges {'overlap' if item['observed_return_ranges_overlap'] else 'do not overlap'}; mean difference ({right} minus {left}) = {item['mean_difference_second_minus_first']:.6g}.")
    lines += ['', 'Artifacts:', ''] + [f'- {key}: `{value}`' for key, value in result['paths'].items()]
    lines += ['', 'Technical/execution notes: `execution_notes.md`; preflight record: `preflight.json`; failures, if any: `../failures/`.',
              '', 'No configuration is ranked or selected. No further experiments are launched by this report.', '']
    (root / 'analysis/execution_report.md').write_text('\n'.join(lines))
    if result['completed_runs'] == result['planned_runs']:
        from test.verify_pilot_outputs import verify
        verify(root)
    write_json(root / 'analysis/finalization_status.json', {'status': 'completed', 'timestamp': now(), 'execution_complete': True})
    print(root / 'analysis/execution_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.wait:
        while True:
            manifest = json.loads((root / 'manifest.json').read_text())
            if all(r['status'] in ('completed', 'failed') for r in manifest['runs']):
                # Launcher regenerates its own outputs while holding this lock.
                import fcntl
                with (root / '.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    report(root)
                break
            time.sleep(30)
    else:
        report(root)
