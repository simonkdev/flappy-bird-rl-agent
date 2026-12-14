"""Dependency-free SVG plots; all plotted values are also exported as CSV."""
from html import escape
from pathlib import Path

COLORS = ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#806000', '#555555']


def plot(root, cfg, curves, summaries, evaluations, seeds):
    directory = Path(root) / 'plots'
    directory.mkdir(exist_ok=True)
    width, height = cfg['plotting']['width'], cfg['plotting']['height']
    stacks = cfg['conditions']['frame_stacks']
    colors = {s: COLORS[i % len(COLORS)] for i, s in enumerate(stacks)}

    def canvas(title, xlabel, values, xmax):
        lo, hi = min([0] + values), max([0] + values)
        span = hi - lo or 1
        lo, hi = lo - .08 * span, hi + .08 * span
        x = lambda v: 85 + v / max(1, xmax) * (width - 130)
        y = lambda v: height - 95 - (v - lo) / (hi - lo) * (height - 175)
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 '<g font-family="sans-serif" font-size="12" fill="#222">',
                 f'<text x="{width/2}" y="25" text-anchor="middle" font-size="18">{escape(title)}</text>',
                 f'<text x="{width/2}" y="{height-12}" text-anchor="middle">{xlabel}</text>',
                 f'<text transform="translate(18,{height/2}) rotate(-90)" text-anchor="middle">Episode return (reward units)</text>']
        for i in range(6):
            value = lo + i * (hi - lo) / 5
            parts.append(f'<path d="M85 {y(value)} H{width-45}" stroke="#ddd"/>')
            parts.append(f'<text x="78" y="{y(value)+4}" text-anchor="end">{value:.3g}</text>')
        for i, stack in enumerate(stacks):
            parts.append(f'<text x="{85+i*(width-130)/len(stacks)}" y="49" fill="{colors[stack]}">stack={stack}</text>')
        return parts, x, y

    values = [r['mean'] for r in curves] + [r['mean'] + sign*r['std'] for r in summaries for sign in (-1, 1)]
    parts, x, y = canvas('Training returns: individual seeds and condition mean ± SD',
                         'Training environment transitions', values, cfg['training']['total_steps'])
    for i in range(6):
        step = cfg['training']['total_steps'] * i / 5
        parts.append(f'<text x="{x(step)}" y="{height-72}" text-anchor="middle">{step:g}</text>')
    def line(rows, color, opacity, thickness):
        if not rows:
            return
        points = ' '.join(f"{x(r['step'])},{y(r['mean'])}" for r in rows)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" opacity="{opacity}" stroke-width="{thickness}"/>')
        for r in rows:
            parts.append(f'<circle cx="{x(r["step"])}" cy="{y(r["mean"])}" r="2" fill="{color}" opacity="{opacity}"/>')
    for stack in stacks:
        for seed in cfg['training']['seeds']:
            line([r for r in curves if r['frame_stack'] == stack and r['seed'] == seed], colors[stack], .4, 1)
        rows = [r for r in summaries if r['frame_stack'] == stack]
        for r in rows:
            parts.append(f'<path d="M{x(r["step"])} {y(r["mean"]-r["std"])} V{y(r["mean"]+r["std"])}" stroke="{colors[stack]}" opacity=".4" stroke-width="5"/>')
        line(rows, colors[stack], 1, 2.5)
    parts.append(f'<text x="85" y="{height-48}">Thin: individual runs (including partial). Thick: equal-run mean. Whiskers: across-run SD.</text>')
    parts.append(f'<text x="85" y="{height-31}">Each point averages completed episodes in one rollout; empty bins omitted. SD is not a confidence interval.</text></g></svg>')
    (directory / 'training_returns.svg').write_text('\n'.join(parts))

    parts, x, y = canvas('Final held-out evaluation returns: episodes and training-seed means',
                         'Observation history (frames)', [r['return'] for r in evaluations], len(stacks)+1)
    for index, stack in enumerate(stacks, 1):
        rows = [r for r in evaluations if r['frame_stack'] == stack]
        parts.append(f'<text x="{x(index)}" y="{height-72}" text-anchor="middle">{stack}</text>')
        for i, row in enumerate(rows):
            # Deterministic horizontal jitter only; never jitter return values.
            offset = ((i * .61803398875) % 1 - .5) * .45
            parts.append(f'<circle cx="{x(index+offset)}" cy="{y(row["return"])}" r="3" opacity=".4" fill="{colors[stack]}"><title>training seed={row["training_seed"]}; evaluation seed={row["evaluation_seed"]}; return={row["return"]}</title></circle>')
        for i, row in enumerate(r for r in seeds if r['frame_stack'] == stack):
            xx, yy = x(index + (i-(len(cfg['training']['seeds'])-1)/2)*.045), y(row['mean'])
            parts.append(f'<rect x="{xx-4}" y="{yy-4}" width="8" height="8" fill="white" stroke="{colors[stack]}"><title>training seed={row["training_seed"]}; mean={row["mean"]}</title></rect>')
    parts.append(f'<text x="85" y="{height-45}">Dots: episode returns. Squares: independent training-seed means. Horizontal jitter separates overlaps.</text>')
    parts.append(f'<text x="85" y="{height-28}">Completed runs only. Repeated episodes within a training run are not independent training replicates.</text></g></svg>')
    (directory / 'evaluation_distribution.svg').write_text('\n'.join(parts))
