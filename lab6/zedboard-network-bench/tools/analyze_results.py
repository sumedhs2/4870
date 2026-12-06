#!/usr/bin/env python3
"""Turn ZedBoard UART logs into report-ready CSV, Markdown and optional plots.

Usage: python tools/analyze_results.py uart_log.txt
Only RESULT/RESULT_FULL rows are considered measurement data. Host smoke tests
must not be used as ZedBoard results.
"""
import argparse
import csv
from pathlib import Path


def parse(path):
    groups = {'RESULT': [], 'RESULT_FULL': []}
    for lineno, raw in enumerate(path.read_text(errors='replace').splitlines(), 1):
        marker = raw.find('RESULT,')
        full_marker = raw.find('RESULT_FULL,')
        if full_marker >= 0:
            row = raw[full_marker:].strip().split(',')
            kind = 'RESULT_FULL'
        elif marker >= 0:
            row = raw[marker:].strip().split(',')
            kind = 'RESULT'
        else:
            continue
        if len(row) != 8:
            print(f'Ignored incomplete measurement at line {lineno}: {raw[:80]}')
            continue
        try:
            groups[kind].append({
                'mode': row[1], 'tile': int(row[2]), 'runs': int(row[3]),
                'mean_us': int(row[4]), 'min_us': int(row[5]),
                'error_naive_micro': int(row[6]), 'error_saved_micro': int(row[7]),
            })
        except ValueError:
            print(f'Ignored unparseable measurement at line {lineno}')
    return groups


def fmt(x):
    return f'{x:.3f}'


def write_group(outdir, name, rows):
    if not rows:
        return
    baseline = next((r for r in rows if r['mode'] == 'naive'), None)
    reordered = next((r for r in rows if r['mode'] == 'reordered'), None)
    for r in rows:
        r['mean_ms'] = r['mean_us'] / 1000.0
        r['min_ms'] = r['min_us'] / 1000.0
        r['speedup_vs_naive'] = (baseline['mean_us'] / r['mean_us']) if baseline and r['mean_us'] else None
        r['speedup_vs_reordered'] = (reordered['mean_us'] / r['mean_us']) if reordered and r['mean_us'] else None
    p = outdir / (name + '_measurements.csv')
    with p.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = [f'## {"Full-network" if name == "full_network" else "Conv2 layer"} on ZedBoard',
          '', '| Mode | Tile | Runs | Mean (ms) | Min (ms) | Speedup vs naive | Error vs naive (x1e-6) |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        s = f"{r['speedup_vs_naive']:.2f}x" if r['speedup_vs_naive'] is not None else '—'
        md.append(f"| {r['mode']} | {r['tile'] or '—'} | {r['runs']} | {fmt(r['mean_ms'])} | {fmt(r['min_ms'])} | {s} | {r['error_naive_micro']} |")
    md.extend(['', 'Method: one warm-up, then timed repeated inference on image_0.',
               'FP32; same data, processor, build flags, and algorithm for all unaffected layers.',
               'The saved-output error is a separate validation against the supplied dataset.', ''])
    if any(r['runs'] < 100 for r in rows):
        md.insert(0, '**WARNING: Fewer than 100 measured inferences in at least one row. Not sufficient for Lab 6.**\n')
    (outdir / (name + '_report_table.md')).write_text('\n'.join(md))
    print(f'Wrote {p}')
    print('\n'.join(md))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed; skipping plots (CSV and Markdown are ready).')
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = [r['mode'] if r['mode'] != 'tiled' else f"tile {r['tile']}" for r in rows]
    ax.bar(labels, [r['mean_ms'] for r in rows])
    ax.set_ylabel('Mean latency per inference (ms)')
    ax.set_title(f'{"Full-network" if name == "full_network" else "Conv2 layer"} latency on ZedBoard')
    ax.tick_params(axis='x', labelrotation=30)
    fig.tight_layout()
    fig.savefig(outdir / (name + '_latency.png'), dpi=180)
    plt.close(fig)
    tiled = [r for r in rows if r['mode'] == 'tiled']
    if tiled:
        tiled.sort(key=lambda r: r['tile'])
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot([r['tile'] for r in tiled], [r['mean_ms'] for r in tiled], marker='o')
        ax.set_xticks([2,4,8,16,32])
        ax.set_xlabel('Tile width (output positions)')
        ax.set_ylabel('Mean latency per inference (ms)')
        ax.set_title(f'Tile-size sweep: {name.replace("_", " ")}')
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / (name + '_tile_sweep.png'), dpi=180)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log_file', type=Path)
    ap.add_argument('--output-dir', type=Path, default=Path('report_results'))
    args=ap.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    g=parse(args.log_file)
    if not any(g.values()):
        raise SystemExit('No RESULT or RESULT_FULL records found. Save the UART transcript and retry.')
    write_group(args.output_dir, 'conv2_layer', g['RESULT'])
    write_group(args.output_dir, 'full_network', g['RESULT_FULL'])

if __name__=='__main__':main()
