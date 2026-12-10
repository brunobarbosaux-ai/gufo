#!/usr/bin/env python3
"""Verdict and report of the nightly gfx1150 row (gfx1150.sh).

Reads the runs in DIR: greedy-<label>.json (served_requests.py) and
serve-<label>.log for each label, plus greedy-<label>-again.json when a
speed check was repeated (the better value counts). Writes report.md and
result.json, or with --speed-check only tells whether the speed row should
be measured again (exit 3).

Labels: qwen4-mtp-{base,head}, qwen4-ar-head, q35-dflash2-{base,head}.
"""
import argparse
import json
import math
import re
from pathlib import Path

SHORT = ['code', 'prose', 'explain', 'json', 'french', 'shell']
SPEED_TOLERANCE = 0.08     # speculative decoding moves this much between runs
MEMORY_TOLERANCE_MIB = 512
SAME_ANSWERS = [
    ('qwen4-mtp-base', 'qwen4-mtp-head', 'Qwen4 35B-A3B, MTP: staging vs main'),
    ('qwen4-ar-head', 'qwen4-mtp-head', 'Qwen4 35B-A3B, staging: MTP vs plain decoding'),
    ('q35-dflash2-base', 'q35-dflash2-head', 'Qwen3.6 35B-A3B, DFlash2: staging vs main'),
]
LOADS = [('qwen4-mtp', 'Qwen4 35B-A3B UD-Q4_K_XL, MTP'), ('q35-dflash2', 'Qwen3.6 35B-A3B UD-Q4_K_XL, DFlash2')]


def runs(directory, label):
    """Every measurement of label: the first run, then the repeat if any."""
    found = []
    for name in (f'greedy-{label}.json', f'greedy-{label}-again.json'):
        path = directory / name
        if path.exists():
            found.append(json.loads(path.read_text())['results'])
    return found


def speed(results):
    decode = math.exp(sum(math.log(results[kind]['tg']) for kind in SHORT) / len(SHORT))
    return decode, results['long8k']['pp']


def best_speed(directory, label):
    measured = [speed(r) for r in runs(directory, label)]
    if not measured:
        return None
    return max(m[0] for m in measured), max(m[1] for m in measured)


def gpu_mib(directory, label):
    path = directory / f'serve-{label}.log'
    if not path.exists():
        return None
    values = re.findall(r'gpu_device_used_mib=(\d+)', path.read_text(errors='replace'))
    return int(values[-1]) if values else None


def speed_regressions(directory):
    base, head = best_speed(directory, 'qwen4-mtp-base'), best_speed(directory, 'qwen4-mtp-head')
    if not base or not head:
        return []
    names = ('decode', 'prefill at 8K')
    return [name for name, b, h in zip(names, base, head) if h < b * (1 - SPEED_TOLERANCE)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', required=True, type=Path)
    parser.add_argument('--speed-check', action='store_true')
    parser.add_argument('--sha', default='')
    parser.add_argument('--base-revision', default='')
    args = parser.parse_args()
    directory = args.dir

    if args.speed_check:
        return 3 if speed_regressions(directory) else 0

    failures = []
    lines = ['## Nightly Strix Point run (gfx1150)', '',
             f'Commit `{args.sha}` on Hermes (Radeon 890M, gfx1150), built natively for gfx1150. '
             f'Baseline: `main` at `{args.base_revision[:8]}`, built the same way. '
             'One session, 64K context, greedy requests.', '']

    lines += ['| Load | GPU memory, main → staging | Result |', '| --- | --- | --- |']
    for prefix, name in LOADS:
        base, head = gpu_mib(directory, f'{prefix}-base'), gpu_mib(directory, f'{prefix}-head')
        if head is None:
            failures.append(f'{name} did not load')
            lines.append(f'| {name} | {base or "?"} → did not load | ❌ |')
            continue
        grew = base is not None and head > base + MEMORY_TOLERANCE_MIB
        if grew:
            failures.append(f'{name} memory')
        shown = f'{base} → {head} MiB' if base is not None else f'{head} MiB'
        lines.append(f'| {name} | {shown} | {"❌" if grew else "✅"} |')
    lines.append('')

    lines += ['| Same answers (8 prompts) | Identical | Result |', '| --- | --- | --- |']
    for left, right, name in SAME_ANSWERS:
        a, b = runs(directory, left), runs(directory, right)
        if not a or not b:
            failures.append(f'{name}: missing run')
            lines.append(f'| {name} | missing run | ❌ |')
            continue
        a, b = a[0], b[0]
        differ = [kind for kind in a if a[kind]['content'] != b.get(kind, {}).get('content')]
        if differ:
            failures.append(f'{name}: answers differ')
        lines.append(f'| {name} | {len(a) - len(differ)}/{len(a)}'
                     + (f' (differ: {", ".join(differ)})' if differ else '') + f' | {"❌" if differ else "✅"} |')
    lines.append('')

    base, head = best_speed(directory, 'qwen4-mtp-base'), best_speed(directory, 'qwen4-mtp-head')
    lines += ['| Speed, Qwen4 35B-A3B with MTP | main | staging | Result |', '| --- | --- | --- | --- |']
    if base and head:
        regressed = speed_regressions(directory)
        for name, b, h in zip(('decode (tok/s, geomean of 6 prompts)', 'prefill at 8K (tok/s)'), base, head):
            bad = any(name.startswith(r.split()[0]) for r in regressed)
            lines.append(f'| {name} | {b:.1f} | {h:.1f} ({(h / b - 1) * 100:+.1f}%) | {"❌" if bad else "✅"} |')
        if regressed:
            failures.append('Qwen4 speed: ' + ', '.join(regressed))
        if (directory / 'greedy-qwen4-mtp-head-again.json').exists():
            lines += ['', f'Measured twice after a first drop past {SPEED_TOLERANCE:.0%}; the better value counts.']
    else:
        failures.append('Qwen4 speed: missing run')
        lines.append('| missing run | | | ❌ |')
    lines.append('')

    errors = sorted(p.name for p in directory.glob('serve-*.log')
                    if re.search(r'HSA_STATUS_ERROR|INVALID_DISPATCH', p.read_text(errors='replace')))
    if errors:
        failures.append('HSA dispatch errors')
        lines += [f'HSA dispatch errors in: {", ".join(errors)}.', '']

    state = 'failure' if failures else 'success'
    description = ('Failed: ' + ', '.join(failures)) if failures else 'gfx1150: loads, same answers as main, speed within 8%'
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    (directory / 'result.json').write_text(json.dumps(
        {'state': state, 'description': description[:140], 'sha': args.sha}, indent=1) + '\n')
    print(f'{state}: {description}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
