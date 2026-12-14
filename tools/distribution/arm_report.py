#!/usr/bin/env python3
"""The nightly report's section for the distribution arm, from distribution-results.json.

Informational: the arm never fails the night. Without the file it prints a
note pointing at the arm's log.

Usage: arm_report.py distribution-results.json [ASSET_NAME]

ASSET_NAME is the name the launcher attaches the file under on the nightly
pre-release (default distribution-results.json).
"""
import json
from pathlib import Path
import sys


def number(value, digits=1):
    return '–' if value is None else f'{value:.{digits}f}'


def render(results, asset='distribution-results.json'):
    entries = results.get('entries', [])
    passed = sum(entry.get('status') == 'passed' for entry in entries)
    lines = ['### Distribution arm', '',
             f'{passed} of {len(entries)} entries passed; informational, it does not decide the night. '
             f'Attached to the nightly pre-release as `{asset}`.', '',
             '| Entry | Load GiB | KV KiB/token | Peak GiB | Smoke | Draft == AR | Gates | Status |',
             '|---|---|---|---|---|---|---|---|']
    for entry in entries:
        label = f"{entry['path']}: {entry['model']} {entry['quant']}"
        if entry.get('variant'):
            label += f", {entry['variant']}"
        if entry.get('extension'):
            label += f" (`{entry['extension']}` {entry.get('version', '')})".replace(' )', ')')
        kv = entry.get('kv_bytes_per_token')
        smoke = entry.get('smoke')
        smoke_cell = f"{smoke['passed']}/{smoke['total']}" if smoke else '–'
        draft = {True: 'yes', False: 'no', None: '–'}[entry.get('draft_matches_ar')]
        gates = ' '.join(f"{gate} {verdict}" for gate, verdict in sorted((entry.get('gates') or {}).items())) or '–'
        status = entry.get('status', 'failed')
        if entry.get('reason'):
            status += f": {entry['reason']}"
        lines.append(f"| {label} | {number(entry.get('load_gib'))} | {number(kv / 1024 if kv else None)} "
                     f"| {number(entry.get('peak_gib'))} | {smoke_cell} "
                     f"| {draft} | {gates} | {status.replace('|', '/')} |")
    return '\n'.join(lines) + '\n'


def main():
    path = Path(sys.argv[1])
    if not path.exists():
        print('### Distribution arm\n\nThe arm wrote no results; see `logs/distribution.log`.\n')
        return 0
    asset = sys.argv[2] if len(sys.argv) > 2 else 'distribution-results.json'
    print(render(json.loads(path.read_text()), asset))
    return 0


if __name__ == '__main__':
    sys.exit(main())
