#!/usr/bin/env python3
"""Render a release's distribution section (Markdown) from distribution.json.

Two tables: the declared extension set with its certification status, and one
row per tested model and quant with memory and speed. The largest context that
fits a memory tier is

    base     = load_gib - kv_bytes_per_token * load_context
    headroom = peak_gib - (base + kv_bytes_per_token * peak_context) + margin
    max      = (tier budget - headroom - base) / kv_bytes_per_token

rounded down to 1K tokens and capped at the model's native context. base is
what the model holds with no KV: weights, recurrent state, buffers. headroom
is the working memory a request needs beyond that: the nightly measures the
peak while serving a 32K-token request, and the margin covers what one
measurement misses. An entry without a peak uses the fixed headroom instead.
The tier budgets, the margin and the fixed headroom come from config.json and
are copied into distribution.json, so the section renders from that file
alone.

Usage: table.py distribution.json [--out section.md]
"""
import argparse
import json
import sys
from pathlib import Path

GIB = 1 << 30
DOC = 'https://github.com/slimsami/strycast/blob/main/docs/internal/strycast-distribution.md'
# The architecture a tier's budget describes when config.json doesn't say.
TIER_ARCH = 'gfx1151'


def headroom(entry, headroom_gib, margin_gib):
    """GiB a request needs beyond weights and KV: measured when the entry has a peak."""
    kv, load, peak = entry.get('kv_bytes_per_token'), entry.get('load_gib'), entry.get('peak_gib')
    if peak is None or kv is None or load is None:
        return headroom_gib
    held = load * GIB + kv * (entry.get('peak_context', 0) - entry.get('load_context', 0))
    return max(0.0, (peak * GIB - held) / GIB) + margin_gib


def max_context(entry, budget_gib, headroom_gib, margin_gib=None):
    """Largest context in tokens for one session in the budget, or 0 when the model doesn't fit.

    Without margin_gib, headroom_gib is used as is; with it, a measured peak replaces it."""
    kv = entry.get('kv_bytes_per_token')
    load = entry.get('load_gib')
    if not kv or load is None:
        return None
    if margin_gib is not None:
        headroom_gib = headroom(entry, headroom_gib, margin_gib)
    base = load * GIB - kv * entry.get('load_context', 0)
    room = budget_gib * GIB - headroom_gib * GIB - base
    if room <= 0:
        return 0
    tokens = int(room // kv) // 1024 * 1024
    native = entry.get('native_context')
    return min(tokens, native) if native else tokens


def context_cell(tokens, native):
    if tokens is None:
        return '–'
    if tokens == 0:
        return "doesn't fit"
    text = f'{tokens // 1024}K'
    return f'{text} (native)' if native and tokens >= native else text


def number(value, digits=0):
    return '–' if value is None else f'{value:.{digits}f}'


def speed_cell(entry, key):
    """'value at depth 0 / value at 32K' for one speed field."""
    rows = {row.get('depth'): row for row in entry.get('speed', [])}
    values = [rows.get(depth, {}).get(key) for depth in (0, 32768)]
    if all(value is None for value in values):
        return '–'
    digits = 0 if key == 'pp' else 1
    return ' / '.join(number(value, digits) for value in values)


def gates_cell(entry):
    gates = entry.get('gates') or {}
    if not gates:
        return 'smoke only' if entry.get('smoke') else '–'
    return ' '.join(f"{name} {'✓' if verdict == 'pass' else '✗'}" for name, verdict in sorted(gates.items()))


def status_cell(entry):
    if entry.get('status') == 'passed':
        return 'passed'
    return f"failed: {entry.get('reason') or 'see the nightly report'}"


def model_label(entry):
    label = f"{entry['model']} {entry['quant']}"
    if entry.get('variant'):
        label += f", {entry['variant']}"
    if entry.get('extension'):
        label += f" (`{entry['extension']}`)"
    if entry.get('arch', 'gfx1151') != 'gfx1151':
        label += f" on {entry['arch']}"
    return label


def tier_header(tier):
    return f"Max ctx @ {tier['name']}" + ('' if tier.get('confirmed') else '*')


def extension_rows(lock):
    lines = ['| Extension | Version | Path | Digest | Gufo tag compatible | Status |',
             '|---|---|---|---|---|---|']
    for ext in lock['extensions']:
        status = ext['status']
        if ext.get('reason'):
            status += f": {ext['reason']}"
        elif ext.get('checks'):
            status += f" ({', '.join(ext['checks'])})"
        lines.append(f"| `{ext['id']}` | {ext['version']} | {ext['path']} | `{ext['digest'][:19]}…` "
                     f"| {'yes' if ext['compatible_with_gufo_tag'] else 'no'} | {status} |")
    return lines


def join_and(items):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def model_rows(lock):
    tiers = lock['tiers']
    header = (['Model / quant', 'Path', 'File GiB', 'Load GiB', 'KV KiB/token']
              + [tier_header(tier) for tier in tiers]
              + ['pp 0/32K', 'tg AR 0/32K', 'tg draft 0/32K', 'Gates', 'Status'])
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    order = lambda e: (e['path'], e['model'], e['quant'], e.get('variant', ''),  # noqa: E731
                       e.get('arch', TIER_ARCH) != TIER_ARCH, e.get('arch', ''))
    for entry in sorted(lock['models'], key=order):
        kv = entry.get('kv_bytes_per_token')
        contexts = [context_cell(max_context(entry, tier['budget_gib'], lock['headroom_gib'],
                                             lock.get('margin_gib')),
                                 entry.get('native_context'))
                    if entry.get('arch', TIER_ARCH) == tier.get('arch', TIER_ARCH) else '–'
                    for tier in tiers]
        draft = speed_cell(entry, 'tg_draft')
        if draft != '–' and entry.get('draft'):
            draft += f" ({entry['draft']})"
        cells = ([model_label(entry), entry['path'], number(entry.get('file_gib'), 1),
                  number(entry.get('load_gib'), 1), number(kv / 1024 if kv else None, 0)]
                 + contexts
                 + [speed_cell(entry, 'pp'), speed_cell(entry, 'tg_ar'), draft,
                    gates_cell(entry), status_cell(entry)])
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def render(lock, doc=DOC):
    gufo, patch = lock['gufo'], lock['strycast']['patch']
    out = [
        '## Distribution',
        '',
        f"Declared set for {lock['release']} ([what this means]({doc})), also attached as "
        '`distribution.json`.',
        '',
        f"- **Path A, the Strycast build:** Gufo {gufo['tag']} (`{gufo['commit'][:8]}`) plus "
        f"{patch['commits']} Strycast commits ({len(patch['prs'])} PRs). Engine code: "
        f"{patch['code']['files_changed']} files, +{patch['code']['insertions']} −{patch['code']['deletions']} "
        f"in `src/` and `include/` without tests or data ({patch['files_changed']} files, "
        f"+{patch['insertions']} −{patch['deletions']} with them). Toolchain: {lock['toolchain']}. "
        f"Bundle: {', '.join(lock['architectures']['bundle'])}; source build also "
        f"{', '.join(a for a in lock['architectures']['source_build'] if a not in lock['architectures']['bundle'])}.",
        f"- **Path B, stock Gufo {gufo['tag']} plus extensions** (extension API {gufo['extension_api']}):",
        '',
        *extension_rows(lock),
        '',
    ]
    nightly = lock.get('nightly')
    if lock['models']:
        out += ['### Per-quant table', '']
        runs = lock.get('nightly_runs') or ([nightly] if nightly else [])
        if runs:
            out += ['Measured by the nightly run' + ('s ' if len(runs) > 1 else ' ')
                    + join_and([f"`{run['run']}` on {run['host']}"
                                + (f" ({run['arch']})" if len(runs) > 1 and run.get('arch') else '')
                                for run in runs]) + '.', '']
        out += model_rows(lock)
        out += ['', f"One session, with the draft model loaded where the row has one. Max context = largest context "
                    "whose KV fits the tier's GPU memory budget "
                    "after the model's own memory and the working memory measured at the 32K-token request "
                    f"plus {lock.get('margin_gib', 0)} GiB ({lock['headroom_gib']} GiB in all where no peak was "
                    'measured); '
                    'speeds in tokens/s at depth 0 and 32K.']
        other = sorted({entry.get('arch', TIER_ARCH) for entry in lock['models']}
                       - {tier.get('arch', TIER_ARCH) for tier in lock['tiers']})
        if other:
            out.append(f"Rows on {', '.join(other)} show the memory measured on that host; the memory tiers are "
                       f"{TIER_ARCH} (Strix Halo) budgets, so their max-context cells are left empty.")
        for tier in lock['tiers']:
            if not tier.get('confirmed'):
                out.append(f"\\* {tier['name']} budget of {tier['budget_gib']} GiB is {tier['note']}.")
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('lock')
    parser.add_argument('--out')
    parser.add_argument('--doc-url', default=DOC, help='link to docs/internal/strycast-distribution.md')
    args = parser.parse_args(argv)
    text = render(json.loads(Path(args.lock).read_text()), args.doc_url)
    if args.out:
        Path(args.out).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
