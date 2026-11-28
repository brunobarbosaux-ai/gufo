#!/usr/bin/env python3
"""Keep only Strycast's nightly models in a Gufo functional plan.

Usage: filter_plan.py PLAN [BASE HEAD]

Gufo's full plan selects every functional model. Athena runs a fixed set:
the models whose weights it holds and whose runtime it can open. Models that
Gufo adds later, and the NPU modes (Athena boots with amd_iommu=off, so the
XDNA driver cannot bind SVA), stay out until they are added here. The plan
lists the others under `disabled`, so the report names each one as not run.
BASE and HEAD are recorded in the plan for the report, as for a pull request.
"""

import json
import sys
from pathlib import Path

NIGHTLY_MODELS = (
    'embedding-gemma2',
    'flash-next-q4',
    'qwen27-q4',
    'qwen3-asr',
    'qwen3-tts-base',
    'qwen3-tts-custom',
    'qwen3-tts-design',
)
REASON = "not in Strycast's nightly selection (tools/nightly/filter_plan.py)"


def kept(row):
    """Whether a plan row (a group or suite entry keyed by profile) stays."""
    return row['profile'].split('/', 1)[0] in NIGHTLY_MODELS


def restrict(plan):
    dropped = [model['id'] for model in plan['models'] if model['id'] not in NIGHTLY_MODELS]
    plan['models'] = [model for model in plan['models'] if model['id'] in NIGHTLY_MODELS]
    for key in ('groups', 'deferred', 'release_only', 'out_of_scope'):
        plan[key] = [row for row in plan.get(key, []) if kept(row)]
    plan['scope'] = [key for key in plan.get('scope', []) if key in NIGHTLY_MODELS]
    shards = []
    for shard in plan.get('shards', []):
        parts = [part for part in shard['parts'] if part['model'] in NIGHTLY_MODELS]
        if parts:
            shards.append(dict(shard, parts=parts))
    plan['shards'] = shards
    # GPU test labels come from the models that remain (DeepSeek V4's ds4).
    plan['ctest_labels'] = sorted({label for model in plan['models']
                                   for label in model.get('ctest', {}).get('labels', [])})
    plan['disabled'] = [row for row in plan.get('disabled', []) if row['id'] in NIGHTLY_MODELS]
    plan['disabled'] += [{'id': key, 'reason': REASON, 'reasons': []} for key in dropped]
    return plan


def main(args):
    if len(args) not in (1, 3):
        sys.exit(__doc__)
    path = Path(args[0])
    plan = restrict(json.loads(path.read_text()))
    if len(args) == 3:
        plan.update(base=args[1], head=args[2])
    path.write_text(json.dumps(plan, indent=2) + '\n')
    missing = sorted(set(NIGHTLY_MODELS) - {model['id'] for model in plan['models']})
    if missing:
        sys.exit(f"the plan no longer selects {', '.join(missing)}")


if __name__ == '__main__':
    main(sys.argv[1:])
