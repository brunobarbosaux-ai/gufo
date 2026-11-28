#!/usr/bin/env python3
"""Write the short-context benchmark configs of one model for the nightly.

Usage: short_config.py BENCH_JSON DESTINATION SPECULATIVE_MODE

DESTINATION.json keeps every table of BENCH_JSON with depths up to 4096 and up
to 4 users. DESTINATION-arhash.json holds the one-user AR variant of the
speculative multi-user table, whose C1 outputs that table checks against.
"""

import json
import sys

MAX_DEPTH = 4096
MAX_USERS = 4


def main(args):
    if len(args) != 3:
        sys.exit(__doc__)
    source, destination, spec = args
    config = json.load(open(source))
    for table in config['tables'].values():
        if 'depths' in table:
            table['depths'] = [depth for depth in table['depths'] if depth <= MAX_DEPTH]
        if 'concurrency' in table:
            table['concurrency'] = [users for users in table['concurrency'] if users <= MAX_USERS]
    with open(destination + '.json', 'w') as file:
        json.dump(config, file, indent=1)
    table = dict(config['tables'][f'multi-{spec}'], modes=['ar'], concurrency=[1],
                 cache_prompt=False, prefill_first=False)
    with open(destination + '-arhash.json', 'w') as file:
        json.dump(dict(config, tables={f'multi-{spec}': table}), file, indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
