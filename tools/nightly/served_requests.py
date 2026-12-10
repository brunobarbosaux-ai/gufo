#!/usr/bin/env python3
"""Greedy requests against a running `gufo serve`, one at a time.

Six short prompts measure decode speed per kind of text; two long prompts
(about 2K and 8K tokens) measure prefill. Every answer is saved, so two
binaries, or speculative and plain decoding, can be compared byte for byte.

Usage: served_requests.py --port PORT --out FILE [--model NAME] [--max-tokens N]
"""
import argparse
import json
import math
import time
import urllib.request

SHORT = [
    ('code', 'Write a Python function that parses an ISO 8601 date string, with comments.'),
    ('prose', 'Summarise the causes of the French Revolution.'),
    ('explain', 'Explain in detail how a CPU cache works.'),
    ('json', 'Return a JSON array of 12 objects describing European capitals: name, country, population, founded.'),
    ('french', "Explique en détail le fonctionnement d'un moteur diesel."),
    ('shell', 'Write a bash script that backs up /etc to a dated tar.gz, keeps the last 7 backups, and logs to syslog.'),
]


def long_prompt(rows):
    lines = '\n'.join(f'row {i}: sensor-{i % 37} reading {(i * 7919) % 1000} at minute {i}' for i in range(rows))
    return (f'Here is a log:\n{lines}\n\nWhich sensor appears most often, and what is the reading '
            f'on row {rows // 2}? Answer briefly.')


LONG = [('long2k', long_prompt(170)), ('long8k', long_prompt(700))]


def ask(url, model, prompt, max_tokens):
    body = json.dumps({
        'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_tokens,
        'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
    }).encode()
    request = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
    start = time.time()
    with urllib.request.urlopen(request, timeout=1800) as response:
        data = json.load(response)
    timings = data.get('timings', {})
    return {
        'content': data['choices'][0]['message'].get('content') or '',
        'prompt_tokens': data['usage']['prompt_tokens'],
        'completion_tokens': data['usage']['completion_tokens'],
        'tg': timings.get('predicted_per_second'),
        'pp': timings.get('prompt_per_second'),
        'wall_s': round(time.time() - start, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', default='t')
    parser.add_argument('--max-tokens', type=int, default=300)
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}/v1/chat/completions'
    ask(url, args.model, 'Say hello in one sentence.', 20)  # warm-up, not recorded
    results = {kind: ask(url, args.model, prompt, args.max_tokens) for kind, prompt in SHORT}
    results.update({kind: ask(url, args.model, prompt, 64) for kind, prompt in LONG})
    with open(args.out, 'w') as handle:
        json.dump({'results': results}, handle, indent=1, ensure_ascii=False)
    decode = math.exp(sum(math.log(results[kind]['tg']) for kind, _ in SHORT) / len(SHORT))
    print(f'decode geomean {decode:.1f} tok/s, prefill '
          + ', '.join(f"{kind} {results[kind]['pp']:.0f} tok/s" for kind, _ in LONG), flush=True)


if __name__ == '__main__':
    main()
