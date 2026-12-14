#!/usr/bin/env python3
"""Nightly distribution arm: measure what a release declares, write distribution-results.json.

Run by tools/nightly/run.sh after the benchmarks, inside the nightly GPU
window. For every entry of arm.json it serves one model on one session and
records, in the schema tools/distribution/README.md describes:

- load memory at two contexts, hence KV bytes per token, and the peak memory
  while serving a 32K-token request (the transient working memory that
  table.py adds on top of weights and KV), with the entry's draft model
  loaded when it has one;
- a greedy known-answer smoke set;
- whether greedy output with the draft (MTP or DFlash2) equals plain decoding;
- the G4/G5 gates against a captured llama.cpp arm, when the host has one;
- one speed row at depth 0 and one at 32K.

Path A entries run on the Strycast bundle under test. Path B entries run on
stock Gufo at the release's tag (built once per tag by stock-gufo.sh) with the
declared extension installed from the registry, which checks the reviewed
digest before building it.

Nothing here fails the night: every problem is recorded on the entries it
affects, with its reason, and the arm exits 0 once it has written the file.

Entries run on the architectures their `archs` list names (default gfx1151).
The Strix Halo nightly runs the gfx1151 entries; the Strix Point row
(tools/nightly/gfx1150.sh) runs the gfx1150 ones with --arch gfx1150 and its
native build.

Usage: arm.py --strycast-gufo BIN --gufo-tag TAG --stock-prefix DIR --out FILE
              [--arch gfx1151|gfx1150] [--deadline-at EPOCH] [--only PATTERN] ...
"""
import argparse
import fnmatch
import glob
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
SCHEMA = 'strycast-distribution-results/1'
GIB = 1 << 30
SERVED_NAME = 'dist'
# Minutes an entry may take at most; the arm stops starting entries when the
# deadline is closer than this.
ENTRY_BUDGET_S = 15 * 60

# Greedy known answers: short, unambiguous, checked as a case-insensitive
# substring of the answer. One miss is tolerated (a coarse quant can misspell),
# two fail the entry.
SMOKE = [
    ('arithmetic', 'What is 17 multiplied by 23? Reply with the number only.', '391'),
    ('capital', 'What is the capital city of Australia? Reply with one word.', 'canberra'),
    ('reverse', "Write the word 'banana' backwards. Reply with the reversed word only.", 'ananab'),
    ('planet', 'Which planet of the solar system is called the Red Planet? Reply with one word.', 'mars'),
    ('python', 'What does this Python code print? print(sorted([3, 1, 2])[::-1]) Reply with the output only.',
     '[3, 2, 1]'),
    ('french', "Translate 'thank you very much' into French. Reply with the translation only.", 'merci'),
]
SMOKE_TOLERATED_MISSES = 1
SPEED_TOKENS = 128
DEFAULT_ARCH = 'gfx1151'


# ---------------------------------------------------------------- GGUF metadata

GGUF_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def gguf_metadata(path, wanted):
    """The wanted metadata keys of a GGUF file (only scalar and string values)."""
    found = {}
    with open(path, 'rb') as handle:
        def read(fmt):
            size = struct.calcsize('<' + fmt)
            return struct.unpack('<' + fmt, handle.read(size))[0]

        def string():
            return handle.read(read('Q')).decode('utf-8', 'replace')

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                inner, count = read('I'), read('Q')
                if inner in GGUF_SCALARS:
                    handle.seek(struct.calcsize('<' + GGUF_SCALARS[inner]) * count, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        value(inner)
                return None
            return read(GGUF_SCALARS[kind])

        if handle.read(4) != b'GGUF':
            raise ValueError(f'{path} is not a GGUF file')
        read('I')  # version
        read('Q')  # tensor count
        for _ in range(read('Q')):
            key = string()
            item = value(read('I'))
            if key in wanted or (key.endswith('.context_length') and '*.context_length' in wanted):
                found[key] = item
            if len(found) >= len(wanted):
                break
    return found


def native_context(path):
    meta = gguf_metadata(path, {'general.architecture', '*.context_length'})
    arch = meta.get('general.architecture')
    return meta.get(f'{arch}.context_length') if arch else None


def model_files(path):
    """Every shard of a split GGUF, or the file alone."""
    match = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', path)
    if not match:
        return [path]
    return sorted(glob.glob(f'{match.group(1)}-[0-9][0-9][0-9][0-9][0-9]-of-{match.group(2)}.gguf'))


def file_gib(path):
    return round(sum(os.path.getsize(p) for p in model_files(path)) / GIB, 1)


# ---------------------------------------------------------------- GPU memory

def gpu_used_bytes():
    """VRAM plus GTT in use on the amdgpu device with the largest GTT (Strix Halo's UMA)."""
    best = None
    for device in glob.glob('/sys/class/drm/card*/device'):
        try:
            gtt_total = int(Path(device, 'mem_info_gtt_total').read_text())
            used = int(Path(device, 'mem_info_vram_used').read_text()) + \
                int(Path(device, 'mem_info_gtt_used').read_text())
        except (OSError, ValueError):
            continue
        if best is None or gtt_total > best[0]:
            best = (gtt_total, used)
    if best is None:
        raise RuntimeError('no amdgpu memory counters in /sys/class/drm')
    return best[1]


class PeakSampler:
    """Highest GPU memory use seen, sampled every 250 ms in a thread."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_used_bytes())
            self._stop.wait(0.25)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# ---------------------------------------------------------------- serving

class ServeError(Exception):
    pass


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Server:
    """One `gufo serve` process on one session."""

    def __init__(self, command, env, log_path, load_timeout=900):
        self.port = free_port()
        self.command = [*command[:-1], *self._serve_args(command[-1])]
        self.env = env
        self.log_path = log_path
        self.load_timeout = load_timeout
        self.process = None

    def _serve_args(self, spec):
        args = ['serve', '--host', '127.0.0.1', '--port', str(self.port), '--sessions', '1', 'llm',
                '--model', spec['gguf'], '--context', str(spec['context']),
                '--served-model-name', SERVED_NAME]
        if spec.get('kv'):
            args += ['--kv-cache', spec['kv']]
        # Thinking stays at the model's default: the gates' oracle arms were
        # captured that way. Smoke and speed requests turn it off themselves.
        draft = spec.get('draft')
        if draft:
            args += ['--speculative', draft['mode']]
            if draft.get('path'):
                args += ['--dflash-model' if draft['mode'] == 'dflash2' else '--mtp-model', draft['path']]
            if draft.get('tokens'):
                args += ['--draft-tokens', str(draft['tokens'])]
            if draft.get('policy'):
                args += ['--draft-policy', draft['policy']]
        return args

    def __enter__(self):
        self.log = open(self.log_path, 'w')
        self.log.write(' '.join(self.command) + '\n')
        self.log.flush()
        self.process = subprocess.Popen(self.command, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        deadline = time.time() + self.load_timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise ServeError(f'server exited with {self.process.returncode} while loading ({self.tail()})')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=3) as response:
                    if response.status == 200:
                        return self
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)
        raise ServeError(f'server not ready after {self.load_timeout} s')

    def tail(self):
        try:
            lines = [line.strip() for line in Path(self.log_path).read_text(errors='replace').splitlines()
                     if line.strip()]
        except OSError:
            return 'no log'
        errors = [line for line in lines if re.search(r'error|fail|abort', line, re.IGNORECASE)]
        return (errors or lines or ['no output'])[-1][:200]

    def __exit__(self, *exc):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.log.close()
        time.sleep(3)  # let the driver return the memory before the next measurement

    def ask(self, prompt, max_tokens):
        body = json.dumps({
            'model': SERVED_NAME, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens, 'temperature': 0,
            'chat_template_kwargs': {'enable_thinking': False},
        }).encode()
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/chat/completions', body,
                                         {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                data = json.load(response)
        except (urllib.error.URLError, OSError) as error:
            raise ServeError(f'request failed: {error} ({self.tail()})') from error
        timings = data.get('timings') or {}
        return {
            'content': data['choices'][0]['message'].get('content') or '',
            'prompt_tokens': data.get('usage', {}).get('prompt_tokens'),
            'pp': timings.get('prompt_per_second'),
            'tg': timings.get('predicted_per_second'),
        }

    @property
    def base_url(self):
        return f'http://127.0.0.1:{self.port}/v1'


def settled_used(samples=8):
    """GPU memory in use once it stops moving, sampled over about 2 s."""
    values = []
    for _ in range(samples):
        values.append(gpu_used_bytes())
        time.sleep(0.25)
    return max(values[samples // 2:])


# ---------------------------------------------------------------- checks

def smoke(server):
    answers = {}
    passed = 0
    for name, prompt, expected in SMOKE:
        content = server.ask(prompt, 48)['content']
        answers[name] = content
        if expected.lower() in content.lower():
            passed += 1
    return {'passed': passed, 'total': len(SMOKE)}, answers


def speed_prompt(depth):
    """A prompt of about max(depth, 2048) tokens whose answer runs past SPEED_TOKENS."""
    rows = max(depth, 2048) // 12
    lines = '\n'.join(f'row {i}: sensor-{i % 37} reading {(i * 7919) % 1000} at minute {i}' for i in range(rows))
    return (f'Here is a log:\n{lines}\n\nDescribe in detail, sensor by sensor, how the readings evolve over '
            'the log, then explain what could cause such patterns.')


def speed(server, depths):
    rows, outputs = [], {}
    for depth in depths:
        reply = server.ask(speed_prompt(depth), SPEED_TOKENS)
        rows.append({'depth': depth, 'prompt_tokens': reply['prompt_tokens'],
                     'pp': round(reply['pp'], 1) if reply['pp'] else None,
                     'tg': round(reply['tg'], 2) if reply['tg'] else None})
        outputs[f'speed-{depth}'] = reply['content']
    return rows, outputs


def gates(server, oracle_dir, work):
    """G4 and G5 verdicts against a captured oracle arm; {} without one."""
    if not oracle_dir:
        return {}, None
    files = {name: oracle_dir / f'{name}.json' for name in ('g4-oracle', 'g5-oracle', 'calibration')}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        return {}, f"oracle arm incomplete ({', '.join(missing)})"
    tool = [sys.executable, str(HERE.parent / 'gates' / 'serve_gates.py')]
    verdicts = {}
    steps = {
        'G4': [[*tool, 'g4', '--engine', 'serve', '--base-url', server.base_url, '--model', SERVED_NAME,
                '--prompts-file', str(files['g4-oracle']), '--out', str(work / 'g4-serve.json')],
               [*tool, 'g4-compare', str(files['g4-oracle']), str(work / 'g4-serve.json'),
                '--calibration', str(files['calibration'])]],
        'G5': [[*tool, 'g5', '--engine', 'serve', '--base-url', server.base_url, '--model', SERVED_NAME,
                '--rows', '200', '--out', str(work / 'g5-serve.json')],
               [*tool, 'g5-verdict', str(work / 'g5-serve.json'), str(files['g5-oracle'])]],
    }
    for gate, (capture, verdict) in steps.items():
        with open(work / f'{gate.lower()}.log', 'w') as log:
            if subprocess.call(capture, stdout=log, stderr=subprocess.STDOUT) != 0:
                verdicts[gate] = 'fail'
                continue
            verdicts[gate] = 'pass' if subprocess.call(verdict, stdout=log, stderr=subprocess.STDOUT) == 0 \
                else 'fail'
    return verdicts, None


def decide(entry):
    """status and reason from an entry's measurements."""
    reasons = []
    if entry.get('load_gib') is None:
        reasons.append('did not load')
    result = entry.get('smoke')
    if result and result['total'] - result['passed'] > SMOKE_TOLERATED_MISSES:
        reasons.append(f"smoke {result['passed']}/{result['total']}")
    if entry.get('draft_matches_ar') is False:
        reasons.append(f"{entry.get('draft', 'draft')} output differs from plain decoding")
    failed_gates = sorted(gate for gate, verdict in (entry.get('gates') or {}).items() if verdict != 'pass')
    if failed_gates:
        reasons.append(f"gate {', '.join(failed_gates)} failed")
    return ('failed', '; '.join(reasons)) if reasons else ('passed', None)


# ---------------------------------------------------------------- one entry

def footprint(serve, contexts, with_draft, name, run):
    """Load memory at the two contexts, and the peak while `run(server)` works on the larger one.

    Returns the memory fields and what `run` returned. Both loads and the peak
    use the same configuration, so a draft entry's figures include its drafter.
    """
    small, large = contexts
    idle = settled_used()
    with serve(small, with_draft, f'{name}-small'):
        load_small = settled_used() - idle
    idle = settled_used()
    with PeakSampler() as sampler, serve(large, with_draft, f'{name}-large') as server:
        load_large = settled_used() - idle
        result = run(server)
    memory = {
        'load_gib': round(load_small / GIB, 2),
        'load_context': small,
        'kv_bytes_per_token': max(0, round((load_large - load_small) / (large - small))),
        'peak_gib': round((sampler.peak - idle) / GIB, 2),
        'peak_context': large,
    }
    return memory, result


def measure(spec, command, env, contexts, depths, oracle_dir, work):
    """Every measurement for one entry; raises ServeError when a server cannot load or answer.

    The memory fields describe the entry as declared: with its draft model
    loaded when it has one (`memory_ar` then keeps the plain-decoding figures).
    """
    entry = {}
    gguf, draft = spec['gguf_path'], spec.get('draft_spec')
    entry['file_gib'] = file_gib(gguf)
    entry['native_context'] = native_context(gguf)
    serve = lambda context, with_draft, name: Server(  # noqa: E731
        [*command, {'gguf': gguf, 'context': context, 'kv': spec.get('kv'),
                    'draft': draft if with_draft else None}],
        env, work / f'{name}.log')

    def plain(server):
        checked, answers = smoke(server)
        rows, outputs = speed(server, depths)
        answers.update(outputs)
        verdicts, note = gates(server, oracle_dir, work)
        return checked, answers, rows, verdicts, note

    ar_memory, (entry['smoke'], answers, rows, entry['gates'], gate_note) = footprint(
        serve, contexts, False, 'ar', plain)
    entry['speed'] = [{'depth': row['depth'], 'pp': row['pp'], 'tg_ar': row['tg']} for row in rows]
    (work / 'answers-ar.json').write_text(json.dumps(answers, indent=1, ensure_ascii=False))
    notes = [gate_note] if gate_note else []

    if draft:
        def drafted(server):
            _, draft_answers = smoke(server)
            draft_rows, outputs = speed(server, depths)
            draft_answers.update(outputs)
            return draft_answers, draft_rows

        draft_memory, (draft_answers, draft_rows) = footprint(serve, contexts, True, 'draft', drafted)
        entry.update(draft_memory)
        entry['memory_ar'] = ar_memory
        entry['draft'] = draft['mode']
        (work / 'answers-draft.json').write_text(json.dumps(draft_answers, indent=1, ensure_ascii=False))
        differing = sorted(key for key in answers if answers[key] != draft_answers.get(key))
        entry['draft_matches_ar'] = not differing
        if differing:
            notes.append(f"draft differs from AR on {', '.join(differing)}")
        for row, draft_row in zip(entry['speed'], draft_rows):
            row['tg_draft'] = draft_row['tg']
    else:
        entry.update(ar_memory)
        entry['draft'] = None
        entry['draft_matches_ar'] = None
    if notes:
        entry['notes'] = notes
    return entry


# ---------------------------------------------------------------- extensions

def bare_digest(digest):
    """The registry writes 'sha256:<hex>', the module store the hex alone."""
    return (digest or '').removeprefix('sha256:')


def providers(gufo, env, ext_id):
    """The model providers an extension registers in this Gufo, as (id, available, reason)."""
    output = subprocess.run([*gufo, 'diagnose', '--section', 'extensions', '--json'], env=env,
                            capture_output=True, text=True, timeout=300)
    report = json.loads(output.stdout)
    return [(p['id'], p.get('available'), p.get('reason')) for p in report.get('providers', [])
            if p.get('extension') == ext_id]


def installed_extensions(gufo, env):
    output = subprocess.run([*gufo, 'extension', 'list', '--json'], env=env, capture_output=True, text=True)
    if output.returncode != 0:
        raise RuntimeError(f'gufo extension list failed: {output.stderr.strip()[-200:]}')
    return {item['name']: item for item in json.loads(output.stdout)['extensions']}


def install_error(log_text, code):
    """The first compiler error of a failed install, else its last error line."""
    lines = log_text.splitlines()
    compiler = [line for line in lines if re.search(r'\berror: ', line)]
    if compiler:
        # Drop the long staging path in front of the source file.
        return re.sub(r'^\S*/\.staging/source/', '', compiler[0].strip())
    other = [line for line in lines if re.search(r'error|refus|mismatch|fail', line, re.IGNORECASE)]
    return (other or [f'exit {code}'])[-1].strip()


def install_extension(gufo, env, ext_id, version, digest, log_path):
    """Install ext_id@version from the registry unless that exact release is installed.

    Returns None when installed and matching the registry digest, else the reason.
    A release whose source failed to compile for this Gufo is not built again:
    the reason is kept in the store, which is per Gufo tag."""
    failed = Path(env['GUFO_EXTENSIONS_DIR']) / f'.failed-{ext_id}-{version}'
    if failed.exists():
        return failed.read_text().strip()
    try:
        current = installed_extensions(gufo, env).get(ext_id)
        fresh = (current and current.get('installed') and current.get('version') == version
                 and current.get('sourceKind') == 'registry'
                 and bare_digest(current.get('digest')) == bare_digest(digest)
                 and current.get('status') != 'needs update')
        if not fresh:
            if current and current.get('installed'):
                subprocess.run([*gufo, 'extension', 'remove', ext_id], env=env, capture_output=True)
            with open(log_path, 'w') as log:
                code = subprocess.call([*gufo, 'extension', 'install', f'{ext_id}@{version}', '--yes'],
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            if code != 0:
                text = Path(log_path).read_text(errors='replace')
                if not re.search(r'\berror: ', text):  # a download or setup problem: try again next night
                    return f'install failed: {install_error(text, code)[:200]}'
                reason = f'does not build on this Gufo: {install_error(text, code)[:200]}'
                failed.write_text(reason + '\n')
                return reason
            current = installed_extensions(gufo, env).get(ext_id)
        if not current or bare_digest(current.get('digest')) != bare_digest(digest):
            return f"installed digest {current and current.get('digest')} is not the registry's {digest}"
        if current.get('status') == 'needs update':
            return 'installed module does not match this Gufo build (needs update)'
        # The module must load and register its model providers.
        found = providers(gufo, env, ext_id)
        if not found:
            return 'the installed module registers no model provider'
        unavailable = [f'{name}: {reason}' for name, available, reason in found if not available]
        if unavailable:
            return f"provider unavailable ({'; '.join(unavailable)[:200]})"
        return None
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        return f'install failed: {error}'


# ---------------------------------------------------------------- main

def registry_digest(index, ext_id, version):
    for release in index['extensions'][ext_id]['releases']:
        if release['version'] == version:
            return release['digest']
    raise KeyError(f'{ext_id} {version} is not in the registry')


def load_index(location):
    if re.match(r'https?://', location):
        with urllib.request.urlopen(location, timeout=60) as response:
            return json.load(response)
    return json.loads(Path(location).read_text())


def resolve(spec, environ):
    """The entry with host paths filled in, or the reason it cannot run here."""
    gguf = environ.get(spec['gguf'], '')
    if not gguf or not os.path.exists(gguf):
        return None, f"model file not configured on this host ({spec['gguf']})"
    resolved = dict(spec, gguf_path=gguf)
    if spec.get('draft'):
        draft = dict(spec['draft'])
        if draft.get('model'):
            path = environ.get(draft['model'], '')
            if not path or not os.path.exists(path):
                return None, f"draft model not configured on this host ({draft['model']})"
            draft['path'] = path
        resolved['draft_spec'] = draft
    return resolved, None


def entry_archs(spec):
    """The architectures an entry runs on."""
    return spec.get('archs', [DEFAULT_ARCH])


def entry_name(spec):
    """'PATH model quant', plus the variant when one model and quant has several entries."""
    name = f"{spec['path']} {spec['model']} {spec['quant']}"
    return f"{name} {spec['variant']}" if spec.get('variant') else name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--strycast-gufo', required=True, help="the bundle's bin/gufo (path A)")
    parser.add_argument('--gufo-tag', required=True, help='Gufo tag of the release, for path B')
    parser.add_argument('--stock-prefix', help='stock Gufo install prefix (stock-gufo.sh); path B fails without')
    parser.add_argument('--stock-runner', default='', help='wrapper that runs the stock binary (run-rocm10.sh)')
    parser.add_argument('--extensions-dir', help='module store for path B (default: <stock prefix>/../extensions)')
    parser.add_argument('--oracle-dir', default=os.environ.get('DIST_ORACLE_DIR', ''))
    parser.add_argument('--plan', default=str(HERE / 'arm.json'))
    parser.add_argument('--declared', default=str(HERE / 'extensions.json'))
    parser.add_argument('--config', default=str(HERE / 'config.json'))
    parser.add_argument('--index', help="registry index.json, URL or file (default: config's registry)")
    parser.add_argument('--out', required=True, help='distribution-results.json to write')
    parser.add_argument('--work', help='logs and answers (default: next to --out)')
    parser.add_argument('--commit', default='')
    parser.add_argument('--run', default='')
    parser.add_argument('--deadline-at', type=float, default=0, help='epoch seconds; no entry starts after it')
    parser.add_argument('--only', default='*',
                        help='comma-separated fnmatch patterns on "PATH model quant [variant]", for a manual run')
    parser.add_argument('--stock-build-error', default='', help='why the stock build is missing, for path B')
    parser.add_argument('--arch', default=DEFAULT_ARCH,
                        help="this host's GPU architecture; only entries whose archs name it run")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    declared = {item['id']: item for item in json.loads(Path(args.declared).read_text())['extensions']}
    config = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    work_root = Path(args.work) if args.work else out.parent / 'distribution'
    work_root.mkdir(parents=True, exist_ok=True)
    results = {
        'schema': SCHEMA,
        'nightly': {'run': args.run, 'host': socket.gethostname(), 'commit': args.commit, 'arch': args.arch},
        'gufo': {'tag': args.gufo_tag},
        'entries': [],
    }

    def write():
        out.write_text(json.dumps(results, indent=1) + '\n')

    try:
        index = load_index(args.index or config['registry'])
        index_error = None
    except (OSError, ValueError) as error:
        index, index_error = None, f'registry unreachable: {error}'

    stock_env = dict(os.environ)
    stock = None
    if args.stock_prefix and Path(args.stock_prefix, 'bin', 'gufo').exists():
        prefix = Path(args.stock_prefix)
        stock = [*([args.stock_runner] if args.stock_runner else []), str(prefix / 'bin' / 'gufo')]
        stock_env['GUFO_SDK_DIR'] = str(prefix / 'lib' / 'gufo' / 'sdk')
        stock_env['GUFO_EXTENSIONS_DIR'] = args.extensions_dir or str(prefix.parent / 'extensions')
        Path(stock_env['GUFO_EXTENSIONS_DIR']).mkdir(parents=True, exist_ok=True)
    install_state = {}

    entries = [spec for spec in plan['entries']
               if args.arch in entry_archs(spec)
               and any(fnmatch.fnmatch(entry_name(spec), pattern)
                      for pattern in args.only.split(','))]
    for number, spec in enumerate(entries, 1):
        label = entry_name(spec) + \
            (f" ({spec['extension']})" if spec.get('extension') else '')
        entry = {key: spec[key] for key in ('path', 'model', 'quant', 'variant', 'kv') if key in spec}
        entry['arch'] = args.arch
        if spec.get('extension'):
            entry['extension'] = spec['extension']
        results['entries'].append(entry)
        print(f"== {time.strftime('%H:%M:%S')} [{number}/{len(entries)}] {label}", flush=True)
        if shutil.which('llq'):  # the bench queue's ETA
            subprocess.run(['llq', 'progress', f'{number - 1}/{len(entries)}', f'distribution: {label}'],
                           capture_output=True, check=False)

        def give_up(reason):
            entry.update(status='failed', reason=reason)
            print(f'   failed: {reason}', flush=True)
            write()

        if args.deadline_at and time.time() + ENTRY_BUDGET_S > args.deadline_at:
            give_up('not measured before the nightly deadline')
            continue
        resolved, problem = resolve(spec, os.environ)
        if problem:
            give_up(problem)
            continue
        command, env = [args.strycast_gufo], dict(os.environ)
        if spec['path'] == 'B':
            ext_id = spec['extension']
            item = declared.get(ext_id)
            if not item:
                give_up(f'{ext_id} is not in extensions.json')
                continue
            entry['version'] = item['version']
            if index is None:
                give_up(index_error)
                continue
            try:
                entry['digest'] = registry_digest(index, ext_id, item['version'])
            except KeyError as error:
                give_up(str(error))
                continue
            if stock is None:
                give_up(args.stock_build_error or f'no stock Gufo {args.gufo_tag} build')
                continue
            if ext_id not in install_state:
                print(f'   install {ext_id}@{item["version"]}', flush=True)
                install_state[ext_id] = install_extension(stock, stock_env, ext_id, item['version'],
                                                          entry['digest'], work_root / f'install-{ext_id}.log')
            if install_state[ext_id]:
                give_up(install_state[ext_id])
                continue
            command, env = stock, stock_env
        work = work_root / re.sub(r'[^A-Za-z0-9.-]+', '-', label).strip('-').lower()
        work.mkdir(parents=True, exist_ok=True)
        oracle = Path(args.oracle_dir) / spec['oracle'] if args.oracle_dir and spec.get('oracle') else None
        try:
            entry.update(measure(resolved, command, env, plan['load_contexts'], plan['speed_depths'], oracle, work))
        except (ServeError, OSError, ValueError, KeyError, RuntimeError) as error:
            entry.setdefault('load_gib', None)
            entry.update(status='failed', reason=str(error)[:300])
            print(f'   failed: {entry["reason"]}', flush=True)
            write()
            continue
        entry['status'], entry['reason'] = decide(entry)
        print(f"   {entry['status']}{': ' + entry['reason'] if entry['reason'] else ''}; load "
              f"{entry['load_gib']} GiB, KV {entry['kv_bytes_per_token']} B/token, peak {entry['peak_gib']} GiB "
              f"at {entry['peak_context']}", flush=True)
        write()
    write()
    return 0


if __name__ == '__main__':
    sys.exit(main())
