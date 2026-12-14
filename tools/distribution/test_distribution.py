"""Tests for lock.py, table.py and arm.py's pure parts on a throwaway Git repository and fixture data.

testdata/index.json is a cut of the gufo-org/gufo-extension registry;
testdata/results.json holds illustrative values, not measurements.
"""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arm  # noqa: E402
import lock  # noqa: E402
import supported  # noqa: E402
import table  # noqa: E402

CONFIG = json.loads((HERE / 'config.json').read_text())
DECLARED = json.loads((HERE / 'testdata' / 'extensions.json').read_text())
INDEX = json.loads((HERE / 'testdata' / 'index.json').read_text())
RESULTS_PATH = HERE / 'testdata' / 'results.json'


def run(repo, *args):
    subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)


def commit(repo, message, files):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    run(repo, 'add', '-A')
    run(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', message)


class Repo:
    """A Gufo v0.41.0 tag with API 0.3.76, and three Strycast commits on top."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        repo = Path(self.tmp.name)
        run(repo, 'init', '-q')
        changes = {f'include/gufo/ext/changes/0.3/record-{i}.md': f'# record {i}\n' for i in range(76)}
        changes['include/gufo/ext/changes/0.3/baseline.md'] = '# baseline\n'
        commit(repo, 'gufo v0.41.0', {
            'version.txt': '0.41.0\n',
            'include/gufo/ext/api-series.json': '{"major": 0, "minor": 3, "revision_base": 0}\n',
            **changes,
        })
        run(repo, 'tag', 'v0.41.0')
        commit(repo, 'feat(qwen): something (#12)', {'src/a.cpp': 'a\nb\n', 'src/qwen/tests/a_test.cpp': 't\n'})
        commit(repo, 'chore: rebase onto Gufo v0.41.0', {'src/b.cpp': 'c\n'})
        commit(repo, 'feat: Q2_0 (#126)', {'include/gufo/ext/changes/0.3/q2.md': '# Q2_0\n'})
        self.repo = repo
        return repo

    def __exit__(self, *exc):
        self.tmp.cleanup()


def results():
    return lock.load_results(RESULTS_PATH)


def gfx1150_results():
    """The fixture's first path A entry as the gfx1150 row would report it."""
    base = results()
    entry = dict(next(entry for entry in base['entries'] if entry['path'] == 'A'), arch='gfx1150')
    return {'schema': lock.RESULTS_SCHEMA, 'gufo': base['gufo'], 'entries': [entry],
            'nightly': {'run': '2026-12-15-abcdef12', 'host': 'hermes', 'commit': 'abc', 'arch': 'gfx1150'}}


class LockTest(unittest.TestCase):
    def build(self, repo, results_data):
        return lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', CONFIG, DECLARED, INDEX, results_data, fetch=False)

    def test_release_declaration(self):
        with Repo() as repo:
            out = self.build(repo, results())
        self.assertEqual(out['gufo']['tag'], 'v0.41.0')
        self.assertEqual(out['gufo']['extension_api'], '0.3.76')
        self.assertEqual(out['strycast']['extension_api'], '0.3.77')
        patch = out['strycast']['patch']
        self.assertEqual(patch['commits'], 3)
        self.assertEqual(patch['prs'], [12, 126])
        self.assertEqual(patch['commits_without_pr'], 1)
        self.assertEqual(patch['files_changed'], 4)
        self.assertEqual(patch['insertions'], 5)
        # The test file and the Markdown change record are not engine code.
        self.assertEqual(patch['code'], {'files_changed': 2, 'insertions': 3, 'deletions': 0})

    def test_certification(self):
        with Repo() as repo:
            out = self.build(repo, results())
        by_id = {ext['id']: ext for ext in out['extensions']}
        self.assertEqual(by_id['strycast_qwen35moe']['status'], 'certified')
        self.assertIn('draft==AR', by_id['strycast_qwen35moe']['checks'])
        self.assertTrue(by_id['strycast_qwen35moe']['compatible_with_gufo_tag'])
        self.assertEqual(by_id['strycast_qwen35moe']['install'], 'gufo extension install strycast_qwen35moe@0.4.0')
        self.assertEqual(by_id['flash_next_iq']['status'], 'failed')
        self.assertIn('MTP output differs', by_id['flash_next_iq']['reason'])
        self.assertEqual(by_id['flint']['status'], 'not-certified')
        self.assertEqual(by_id['flint']['reason'], 'does not build on Gufo v0.40+')
        self.assertEqual(len(out['models']), 3)

    def test_no_results_means_untested(self):
        with Repo() as repo:
            out = self.build(repo, None)
        statuses = {ext['id']: ext['status'] for ext in out['extensions']}
        self.assertEqual(statuses, {'strycast_qwen35moe': 'untested', 'flash_next_iq': 'untested',
                                    'flint': 'not-certified'})
        self.assertEqual(out['models'], [])
        self.assertIsNone(out['nightly'])

    def test_wrong_digest_fails(self):
        data = results()
        data['entries'][1]['digest'] = 'sha256:' + '0' * 64
        with Repo() as repo:
            out = self.build(repo, data)
        ext = next(e for e in out['extensions'] if e['id'] == 'strycast_qwen35moe')
        self.assertEqual(ext['status'], 'failed')
        self.assertIn("is not the registry's", ext['reason'])

    def test_unknown_release_is_an_error(self):
        declared = {'extensions': [{'id': 'flint', 'version': '9.9.9', 'path': 'B'}]}
        with Repo() as repo, self.assertRaises(lock.LockError):
            lock.build(repo, 'r', 'HEAD', CONFIG, declared, INDEX, None, fetch=False)

    def test_missing_gufo_tag_without_fetch(self):
        with Repo() as repo:
            run(repo, 'tag', '-d', 'v0.41.0')
            with self.assertRaises(lock.LockError):
                self.build(repo, None)

    def test_bad_results_schema(self):
        with tempfile.NamedTemporaryFile('w', suffix='.json') as bad:
            json.dump({'schema': 'other/1', 'entries': []}, bad)
            bad.flush()
            with self.assertRaises(lock.LockError):
                lock.load_results(bad.name)

    def test_api_ranges(self):
        self.assertTrue(lock.api_satisfied('>= 0.3.76', '0.3.76'))
        self.assertFalse(lock.api_satisfied('>= 0.3.77', '0.3.76'))
        self.assertFalse(lock.api_satisfied('>= 0.2.7', '0.3.76'))  # other series
        self.assertFalse(lock.api_satisfied('>= 0.3.0, < 0.3.50', '0.3.76'))
        self.assertTrue(lock.api_satisfied('>= 0.3.0, < 0.4.0', '0.3.76'))


class TableTest(unittest.TestCase):
    def test_tier_math(self):
        entry = {'load_gib': 24.0, 'load_context': 16384, 'kv_bytes_per_token': 20480,
                 'native_context': 262144}
        # base = 24 GiB - 320 MiB; room at 120 GiB with 4 headroom is far above native.
        self.assertEqual(table.max_context(entry, 120, 4), 262144)
        big = {'load_gib': 100.0, 'load_context': 0, 'kv_bytes_per_token': 65536,
               'native_context': 262144}
        # (120 - 4 - 100) GiB / 64 KiB = 262144 exactly; 88 GiB leaves nothing.
        self.assertEqual(table.max_context(big, 120, 4), 262144)
        self.assertEqual(table.max_context(big, 88, 4), 0)
        mid = dict(big, load_gib=110.0)
        self.assertEqual(table.max_context(mid, 120, 4), 98304)  # 6 GiB / 64 KiB
        self.assertIsNone(table.max_context({'load_gib': 1.0}, 120, 4))

    def test_measured_headroom(self):
        # 20 GiB at 16K, 24 GiB of KV per 192K tokens; the 64K server peaked 3 GiB above weights + KV.
        kv = 128 * 1024
        entry = {'load_gib': 22.0, 'load_context': 16384, 'kv_bytes_per_token': kv,
                 'peak_gib': 22.0 + 6.0 + 3.0, 'peak_context': 65536, 'native_context': 1 << 20}
        self.assertAlmostEqual(table.headroom(entry, 4, 1), 4.0)
        # base = 20 GiB; (40 - 4 - 20) GiB / 128 KiB = 128K tokens.
        self.assertEqual(table.max_context(entry, 40, 4, 1), 131072)
        less = dict(entry, peak_gib=27.5)  # under weights + KV: no negative headroom
        self.assertAlmostEqual(table.headroom(less, 4, 1), 1.0)
        no_peak = {key: value for key, value in entry.items() if key != 'peak_gib'}
        self.assertEqual(table.headroom(no_peak, 4, 1), 4)

    def test_context_cells(self):
        self.assertEqual(table.context_cell(262144, 262144), '256K (native)')
        self.assertEqual(table.context_cell(98304, 262144), '96K')
        self.assertEqual(table.context_cell(0, 262144), "doesn't fit")
        self.assertEqual(table.context_cell(None, None), '–')

    def test_render_with_results(self):
        with Repo() as repo:
            out = lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', CONFIG, DECLARED, INDEX, results(), fetch=False)
        text = table.render(out)
        self.assertIn('| `flint` | 0.5.0 | B |', text)
        self.assertIn('not-certified: does not build on Gufo v0.40+', text)
        self.assertIn('Max ctx @ 96 GB |', text)
        self.assertNotIn('pending confirmation', text)
        self.assertIn('3080 / 1862', text)
        self.assertIn('failed: MTP output differs from plain decoding', text)

    def test_render_marks_an_unconfirmed_tier(self):
        config = json.loads(json.dumps(CONFIG))
        config['tiers'][0].update(confirmed=False, note='pending confirmation on #97 from a 96 GB owner')
        with Repo() as repo:
            out = lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', config, DECLARED, INDEX, results(), fetch=False)
        text = table.render(out)
        self.assertIn('Max ctx @ 96 GB*', text)
        self.assertIn('96 GB budget of 88 GiB is pending confirmation', text)

    def test_render_with_a_second_host(self):
        merged = lock.merge_results([results(), gfx1150_results()])
        self.assertEqual(len(merged['entries']), len(results()['entries']) + 1)
        with Repo() as repo:
            out = lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', CONFIG, DECLARED, INDEX, merged, fetch=False)
        self.assertEqual([run['host'] for run in out['nightly_runs']], [results()['nightly']['host'], 'hermes'])
        text = table.render(out)
        self.assertIn('`2026-12-15-abcdef12` on hermes (gfx1150)', text)
        row = next(line for line in text.splitlines() if ' on gfx1150 |' in line)
        # The tiers are Strix Halo budgets: no max context for a gfx1150 row.
        cells = [cell.strip() for cell in row.strip('|').split('|')]
        self.assertEqual(cells[5:5 + len(CONFIG['tiers'])], ['–'] * len(CONFIG['tiers']))
        self.assertIn('Rows on gfx1150 show the memory measured on that host', text)
        # One host alone renders as before.
        self.assertEqual(lock.merge_results([results(), None]), results())

    def test_render_without_results(self):
        with Repo() as repo:
            out = lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', CONFIG, DECLARED, INDEX, None, fetch=False)
        text = table.render(out)
        self.assertNotIn('Per-quant table', text)
        self.assertIn('untested: no nightly result for this release', text)


class ReleaseSectionTest(unittest.TestCase):
    """release-section.sh never blocks a release: no results or a broken build leave it as it was."""

    NOTES = 'Strycast on Gufo v0.41.0.\n'

    def section(self, repo, results_path, *more):
        release = repo / 'release'
        release.mkdir(exist_ok=True)
        (release / 'notes.md').write_text(self.NOTES)
        (release / 'SHA256SUMS').write_text('0  bundle.tar.gz\n')
        env = {'PATH': '/usr/bin:/bin', 'GITHUB_STEP_SUMMARY': str(repo / 'summary.md'),
               'DISTRIBUTION_INDEX': str(HERE / 'testdata' / 'index.json'), 'DISTRIBUTION_NO_FETCH': '1'}
        done = subprocess.run(['bash', str(HERE / 'release-section.sh'), 'v0.41.0-strycast.2', 'HEAD',
                               str(results_path), str(release), 'https://example.invalid/distribution.md',
                               *map(str, more)],
                              cwd=repo, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return release, done

    def test_with_results(self):
        with Repo() as repo:
            release, _ = self.section(repo, RESULTS_PATH)
            notes = (release / 'notes.md').read_text()
            self.assertTrue(notes.startswith(self.NOTES))
            self.assertIn('## Distribution', notes)
            self.assertTrue((release / 'distribution.json').exists())
            self.assertIn('distribution.json', (release / 'SHA256SUMS').read_text())
            self.assertFalse((release / 'distribution.md').exists())

    def test_with_a_second_host(self):
        with Repo() as repo:
            extra = repo / 'gfx1150.json'
            extra.write_text(json.dumps(gfx1150_results()))
            release, _ = self.section(repo, RESULTS_PATH, extra, repo / 'missing.json')
            lock_data = json.loads((release / 'distribution.json').read_text())
            self.assertIn('gfx1150', {entry.get('arch') for entry in lock_data['models']})
            self.assertEqual(len(lock_data['nightly_runs']), 2)

    def test_without_results(self):
        with Repo() as repo:
            release, done = self.section(repo, '')
            self.assertEqual((release / 'notes.md').read_text(), self.NOTES)
            self.assertFalse((release / 'distribution.json').exists())
            self.assertEqual((release / 'SHA256SUMS').read_text(), '0  bundle.tar.gz\n')
            self.assertIn('no distribution section', (repo / 'summary.md').read_text())

    def test_broken_results_do_not_block(self):
        with Repo() as repo:
            bad = repo / 'bad.json'
            bad.write_text('{"schema": "other/1"}')
            release, done = self.section(repo, bad)
            self.assertEqual((release / 'notes.md').read_text(), self.NOTES)
            self.assertFalse((release / 'distribution.json').exists())
            self.assertIn('::warning::', done.stdout)


def gguf_bytes(items):
    """A GGUF header with the given metadata (str, int or list values) and no tensors."""
    def text(value):
        data = value.encode()
        return struct.pack('<Q', len(data)) + data
    out = b'GGUF' + struct.pack('<IQQ', 3, 0, len(items))
    for key, value in items:
        out += text(key)
        if isinstance(value, str):
            out += struct.pack('<I', 8) + text(value)
        elif isinstance(value, list) and value and isinstance(value[0], str):
            out += struct.pack('<IIQ', 9, 8, len(value)) + b''.join(text(v) for v in value)
        elif isinstance(value, list):
            out += struct.pack('<IIQ', 9, 5, len(value)) + struct.pack(f'<{len(value)}i', *value)
        else:
            out += struct.pack('<II', 4, value)
    return out


class ArmTest(unittest.TestCase):
    def test_native_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.gguf'
            path.write_bytes(gguf_bytes([('general.architecture', 'qwen35moe'),
                                         ('tokenizer.ggml.tokens', ['a', 'bb', 'ccc']),
                                         ('qwen35moe.rope.dims', [1, 2, 3]),
                                         ('qwen35moe.context_length', 262144)]))
            self.assertEqual(arm.native_context(str(path)), 262144)

    def test_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in (1, 2, 3):
                (Path(tmp) / f'm-0000{i}-of-00003.gguf').write_bytes(b'x' * i)
            (Path(tmp) / 'm-00001-of-00002.gguf').write_bytes(b'y')
            first = str(Path(tmp) / 'm-00001-of-00003.gguf')
            self.assertEqual(len(arm.model_files(first)), 3)
            self.assertEqual(arm.model_files(str(Path(tmp) / 'single.gguf')), [str(Path(tmp) / 'single.gguf')])

    def test_decide(self):
        good = {'load_gib': 20.0, 'smoke': {'passed': 5, 'total': 6}, 'draft': 'mtp',
                'draft_matches_ar': True, 'gates': {'G4': 'pass'}}
        self.assertEqual(arm.decide(good), ('passed', None))
        status, reason = arm.decide(dict(good, smoke={'passed': 4, 'total': 6}, draft_matches_ar=False,
                                         gates={'G4': 'pass', 'G5': 'fail'}))
        self.assertEqual(status, 'failed')
        self.assertEqual(reason, 'smoke 4/6; mtp output differs from plain decoding; gate G5 failed')

    def test_resolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / 'm.gguf'
            gguf.write_bytes(b'')
            spec = {'gguf': 'M', 'draft': {'mode': 'dflash2', 'model': 'D', 'tokens': 7}}
            self.assertIn('not configured', arm.resolve(spec, {})[1])
            self.assertIn('draft model', arm.resolve(spec, {'M': str(gguf)})[1])
            resolved, problem = arm.resolve(spec, {'M': str(gguf), 'D': str(gguf)})
            self.assertIsNone(problem)
            self.assertEqual(resolved['draft_spec']['path'], str(gguf))

    def test_serve_arguments(self):
        server = arm.Server(['gufo', {'gguf': 'm.gguf', 'context': 16384,
                                      'draft': {'mode': 'dflash2', 'path': 'd.gguf', 'tokens': 7,
                                                'policy': 'adaptive'}}], {}, '/dev/null')
        command = ' '.join(server.command)
        self.assertIn('--sessions 1 llm --model m.gguf --context 16384', command)
        self.assertIn('--speculative dflash2 --dflash-model d.gguf --draft-tokens 7 --draft-policy adaptive',
                      command)
        mtp = arm.Server(['gufo', {'gguf': 'm.gguf', 'context': 1, 'draft': {'mode': 'mtp'}}], {}, '/dev/null')
        self.assertTrue(' '.join(mtp.command).endswith('--speculative mtp'))
        q8 = arm.Server(['gufo', {'gguf': 'm.gguf', 'context': 1, 'kv': 'q8_0', 'draft': {'mode': 'mtp'}}], {},
                        '/dev/null')
        self.assertIn('--served-model-name ' + arm.SERVED_NAME + ' --kv-cache q8_0 --speculative mtp',
                      ' '.join(q8.command))
        self.assertNotIn('--kv-cache', command)

    def test_install_helpers(self):
        self.assertEqual(arm.bare_digest('sha256:ab12'), 'ab12')
        self.assertEqual(arm.bare_digest('ab12'), 'ab12')
        log = ('[3/9] Building\n/s/ext/.staging/source/src/provider.cpp:18:7: error: no matching function\n'
               'src/x.cpp:2:1: error: later\nError: building extension x failed\n')
        self.assertEqual(arm.install_error(log, 1), 'src/provider.cpp:18:7: error: no matching function')
        self.assertEqual(arm.install_error('fatal: unable to access\n', 128), 'exit 128')
        self.assertEqual(arm.install_error('Error: digest mismatch\n', 1), 'Error: digest mismatch')

    def test_plan_is_consistent(self):
        plan = json.loads((HERE / 'arm.json').read_text())
        declared = {item['id'] for item in DECLARED['extensions']}
        for spec in plan['entries']:
            self.assertIn(spec['path'], ('A', 'B'))
            if spec['path'] == 'B':
                self.assertIn(spec['extension'], declared)
        self.assertEqual(len(plan['load_contexts']), 2)
        # Entries sharing a model and quant must be told apart by a variant.
        names = [arm.entry_name(spec) + spec.get('extension', '') for spec in plan['entries']]
        self.assertEqual(len(names), len(set(names)))

    def test_archs(self):
        self.assertEqual(arm.entry_archs({'path': 'A'}), ['gfx1151'])
        self.assertEqual(arm.entry_archs({'path': 'A', 'archs': ['gfx1151', 'gfx1150']}), ['gfx1151', 'gfx1150'])
        plan = json.loads((HERE / 'arm.json').read_text())
        for spec in plan['entries']:
            self.assertTrue(set(arm.entry_archs(spec)) <= {'gfx1151', 'gfx1150'}, spec)
            # Path B builds stock Gufo, which only the Strix Halo nightly does.
            if spec['path'] == 'B':
                self.assertEqual(arm.entry_archs(spec), ['gfx1151'])
        self.assertTrue(any('gfx1150' in arm.entry_archs(spec) for spec in plan['entries']))

    def test_variant(self):
        spec = {'path': 'A', 'model': 'Qwen3.8-Flash-Next', 'quant': 'UD-IQ4_XS', 'variant': 'DFlash2'}
        self.assertEqual(arm.entry_name(spec), 'A Qwen3.8-Flash-Next UD-IQ4_XS DFlash2')
        self.assertEqual(table.model_label(spec), 'Qwen3.8-Flash-Next UD-IQ4_XS, DFlash2')
        del spec['variant']
        self.assertEqual(arm.entry_name(spec), 'A Qwen3.8-Flash-Next UD-IQ4_XS')
        self.assertEqual(table.model_label(spec), 'Qwen3.8-Flash-Next UD-IQ4_XS')

    def test_draft_entry_memory_includes_the_drafter(self):
        """A draft entry's memory fields come from loads with the draft model."""
        gib = arm.GIB
        # Fake GPU: idle 1 GiB; weights 20 GiB, plus 3 GiB of drafter; KV 1 KiB/token
        # plain, 1.25 KiB/token with the drafter's cache; 2 GiB of working memory.
        state = {'used': gib, 'loaded': None}

        class FakeServer:
            def __init__(self, command, env, log_path):
                self.spec = command[-1]

            def __enter__(self):
                with_draft = self.spec['draft'] is not None
                per_token = 1280 if with_draft else 1024
                state['loaded'] = (gib + 20 * gib + (3 * gib if with_draft else 0)
                                   + per_token * self.spec['context'])
                state['used'] = state['loaded']
                return self

            def __exit__(self, *exc):
                state['used'] = gib

        class FakeSampler:
            def __enter__(self):
                self.peak = 0
                return self

            def __exit__(self, *exc):
                pass

        sampler_box = []

        def sampler():
            sampler_box.append(FakeSampler())
            return sampler_box[-1]

        def working(server):
            sampler_box[-1].peak = state['loaded'] + 2 * gib

        def smoke(server):
            working(server)
            return {'passed': 6, 'total': 6}, {'q': 'a'}

        speed = lambda server, depths: ([{'depth': d, 'pp': 1.0, 'tg': 2.0} for d in depths], {})  # noqa: E731
        saved = {name: getattr(arm, name) for name in
                 ('Server', 'PeakSampler', 'settled_used', 'smoke', 'speed', 'gates', 'file_gib', 'native_context')}
        try:
            arm.Server, arm.PeakSampler = FakeServer, sampler
            arm.settled_used = lambda samples=8: state['used']
            arm.smoke, arm.speed = smoke, speed
            arm.gates = lambda server, oracle, work: ({}, None)
            arm.file_gib = lambda path: 20.0
            arm.native_context = lambda path: 262144
            with tempfile.TemporaryDirectory() as tmp:
                spec = {'gguf_path': 'm.gguf', 'draft_spec': {'mode': 'mtp'}}
                entry = arm.measure(spec, ['gufo'], {}, [16384, 65536], [0, 32768], None, Path(tmp))
                plain = arm.measure({'gguf_path': 'm.gguf'}, ['gufo'], {}, [16384, 65536], [0, 32768], None,
                                    Path(tmp))
        finally:
            for name, value in saved.items():
                setattr(arm, name, value)
        self.assertEqual(entry['kv_bytes_per_token'], 1280)
        self.assertAlmostEqual(entry['load_gib'], round((23 * gib + 1280 * 16384) / gib, 2))
        self.assertAlmostEqual(entry['peak_gib'], round((25 * gib + 1280 * 65536) / gib, 2))
        self.assertEqual(entry['memory_ar']['kv_bytes_per_token'], 1024)
        self.assertAlmostEqual(entry['memory_ar']['load_gib'], round((20 * gib + 1024 * 16384) / gib, 2))
        self.assertTrue(entry['draft_matches_ar'])
        self.assertEqual(plain['kv_bytes_per_token'], 1024)
        self.assertNotIn('memory_ar', plain)


class SupportedTest(unittest.TestCase):
    PLAN = {'entries': [
        {'path': 'A', 'model': 'M', 'quant': 'Q4', 'gguf': 'X', 'draft': {'mode': 'mtp'}},
        {'path': 'A', 'model': 'M', 'quant': 'Q4', 'variant': 'DFlash2', 'gguf': 'X',
         'archs': ['gfx1151', 'gfx1150'], 'draft': {'mode': 'dflash2', 'model': 'D'}},
        {'path': 'A', 'model': 'M', 'quant': 'Q4', 'variant': '8-bit KV', 'kv': 'q8_0', 'gguf': 'X'},
        {'path': 'A', 'model': 'M', 'quant': 'IQ4', 'weights': 'Dynamic 3.1', 'gguf': 'Y'},
        {'path': 'B', 'extension': 'ext', 'model': 'M', 'quant': 'Q4', 'gguf': 'X'},
    ]}

    def test_rows(self):
        rows = list(supported.rows(self.PLAN))
        self.assertEqual([(row['quant'], row['build'], row['kv']) for row in rows],
                         [('Q4', 'Strycast', 'f16'), ('Q4', 'Strycast', '8-bit (`q8_0`)'),
                          ('IQ4 (Dynamic 3.1)', 'Strycast', 'f16'), ('Q4', 'stock Gufo + `ext`', 'f16')])
        self.assertEqual(rows[0]['decoding'], 'AR, MTP, DFlash2')
        self.assertEqual(rows[0]['archs'], 'Strix Halo (gfx1151), Strix Point (gfx1150)')
        self.assertEqual(rows[1]['decoding'], 'AR')
        self.assertEqual(rows[1]['archs'], 'Strix Halo (gfx1151)')

    def test_write_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            readme, plan = Path(tmp, 'README.md'), Path(tmp, 'arm.json')
            plan.write_text(json.dumps(self.PLAN))
            readme.write_text(f'# Title\n\n{supported.BEGIN}\nstale\n{supported.END}\n\nAfter.\n')
            args = ['--readme', str(readme), '--plan', str(plan)]
            self.assertEqual(supported.main([*args, '--check']), 1)
            self.assertEqual(supported.main([*args, '--write']), 0)
            self.assertEqual(supported.main([*args, '--check']), 0)
            text = readme.read_text()
            self.assertTrue(text.startswith('# Title\n\n') and text.endswith('\n\nAfter.\n'))
            self.assertIn('| M | IQ4 (Dynamic 3.1) | Strycast | AR | f16 | Strix Halo (gfx1151) |', text)
            readme.write_text('# No markers\n')
            self.assertEqual(supported.main([*args, '--check']), 1)

    def test_readme_is_current(self):
        self.assertEqual(supported.main(['--check']), 0)


if __name__ == '__main__':
    unittest.main()
