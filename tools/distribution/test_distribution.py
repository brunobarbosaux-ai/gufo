"""Tests for lock.py and table.py on a throwaway Git repository and fixture data.

testdata/index.json is a cut of the gufo-org/gufo-extension registry;
testdata/results.json holds illustrative values, not measurements.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lock  # noqa: E402
import table  # noqa: E402

CONFIG = json.loads((HERE / 'config.json').read_text())
DECLARED = json.loads((HERE / 'extensions.json').read_text())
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
        self.assertIn('Max ctx @ 96 GB*', text)
        self.assertIn('pending confirmation', text)
        self.assertIn('3080 / 1862', text)
        self.assertIn('failed: MTP output differs from plain decoding', text)

    def test_render_without_results(self):
        with Repo() as repo:
            out = lock.build(repo, 'v0.41.0-strycast.2', 'HEAD', CONFIG, DECLARED, INDEX, None, fetch=False)
        text = table.render(out)
        self.assertNotIn('Per-quant table', text)
        self.assertIn('untested: no nightly result for this release', text)


class ReleaseSectionTest(unittest.TestCase):
    """release-section.sh never blocks a release: no results or a broken build leave it as it was."""

    NOTES = 'Strycast on Gufo v0.41.0.\n'

    def section(self, repo, results_path):
        release = repo / 'release'
        release.mkdir(exist_ok=True)
        (release / 'notes.md').write_text(self.NOTES)
        (release / 'SHA256SUMS').write_text('0  bundle.tar.gz\n')
        env = {'PATH': '/usr/bin:/bin', 'GITHUB_STEP_SUMMARY': str(repo / 'summary.md'),
               'DISTRIBUTION_INDEX': str(HERE / 'testdata' / 'index.json'), 'DISTRIBUTION_NO_FETCH': '1'}
        done = subprocess.run(['bash', str(HERE / 'release-section.sh'), 'v0.41.0-strycast.2', 'HEAD',
                               str(results_path), str(release), 'https://example.invalid/distribution.md'],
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


if __name__ == '__main__':
    unittest.main()
