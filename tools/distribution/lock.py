#!/usr/bin/env python3
"""Write distribution.json: what a Strycast release contains and what was tested.

The declaration covers both install paths (docs/internal/strycast-distribution.md):
- path A, the Strycast build: the Gufo tag it is based on, the Strycast commits
  carried on top of it (with their PR numbers) and the size of that patch;
- path B, stock Gufo plus extensions: the declared set in extensions.json, each
  pinned to its registry release (digest, revision, API range).

Certification comes from the results file the nightly extension arm writes
(RESULTS.md describes it). An extension release is "certified" when every one
of its result entries passed, "failed" when one failed, "untested" when the
file has none, and "not-certified" when extensions.json says it can't be
tested. Without a results file every extension is "untested".

Usage:
  lock.py --release v0.41.0-strycast.2 [--commit SHA] [--results FILE]...  (one per nightly host)
          [--index URL|FILE] [--out distribution.json]
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_SCHEMA = 'strycast-distribution-results/1'
SCHEMA = 'strycast-distribution/1'
PR_SUBJECT = re.compile(r'\(#(\d+)\)\s*$')


class LockError(Exception):
    pass


def git(repo, *args):
    done = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise LockError(f'git {" ".join(args)}: {done.stderr.strip()}')
    return done.stdout


def load_json(source):
    """A JSON document from a local path or an http(s) URL."""
    if re.match(r'https?://', source):
        with urllib.request.urlopen(source, timeout=60) as response:
            return json.load(response)
    return json.loads(Path(source).read_text())


def gufo_tag_commit(repo, tag, remote, fetch):
    """The commit of Gufo's tag, fetched from Gufo when the clone lacks it."""
    try:
        return git(repo, 'rev-parse', '--verify', '-q', f'refs/tags/{tag}^{{commit}}').strip()
    except LockError:
        if not fetch:
            raise LockError(f'{tag} is not in the clone; fetch it from {remote} or drop --no-fetch')
    git(repo, 'fetch', '--quiet', '--no-tags', remote, f'+refs/tags/{tag}:refs/tags/{tag}')
    return git(repo, 'rev-parse', '--verify', f'refs/tags/{tag}^{{commit}}').strip()


def extension_api(repo, commit):
    """The extension API version at a commit, as cmake/GufoExtensionVersion.cmake derives it."""
    series = json.loads(git(repo, 'show', f'{commit}:include/gufo/ext/api-series.json'))
    major, minor, base = series['major'], series['minor'], series['revision_base']
    listing = git(repo, 'ls-tree', '--name-only', f'{commit}:include/gufo/ext/changes/{major}.{minor}')
    records = [name for name in listing.split()
               if name.endswith('.md') and name not in ('baseline.md', f'{base}.md')]
    return f'{major}.{minor}.{base + len(records)}'


def patches(repo, base, commit):
    """Strycast's commits on top of the Gufo tag, and the size of the patch."""
    log = git(repo, 'log', '--no-merges', '--format=%H%x00%s', f'{base}..{commit}')
    prs, unnumbered = set(), 0
    commits = 0
    for line in log.splitlines():
        if not line:
            continue
        commits += 1
        found = PR_SUBJECT.search(line.split('\0', 1)[1])
        if found:
            prs.add(int(found.group(1)))
        else:
            unnumbered += 1
    stat = git(repo, 'diff', '--shortstat', base, commit)
    numbers = {key: int(value) for value, key in
               re.findall(r'(\d+) (file|insertion|deletion)', stat)}
    code = code_size(repo, base, commit)
    return {
        'commits': commits,
        'prs': sorted(prs),
        'commits_without_pr': unnumbered,
        'files_changed': numbers.get('file', 0),
        'insertions': numbers.get('insertion', 0),
        'deletions': numbers.get('deletion', 0),
        'code': code,
    }


CODE_ROOTS = ('src/', 'include/')
NOT_CODE = re.compile(r'test|golden|calib|fixture|\.md$', re.IGNORECASE)


def code_size(repo, base, commit):
    """The part of the patch that is engine code: src/ and include/, without tests,
    goldens, calibration data, fixtures or Markdown records. The whole patch is mostly those."""
    files = insertions = deletions = 0
    numstat = git(repo, 'diff', '--numstat', '--no-renames', base, commit, '--', *CODE_ROOTS)
    for line in numstat.splitlines():
        added, removed, path = line.split('\t', 2)
        if NOT_CODE.search(path):
            continue
        files += 1
        # Binary files report '-'; they count as a changed file with no lines.
        insertions += int(added) if added != '-' else 0
        deletions += int(removed) if removed != '-' else 0
    return {'files_changed': files, 'insertions': insertions, 'deletions': deletions}


def version_tuple(text):
    return tuple(int(part) for part in text.split('.'))


def api_satisfied(spec, api):
    """Whether the host API satisfies a registry range such as '>= 0.3.76' or '>= 0.3.0, < 0.4.0'.

    The MAJOR.MINOR series must match, as the registry client requires."""
    host = version_tuple(api)
    for clause in (part.strip() for part in spec.split(',')):
        found = re.fullmatch(r'(>=|<)\s*(\d+\.\d+\.\d+)', clause)
        if not found:
            raise LockError(f'unsupported api_version clause {clause!r}')
        bound = version_tuple(found.group(2))
        if found.group(1) == '>=':
            if host[:2] != bound[:2] or host < bound:
                return False
        elif host >= bound:
            return False
    return True


def registry_release(index, extension_id, version):
    entry = index.get('extensions', {}).get(extension_id)
    if entry is None:
        raise LockError(f'{extension_id} is not in the registry')
    for release in entry['releases']:
        if release['version'] == version:
            return entry, release
    raise LockError(f'{extension_id} {version} is not in the registry')


def certification(declared, release, entries):
    """Status of one declared extension release from its result entries."""
    if declared.get('certify', True) is False:
        return {'status': 'not-certified', 'reason': declared.get('reason', 'not tested by Strycast')}
    if not entries:
        return {'status': 'untested', 'reason': 'no nightly result for this release'}
    reasons = []
    for entry in entries:
        label = f"{entry['model']} {entry['quant']} ({entry.get('arch', 'gfx1151')})"
        if entry.get('digest') and entry['digest'] != release['digest']:
            reasons.append(f"{label}: tested digest {entry['digest']} is not the registry's")
        elif entry.get('status') != 'passed':
            reasons.append(f"{label}: {entry.get('reason') or 'failed'}")
    if reasons:
        return {'status': 'failed', 'reason': '; '.join(reasons)}
    checks = sorted({check for entry in entries for check in entry_checks(entry)})
    return {'status': 'certified', 'checks': checks}


def entry_checks(entry):
    """The checks one result entry covered, in the names docs/internal/strycast-distribution.md uses."""
    checks = ['load']
    if entry.get('smoke'):
        checks.append('smoke')
    if entry.get('draft_matches_ar') is not None:
        checks.append('draft==AR')
    if entry.get('gates'):
        checks.append('gates:' + ','.join(sorted(entry['gates'])))
    if entry.get('speed'):
        checks.append('speed')
    return checks


def load_results(path):
    if path is None:
        return None
    results = json.loads(Path(path).read_text())
    if results.get('schema') != RESULTS_SCHEMA:
        raise LockError(f"{path}: schema {results.get('schema')!r}, expected {RESULTS_SCHEMA!r}")
    for entry in results.get('entries', []):
        missing = [key for key in ('path', 'model', 'quant', 'status') if key not in entry]
        if missing:
            raise LockError(f'{path}: a result entry lacks {", ".join(missing)}')
        if entry['path'] == 'B' and not entry.get('extension'):
            raise LockError(f"{path}: path B entry {entry['model']} {entry['quant']} names no extension")
    return results


def merge_results(results_list):
    """One results document from several nightly runs (Strix Halo first, then e.g. the gfx1150 row).

    Entries are concatenated; `nightly` stays the first run's and `nightly_runs`
    lists every run, so the table can say which host measured which rows.
    """
    results_list = [results for results in results_list if results]
    if not results_list:
        return None
    if len(results_list) == 1:
        return results_list[0]
    merged = dict(results_list[0])
    merged['entries'] = [entry for results in results_list for entry in results.get('entries', [])]
    merged['nightly_runs'] = [results.get('nightly') for results in results_list if results.get('nightly')]
    return merged


def build(repo, release, commit, config, declared, index, results, fetch=True):
    commit = git(repo, 'rev-parse', '--verify', f'{commit}^{{commit}}').strip()
    gufo_version = git(repo, 'show', f'{commit}:version.txt').strip()
    if not re.fullmatch(r'\d+\.\d+\.\d+', gufo_version):
        raise LockError(f'version.txt holds {gufo_version!r}, not a Gufo version')
    tag = f'v{gufo_version}'
    gufo_commit = gufo_tag_commit(repo, tag, config['gufo_remote'], fetch)
    if subprocess.run(['git', '-C', str(repo), 'merge-base', '--is-ancestor', gufo_commit, commit]).returncode:
        raise LockError(f'{commit[:8]} is not based on Gufo {tag}')
    gufo_api = extension_api(repo, gufo_commit)
    entries = (results or {}).get('entries', [])

    extensions = []
    for item in declared['extensions']:
        meta, reg = registry_release(index, item['id'], item['version'])
        tested = [entry for entry in entries
                  if entry['path'] == 'B' and entry.get('extension') == item['id']
                  and entry.get('version', item['version']) == item['version']]
        record = {
            'id': item['id'],
            'version': item['version'],
            'path': item['path'],
            'source': meta.get('source'),
            'revision': reg['revision'],
            'digest': reg['digest'],
            'api_version': reg['api_version'],
            'compatible_with_gufo_tag': api_satisfied(reg['api_version'], gufo_api),
            'install': f"gufo extension install {item['id']}@{item['version']}",
        }
        record.update(certification(item, reg, tested))
        extensions.append(record)

    return {
        'schema': SCHEMA,
        'release': release,
        'gufo': {'tag': tag, 'commit': gufo_commit, 'extension_api': gufo_api},
        'strycast': {
            'commit': commit,
            'extension_api': extension_api(repo, commit),
            'patch': patches(repo, gufo_commit, commit),
        },
        'toolchain': config['toolchain'],
        'architectures': config['architectures'],
        'tiers': config['tiers'],
        'headroom_gib': config['headroom_gib'],
        'margin_gib': config['margin_gib'],
        'nightly': (results or {}).get('nightly'),
        'nightly_runs': (results or {}).get('nightly_runs') or
                        ([results['nightly']] if (results or {}).get('nightly') else []),
        'extensions': extensions,
        'models': entries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--release', required=True, help='release tag, e.g. v0.41.0-strycast.2')
    parser.add_argument('--commit', default='HEAD')
    parser.add_argument('--repo', default='.', help='Strycast clone (default: the current directory)')
    parser.add_argument('--config', default=str(HERE / 'config.json'))
    parser.add_argument('--extensions', default=str(HERE / 'extensions.json'))
    parser.add_argument('--index', help="registry index.json, URL or file (default: config's registry)")
    parser.add_argument('--results', action='append', default=[],
                        help='nightly results file (README.md); repeat it for several hosts; '
                             'without one, all untested')
    parser.add_argument('--no-fetch', action='store_true', help="don't fetch the Gufo tag")
    parser.add_argument('--out', default='distribution.json')
    args = parser.parse_args(argv)

    config = json.loads(Path(args.config).read_text())
    try:
        declared = json.loads(Path(args.extensions).read_text())
        index = load_json(args.index or config['registry'])
        results = merge_results([load_results(path) for path in args.results])
        lock = build(Path(args.repo), args.release, args.commit, config, declared, index, results,
                     fetch=not args.no_fetch)
    except (LockError, OSError, ValueError, KeyError) as error:
        print(f'lock.py: {error}', file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(lock, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
