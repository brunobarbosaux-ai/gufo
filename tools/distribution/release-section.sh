#!/usr/bin/env bash
# Add the distribution section to a prepared release (tools/ci/strycast-release.sh).
#
# Usage: release-section.sh <tag> <commit> <results file or ""> <release dir> <doc url> [more results...]
#
# More results files are other hosts' runs of the arm on the same tree (the
# gfx1150 row's), merged into the same table; one that is missing or empty is
# skipped.
#
# With a results file: writes <release dir>/distribution.json, appends the
# section to <release dir>/notes.md and adds distribution.json to SHA256SUMS.
# Without one, or when the declaration can't be built (registry unreachable,
# bad results), it changes nothing and only says why: the release goes out
# without the section and is never blocked by it. DISTRIBUTION_INDEX and
# DISTRIBUTION_NO_FETCH=1 point lock.py at a local registry index and skip the
# Gufo tag fetch (for tests).
set -uo pipefail

tag=$1 commit=$2 results=$3 dir=$4 doc=$5
shift 5
here=$(cd "$(dirname "$0")" && pwd)
summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}

if [ -z "$results" ] || [ ! -s "$results" ]; then
  echo "No distribution results for this tree: the release has no distribution section." | tee -a "$summary"
  exit 0
fi

args=(--release "$tag" --commit "$commit" --results "$results" --out "$dir/distribution.json")
for more in "$@"; do
  [ -n "$more" ] && [ -s "$more" ] && args+=(--results "$more")
done
[ -n "${DISTRIBUTION_INDEX:-}" ] && args+=(--index "$DISTRIBUTION_INDEX")
[ "${DISTRIBUTION_NO_FETCH:-}" = 1 ] && args+=(--no-fetch)

if python3 "$here/lock.py" "${args[@]}" &&
   python3 "$here/table.py" "$dir/distribution.json" --doc-url "$doc" --out "$dir/distribution.md"; then
  { echo; cat "$dir/distribution.md"; } >> "$dir/notes.md"
  rm -f "$dir/distribution.md"
  (cd "$dir" && sha256sum distribution.json >> SHA256SUMS)
  echo "Added the distribution section and distribution.json." | tee -a "$summary"
else
  rm -f "$dir/distribution.json" "$dir/distribution.md"
  echo "::warning::Could not build the distribution section; releasing without it."
  echo "The distribution section could not be built; the release goes out without it." >> "$summary"
fi
exit 0
