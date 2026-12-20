#!/usr/bin/env bash
# Nightly Strix Halo run of a staging commit: GPU tests, Gufo's functional suite,
# the Strycast model benchmarks and the distribution arm. Run on the GPU host by its nightly launcher
# inside a bench-queue job, from a checkout of the commit under test.
#
# Usage: run.sh --config FILE --head-bundle DIR --base-bundle DIR --out DIR [--deadline HH:MM]
#               [--phases "gpu_tests functional benchmarks distribution"]
#   --config       host settings (model paths, toolchain); see tools/nightly/README.md
#   --head-bundle  portable Linux bundle CI built for this commit (bin/, runtime/)
#   --base-bundle  the same for main (or a commit with main's tree), the timing
#                  baseline of the functional suite
#   --out          results: result.json, report.md, logs/
#   --deadline     local time after which phases still pending are skipped
#   --phases       the phases to run, for a manual run; a night runs all four
#                  (short_benchmarks alone runs the short-context part of benchmarks)
#
# result.json holds {"state": "success" | "failure", "description": ...}; the
# launcher turns it into the commit status and the promotion PR comment.
set -uo pipefail

deadline=
phases=(gpu_tests functional benchmarks distribution)
while [ $# -gt 0 ]; do
  case $1 in
    --config) config=$2 ;;
    --head-bundle) head_bundle=$2 ;;
    --base-bundle) base_bundle=$2 ;;
    --out) out=$2 ;;
    --deadline) deadline=$2 ;;
    --phases) read -ra phases <<< "$2" ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
# Where the run's logs are published, for the reports' links.
RUN_URL=${RUN_URL:-https://github.com/slimsami/strycast/releases/tag/nightly}
# shellcheck source=/dev/null
source "$config"
export ROCM_PATH HIP_PLATFORM=amd
src=$(git rev-parse --show-toplevel)
sha=$(git rev-parse HEAD)
mkdir -p "$out/logs"
out=$(cd "$out" && pwd)
report=$out/report.md
head_gufo=$head_bundle/bin/gufo
base_gufo=$base_bundle/bin/gufo
base_revision=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' \
  "$base_bundle/bin/manifest.json")
failures=()
skipped=()

log() { echo "== $(date +%H:%M:%S) $*"; }
fail() { failures+=("$1"); }
progress() { if command -v llq >/dev/null; then llq progress "$@" >/dev/null 2>&1; fi; }
# Phases still pending at the deadline are skipped so production is back in time.
# The deadline is a local time, taken as today's unless that passed more than
# 12 hours before the start, then as tomorrow's: a run started at 23:00 with
# --deadline 00:45 stops at 00:45 the next day, while one started at 09:00
# with --deadline 08:00 skips every phase.
deadline_at=
if [ -n "$deadline" ]; then
  deadline_at=$(date -d "$deadline" +%s) || { echo "bad --deadline: $deadline" >&2; exit 2; }
  if [ "$deadline_at" -le "$(date +%s)" ] && [ $(( $(date +%s) - deadline_at )) -gt $((12 * 3600)) ]; then
    deadline_at=$(date -d "tomorrow $deadline" +%s)
  fi
fi
late() {
  [ -n "$deadline_at" ] || return 1
  [ "$(date +%s)" -gt "$deadline_at" ] || return 1
  skipped+=("$1 (deadline $deadline)")
  log "skipping $1: past $deadline"
}

{
  echo "## Nightly Strix Halo run"
  echo
  echo "Commit \`$sha\` on $(hostname), $(date -u '+%Y-%m-%d %H:%M UTC')."
  # The first line names the version; the extension listing follows it.
  echo "Binary: the CI bundle for this commit ($("$head_gufo" --version 2>&1 | grep -m1 '^gufo version'))."
  echo
} > "$report"

# Python for the tests that CTest starts and for the functional client, kept in
# the build directory between nights; the requirements include numpy, and
# zstandard reads the compressed code objects before Python 3.14.
venv=$src/build/nightly-venv
python3 -m venv "$venv" &&
  "$venv/bin/pip" -q install -r "$src/tests/functional/requirements.txt" zstandard > "$out/logs/pip.log" 2>&1
venv_rc=$?

# The Gufo commits main and this commit sit on (where each leaves Gufo's main),
# as "OLD NEW", when they differ: the night after a rebase.
gufo_bases() {
  git -C "$src" fetch --quiet --no-tags https://github.com/gufo-org/gufo.git \
    '+refs/heads/main:refs/remotes/upstream/main' || return 1
  git -C "$src" cat-file -e "$base_revision^{commit}" 2>/dev/null ||
    git -C "$src" fetch --quiet origin "$base_revision" || return 1
  local old new
  old=$(git -C "$src" merge-base "$base_revision" upstream/main) || return 1
  new=$(git -C "$src" merge-base HEAD upstream/main) || return 1
  [ "$old" != "$new" ] && git -C "$src" merge-base --is-ancestor "$old" "$new" || return 1
  echo "$old $new"
}

# 1. GPU tests: every test in the tree except the model families Strycast does
# not run nightly (MiniMax H3 and DeepSeek V4 need weights that are not here),
# qwen_mtp_reference_test, whose fixtures come from a checkpoint other than the
# published 27B quantizations, and kernel_resources_test, checked below on the
# CI binaries.
gpu_tests() {
  local tree=$src/build/nightly-gpu
  log "build GPU tests"
  # Link the test binaries against the pinned runtime so that tests which start
  # them from Python find it too.
  local flags
  flags=$(bash "$TOOLCHAIN/rocm10-link.sh")
  # Some host C++ files include hipBLAS, hipBLASLt or rocBLAS headers without
  # linking those libraries. ROCm installs keep every header under one prefix,
  # but the pinned toolchain keeps each library in its own nix store path.
  local incs="-isystem $TOOLCHAIN/rocm10-headers/include" p d
  for p in clr-10.1 hipblas-10.1 hipblas-common-10.1 hipblaslt-gfx1151-10.1 rocblas-gfx1151-10.1 \
           rocsolver-gfx1151-10.1 rocm-core-10.1 rocprofiler-register-10.1; do
    for d in /nix/store/*-"$p"; do
      [ -d "$d/include" ] && incs="$incs -isystem $d/include"
    done
  done
  # Gufo's Rust components need the toolchain rust-toolchain.toml pins; the
  # distribution's cargo is too old. rustup's proxies select the pinned one.
  local rust=()
  # Gufo's NPU runtime needs XRT's headers and coreutil library at configure
  # time; the pinned toolchain's Nix store carries them.
  if [ -z "${XILINX_XRT:-}" ]; then
    for d in /nix/store/*-xrt-amdxdna-*/opt/xilinx/xrt; do
      [ -f "$d/include/xrt/xrt_bo.h" ] && export XILINX_XRT=$d
    done
  fi
  # XRT's headers include <uuid/uuid.h> and Gufo links libuuid; the host
  # installs neither the header nor the development library.
  for d in /nix/store/*-util-linux-minimal-*-dev; do
    [ -f "$d/include/uuid/uuid.h" ] && incs="$incs -isystem $d/include"
  done
  for d in /nix/store/*-util-linux-minimal-*-lib; do
    [ -f "$d/lib/libuuid.so" ] && flags="$flags -L$d/lib -Wl,-rpath,$d/lib"
  done
  # Since v0.42 Gufo's CMake looks libuuid up itself (find_path/find_library,
  # REQUIRED), so the same store paths go on CMake's search path too.
  for d in /nix/store/*-util-linux-minimal-*-dev /nix/store/*-util-linux-minimal-*-lib; do
    { [ -f "$d/include/uuid/uuid.h" ] || [ -f "$d/lib/libuuid.so" ]; } &&
      export CMAKE_PREFIX_PATH="$d${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  done
  [ -x "$HOME/.cargo/bin/cargo" ] &&
    rust=(-DCARGO_EXECUTABLE="$HOME/.cargo/bin/cargo" -DRUSTC_EXECUTABLE="$HOME/.cargo/bin/rustc")
  if [ $venv_rc != 0 ]; then
    fail "test Python setup"
    return
  fi
  if ! BUILD_TESTING=ON GUFO_BUILD_TOOLS=ON bash "$TOOLCHAIN/configure-rocm10.sh" "$src" nightly-gpu \
       > "$out/logs/configure.log" 2>&1 ||
     ! cmake -S "$src" -B "$tree" -DCMAKE_EXE_LINKER_FLAGS="$flags" -DCMAKE_SHARED_LINKER_FLAGS="$flags" \
         -DCMAKE_MODULE_LINKER_FLAGS="$flags" -DPython3_EXECUTABLE="$venv/bin/python" -DCMAKE_CXX_FLAGS="$incs" "${rust[@]}" \
       >> "$out/logs/configure.log" 2>&1 ||
     ! cmake --build "$tree" -j"$(nproc)" --target all qwen38_flash_next_model_tests \
         > "$out/logs/build.log" 2>&1; then
    fail "GPU test build"
    { echo "### GPU tests"; echo; echo "The test tree did not build:"; echo
      echo '```'; grep -hE "error:|FAILED:|CMake Error" "$out/logs/configure.log" "$out/logs/build.log" 2>/dev/null |
        sort -u | head -20; echo '```'; echo; } >> "$report"
    return
  fi
  log "run GPU tests"
  (
    cd "$tree" || exit 1
    export GUFO_QWEN27B_MODEL=$QWEN27_GGUF GUFO_QWEN27B_DFLASH_MODEL=$QWEN27_DFLASH
    export GUFO_QWEN27B_MTP_MODEL=$QWEN27_GGUF GUFO_QWEN_GGUF=$QWEN27_GGUF
    export GUFO_QWEN35BA3B_MODEL=$Q35_Q6 EMBEDDING_GEMMA2_MODEL_ROOT=$EMBEDDING_ROOT
    export QWEN3_ASR_MODEL_ROOT=$ASR_ROOT
    # Flash-Next's in-pass checkpoint test, built outside `all`, skips itself
    # unless the host names the model.
    export QWEN38_FLASH_NEXT_MODEL=${FLASH_NEXT_GGUF:-} QWEN38_FLASH_NEXT_MTP_MODEL=${FLASH_NEXT_MTP:-}
    ctest -E '^(minimax_h3_|ds4\.|qwen_mtp_reference_test$|kernel_resources_test$)' --timeout 1800 --output-junit "$out/ctest.xml" \
      > "$out/logs/ctest.log" 2>&1
  )
  local rc=$?
  # The 35B target test runs once per quantization; ctest covered UD-Q6_K_XL.
  local target35=$tree/tests/models/qwen35ba3b/qwen35ba3b_target_test
  local extra=()
  for q in Q35_Q4 Q35_Q8 Q35_Q4KM; do
    (cd "$src" && GUFO_QWEN35BA3B_MODEL=${!q} timeout 1800 "$target35") \
      > "$out/logs/qwen35ba3b_target_test.$q.log" 2>&1
    local code=$?
    extra+=("| qwen35ba3b_target_test ($(basename "${!q}")) | $([ $code = 0 ] && echo passed || echo "failed ($code)") |")
    [ $code = 0 ] || rc=1
  done
  # Kernel scratch, checked on the CI binaries rather than the test tree. Gufo's
  # allowance file predates some kernels' clang 24 scratch, so a kernel over it
  # passes when it is no worse than on main. After a rebase, kernels that Gufo
  # itself changed between main's base and staging's may grow too; those pass
  # when no file Strycast changes names them (kernel_scratch.py).
  local check=("$venv/bin/python" "$src/tools/ci/check-kernel-resources.py"
               --bundler "$TOOLCHAIN/clang-offload-bundler")
  local elf=bin/libexec/gufo summary bases
  if "${check[@]}" --baseline "$src/tools/ci/kernel-resources.json" "$head_bundle/$elf" \
       > "$out/logs/kernel-resources.log" 2>&1; then
    extra+=("| kernel scratch against the allowance file | passed |")
  else
    summary=$(tail -1 "$out/logs/kernel-resources.log")
    local upstream=()
    if bases=$(gufo_bases); then
      read -ra upstream <<< "--upstream $bases"
    fi
    if "$venv/bin/python" "$src/tools/nightly/kernel_scratch.py" --bundler "$TOOLCHAIN/clang-offload-bundler" \
         "${upstream[@]}" "$head_bundle/$elf" "$base_bundle/$elf" > "$out/logs/kernel-resources-main.log" 2>&1; then
      extra+=("| kernel scratch | passed: $(tail -1 "$out/logs/kernel-resources-main.log") ($summary against the allowance file) |")
    else
      extra+=("| kernel scratch | failed: $(tail -1 "$out/logs/kernel-resources-main.log") |")
      rc=1
    fi
  fi
  python3 "$src/tools/nightly/ctest_report.py" "$out/ctest.xml" "${extra[@]}" >> "$report"
  [ $rc = 0 ] || fail "GPU tests"
}

# 2. Gufo's functional suite on its own models, full tier, timed against main.
functional() {
  log "functional suite"
  if [ $venv_rc != 0 ]; then
    fail "functional suite setup"
    return
  fi
  # The planner picks models from changed paths; these two select every model.
  # filter_plan.py keeps Strycast's nightly models (the report names the others
  # as not run) and records the revisions, as for a pull request.
  if ! python3 "$src/tests/functional/devlab_plan.py" nightly/full src/models/qwen/engine.cpp --tier full \
       --output "$out/functional-plan.json" > "$out/logs/functional-plan.log" 2>&1 ||
     ! python3 "$src/tools/nightly/filter_plan.py" "$out/functional-plan.json" "$base_revision" "$sha" \
       >> "$out/logs/functional-plan.log" 2>&1; then
    fail "functional plan"
    return
  fi
  "$venv/bin/python" "$src/tests/functional/devlab_run.py" --plan "$out/functional-plan.json" \
    --assets "$FUNCTIONAL_ASSETS" --binary "$head_gufo" --base-binary "$base_gufo" \
    --output "$out/functional-results" --report "$out/functional-report" --logs "$out/logs/functional" \
    > "$out/logs/functional.log" 2>&1
  local rc=$?
  cp "$out/functional-results/summary.json" "$out/functional-report/" 2>/dev/null
  render_functional() {
    python3 "$src/tests/functional/report.py" --plan "$out/functional-plan.json" \
      --results "$out/functional-report" --authorize success \
      --smoke "$([ $rc = 0 ] && echo success || echo failure)" --run-url "$RUN_URL" \
      --comment "$out/functional.md" --status "$out/functional.env" >> "$out/logs/functional-report.log" 2>&1
  }
  render_functional
  # Two paired repeats per side can both land on the slow side of a bimodal
  # startup phase: a model whose phases came out slower is timed again with six
  # repeats, and that timing counts.
  local again=
  if [ $rc = 0 ] && ! grep -q '^state=success$' "$out/functional.env" && ! late "the second functional timing"; then
    log "time the slower functional models again"
    again=$("$venv/bin/python" "$src/tools/nightly/retime_functional.py" --plan "$out/functional-plan.json" \
      --report "$out/functional-report" --assets "$FUNCTIONAL_ASSETS" --binary "$head_gufo" \
      --base-binary "$base_gufo" --logs "$out/logs/functional" 2>> "$out/logs/functional.log")
    [ -n "$again" ] && render_functional
  fi
  { echo "### Gufo functional suite"; echo
    [ -n "$again" ] && echo "Timed again with six repeats after a first slower verdict, that timing counts: $(sed 's/.*/`&`/' <<< "$again" | paste -sd, - | sed 's/,/, /g')" && echo
    grep -v '^<!-- devlab-functional -->$' "$out/functional.md"; echo; } >> "$report"
  grep -q '^state=success$' "$out/functional.env" || rc=1
  [ $rc = 0 ] || fail "functional suite"
}

# 3. Benchmarks: every Gufo table of the Strycast models, compared with the
# committed artifacts.
benchmarks() {
  log "benchmarks"
  # The memory tables read hipMemGetInfo from the CLR the bundle runs on.
  local py="env GUFO_HIP_LIBRARY=$ROCM_PATH/lib/libamdhip64.so $TOOLCHAIN/run-rocm10.sh $BENCH_PYTHON"
  local art=$out/bench
  local c35=$src/docs/internal/models/qwen3.6-35b-a3b/artifacts corn=$src/docs/internal/models/ornith-1.5-122b/artifacts
  mkdir -p "$art/35b" "$art/ornith"
  # Speculative concurrency tables check their outputs against AR C1 hashes,
  # recorded first with a one-user AR variant of the DFlash2 table.
  python3 - "$c35/bench.json" "$out/bench-arhash.json" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
table = dict(config['tables']['multi-dflash2'], modes=['ar'], concurrency=[1],
             cache_prompt=False, prefill_first=False)
config['tables'] = {'multi-dflash2': table}
json.dump(config, open(sys.argv[2], 'w'), indent=1)
PY
  # Only Q6, the variant production served and the GPU tests load, keeps the
  # 128K depth: it is about 40% of a single-user table's time. The other
  # variants stop at 64K; the comparison skips rows a night did not measure.
  local f
  for f in bench.json bench-mtp.json; do
    python3 - "$c35/$f" "$out/short-$f" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
for table in config['tables'].values():
    if 'depths' in table:
        table['depths'] = [depth for depth in table['depths'] if depth <= 65536]
json.dump(config, open(sys.argv[2], 'w'), indent=1)
PY
  done
  cfg35() { if [ "$1" = q6 ]; then echo "$c35/$2"; else echo "$out/short-$2"; fi; }
  local -A gguf=([q4]=$Q35_Q4 [q6]=$Q35_Q6 [q8]=$Q35_Q8 [q4km]=$Q35_Q4KM)
  local measuring_again=
  bench_failed() {
    # Rows that fail when measured again keep their first value, which
    # compare_bench.py still judges. Later repetitions use other prompts, and
    # the repetition corpus can stop at EOS on them (Ornith, 2026-11-03).
    if [ -n "$measuring_again" ]; then log "$1: a row failed when measured again; its first value stands"
    else fail "$1"; fi
  }
  mb35() {
    $py tools/bench/model-bench.py --model qwen3.6-35b-a3b --gufo "$head_gufo" --config "$2" \
      --artifacts-dir "$art/35b" --log-dir "$out/logs/bench" --gguf "$1=${gguf[$1]}" --draft "$Q35_DRAFT" \
      run --target gufo --table "$3" "${@:4}" >> "$out/logs/bench.log" 2>&1 || bench_failed "benchmark $3"
  }
  mbo() {
    $py tools/bench/model-bench.py --model ornith-1.5-122b --gufo "$head_gufo" --config "$1" \
      --artifacts-dir "$art/ornith" --log-dir "$out/logs/bench" --gguf "q4km=$ORNITH_GGUF" \
      run --target gufo --table "$2" "${@:3}" >> "$out/logs/bench.log" 2>&1 || bench_failed "benchmark Ornith $2"
  }
  cd "$src" || return
  for v in q4 q6 q8 q4km; do
    late "benchmarks from 35B $v" && return
    log "35B $v"
    mb35 $v "$(cfg35 $v bench.json)" single-ar-$v
    mb35 $v "$(cfg35 $v bench.json)" single-dflash2-$v
    [ $v = q4km ] || mb35 $v "$(cfg35 $v bench-mtp.json)" single-mtp-$v
    mb35 $v "$out/bench-arhash.json" multi-dflash2-$v
    mb35 $v "$c35/bench.json" multi-ar-$v
    mb35 $v "$c35/bench.json" multi-dflash2-$v
    [ $v = q4km ] || mb35 $v "$c35/bench-mtp.json" multi-mtp-$v
    mb35 $v "$c35/bench.json" memory-$v
  done
  late "35B loading and Ornith benchmarks" && return
  $py tools/bench/model-bench.py --model qwen3.6-35b-a3b --gufo "$head_gufo" --config "$c35/bench.json" \
    --artifacts-dir "$art/35b" --log-dir "$out/logs/bench" --gguf "q4=$Q35_Q4" --gguf "q6=$Q35_Q6" \
    --gguf "q8=$Q35_Q8" --gguf "q4km=$Q35_Q4KM" --draft "$Q35_DRAFT" \
    run --target gufo --table loading >> "$out/logs/bench.log" 2>&1 || fail "benchmark loading"
  log "Ornith"
  mbo "$corn/bench.json" single-ar-q4km
  mbo "$corn/bench-mtp.json" single-mtp-q4km
  mbo "$corn/bench.json" memory-q4km
  mbo "$corn/bench.json" loading
  local groups=("Qwen3.6 35B-A3B" "$c35" "$art/35b" "Ornith 1.5 122B" "$corn" "$art/ornith")
  # A table that regressed is measured once more, and the better value counts:
  # concurrent tables move up to 10% between two runs of one binary. Single-user
  # rows are one sample each and some sit at one of two levels from run to run
  # (Ornith pp at 8K: 940 or 981 tok/s on one binary), so they are measured
  # twice more on the same prompts, and the best of the three counts. A mean
  # over other prompts (--repetitions) cannot recover a slow first run.
  # Multi-user MTP tables are measured twice more too. With identical prompts
  # the users decode in step and share their experts' weight reads, so a
  # request that drafts before the others join the batch falls out of step and
  # slows the whole batch (35B Q8 repetition at 4 users: 144.5, 141.5 or
  # 130.6 tok/s on one binary). The repetitive workload now gives each user its
  # own prompt and holds within 3%; the mixed one still sends one prompt.
  python3 "$src/tools/nightly/compare_bench.py" --set-aside "$out/bench-retry.txt" "${groups[@]}" > /dev/null
  local index config table group pass passes
  measuring_again=1
  while read -r index config table; do
    group=$art/35b
    [ "$index" = 0 ] || group=$art/ornith
    passes=1
    [[ $table = single-* || $table = multi-mtp-* ]] && passes=2
    for ((pass = 1; pass <= passes; pass++)); do
      late "measuring $table again" && break 2
      log "measure $table again ($pass/$passes)"
      if [ "$config" = bench-arhash.json ]; then
        mb35 "${table##*-}" "$out/bench-arhash.json" "$table"
      elif [ "$index" = 0 ]; then
        mb35 "${table##*-}" "$(cfg35 "${table##*-}" "$config")" "$table"
      else
        mbo "$corn/$config" "$table"
      fi
      # Keep this pass's artifacts beside the first ones for compare_bench.py.
      if [ "$pass" -lt "$passes" ]; then
        mkdir -p "$group/again"
        if [[ $table = multi-mtp-* ]]; then
          # Multi-user artifacts are named by workload and end with the mode.
          mv -f "$group/multi-"*"-${table##*-}-gufo-mtp.json" "$group/again/" 2>/dev/null || true
        else
          mv -f "$group/${table%-*}"*"-${table##*-}-gufo.json" "$group/again/" 2>/dev/null || true
        fi
      fi
    done
  done < "$out/bench-retry.txt"
  measuring_again=
  python3 "$src/tools/nightly/compare_bench.py" "${groups[@]}" >> "$report" || fail "benchmark regressions"
  short_benchmarks
}

# The other models Strycast serves, Qwen3.8 27B and Flash-Next, at short context
# only: depths up to 4096 and up to 4 users. The same speed as the base bundle
# the same night, and speculative outputs equal to AR, are enough for them; the
# long-context rows stay with the 35B and Ornith. Each table is measured on the
# base bundle, then on this commit.
short_benchmarks() {
  local py="env GUFO_HIP_LIBRARY=$ROCM_PATH/lib/libamdhip64.so $TOOLCHAIN/run-rocm10.sh $BENCH_PYTHON"
  local art=$out/bench groups=()
  short_model() { # label docs-id speculative-mode table-suffix model-bench-arguments...
    local label=$1 model=$2 spec=$3 suffix=$4 config=$out/short-$2 entry arm bin file
    shift 4
    python3 "$src/tools/nightly/short_config.py" "$src/docs/internal/models/$model/artifacts/bench.json" \
      "$config" "$spec" || { fail "benchmark $label configuration"; return; }
    log "$label short-context benchmarks"
    # Each table but the AR hash one is measured twice on each bundle, in turn,
    # and the better value of each side counts (compare_bench.py reads the
    # first pass from again/): single-user rows are one sample each, and
    # Flash-Next MTP rows moved up to 25% between two runs.
    local passes pass dir marker
    for entry in arhash:multi-$spec short:single-ar short:single-$spec short:multi-$spec; do
      file=$config.json passes=2
      [ "${entry%%:*}" = arhash ] && file=$config-arhash.json passes=1
      for ((pass = 1; pass <= passes; pass++)); do
        late "$label ${entry#*:} benchmark" && return
        for arm in base head; do
          bin=$head_gufo
          [ $arm = base ] && bin=$base_gufo
          dir=$art/$model-$arm marker=$art/$model-$arm.pass
          mkdir -p "$dir/again"
          touch "$marker"
          $py tools/bench/model-bench.py --model "$model" --gufo "$bin" --config "$file" \
            --artifacts-dir "$dir" --log-dir "$out/logs/bench-$arm" "$@" \
            run --target gufo --table "${entry#*:}$suffix" >> "$out/logs/bench.log" 2>&1 ||
            fail "benchmark $label ${entry#*:} ($arm)"
          if [ "$pass" -lt "$passes" ]; then
            find "$dir" -maxdepth 1 -name '*-gufo*.json' -newer "$marker" -exec mv -f {} "$dir/again/" \;
          fi
        done
      done
    done
    groups+=("$label" "$art/$model-base" "$art/$model-head")
  }
  cd "$src" || return
  if [ -f "${QWEN27_GGUF:-}" ] && [ -f "${QWEN27_DFLASH:-}" ]; then
    short_model "Qwen3.8 27B Q4" qwen3.8-27b dflash2 -q4 --gguf "q4=$QWEN27_GGUF" --draft "$QWEN27_DFLASH"
  else
    fail "Qwen3.8 27B benchmarks: QWEN27_GGUF or QWEN27_DFLASH is missing"
  fi
  if [ -f "${FLASH_NEXT_GGUF:-}" ] && [ -f "${FLASH_NEXT_MTP:-}" ]; then
    short_model "Flash-Next Q4" qwen3.8-flash-next mtp "" --gguf "$FLASH_NEXT_GGUF" --mtp "$FLASH_NEXT_MTP"
  else
    fail "Flash-Next benchmarks: FLASH_NEXT_GGUF or FLASH_NEXT_MTP is missing"
  fi
  [ ${#groups[@]} -gt 0 ] || return
  python3 "$src/tools/nightly/compare_bench.py" --against-base "${groups[@]}" >> "$report" ||
    fail "short-context benchmark regressions"
}

# 4. Distribution arm: what each release declares (tools/distribution/arm.py).
# Load memory, KV per token, peak memory, smoke answers, draft == AR, the gates
# where the host has an oracle arm and one speed row, for the Strycast models
# and for the declared extensions on stock Gufo at this commit's tag. It writes
# distribution-results.json, which the launcher attaches to the nightly
# pre-release. It never fails the night: a problem fails the entries it
# touches, with its reason, and they show as not certified in the release.
distribution() {
  local tag stock_prefix='' stock_error='' root=${DIST_STOCK_ROOT:-$HOME/strycast-nightly/stock}
  tag=v$(cat "$src/version.txt")
  # Stock Gufo is built once per tag; the night after a rebase pays for it, so
  # it starts only with enough time left for it and a few entries.
  if [ -n "$deadline_at" ] && [ ! -f "$root/$tag/prefix/.complete" ] &&
     [ $((deadline_at - $(date +%s))) -lt 5400 ]; then
    stock_error="stock Gufo $tag was not built: too close to the deadline"
  else
    log "stock Gufo $tag"
    stock_prefix=$(TOOLCHAIN=$TOOLCHAIN bash "$src/tools/distribution/stock-gufo.sh" "$tag" "$root"                    2> "$out/logs/stock-gufo.log") ||
      { stock_prefix=''; stock_error="stock Gufo $tag did not build: $(tail -1 "$out/logs/stock-gufo.log")"; }
  fi
  log "distribution arm"
  # The arm reads model paths from the host settings by name.
  ( set -a
    # shellcheck source=/dev/null
    source "$config"
    set +a
    python3 "$src/tools/distribution/arm.py" --strycast-gufo "$head_gufo" --gufo-tag "$tag"       --stock-prefix "$stock_prefix" --stock-runner "$TOOLCHAIN/run-rocm10.sh"       --stock-build-error "$stock_error" --out "$out/distribution-results.json" --work "$out/distribution"       --commit "$sha" --run "$(basename "$out")" --deadline-at "${deadline_at:-0}"
  ) > "$out/logs/distribution.log" 2>&1
  python3 "$src/tools/distribution/arm_report.py" "$out/distribution-results.json" >> "$report" 2>> "$out/logs/distribution.log"
}

for i in "${!phases[@]}"; do
  phase=${phases[$i]}
  # The distribution arm is informational: past the deadline it is left out
  # without failing the night.
  if [ "$phase" = distribution ] && [ -n "$deadline_at" ] && [ "$(date +%s)" -gt "$deadline_at" ]; then
    log "distribution arm not run: past $deadline"
    continue
  fi
  late "$phase" && continue
  cd "$src" || exit 1
  $phase
  progress "$((i + 1))/${#phases[@]}" "$phase"
done

if [ ${#skipped[@]} -gt 0 ]; then
  { echo "### Not run"; echo; printf -- '- %s\n' "${skipped[@]}"; echo; } >> "$report"
  fail "phases skipped at the deadline"
fi
if [ ${#failures[@]} -eq 0 ]; then
  state=success description="GPU tests, functional suite and benchmarks passed"
else
  joined=$(printf '%s, ' "${failures[@]}")
  state=failure description="Failed: ${joined%, }"
fi
python3 - "$out/result.json" "$state" "$description" "$sha" <<'PY'
import json, sys
path, state, description, sha = sys.argv[1:]
json.dump({'state': state, 'description': description[:140], 'sha': sha}, open(path, 'w'), indent=1)
PY
log "$state: $description"
[ "$state" = success ]
