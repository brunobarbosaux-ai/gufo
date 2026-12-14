#!/usr/bin/env bash
# Nightly gfx1150 (Strix Point) row: a short check of a staging commit on a
# Radeon 890M host, next to the Strix Halo run (run.sh). Run by the host's
# nightly launcher inside bench-queue jobs, from a checkout of the commit.
#
# Usage: gfx1150.sh --config FILE --phase build|test --base REV --base-tree DIR --out DIR
#   --phase build   build gufo for gfx1150 at this commit (build/gfx1150) and
#                   at REV in the worktree DIR; CPU only, beside production
#   --phase test    in a GPU window (the host's serving units stopped, then
#                   restarted, about 25 minutes): load each model on both builds, compare the
#                   greedy answers and Qwen4's speed, write result.json and
#                   report.md (gfx1150_report.py), then run the distribution
#                   arm's gfx1150 entries on this commit's build
#                   (distribution-results.json, informational)
#
# Config variables: ROCM_PATH (ROCm 10.1 with gfx1150 libraries), optional
# XILINX_XRT, QWEN4_GGUF, Q35_GGUF, Q35_DRAFT, and SERVING_UNITS, a command
# that prints the serving units to stop. The distribution arm reads the model
# paths its gfx1150 entries name (tools/distribution/arm.json); Q35_Q4
# defaults to Q35_GGUF. See tools/nightly/README.md.
set -uo pipefail

while [ $# -gt 0 ]; do
  case $1 in
    --config) config=$2 ;;
    --phase) phase=$2 ;;
    --base) base=$2 ;;
    --base-tree) base_tree=$2 ;;
    --out) out=$2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
# shellcheck source=/dev/null
source "$config"
# CMake finds XRT through the environment.
[ -n "${XILINX_XRT:-}" ] && export XILINX_XRT
src=$(git rev-parse --show-toplevel)
sha=$(git rev-parse HEAD)
mkdir -p "$out"
out=$(cd "$out" && pwd)
export PATH=$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib
unset HSA_OVERRIDE_GFX_VERSION
head_gufo=$src/build/gfx1150/gufo
base_gufo=$base_tree/build/gfx1150/gufo
port=8296

log() { echo "== $(date '+%F %T') $*" | tee -a "$out/run.log"; }
progress() { if command -v llq >/dev/null; then llq progress "$@" >/dev/null 2>&1; fi; }

build() {  # tree label
  local tree=$1 b=$1/build/gfx1150 xrt=()
  if [ -n "${XILINX_XRT:-}" ]; then
    xrt=("-DCMAKE_BUILD_RPATH=$ROCM_PATH/lib;$XILINX_XRT/lib" "-DCMAKE_EXE_LINKER_FLAGS=-L$XILINX_XRT/lib"
         "-DCMAKE_SHARED_LINKER_FLAGS=-L$XILINX_XRT/lib" "-DCMAKE_MODULE_LINKER_FLAGS=-L$XILINX_XRT/lib")
  fi
  mkdir -p "$tree/build"
  if [ ! -f "$b/build.ninja" ]; then
    cmake -S "$tree" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF \
      -DENGINE_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1150 \
      -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_CXX_FLAGS="-isystem $ROCM_PATH/include" "${xrt[@]}" \
      > "$out/configure-$2.log" 2>&1 || { log "configure $2 failed"; return 1; }
  fi
  local start=$SECONDS
  nice -n 10 ninja -C "$b" -j "$(nproc)" gufo gufo-server > "$out/build-$2.log" 2>&1 ||
    { log "build $2 failed"; grep -m5 -B2 -A6 'error' "$out/build-$2.log"; return 1; }
  log "built $2 ($("$b/gufo" --version 2>&1 | grep -m1 '^gufo version')) in $((SECONDS - start)) s"
}

if [ "$phase" = build ]; then
  if [ -d "$base_tree" ]; then
    git -C "$base_tree" checkout -q --force --detach "$base"
  else
    git -C "$src" worktree add -q --detach "$base_tree" "$base"
  fi
  build "$src" head && build "$base_tree" base
  exit
fi

# The test phase: a GPU window.
stopped=()
server=
gtt_file=$(ls /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
gtt_base=
gtt() { cat "$gtt_file" 2>/dev/null || echo 0; }
# Waits, up to 3 minutes, until no process holds /dev/kfd and GTT use is back
# within 1 GiB of its level when the window opened. Loading a model while the
# previous process's GPU memory is still being torn down wedged the 890M on
# 2026-12-12 (MES ring buffer full; only a reboot recovered it).
gpu_released() {
  for _ in $(seq 1 90); do
    if ! fuser -s /dev/kfd 2>/dev/null &&
      { [ -z "$gtt_base" ] || [ "$(gtt)" -le $((gtt_base + 1073741824)) ]; }; then
      return 0
    fi
    sleep 2
  done
  log "the GPU was not released after 3 minutes (/dev/kfd held by:$(fuser /dev/kfd 2>/dev/null), GTT $(($(gtt) >> 20)) MiB)"
  return 1
}
stop_server() {  # SIGTERM, then SIGKILL after a minute; always reaps it
  [ -n "$server" ] || return 0
  kill "$server" 2>/dev/null
  for _ in $(seq 1 30); do
    kill -0 "$server" 2>/dev/null || break
    sleep 2
  done
  kill -9 "$server" 2>/dev/null
  wait "$server" 2>/dev/null
  server=
}
restore() {
  stop_server
  [ ${#stopped[@]} -gt 0 ] || return 0
  gpu_released || log "starting the serving units anyway"
  log "starting ${stopped[*]}"
  sudo -n systemctl --no-block start "${stopped[@]}"
}
trap restore EXIT
trap 'exit 143' TERM INT

for _ in $(seq 1 90); do  # let requests in flight finish, up to 15 minutes
  busy=$(curl -s -m 3 localhost:8010/health |
    python3 -c 'import json, sys; print(json.load(sys.stdin).get("in_flight_total", 0))' 2>/dev/null || echo 0)
  [ "$busy" = 0 ] && break
  log "$busy requests in flight, waiting"
  sleep 10
done
for unit in $($SERVING_UNITS); do
  systemctl is-active --quiet "$unit" && stopped+=("$unit")
done
if [ ${#stopped[@]} -gt 0 ]; then
  log "stopping ${stopped[*]}"
  sudo -n systemctl --no-block stop "${stopped[@]}"
  for _ in $(seq 1 60); do
    systemctl is-active --quiet "${stopped[@]}" || break
    sleep 2
  done
  gpu_released
fi
gtt_base=$(gtt)

measure() {  # label gufo model [serve args...]; output greedy-<label>.json
  local label=$1 gufo=$2 model=$3
  shift 3
  [ -x "$gufo" ] || { log "$label: no binary"; return 1; }
  "$gufo" serve --host 127.0.0.1 --port $port --sessions 1 llm --model "$model" --served-model-name t \
    --context 65536 "$@" > "$out/serve-$label.log" 2>&1 &
  server=$!
  for _ in $(seq 1 300); do
    curl -sf localhost:$port/v1/models > /dev/null && break
    kill -0 "$server" 2>/dev/null || break
    sleep 2
  done
  if curl -sf localhost:$port/v1/models > /dev/null; then
    python3 -I "$src/tools/nightly/served_requests.py" --port $port --out "$out/greedy-$label.json" 2>&1 |
      sed "s/^/$label: /" | tee -a "$out/run.log"
  else
    log "$label: the server did not come up"
  fi
  stop_server
  gpu_released
}

mtp=(--speculative mtp)
dflash2=(--speculative dflash2 --dflash-model "$Q35_DRAFT")
steps=(
  "qwen4-mtp-base|$base_gufo|$QWEN4_GGUF|mtp"
  "qwen4-mtp-head|$head_gufo|$QWEN4_GGUF|mtp"
  "qwen4-ar-head|$head_gufo|$QWEN4_GGUF|"
  "q35-dflash2-base|$base_gufo|$Q35_GGUF|dflash2"
  "q35-dflash2-head|$head_gufo|$Q35_GGUF|dflash2"
)
n=0
for step in "${steps[@]}"; do
  IFS='|' read -r label gufo model mode <<< "$step"
  case $mode in
    mtp) measure "$label" "$gufo" "$model" "${mtp[@]}" ;;
    dflash2) measure "$label" "$gufo" "$model" "${dflash2[@]}" ;;
    *) measure "$label" "$gufo" "$model" ;;
  esac
  n=$((n + 1))
  progress "$n/${#steps[@]}" "$label"
done
# A speed drop is measured once more on both builds; the better value counts.
if ! python3 -I "$src/tools/nightly/gfx1150_report.py" --dir "$out" --speed-check; then
  log "Qwen4 speed dropped past the tolerance, measuring again"
  measure qwen4-mtp-base-again "$base_gufo" "$QWEN4_GGUF" "${mtp[@]}"
  measure qwen4-mtp-head-again "$head_gufo" "$QWEN4_GGUF" "${mtp[@]}"
fi
python3 -I "$src/tools/nightly/gfx1150_report.py" --dir "$out" --sha "$sha" \
  --base-revision "$(git -C "$base_tree" rev-parse HEAD)" | tee -a "$out/run.log"

# The distribution arm's gfx1150 entries (tools/distribution/arm.py) on this
# commit's build: load memory, KV per token, peak memory, smoke answers, draft
# == AR and one speed row, for the release's per-quant table. The launcher
# attaches the file to the nightly pre-release as
# distribution-results-gfx1150.json. Informational: it never changes the
# row's result.
log "distribution arm"
( set -a
  # shellcheck source=/dev/null
  source "$config"
  Q35_Q4=${Q35_Q4:-${Q35_GGUF:-}}
  set +a
  python3 -I "$src/tools/distribution/arm.py" --arch gfx1150 --strycast-gufo "$head_gufo" \
    --gufo-tag "v$(cat "$src/version.txt")" --out "$out/distribution-results.json" \
    --work "$out/distribution" --commit "$sha" --run "$(basename "$out")"
) > "$out/distribution.log" 2>&1 || log "the distribution arm exited with $?"
python3 -I "$src/tools/distribution/arm_report.py" "$out/distribution-results.json" \
  distribution-results-gfx1150.json >> "$out/report.md" 2>> "$out/distribution.log"
