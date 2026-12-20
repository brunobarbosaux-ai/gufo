#!/usr/bin/env bash
# Build and install stock Gufo at a release tag with the nightly's pinned ROCm
# 10.1 toolchain, once per tag: the distribution arm installs extensions into
# it as modules, so it needs the installed SDK as well as the binary.
#
# Usage: stock-gufo.sh TAG ROOT
#   TAG   Gufo release tag, e.g. v0.41.0
#   ROOT  cache directory; the result is ROOT/TAG/prefix (bin/gufo, lib/gufo/sdk)
# Environment: TOOLCHAIN (configure-rocm10.sh, rocm10-link.sh, rocm10-headers).
#
# Prints the prefix on success. A finished prefix is reused as is.
set -uo pipefail
tag=$1 root=$2
: "${TOOLCHAIN:?TOOLCHAIN must name the pinned toolchain directory}"
dir=$root/$tag src=$root/$tag/src tree=$root/$tag/src/build/stock prefix=$root/$tag/prefix
if [ -f "$prefix/.complete" ] && [ -x "$prefix/bin/gufo" ]; then
  echo "$prefix"
  exit 0
fi
mkdir -p "$dir"
log=$dir/build.log
: > "$log"
if [ ! -d "$src/.git" ]; then
  git clone --quiet --depth 1 --branch "$tag" https://github.com/gufo-org/gufo.git "$src" >> "$log" 2>&1 ||
    { echo "cloning Gufo $tag failed (see $log)" >&2; exit 1; }
fi

# The same flags as the nightly's GPU test build (tools/nightly/run.sh): the
# pinned runtime's link flags, the per-library ROCm headers of the Nix store,
# XRT and libuuid for the NPU runtime, and the pinned Rust toolchain.
flags=$(bash "$TOOLCHAIN/rocm10-link.sh")
incs="-isystem $TOOLCHAIN/rocm10-headers/include"
for p in clr-10.1 hipblas-10.1 hipblas-common-10.1 hipblaslt-gfx1151-10.1 rocblas-gfx1151-10.1 \
         rocsolver-gfx1151-10.1 rocm-core-10.1 rocprofiler-register-10.1; do
  for d in /nix/store/*-"$p"; do [ -d "$d/include" ] && incs="$incs -isystem $d/include"; done
done
if [ -z "${XILINX_XRT:-}" ]; then
  for d in /nix/store/*-xrt-amdxdna-*/opt/xilinx/xrt; do
    [ -f "$d/include/xrt/xrt_bo.h" ] && export XILINX_XRT=$d
  done
fi
for d in /nix/store/*-util-linux-minimal-*-dev; do [ -f "$d/include/uuid/uuid.h" ] && incs="$incs -isystem $d/include"; done
for d in /nix/store/*-util-linux-minimal-*-lib; do
  [ -f "$d/lib/libuuid.so" ] && flags="$flags -L$d/lib -Wl,-rpath,$d/lib"
done
# Gufo v0.42+ finds libuuid with find_path/find_library (REQUIRED).
for d in /nix/store/*-util-linux-minimal-*-dev /nix/store/*-util-linux-minimal-*-lib; do
  { [ -f "$d/include/uuid/uuid.h" ] || [ -f "$d/lib/libuuid.so" ]; } &&
    export CMAKE_PREFIX_PATH="$d${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
done
rust=()
[ -x "$HOME/.cargo/bin/cargo" ] &&
  rust=(-DCARGO_EXECUTABLE="$HOME/.cargo/bin/cargo" -DRUSTC_EXECUTABLE="$HOME/.cargo/bin/rustc")

{ bash "$TOOLCHAIN/configure-rocm10.sh" "$src" stock &&
  cmake -S "$src" -B "$tree" -DCMAKE_EXE_LINKER_FLAGS="$flags" -DCMAKE_SHARED_LINKER_FLAGS="$flags" \
    -DCMAKE_MODULE_LINKER_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$incs" "${rust[@]}"; } >> "$log" 2>&1 ||
  { echo "configuring Gufo $tag failed (see $log)" >&2; exit 1; }
nice -n 10 cmake --build "$tree" -j"$(nproc)" >> "$log" 2>&1 ||
  { echo "building Gufo $tag failed (see $log)" >&2; grep -E "error:|FAILED:" "$log" | sort -u | head -10 >&2; exit 1; }
rm -rf "$prefix"
cmake --install "$tree" --prefix "$prefix" >> "$log" 2>&1 ||
  { echo "installing Gufo $tag failed (see $log)" >&2; exit 1; }
[ -d "$prefix/lib/gufo/sdk" ] || { echo "Gufo $tag installed no SDK" >&2; exit 1; }
touch "$prefix/.complete"
echo "$prefix"
