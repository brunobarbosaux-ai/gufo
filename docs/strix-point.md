# Strix Point (gfx1150)

Strix Point (Ryzen AI 300 series, Radeon 880M/890M) is the same RDNA 3.5 GPU as
Strix Halo with fewer compute units and two thirds of the registers per SIMD.
The Nix package, and so the release bundle and the container, carry gfx1150
code objects next to the gfx1151 ones, and the HIP runtime loads those of the
GPU it finds. To build for it yourself, see
[Build from source](install.md#build-from-source).

Strycast's kernels are tuned on gfx1151. On gfx1150 their minimum-occupancy
hints are scaled by two thirds (`src/runtime/hip/occupancy.hpp`), so each wave
keeps the registers it was tuned with instead of spilling.

Don't run a gfx1151-only build with `HSA_OVERRIDE_GFX_VERSION=11.5.1`: gfx1151
kernels that launch 1024 threads with more than 128 registers fail on gfx1150
with `HSA_STATUS_ERROR_INVALID_DISPATCH_PARAMETERS`. Raise the GPU memory limit
for large models (`ttm.pages_limit`; the kernel default is about half of RAM).

For Qwen4 35B-A3B, a 32 GiB `ttm.pages_limit=8388608` fits **112k context × 1
session**: its PLE n-gram table stays on SSD, so GTT holds the weights and stays
flat at ~31.4 GiB regardless of context. 256k needs **≥ 40 GiB**
(`ttm.pages_limit=10485760`). See the
[Qwen4 page](models/qwen4-35b-a3b.md#strix-point-gfx1150-radeon-890m).
