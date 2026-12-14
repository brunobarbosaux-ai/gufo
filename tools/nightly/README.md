# Nightly Strix Halo run

Each night at 01:00 a Strix Halo host tests the head of `staging`, so that a
promotion to `main` is ready to merge in the morning. The host's launcher
(outside this repository) fetches the portable Linux bundles CI built for
`staging` and for `main`, waits for a turn in the host's bench queue, and runs
[`run.sh`](run.sh) from a checkout of the commit:

1. **GPU tests.** It builds the test tree with the pinned ROCm 10.1 toolchain
   and runs every CTest test except MiniMax H3 and DeepSeek V4, whose weights
   are not on the host, and `qwen_mtp_reference_test`, whose fixtures come
   from another 27B checkpoint. `qwen35ba3b_target_test` also runs once for
   each 35B quantization. Tests whose model or reference files are not
   configured exit with 77 and are listed as skipped. Kernel scratch is checked
   on the CI binary: against Gufo's allowance file, or, for kernels already
   over it, against `main`. The night after a rebase, a kernel whose scratch
   grew passes when Gufo changed it between `main`'s base and the new one and
   no file Strycast changes names it ([`kernel_scratch.py`](kernel_scratch.py)).
2. **Gufo's functional suite.** The full tier on Gufo's own models
   (Flash-Next, 27B, Embedding Gemma 2, Qwen3 ASR and the three TTS
   variants), using the `staging` bundle, with server phases timed against
   the `main` bundle. [`filter_plan.py`](filter_plan.py) keeps exactly these
   models: models Gufo adds later and the NPU modes (the host boots with
   `amd_iommu=off`, so the NPU cannot be opened) are listed as not run. A model whose phases come out slower in both paired
   repeats is timed again with six repeats by
   [`retime_functional.py`](retime_functional.py), and that timing counts:
   some startup phases are bimodal on either binary, so two repeats can both
   land slow by chance.
3. **Benchmarks.** Every Gufo table of the Strycast models, measured with the
   `staging` bundle and compared with the committed artifacts by
   [`compare_bench.py`](compare_bench.py). A night fails when a value drops by
   more than 3% (single-user AR), 8% (speculative and multi-user tables), 15%
   or 2 s (loading) or 0.5 GiB (memory), or when a speculative completion
   differs from AR. A single-user or multi-user table that regressed is
   measured once more and the better value counts, since concurrent tables
   move up to 10% between two runs of one binary. A single-user table is
   measured twice more on the same prompts and the best of the three counts,
   since each of its rows is a single sample and some rows sit at one of two
   levels from run to run (Ornith prefill at 8K: 940 or 981 tok/s on one
   binary). Multi-user MTP tables are also measured twice more: when every
   user sends the same prompt, their rows decode in step, and a request that
   drafts before the others join the batch moves the batch to a slower level
   (35B Q8 at 4 users: 144.5, 141.5 or 130.6 tok/s on one binary). The 35B
   repetitive workload now gives each user its own prompt, which holds within
   3%; the mixed workload still sends one prompt to all. An artifact a later
   run does not write keeps an earlier measurement.
4. **Short-context benchmarks.** The other models Strycast serves, Qwen3.8
   27B Q4 with DFlash2 and Flash-Next Q4 with MTP, at depths up to 4096 and
   up to 4 users only ([`short_config.py`](short_config.py)). Each table is
   measured on the `main` bundle, then on `staging`, the same night. The
   night fails past the same tolerances, or when a speculative completion
   differs from AR. Long contexts stay with the 35B and Ornith.

5. **Distribution arm.** What each release declares
   ([`tools/distribution`](../distribution/README.md#the-nightly-arm)): load
   memory, KV per token, peak memory, smoke answers, draft against plain
   decoding, the G4/G5 gates where the host has a captured llama.cpp arm, and
   one speed row, for the Strycast models on this commit's bundle and for the
   declared extensions installed by digest on stock Gufo at its tag. It writes
   `distribution-results.json`, which the launcher attaches to the `nightly`
   pre-release. It is informational: it never fails the night, and past the
   deadline it is left out.

Phases still pending at the host's deadline (08:00, `NIGHTLY_DEADLINE` in the
launcher's environment) are skipped, which fails the night, so the host is back
in production soon after.

The launcher then reports to GitHub:

- the `nightly/athena` status on the `staging` commit, required to merge into
  `main`;
- the report as a comment on the `staging` → `main` promotion PR, which it
  opens when `staging` is ahead, with the `gpu-checked` label when the night
  passed;
- after a passing night, the bundle as the rolling
  [`nightly`](https://github.com/slimsami/strycast/releases/tag/nightly)
  pre-release. When that tree reaches `main`, the release workflow attaches
  the same bundle to the release.

A night is skipped when `staging` has not moved since the last run.

## gfx1150 row (Strix Point)

The same night, a Radeon 890M (gfx1150) host runs a short check of the same
`staging` commit with [`gfx1150.sh`](gfx1150.sh). CI builds no gfx1150
bundle, so the host builds `gufo` for gfx1150 itself, at `staging` and at
`main`, in a CPU-only bench-queue job beside production. A second job then
stops the host's serving units for about 25 minutes and, on one session with
a 64K context, serves:

- Qwen4 35B-A3B UD-Q4_K_XL with MTP on both builds, and without MTP on
  `staging`;
- Qwen3.6 35B-A3B UD-Q4_K_XL with DFlash2 on both builds.

Each server answers six short prompts and two long ones (about 2K and 8K
tokens) greedily ([`served_requests.py`](served_requests.py)).
[`gfx1150_report.py`](gfx1150_report.py) fails the row when:

- a model does not load, or uses more than 0.5 GiB more GPU memory than on
  `main`;
- an answer differs between `staging` and `main`, or between MTP and plain
  decoding;
- Qwen4's decode or 8K prefill speed drops by more than 8% against `main`
  (a drop is measured once more on both builds and the better value counts);
- a server log shows an HSA dispatch error.

Last, in the same window, it runs the distribution arm's gfx1150 entries
(`archs` in [`arm.json`](../distribution/arm.json)) on the `staging` build:
`arm.py --arch gfx1150` measures them as on Athena and writes
`distribution-results.json`. Like on Athena, the arm never changes the row's
result.

Its launcher sets the `nightly/gfx1150` status and posts its own comment on
an open promotion PR. The row is informational: it neither labels the PR nor
publishes the nightly pre-release. It only attaches the arm's results to that
pre-release as `distribution-results-gfx1150.json`, replacing the previous
night's; the release workflow merges them into the per-quant table when they
are for the tree it releases.

## Host settings

`run.sh --config FILE` reads these variables. For a manual run, `--phases`
picks some of `gpu_tests`, `functional`, `benchmarks` and `distribution`.

| Variable | Meaning |
| --- | --- |
| `TOOLCHAIN` | Directory with `configure-rocm10.sh`, `run-rocm10.sh`, `rocm10-link.sh` and `clang-offload-bundler` |
| `ROCM_PATH` | The ROCm 10.1 CLR the test binaries run against |
| `BENCH_PYTHON` | Python for `model-bench.py`, run under `run-rocm10.sh` |
| `Q35_Q4`, `Q35_Q6`, `Q35_Q8`, `Q35_Q4KM`, `Q35_DRAFT` | Qwen3.6 35B-A3B files and its DFlash2 draft, as in its guide |
| `ORNITH_GGUF` | Ornith 1.5 122B Q4_K_M |
| `QWEN27_GGUF`, `QWEN27_DFLASH` | Qwen3.8 27B UD-Q4_K_XL and its DFlash2 draft |
| `QWEN27_Q8_GGUF` | Qwen3.8 27B UD-Q8_K_XL, for the distribution arm |
| `QWEN4_GGUF` | Qwen4 35B-A3B UD-Q4_K_XL (first shard), for the distribution arm |
| `FLASH_NEXT_GGUF`, `FLASH_NEXT_MTP` | Qwen3.8 Flash-Next UD-Q4_K_XL (first shard) and its shared Q8_0 MTP head |
| `EMBEDDING_ROOT`, `ASR_ROOT` | Embedding Gemma 2 and Qwen3 ASR snapshots |
| `FUNCTIONAL_ASSETS` | JSON mapping each `tests/functional/devlab.json` asset to its directory |
| `FLASH_NEXT_IQ4XS_GGUF` | Flash-Next UD-IQ4_XS (first shard), for the distribution arm |
| `FLASH_NEXT_DFLASH` | Flash-Next DFlash2 drafter (`Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`), for the distribution arm |
| `FLASH_NEXT_D31_IQ4XS_GGUF` | Flash-Next Unsloth Dynamic 3.1 UD-IQ4_XS (revision `d9620119`), first shard, for the distribution arm |
| `DIST_ORACLE_DIR` | Captured llama.cpp arms for the distribution arm's gates, one directory per `oracle` of `tools/distribution/arm.json` |
| `DIST_STOCK_ROOT` | Optional: where stock Gufo is built per tag (default `~/strycast-nightly/stock`) |

### gfx1150 row

`gfx1150.sh --config FILE` reads these variables.

| Variable | Meaning |
| --- | --- |
| `ROCM_PATH` | ROCm 10.1 with the gfx1150 BLAS libraries (AMD's packages) |
| `XILINX_XRT` | Optional XRT prefix for the NPU backend's headers and libraries |
| `QWEN4_GGUF` | First shard of Qwen4 35B-A3B UD-Q4_K_XL |
| `Q35_GGUF` | Qwen3.6 35B-A3B UD-Q4_K_XL (also the distribution arm's `Q35_Q4` unless that is set) |
| `Q35_DRAFT` | Its DFlash2 draft |
| `SERVING_UNITS` | A command printing the serving units to stop during the window |
