# Flint 40B benchmarks

AMD Strix Halo `gfx1151` (124 GB unified memory), ROCm 7.2.1. Flint 40B is the
256-expert top-6 attention-only model (49 layers, hidden 2048, 32 query heads
over 4 KV heads at head_dim 128, sliding window 513, 14 global/NoPE layers).
Status: **serve path and deployment complete (Phases 0–6)** — graph-captured
decode, deterministic fused-MoE, online-tile attention routing, epilogue-fused
residuals, ring KV, and the G10/G11 deployment gates. Optimization plan and
progress log:
`Kazoku-system-prompts/infra/strix-halo/flint-optimization-plan.md` (the
companion requirements and ceilings docs live beside it). Upstream readiness:
[UPSTREAM-PR.md](UPSTREAM-PR.md).

All serve tables: greedy (T=0), HTTP chat completions, `-c 32768`, firmware
Performance mode, `fj4_bench.py` protocol (edge/Tctl/power sampled per run;
prefill = prompt_tokens/TTFT, decode = (completion−1)/(T_last−T_first)).
Positive gain favors Gufo.

## F-J4 serve cells — IQ4_XS (`RecursiveSI_flint-IQ4_XS.gguf`, bartowski)

2026-10-25, `feat/flint-ar` `65fc4f08`, means of 3 after a 1×long warm-up
(sustained: Tctl 87–88 °C, edge 69–72 °C, 91–105 W, sclk 2900 MHz).

| Cell | Prompt tok | Prefill t/s | Decode t/s | llama.cpp b11804 (UD-Q6_K_XL) |
| --- | ---: | ---: | ---: | ---: |
| msg | 184 | 695.9 | 38.8 | 526.4 / 48.2 (Q6_K artifact) |
| doc | 6652 | 1439.7 | 20.6 | 1444.4 / 44.5 (Q6_K artifact) |
| long | 23586 | 1216.2 | 10.9 | 1131.3 / 38.8 (Q6_K artifact) |

Marginal prefill (long vs msg): ~817.4 t/s. Doc prefill is at llama.cpp
parity on the IQ4_XS artifact (1439.7 vs 1444.4 measured on Q6_K); long
prefill clears the ≥1200 floor.

## F-J4 re-record after the ring fix — IQ4_XS

2026-10-27, `feat/flint-ar` `4e7dfc25`, means of 3 after a warm-up, iGPU
DPM locked to `high` (EC power mode `performance`). Same artifact, `-c 32768`.

| Cell | Prompt tok | Prefill t/s | Decode t/s |
| --- | ---: | ---: | ---: |
| msg | 184 | 750.4 | **38.7** |
| doc | 6652 | 1717.0 | **20.6** |
| long | 23586 | 1394.0 | **10.9** |

Clears the revised §9 floor (38/20/10) and returns to the Phase-3 record
(38.8/20.6/10.9). Two independent gaps had to close:

- **Environmental (~1.0 t/s).** The pre-ring layout measured 37.8/19.4/10.1
  with the iGPU DPM level stuck at `auto`. Locking
  `power_dpm_force_performance_level=high` (EC power mode `performance`) took
  the same binary to 38.3/20.0/10.4. The Phase-3 record was measured with
  this setting active; it is now part of the reproduce recipe.
- **Ring (~0.7 t/s).** F-I2 allocated windowed layers
  `min(max_context, 513 + 1024) = 1537` rows, so every key access in the 35
  windowed-layer attention loops paid a runtime modulo. Rounding the ring up
  to a power of two (2048) and wrapping with a mask restored the loss;
  prefill also improved (doc 1653→1717, long 1345→1394). See the kernel
  history row below.

## F-J4 serve cells — UD-Q6_K_XL (`flint-UD-Q6_K_XL.gguf`)

2026-10-25, same binary, means of 2 (apples-to-apples against the llama.cpp
anchors, which were measured on this artifact).

| Cell | Prompt tok | Prefill t/s | Decode t/s | llama.cpp b11804 |
| --- | ---: | ---: | ---: | ---: |
| msg | 184 | 533.7 | 36.7 | 526.4 / 48.2 |
| doc | 6652 | 1165.4 | 19.7 | 1444.4 / 44.5 |
| long | 23586 | 1038.8 | 10.6 | 1131.3 / 38.8 |

Marginal prefill: ~955.5 t/s. **msg prefill beats the llama.cpp anchor**
(+1.4%). Decode is nearly quant-invariant (IQ4_XS → UD-Q6_K_XL is +60%
routed-FFN bytes yet decode moves −3/−5%), while prefill scales with bytes
(−15/−23%) — the decode bottleneck is structural, not weight-bandwidth.

## Prefill chunk sweep (F-L4)

| Config | Chunk | t/s | When |
| --- | --- | ---: | --- |
| UD-Q6_K_XL, pre-flash | 512 | 921.4 | 2026-10-24 W2 sweep |
| IQ4_XS, pre-flash | 512 | 1067.7 | 2026-10-24 (lever 1) |
| IQ4_XS, flash attention (2.6) | 512 | 1430.3 | 2026-10-24 |
| IQ4_XS, flash attention (2.6) | 1024 | **1603.1** | 2026-10-24 — the committed serve config |

Flash attention made attention cost linear (143→39 ms @512, 450→85 ms
@1024); router GEMM 82.2→18.6 ms/chunk (4.4×); grouped-WMMA MoE 4.06×.

## Kernel-change history (decode)

| Change | Commit | Effect |
| --- | --- | --- |
| HIP graph capture (3.1) | `605fe52e` | serve decode +67% (30.8→51.5 t/s @msg); one control write + one `hipGraphLaunch` per step |
| Deeper MoE decode kernels (3.2) | — | step 18.9→17.0 ms; FFN ~310 GB/s |
| **Deterministic fused-MoE accumulation (3.6)** | `9215b85b` | replaced per-row `atomicAdd` (wave-order float adds = run-to-run noise that flipped fragile argmax ties) with disjoint per-job partials + fixed-order reduce; serve wander/G8 flakiness eliminated in both KV modes |
| Global-layer routing (3.7) | `b3d39a38` | doc decode at `-c 8192`: 8.2→**20.7 t/s** (2.5×); spans >4096 always take the online-tile kernel |
| Residual-epilogue fusion (3.3) | `65fc4f08` | o-proj/dense-down/MoE-reduce store `residual + A·x` directly (~94 launches/step fewer); numerically transparent, perf neutral (recorded) |
| Ring rows rounded to a power of two (F-I2/F-J4) | `4e7dfc25` | windowed ring 1537→2048 rows and `position & (rows-1)` instead of `position % rows`: decode 37.3/19.1/9.8 → **38.7/20.6/10.9**, prefill doc +3.9% / long +3.6%; +73 MiB fp32 windowed planes at 32k |
| f16 KV cache (opt-in, `GUFO_FLINT_KV_F16=1`) | `4c17326d` | machinery + gates green, but A/B **negative for decode** (doc −10%, long −15%): decode is not KV-byte-bound. Stays opt-in; valid for per-session KV-arena halving |
| Flash-decode variants | — | all five rejected (recorded); fixed-LDS ladder remains for spans ≤4096 |

## Speculative decoding — DFlash2 (7.7 follow-up)

2026-10-29, `feat/flint-p7` `a21b3597` (release), iGPU DPM `high`. Target
`flint-UD-Q6_K_XL.gguf`, draft `Flint-DFlash2-*.gguf`. Battery = 5 prompts at
temp 1.0; depth curve = greedy (T=0), cold prefill, `-c 163840`, 3 runs. `-d`
is `--draft-tokens` (a cap under the adaptive policy).

**Draft quant** (battery, `-d 7`, adaptive, 3 runs):

| Draft | Size | Decode t/s | Acceptance |
| --- | ---: | ---: | ---: |
| plain | — | 53.7 | — |
| Q8_0 | 433 MB | 55.8 | 0.524 |
| Q6_K | 336 MB | 56.7 | 0.525 |
| Q5_K_M | 286 MB | **failed to load** | — |
| Q4_K_M | 240 MB | 55.5 | 0.514 |

The three that load are within run noise (55.5–56.7; the within-quant spread
exceeds the between-quant spread). **The draft quant is not the lever.** Q5_K_M
is a **loader gap**, not a perf result: `dflash_weights.cpp`
`IsSupportedMatrixType` accepts F32/BF16/Q8_0/Q4_K/Q6_K but **not Q5_K**, and
the Q5_K_M export stores its `selector_*` tensors as Q5_K.

**Draft length** (Q6_K, battery, adaptive, 3 runs):

| `-d` | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decode t/s | 42.8 | 53.2 | 55.7 | **59.8** | 56.2 | 57.4 | 58.0 |
| acceptance | 0.758 | 0.685 | 0.599 | 0.569 | 0.518 | 0.529 | 0.523 |

`-d 4` is the peak (1.11× over plain); the default `-d 7` is ~3% behind. `-d 1`
is pathological (0.80× — one draft token cannot amortise the verify round). The
d4-vs-d7 gap is within the run spread, so treat "4 is best" as suggestive.

**Depth curve** (Q6_K, greedy, cold prefill, 3 runs):

| Depth | plain prefill | plain decode | d4 prefill | d4 decode | d4/plain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1805.2 | 48.62 | 1691.7 | 45.07 | 0.93× |
| 8k | 1678.5 | 41.97 | 1607.9 | 36.87 | 0.88× |
| 32k | 1271.2 | 28.76 | 1230.8 | 24.48 | 0.85× |
| 64k | 925.0 | 19.95 | 917.2 | 14.35 | 0.72× |
| 131k | 607.5 | 12.45 | 606.4 | 7.25 | 0.58× |

**DFlash2 is a net loss at every depth on long prose, and the loss grows with
depth.** Prefill is unchanged (the draft is free at prefill). Acceptance is
roughly flat (~46–54%), so the loss is the **verify cost growing with depth**,
not acceptance collapse. The plain numbers match the post-Phase-7 record
(2k 48.6 vs 51.1, 8k 42.0 vs 43.4, 32k 28.8 vs 28.9), so the Phase 7 attention
work survived the strycast merge.

**Policy** (focused test, 8k and 16k, 3 runs):

| Arm | 8k | 16k |
| --- | ---: | ---: |
| plain | 41.97 | — |
| adaptive `-d 4` | 36.25 | 28.76 |
| fixed `-d 4` | 36.80 | 28.27 |
| **fixed `-d 3`** | **38.95** | **29.24** |

The policy **does** matter: `fixed -d 3` beats `adaptive -d 4` by 7.4% at 8k and
1.7% at 16k. The adaptive controller picks ~2.96 at 8k (from
`draft_proposed`/`draft_rounds`) yet is 7% slower than forcing 3 — its cost model
(`kMoeRelativeCost` / `kMoeContextCost`) is calibrated on the **Qwen3.6-35B MoE**,
not Flint, so it is miscalibrated for this target. Recalibrating it for Flint is
a follow-up. Even so, DFlash2 still loses to plain at 8k (38.95 vs 41.97).

**Verdict:** DFlash2 is opt-in and **not recommended for long-context prose** —
it should be off for long-context work. The adaptive controller does not save it.

## UD-Q4_K_XL — Phase 7 closeout (2026-10-30)

Single sitting on `flint-UD-Q4_K_XL.gguf` (25,054,688,704 bytes); nothing was
re-measured on IQ4_XS or UD-Q6_K_XL in this sitting. Release build at HEAD
`2bb82487` (no source changes), ROCm 7.2.1, kernel 7.0.0-42-generic, iGPU DPM
high, firmware mode performance (asserted), sclk 2899–2900 MHz, Tctl 83–92 °C
once warm, 99–121 W (sustained regime). The same file was served by both
engines; llama.cpp is b11804 ROCm with `--ctx-size 65536 --parallel 1
--batch-size 4096 --ubatch-size 2048 -ngl 999 --flash-attn on`.

F-J4 serve cells (`-c 32768`, T = 0, means of 3 after one discarded 1× long
warm-up):

| Cell | Prompt tok | Prefill t/s | Decode t/s |
| --- | ---: | ---: | ---: |
| msg | 184 | 422.8 | 56.5 |
| doc | 6652 | 951.6 | 49.5 |
| long | 23586 | 855.7 | 34.9 |

Marginal prefill: ~1159.3 t/s. Decode clears the revised 38/20/10 t/s floors on
all three cells. This is a record, not a gate.

7-depth curve, Gufo vs llama.cpp (cold prefill, 256 gen tokens, means of 3,
`-c 65536`, `--no-cache-prompt`, one discarded 2k warm-up):

| Prompt tok | Gufo prefill | llama prefill | Gufo/llama prefill | Gufo decode | llama decode | Gufo/llama decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 514 | 728.6 | 1416.1 | 51.5% | 54.66 | 54.48 | 100.3% |
| 2041 | 1009.9 | 1821.2 | 55.5% | 54.01 | 51.92 | 104.0% |
| 4083 | 998.8 | 1798.1 | 55.6% | 49.76 | 50.83 | 97.9% |
| 8183 | 968.5 | 1742.5 | 55.6% | 45.69 | 49.39 | 92.5% |
| 16366 | 911.7 | 1623.5 | 56.2% | 39.26 | 46.93 | 83.7% |
| 32748 | 786.4 | 1411.5 | 55.7% | 30.52 | 42.65 | 71.6% |
| 65265 | 644.1 | 1110.3 | 58.0% | 20.80 | 36.18 | 57.5% |

- Decode tracks llama.cpp to ~4k (100.3% / 104.0% / 97.9%), then falls behind
  with depth: 92.5% at 8k, 71.6% at 32k, 57.5% at 65k.
- **Prefill is 51–58% of llama.cpp at every depth, nearly flat with depth — this
  is Q4_K_XL-specific.** On UD-Q6_K_XL prefill is at parity with llama.cpp (see
  the UD-Q6_K_XL closeout below); the open Q6 gap is the decode slope at depth,
  not prefill.
- The Phase 7 gains (chunk 2048, grouped-WMMA G=2 tiles) were measured on Q6
  only; they were not checked against this mixed Q5_K / IQ4_XS / Q4_K / IQ3_S
  routed stack.

## UD-Q6_K_XL closeout (2026-10-30)

Same sitting as the UD-Q4_K_XL closeout above and as llama.cpp b11804; HEAD
`2bb82487`, release build, ROCm 7.2.1, iGPU DPM high. Cold prefill, 256 gen
tokens, means of 3, `-c 65536`, `--no-cache-prompt`, one discarded 2k warm-up.
llama.cpp b11804 ROCm with `--ctx-size 65536 --parallel 1 --batch-size 4096
--ubatch-size 2048 -ngl 999 --flash-attn on`.

| Prompt tok | Gufo prefill | llama prefill | Gufo decode | llama decode | decode ms/token (Gufo / llama) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 514 | 1171.9 | 1264.9 | 52.14 | 50.29 | 19.2 / 19.9 |
| 2041 | 1772.1 | 1715.5 | 51.38 | 48.41 | 19.5 / 20.7 |
| 4083 | 1729.0 | 1703.7 | 47.50 | 47.38 | 21.1 / 21.1 |
| 8183 | 1640.3 | 1657.0 | 43.44 | 46.21 | 23.0 / 21.6 |
| 16366 | 1495.4 | 1552.1 | 37.18 | 44.02 | 26.9 / 22.7 |
| 32748 | 1238.7 | 1361.4 | 28.76 | 40.26 | 34.8 / 24.8 |
| 65265 | 909.8 | 1073.0 | 19.58 | 34.48 | 51.1 / 29.0 |

F-J4 (`-c 32768`, prefill/decode t/s): msg 606.9 / 54.0 · doc 1641.8 / 47.6 ·
long 1386.6 / 34.0.

Prefill is at parity with llama.cpp from 2k to 8k (Gufo ahead at 2k: 1772 vs
1715) and drifts to 85% at 65k. Decode is at parity to ~4k, then falls behind
with depth (71% at 32k, 57% at 65k) — the open Q6 gap is the decode slope, not
prefill. Raw: `Kazoku-system-prompts/infra/strix-halo/flint-phase7-plan.md` §8.7.

## Correctness gates

All gates run against the same artifact (oracle = llama.cpp b11804 on the
box, or the CPU reference for G3-format).

- **G3-format smoke** (`qwen_flint_real_smoke_test`): IQ4_XS fp32 cos=1,
  dlogp ≤ 3.3e-4; UD-Q6_K_XL cos=1, dlogp ≤ 2.8e-4; f16-KV opt-in within its
  documented envelope (cos ≥ 0.995, token sequence holds).
- **G4 near-tie fork structure** (serve vs oracle, IQ4_XS envelope Δ≤1.0,
  rank ≤3): 7/8 — the lone failure is the documented finding-20 cjk fork
  (oracle-side instability, identical at every depth; clean verdict parked on
  the Phase-4 `logprobs` gate).
- **G5 distribution** (200-row word-category): PASS, TV=0.19.
- **G6 split invariance**: multi-split bit-exact (9 points, both artifacts;
  chunk split(512+512) and split@3way bit-exact).
- **G8 concurrency identity**: byte-identical across 1–8 concurrent sessions
  (was intermittently 2-distinct before the 3.6 atomic fix).
- **Serve determinism**: identical greedy outputs across repeated identical
  requests in both KV modes — a property of the committed config since
  `9215b85b`.

## Reproduce

```sh
# serve (gufo)
gufo serve llm -m RecursiveSI_flint-IQ4_XS.gguf -p 8006 -c 32768 \
  --served-model-name t-flint-40b
# F-J4 cells (pin -c and firmware mode)
python3 tools/flint/fj4_bench.py --runs 3 --max-tokens 256 \
  --prompts msg,doc,long --firmware-mode performance
# G4/G5/G8 gates (oracle on :8098)
python3 tools/flint/serve_gates.py g8 --engine serve --sessions 8
# G3-format smoke + G6 splits (real artifact)
GUFO_FLINT_GGUF=<gguf> ctest -R qwen_flint_real_smoke_test
GUFO_FLINT_GGUF=<gguf> GUFO_FLINT_SPLITS=1 \
  ./tests/models/qwen/qwen_flint_real_smoke_test chunk
```

## TODO cells

- llama.cpp anchor re-measure on IQ4_XS (the current anchors are its
  UD-Q6_K_XL table).
- doc/long decode vs llama.cpp: the structural gap (−56%/−73% on Q6_K) —
  next investigation; §9 decode floors (60/55/42) not met, acceptance
  question (LUT stretch vs floor revision) open.
- IOMMU-off host lever (×1.13–1.16 prefill, measured on same silicon) not
  yet taken.
