# Strycast: Strix Halo outcasts for Gufo

<p align="center">
  <img src="assets/strycast-logo.png" alt="Strycast logo" width="180">
</p>

Strycast ("Strix outcast") is a community fork of [Gufo](https://github.com/gufo-org/gufo),
the open-source inference engine for AMD Strix Halo. Gufo supports only the best
model for each size on a 128 GiB Strix Halo. Strycast takes models that aren't
Gufo's first choice there but are worth running anyway:

- **Smaller memory.** Models and quants that fit a 96 or 64 GiB Strix Halo or a
  Ryzen AI laptop (gfx1150) where Gufo's flagship models don't.
- **A specific use case.** For example, a low-latency local assistant (Home
  Assistant voice control) that leaves room on the same box for speech-to-text,
  text-to-speech, embeddings and reranking.

Strycast is moving towards owning the evidence rather than the build
([#97](https://github.com/slimsami/strycast/issues/97)): a nightly run on real
Strix hardware, quality gates against llama.cpp, tested releases and numbers
per quant and memory size. Model code moves out of the fork step by step,
upstream to Gufo where it fits and into extensions for stock Gufo where it
doesn't, and Strycast certifies the extensions it tests. That is an experiment,
reviewed in February 2027.

Strycast tracks Gufo releases and is rebased on each one, or on a newer Gufo
`main` commit when it needs work that is not released yet (currently Gufo
v0.41.0). Everything Gufo supports still works here; the models below
are the additions. Strycast is not affiliated with gufo-org: report problems
with these models here, not upstream.

| Model | Inference modes | Hugging Face weights | Benchmarks | Quality |
| --- | --- | --- | --- | --- |
| [Qwen3.6 35B-A3B](docs/internal/models/qwen3.6-35b-a3b/README.md) | Q4/Q4_K_M/Q6/Q8, AR, DFlash2, MTP | Unsloth [Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf) / [Q6_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf) / [Q8_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf) · lmstudio [Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF/blob/68a34855558af61cbef0324d31f411be8a506b08/Qwen3.6-35B-A3B-Q4_K_M.gguf) · [DFlash2 Q8_0](https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/blob/1e26e3499d865b9d2fc55e019d65b3f0e8ab6846/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf) | Q4: **3,400.57 tok/s pp**; up to **218.56 tok/s tg** single user and **269.74 aggregated tok/s** on 8 concurrent requests with DFlash2 · [Benchmarks](docs/internal/models/qwen3.6-35b-a3b/BENCHMARKS.md) | [Quality](docs/internal/models/qwen3.6-35b-a3b/QUALITY.md) |
| [Ornith 1.5 122B](docs/internal/models/ornith-1.5-122b/README.md) (Qwen3.5-122B-A10B fine-tune) | Q4_K_M, images, AR, MTP | [Q4_K_M](https://huggingface.co/ornith-ai/Ornith-1.5-122B-GGUF/blob/8d5893d767c449a4f18dd08f4bb6d0d6d4426175/Ornith-1.5-122B-Q4_K_M.gguf) · [mmproj BF16](https://huggingface.co/ornith-ai/Ornith-1.5-122B-GGUF/blob/8d5893d767c449a4f18dd08f4bb6d0d6d4426175/mmproj-Ornith-1.5-122B-BF16.gguf) | **1,079.22 tok/s pp** (AR); up to **36.39 tok/s tg** single user with MTP; multiple users not measured yet · [Benchmarks](docs/internal/models/ornith-1.5-122b/BENCHMARKS.md) | [Quality](docs/internal/models/ornith-1.5-122b/QUALITY.md) |
| [Qwen3.8 Flash-Next UD-IQ4_XS](docs/internal/models/qwen3.8-flash-next-iq4-xs/README.md) (for 96 GB) | IQ4_XS, images, AR, MTP, DFlash2 | Unsloth [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ4_XS) · [MTP Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/38bb39ee97821de2c9009abb7e93950eec396e66/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) · [mmproj BF16](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/38bb39ee97821de2c9009abb7e93950eec396e66/mmproj-BF16.gguf) | 96 GB Evo-X2: **1,876.70 tok/s pp** (AR); up to **161.75 tok/s tg** single user and **252.61 aggregated tok/s** on 8 concurrent requests with MTP · [Benchmarks](docs/internal/models/qwen3.8-flash-next-iq4-xs/BENCHMARKS.md) | [Quality](docs/internal/models/qwen3.8-flash-next-iq4-xs/QUALITY.md) |
| Qwen3.8 Flash-Next Dynamic 3.1 UD-IQ3_XXS / UD-IQ4_XS (for 96 GB) | IQ3_XXS/IQ4_XS, AR, MTP | Unsloth [UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/d96201194f103c906994f283f504209dc8d2a10c/UD-IQ3_XXS) / [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/d96201194f103c906994f283f504209dc8d2a10c/UD-IQ4_XS) · [MTP Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/d96201194f103c906994f283f504209dc8d2a10c/mtp-Qwen3.8-Flash-Next-Q8_0.gguf) | Athena (128 GB Strix Halo): IQ3_XXS **1,779 tok/s pp**, **33.0 tok/s tg** AR, **42.8 tok/s tg** MTP; IQ4_XS 1,712 / 32.5 / 40.7. GPU memory at load: 55.2 GiB (IQ3_XXS), 64.5 GiB (IQ4_XS) · [#126](https://github.com/slimsami/strycast/pull/126) | G4 and G5 gates pass against llama.cpp b11804 ([#126](https://github.com/slimsami/strycast/pull/126)) |

Same measurement rules as Gufo's [benchmarks](docs/benchmarks.md).
Qwen3.6 35B-A3B was [gufo-org/gufo#299](https://github.com/gufo-org/gufo/pull/299);
Dynamic 3.1 support was
[@johandevlabs](https://github.com/johandevlabs)'s work, ported by
[@brunobarbosaux-ai](https://github.com/brunobarbosaux-ai);
Ornith 1.5 122B was contributed by [@lucasmcoleman](https://github.com/lucasmcoleman)
in [#12](https://github.com/slimsami/strycast/pull/12), formerly
[gufo-org/gufo#735](https://github.com/gufo-org/gufo/pull/735).

Qwen3.6 35B-A3B also runs on stock Gufo as the `strycast_qwen35moe` extension
(`gufo extension install strycast_qwen35moe`), generated from this tree
([details](tools/extension/qwen35moe/README.md)). Strycast also adds an 8-bit
KV cache (`--kv-cache q8_0`) to the 35B-A3B, to Gufo's Qwen3.8 27B
([notes](docs/internal/models/qwen3.8-27b/README.md#8-bit-kv-cache)), which
holds 34 instead of 64 KiB per token, and to Qwen3.8 Flash-Next and Qwen4
35B-A3B ([#130](https://github.com/slimsami/strycast/pull/130), by
[@doctorjei](https://github.com/doctorjei)). On Flash-Next it takes the KV
cache from 25 to 13 KiB per token, passes the same G4/G5 gates as f16, and
costs about 1% of prefill and nothing on decode. Gufo doesn't plan an 8-bit
KV cache for now, so it stays here.

### Supported quants

<!-- supported-quants:begin (generated by tools/distribution/supported.py from arm.json) -->

What the nightly run tests on real hardware, every night: each row loads, answers a known-answer set, compares the draft output with plain decoding byte for byte where it has a draft, and is measured for memory and speed. Each release's notes carry those numbers in a per-quant table ([what this means](docs/internal/strycast-distribution.md)).

| Model | Quant | Build | Decoding | KV cache | Tested on |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151), Strix Point (gfx1150) |
| Qwen3.6-35B-A3B | UD-Q6_K_XL | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen3.6-35B-A3B | UD-Q8_K_XL | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen3.6-35B-A3B | Q4_K_M | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Ornith-1.5-122B | Q4_K_M | Strycast | AR, MTP | f16 | Strix Halo (gfx1151) |
| Qwen3.8-27B | UD-Q4_K_XL | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen3.8-27B | UD-Q8_K_XL | Strycast | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen4-35B-A3B | UD-Q4_K_XL | Strycast | AR, MTP | f16 | Strix Halo (gfx1151), Strix Point (gfx1150) |
| Qwen4-35B-A3B | UD-Q4_K_XL | Strycast | AR, MTP | 8-bit (`q8_0`) | Strix Halo (gfx1151) |
| Qwen3.8-Flash-Next | UD-Q4_K_XL | Strycast | AR, MTP | f16 | Strix Halo (gfx1151) |
| Qwen3.8-Flash-Next | UD-IQ4_XS | Strycast | AR, MTP, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen3.8-Flash-Next | UD-IQ4_XS (Dynamic 3.1) | Strycast | AR, DFlash2 | 8-bit (`q8_0`) | Strix Halo (gfx1151) |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | stock Gufo + `strycast_qwen35moe` | AR, DFlash2 | f16 | Strix Halo (gfx1151) |
| Qwen3.6-35B-A3B | UD-Q8_K_XL | stock Gufo + `strycast_qwen35moe` | AR, DFlash2 | f16 | Strix Halo (gfx1151) |

<!-- supported-quants:end -->

### Strix Point (gfx1150)

Strycast also builds for Strix Point, the Ryzen AI 300 series with a Radeon
880M or 890M (`gfx1150`). It is the same RDNA 3.5 GPU as Strix Halo with fewer
compute units and a smaller register file, so it needs its own code objects:
`-DCMAKE_HIP_ARCHITECTURES=gfx1150`, or `"gfx1151;gfx1150"` for one binary that
runs on both ([build notes](docs/strix-point.md)). Release
bundles are still gfx1151 only. Each night a Radeon 890M machine builds and
checks `staging` for gfx1150 too ([details](tools/nightly/README.md#gfx1150-row-strix-point)).
Gufo `main` has gfx1150 support since
[gufo-org/gufo#682](https://github.com/gufo-org/gufo/pull/682); Strycast drops
its own copy at the first rebase onto a Gufo tag that carries it.

Don't run a gfx1151 build on Strix Point with
`HSA_OVERRIDE_GFX_VERSION=11.5.1`. Some kernels then work, but every gfx1151
kernel that launches 1024 threads with more than 128 registers is rejected by
the GPU (`HSA_STATUS_ERROR_INVALID_DISPATCH_PARAMETERS`); the Qwen3.8 27B dies
on its first long prompt that way.

Measured on a Radeon 890M (16 CUs, 96 GB DDR5-5600, 80 GiB GTT), greedy:

| Model | Prefill 2K / 8K | Decode | Decode with a draft |
| --- | --- | --- | --- |
| Qwen3.6 35B-A3B UD-Q4_K_XL | 1,196 / 1,246 tok/s | 24.4 tok/s | 40.8 tok/s (DFlash2) |
| Qwen3.8 27B UD-Q4_K_XL | 170 tok/s (2K) | 4.4 tok/s | 11.3 tok/s (DFlash2) |
| Qwen4 35B-A3B UD-Q4_K_XL | 1,049 / 1,027 tok/s | 21.0 tok/s | 28.6 tok/s (MTP) |

On the 35B the gfx1150 build gives byte-identical answers to the gfx1151 code
objects on the same GPU, at the same speed. The Qwen4 35B-A3B row uses the MTP
block built into its GGUF (Gufo's DFlash2 drafter for it has not been measured
on Strix Point yet); its greedy answers with MTP are byte-identical to AR, and two sessions of 262,144 tokens take 34.5 GiB
of GPU memory. The Qwen4 row is `gufo bench -p 2048,8192 -n 128 -r 2` on
v0.40.0-strycast.2 (December 7, 2026). Qwen3.8 Flash-Next UD-Q4_K_XL does
not fit in the 80 GiB of GPU memory there; UD-IQ4_XS has not been tried on
Strix Point.

### Maintainers

- [@slimsami](https://github.com/slimsami)
- [@brunobarbosaux-ai](https://github.com/brunobarbosaux-ai): the
  serve-path quality gates ([#58](https://github.com/slimsami/strycast/pull/58))
  on model and quantization PRs, quantization-kernel reviews, and shared
  rebase and release duty. Maintainer of the
  [Flint](https://github.com/brunobarbosaux-ai/flint-gufo-extension) extension for Gufo.

### Credits

- [@lucasmcoleman](https://github.com/lucasmcoleman) brought
  up Ornith 1.5 122B: its attention, MMVQ decode and chat-template support, and
  Gufo's device-memory weights change ([gufo-org/gufo#708](https://github.com/gufo-org/gufo/pull/708)),
  which every Qwen model here now uses.
- [@D3rPapts](https://github.com/D3rPapts) wrote the MMQ dispatch for K-quant
  35B experts in decode ([#7](https://github.com/slimsami/strycast/pull/7)),
  which put UD-Q4_K_XL ahead of llama.cpp in every multi-user row.

### Related forks

Other community forks of Gufo for Strix Halo. They are not part of Strycast;
report problems with them in their own repositories.

- [D3rPapst/gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows):
  two Strix Halo machines as one AI studio on Windows 11, behind one
  OpenAI-compatible port with a shared job pool, priorities and user accounts:
  text, image (Qwen-Image 2.1, MOSS-Image), video (MiniMax H3, Wan), speech,
  music (ACE-Step 1.5, MOSS-Music), 3D (TripoSG, TRELLIS.2) and upscaling.
- [franzmoca/gufo](https://github.com/franzmoca/gufo): DeepSeek-V4.1-Flash
  (763B) on a single 128 GB Strix Halo, at IQ1_M in GPU memory or IQ2_XXS with
  experts streamed from SSD, and Gemma 4 26B-A4B and 31B, with MTP and image
  input. DeepSeek-V4.1-Flash is also an extension for stock Gufo:
  [franzmoca/ds41-gufo-extension](https://github.com/franzmoca/ds41-gufo-extension).
- [johandevlabs/gufo-iq4_xs](https://github.com/johandevlabs/gufo-iq4_xs):
  Qwen3.8 Flash-Next in Unsloth's UD-IQ4_XS and UD-IQ3_XXS for 96 GB machines,
  and ISTA-DASLab's GSQ-RCO IQ3_XXS on a branch. Its UD-IQ4_XS support is
  in Strycast.
- [neuhaus/gufo](https://github.com/neuhaus/gufo): Gufo RDMA for two Strix
  Halo machines linked by InfiniBand, RoCE v2 or USB4, with tensor parallelism,
  so Qwen3.8 Flash-Next runs at Q8 with longer contexts.
- [zugliebhaber/gufo](https://github.com/zugliebhaber/gufo): batch-serving
  throughput, with a shared paged KV block pool, a prefix cache shared between
  sessions, wide decode batches and Prometheus metrics, on Linux and Windows.
- [fewtarius/gufo](https://github.com/fewtarius/gufo): Laguna S and Qwen3.6
  35B-A3B, q8_0/q4_0 KV cache, and the Radeon 780M (gfx1103) APU.
- [ToR-O3/gufo](https://github.com/ToR-O3/gufo): Qwen3.8 Flash-Next UD-IQ4_XS
  and mixed-quantization GGUFs under WSL, with WMMA prefill for IQ-quantized
  experts.

Fork maintainers describe their work, and where it overlaps, in the
fork-coordination thread
[gufo-org/gufo#1219](https://github.com/gufo-org/gufo/discussions/1219).

### Contributing a model

PRs for other models are welcome; open them against `staging`. Approved PRs
are squash-merged there, and `staging` is promoted to `main` once its CPU and
GPU tests pass, so `main` only holds tested work. Strycast keeps Gufo's quality
bar:

- Greedy speculative and batched decoding must stay bit-exact against plain
  (AR) decoding, with a test that asserts it.
- Each model gets a guide under `docs/internal/models` with its files pinned to
  a revision, plus `BENCHMARKS.md` and `QUALITY.md`.
- Changes must leave the outputs of Gufo's own models byte-identical.
- Build with the ROCm 10.1 toolchain Gufo pins; other compilers can break the
  bit-exact checks.
- Model and quantization PRs pass the serve-path quality gates against
  llama.cpp ([tools/gates](tools/gates/README.md)).

Code Gufo would take is better sent there, and a model Gufo won't take can
also ship as an extension for stock Gufo; the nightly can test and certify it
either way ([Strycast as a distribution](docs/internal/strycast-distribution.md)).

A model PR can be opened at any stage, so the work is visible and can be
reviewed as it goes. It is merged only once Strycast runs the model faster than
llama.cpp runs the same GGUF on the same machine; otherwise there is little
reason to run it on Strycast. The model's `BENCHMARKS.md` carries that
comparison, and its guide lists any gaps that remain.

### Rebasing onto Gufo

Each Gufo release is brought in by rebasing, not merging, so Strycast stays a
short series of commits on top of a Gufo tag, or of a Gufo `main` commit
between releases. The rulesets block force-pushes
to `staging` and `main`, so a rebase goes through the
[Check a Gufo rebase](.github/workflows/rebase-upstream.yml) workflow and an
admin:

1. Rebase `staging` onto the new tag on a branch named `rebase/<tag>` (or onto
   a `main` commit on `rebase/main-<commit>`), update "currently Gufo" above
   (for example `v0.41.0`, or `main` and the commit's first eight hex digits), and open a
   PR against `staging`. A commit the new base makes obsolete may be dropped:
   name it in a `Drops: <its subject>` trailer of a commit on the branch, and
   say why in that commit.
2. Run the GPU checks for every Strycast model and for Gufo's own models, put
   the results in the PR, and add the `gpu-checked` label.
3. Run the workflow with the PR number. It checks that the branch sits exactly
   on the tag or `main` commit, that it is newer than the current base, that
   no Strycast commit was dropped and that the required checks passed, then
   prints the commands that tag the old head `archive/staging-<old base>` and
   replace `staging`.
4. An admin sets the ruleset's bypass for the repository admin role to
   "always", runs those commands and sets it back to "pull requests only".
5. Promote with a `staging` → `main` PR as usual, labelled `gpu-checked`, and
   repeat steps 3 and 4 with that PR to replace `main`.

After a rebase, move an open branch onto the new `staging` with
`git rebase --onto origin/staging archive/staging-<old base> <branch>`.

### Nightly run and releases

Each night a Strix Halo machine runs the GPU tests, Gufo's functional suite
and the model benchmarks on the head of `staging`
([details](tools/nightly/README.md)). It reports to the `staging` → `main`
promotion PR, opening it when needed, sets a `nightly/athena` status on it,
and labels it `gpu-checked` after a passing night, so it can be merged in the
morning. The status is not a required check yet; promotions wait for a
passing night by convention. A Strix Point machine runs a shorter check of the
same commit and sets `nightly/gfx1150`.

Every push to `main`, whether a promotion or a rebase, is released once its
checks pass, by the [Strycast release](.github/workflows/release.yml)
workflow. It tags the commit `v<Gufo version>-strycast.<n>` (for example
`v0.26.0-strycast.1`), takes the release notes from the promotion PR, and
attaches the portable Linux bundle the nightly run tested for that tree (or,
for a rebase pushed straight to `main`, the bundle CI built). The bundle
carries its own ROCm runtime, so a Strix Halo machine needs only the amdgpu
kernel driver. The same bundle is published as an OCI image,
`ghcr.io/slimsami/strycast:<version>` and `:latest`, which runs with the
Quickstart's `podman run` options below. The latest bundle that passed a night
is also published as the
[`nightly`](https://github.com/slimsami/strycast/releases/tag/nightly)
pre-release.

Each release also declares what it contains and what the nightly tested: the
Gufo tag it carries, Strycast's patch on top, the extensions it certified for
stock Gufo, and how much context each model fits in 96 and 128 GB
([Strycast as a distribution](docs/internal/strycast-distribution.md)).

The rest of this README is Gufo's.

## About Gufo

Gufo is an open-source inference engine for one machine: AMD Strix Halo, the
Ryzen AI MAX+ 395 with its Radeon 8060S (`gfx1151`) and up to 128 GiB of
unified memory. It serves text, embedding, speech, image and video models over
OpenAI-compatible APIs, from a single binary with kernels tuned for that chip.
It runs on Linux, where releases are built and tested, and natively on
Windows.

Gufo supports one model per use case, the best that fits, and checks each one
against the original before optimizing it. Its cache is built for coding agents
that resend long conversations, and extensions let you bring your own model.

## Models

| Model | What it does | Weights license |
| --- | --- | --- |
| [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next.md) | Text and images | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |
| [Qwen3.8 27B](docs/models/qwen3.8-27b.md) | Text and images | Apache 2.0 |
| [Qwen4 35B-A3B](docs/models/qwen4-35b-a3b.md) | Text and images | Apache 2.0 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1-flash.md) | Text and images, experts streamed from SSD | MIT |
| [EmbeddingGemma 2](docs/models/embeddinggemma-2.md) | Embeddings for text, images, audio and video | Apache 2.0 |
| [Qwen3-Reranker 0.6B](docs/models/qwen3-reranker-0.6b.md) | Reranking search results | Apache 2.0 |
| [Qwen3-ASR 1.7B](docs/models/qwen3-asr.md) | Speech to text | Apache 2.0 |
| [Qwen3-TTS 1.7B](docs/models/qwen3-tts.md) | Text to speech and voice cloning | Apache 2.0 |
| [Qwen-Image-2.1](docs/models/qwen-image-2.1.md) | Image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), non-commercial |
| [Qwen-Image-2.1-Turbo](docs/models/qwen-image-2.1.md#qwen-image-21-turbo) | Eight-step image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), non-commercial |
| [MiniMax H3](docs/models/minimax-h3.md) | Video with sound | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |

Each model page lists the files to download, the modes and the measured speed.
Gufo's own code is MIT; the weights keep their publishers' terms.

Extensions add more models without changing Gufo. With `gufo` set up as in the
[quickstart](#quickstart), install a reviewed one from the
[extension registry](https://github.com/gufo-org/gufo-extension):

```sh
gufo extension install lfm3
```

[Extensions](docs/extensions.md) explains what that runs and how to trust it;
the [catalogue](https://gufo.blog/extensions) lists the official and community
extensions.

## Quickstart

Download Qwen3.8 Flash-Next and its MTP head:

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision d96201194f103c906994f283f504209dc8d2a10c \
  --include "UD-Q4_K_XL/*" \
  --include "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" \
  --local-dir models/flash-next
```

Define `gufo` to run in the container, with the GPU and the models folder:

```sh
gufo() {
  podman run --rm -it --network host \
    --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups \
    --device /dev/kfd --device /dev/dri --ulimit memlock=-1 \
    -v ./models:/models:ro \
    -v gufo-extensions:/home/gufo/.local/share/gufo/extensions \
    ghcr.io/gufo-org/toolboxes/gufo-runtime:latest gufo "$@"
}
```

Serve the model, then ask it something from another terminal:

```sh
gufo serve llm --served-model-name flash-next \
  --model /models/flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf

curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Say something"}]}'
```

incoai's DFlash2 drafter is available too: download
`Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` from `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`
(revision `4f5a39be8f0a9e9a573ac9824251830a8f4096d9`) and serve with
`--speculative dflash2 --dflash-model` and its path instead of the MTP options.

Any OpenAI client works with the base URL `http://localhost:8080/v1`: Open
WebUI, the OpenAI SDKs, Codex and other agents. If the GPU isn't found, see
[troubleshooting](docs/troubleshooting.md#the-gpu-isnt-found). For the Debian
or Arch Linux package, Nix, a source build or Windows, see
[install](docs/install.md).

## Documentation

The documentation is on [gufo.blog/docs](https://gufo.blog/docs), one version
per release, and in [`docs/`](docs/README.md) for the development version.

- **Get started:** [install](docs/install.md), [models](docs/models/README.md),
  [command line](docs/cli.md), [server API](docs/server.md).
- **Run it well:** [cache](docs/cache.md),
  [troubleshooting](docs/troubleshooting.md), [benchmarks](docs/benchmarks.md),
  [versions](docs/versions.md).
- **Extend it:** [extensions](docs/extensions.md),
  [writing an extension](docs/writing-extensions.md),
  [extension API](docs/extension-api.md).

The [changelog](CHANGELOG.md) and [releases](https://github.com/gufo-org/gufo/releases)
list what changed.

## Principles

- **One machine.** Every kernel is tuned for Strix Halo with 128 GiB. Smaller
  memory configurations work for the models that fit.
- **The best model per use case.** Fewer models means less code to maintain and
  more time to optimize and test each one. Each model keeps its own kernels, so
  a change to one can't break another.
- **Quality before speed.** Every model has a quality report that compares it
  with an independent reference; an optimization that changes the output isn't
  one.
- **Real workloads.** Concurrent requests, cancellation and long conversations
  are first-class, not afterthoughts.
- **Small production footprint.** Few runtime dependencies; development and
  reference tools stay out of the package.

## Contributing

Contributions are welcome: Gufo needs the Strix Halo community to keep
improving. Start with [development](docs/internal/development.md) and
[testing](docs/internal/testing.md); [AGENTS.md](AGENTS.md) holds the rules
that people and coding agents follow. To add a model without changing Gufo,
[write an extension](docs/writing-extensions.md).

Community projects built on Gufo include
[Gufo RDMA for Dual Strix Halo](https://github.com/neuhaus/gufo), which runs
models across two machines and isn't merged yet.

## License

Gufo's original code is [MIT licensed](LICENSE). Its design builds on other
open-source engines, listed in [reference projects](docs/reference-projects.md). Adapted code and dependencies
keep their own notices in [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`, installed
under `share/licenses/gufo`. Model weights aren't bundled and keep their
publishers' terms.
