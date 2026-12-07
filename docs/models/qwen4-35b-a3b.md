# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text. Gufo runs it in two sizes, Q4 and Q8, and speeds up generation
with a small helper model called a drafter.

> All performance figures on this page are on **Strix Halo (`gfx1151`, 128 GB)**
> unless a section is explicitly labeled **Strix Point (`gfx1150`, Radeon 890M)**.

## Install

```sh
gufo model install qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

This downloads the model, its image support and the DFlash2 drafter, and
prints their paths. Q4 needs about 37 GB of disk; Q8 needs about 63 GB and
generates text at about half Q4's speed.

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | The Q4 model |
| `UD-Q8_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q8_K_XL) | The Q8 model |
| `mmproj-BF16.gguf` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) | Images |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) | DFlash2 |

Pass the first of the two model files to `--model`; Gufo finds the other.

## Run

```sh
gufo serve llm --model qwen4-35b-a3b-q4 \
  --speculative dflash2 --dflash-model <drafter path printed by install>
```

**DFlash2** is the fastest way to run this model. The drafter guesses several
tokens ahead and the model checks every guess, so the answers are exactly the
ones the model would give on its own, only faster.

Without the drafter, `--speculative mtp` uses the model's own built-in
predictor. It needs no extra file and is still faster than plain generation.

To accept images, add `--mmproj <path>` with the image projector path that
`gufo model install` printed.

## Thinking

Thinking is on by default. Requests choose how much the model thinks with
`reasoning_effort`: `low`, `high` (the default) or `xhigh`; `off` turns
thinking off. Gufo maps `minimal` to `low`, `medium` to `high` and higher
efforts to `xhigh`.

## Speed

As of December 7, 2026, Q4 on Strix Halo (`gfx1151`, 128 GB), short chat answers (code, JSON,
math, SQL and prose), tokens per second for all users together:

| Users | Built-in MTP | DFlash2 |
| ---: | ---: | ---: |
| 1 | 125 | 135 |
| 2 | 157 | 171 |
| 4 | 189 | 207 |
| 8 | 220 | 242 |

DFlash2 is fastest for short and code-heavy answers. When you paste a long
document (30,000 tokens or more) and ask for a summary, MTP is about 15%
faster. Gufo reads prompts at about 3,300 tokens per second (Q4).

For how these numbers were measured, and comparisons with llama.cpp, see the
[benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md); for output
quality, the [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).

## Strix Point (gfx1150, Radeon 890M)

As of December 7, 2026, on **Strix Point — Radeon 890M (`gfx1150`), 32 GB of
unified memory**, built from source for `gfx1150` (ROCm toolchain, not the Nix
build above). These are a separate data point; compare within this section, not
against the Strix Halo tables.

The PLE n-gram table is read from disk per token, so the weights sit in GTT while
the table stays on SSD. That lets **112k context × 1 session fit a 32 GiB GTT**:
GTT stays flat at ~31.4 GiB regardless of context (≈1.4 GiB headroom). 256k needs
a ≥40 GiB cap (`ttm.pages_limit`).

`gufo bench --n-prompt … --n-gen 128` with MTP, context sized to the sweep:

| Prompt (tokens) | Prompt (tok/s) | Prompt (tokens) | Prompt (tok/s) |
| ---: | ---: | ---: | ---: |
| 512 | 591 | 16,384 | 859 |
| 1,024 | 912 | 32,768 | 812 |
| 2,048 | 943 | 49,152 | 776 |
| 4,096 | 951 | 65,536 | 750 |
| 8,192 | 901 | 98,304 | 705 |

`tg128` is 28.1 tok/s; MTP keeps 67.7% of drafts. Raw prefill peaks ~950 at 2–4k
and declines to ~705 at 98k.

Real prose through the HTTP server (112k context, 1 session), fresh prompts:

| Prompt (tokens) | Prompt (tok/s) | Generation (tok/s) | MTP kept |
| ---: | ---: | ---: | ---: |
| 605 | 382 | 26.1 | 52.8% |
| 8,374 | 540 | 31.0 | 64.9% |
| 33,679 | 754 | 32.3 | 67.0% |
| 65,742 | 690 | 30.0 | 64.3% |
| 101,470 | 655 | 28.6 | 62.3% |

A fresh 112k prompt costs ~3 min of prefill; appended turns reuse the KV and stay
cheap (~33 s even at 100k total context).
