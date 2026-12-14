# Distribution tooling

What a Strycast release declares and what was tested on it. User-facing
policy: [docs/internal/strycast-distribution.md](../../docs/internal/strycast-distribution.md).

| File | Role |
|---|---|
| `config.json` | Registry URL, toolchain, architectures, memory tiers, headroom and margin |
| `arm.json` | What the nightly arm measures: models, quants, drafts, oracle arms, architectures |
| `arm.py` | The nightly arm; writes `distribution-results.json` |
| `arm_report.py` | The arm's section of the nightly report |
| `stock-gufo.sh` | Builds and installs stock Gufo at a tag, once per tag, for path B |
| `extensions.json` | The declared extension set (path B) |
| `lock.py` | Writes `distribution.json` from the release commit, the registry and the nightly results |
| `table.py` | Renders the release-notes section from `distribution.json` |
| `supported.py` | Writes the README's Supported quants list from `arm.json`; CI runs `--check` |
| `test_distribution.py` | Unit tests (`python3 -m unittest discover -s tools/distribution`) |

`tools/ci/strycast-release.sh` runs both scripts when the `nightly` pre-release
it takes the bundle from also carries `distribution-results.json`. Without
that file the release has no distribution section and nothing else changes.
When the pre-release also carries `distribution-results-gfx1150.json` for the
same tree, its rows join the table (`lock.py` takes `--results` once per
host).

```sh
python3 tools/distribution/lock.py --release v0.41.0-strycast.2 \
  --results distribution-results.json --out distribution.json
python3 tools/distribution/table.py distribution.json
```

## The nightly arm

The last phase of the Athena nightly (`tools/nightly/run.sh`, phase
`distribution`) runs `arm.py` inside the GPU window, after the benchmarks.
For each entry of `arm.json` it serves the model on one session and:

1. loads it at 16K and at 64K context with plain decoding; the GPU memory in
   use after each load (VRAM + GTT, from amdgpu's sysfs counters, minus what was
   in use before) gives `load_gib` and, from the difference,
   `kv_bytes_per_token`;
2. on the 64K server, asks the six known-answer smoke prompts, measures one
   request at depth 0 (a 2K-token prompt) and one at 32K, and runs G4 and G5
   when the host has a captured llama.cpp arm for that file (`oracle` in
   `arm.json`, under the host's `DIST_ORACLE_DIR`); the highest memory use
   seen meanwhile, sampled every 250 ms, is `peak_gib`;
3. for an entry with a draft (MTP or DFlash2), loads it again at both
   contexts with the draft model, asks the same smoke and speed requests, and
   compares every answer with plain decoding byte for byte. The memory fields
   then come from these draft loads, so they include the drafter's weights and
   cache: an entry is measured as it is declared and served. The plain-decoding
   figures stay in `memory_ar`.

Path A entries use the bundle under test. Path B entries use stock Gufo at
the commit's tag, which `stock-gufo.sh` builds and installs once per tag
(about 5 minutes on Athena), with the extension installed by
`gufo extension install <id>@<version>` from the registry: Gufo checks the
source against the registry's reviewed digest before building the module,
and the arm checks that the store records that digest. Modules are kept per
tag between nights and reinstalled only when the declared version changes.

Entries run on the architectures their `archs` list names, `gfx1151` when
it has none. The gfx1150 row of the nightly
([`gfx1150.sh`](../nightly/gfx1150.sh)) runs `arm.py --arch gfx1150` on its
own native build for the entries that name `gfx1150`, path A only; its
launcher attaches the file as `distribution-results-gfx1150.json`.

The arm never fails the night. A model that doesn't load, a missing file, a
failed install or an entry the deadline leaves out fails that entry with its
reason, and the release shows the extension as not certified. Entries stop
starting 15 minutes before the night's deadline.

## Results file

The nightly extension arm writes `distribution-results.json`; the nightly
launcher attaches it to the `nightly` pre-release next to the bundle it
tested. Schema `strycast-distribution-results/1`:

```json
{
  "schema": "strycast-distribution-results/1",
  "nightly": {"run": "2026-12-12-601d6cb8", "host": "athena", "commit": "<staging sha>", "arch": "gfx1151"},
  "gufo": {"tag": "v0.41.0", "commit": "<sha>"},
  "entries": [
    {
      "path": "B",
      "extension": "strycast_qwen35moe",
      "version": "0.4.0",
      "digest": "sha256:…",
      "model": "Qwen3.6-35B-A3B",
      "quant": "UD-Q4_K_XL",
      "arch": "gfx1151",
      "file_gib": 21.3,
      "native_context": 262144,
      "load_gib": 23.4,
      "load_context": 16384,
      "kv_bytes_per_token": 20480,
      "peak_gib": 26.1,
      "peak_context": 65536,
      "smoke": {"passed": 5, "total": 6},
      "draft": "mtp",
      "draft_matches_ar": true,
      "gates": {"G4": "pass", "G5": "pass"},
      "speed": [
        {"depth": 0, "pp": 3100, "tg_ar": 58.2, "tg_draft": 80.1},
        {"depth": 32768, "pp": 1860, "tg_ar": 52.0, "tg_draft": 70.3}
      ],
      "status": "passed",
      "reason": null
    }
  ]
}
```

- `path`: `A` for the Strycast build, `B` for stock Gufo plus `extension`.
- `variant`: optional, set when one model and quant has several entries, such
  as the same quant with MTP and with DFlash2. It is shown after the quant.
- `arch`: the GPU architecture of the host that measured the entry
  (`--arch`); `nightly.arch` says the same for the whole file.
- `weights`: optional, in `arm.json` only: the release of the weights when it
  matters for the Supported quants list (e.g. `Dynamic 3.1`).
- `kv`: optional KV cache type the entry serves with (`--kv-cache`, e.g.
  `q8_0`), on both the plain and the draft servers; absent means the default
  f16. Set in `arm.json` and copied to the result.
  Path A rows come from this file too: the nightly benchmark artifacts on the
  host don't record load memory or KV per token.
- `version`, `digest`: the registry release the arm installed. A digest that
  isn't the registry's fails certification.
- `load_gib`: GPU memory used after loading one session at `load_context`,
  with the entry's draft model when it has one.
  `kv_bytes_per_token`: KV cost of one more token of context, measured (two
  loads at different contexts) or derived from the model's KV layout.
- `peak_gib`, `peak_context`: the highest GPU memory use while a server at
  `peak_context` answered every request, a 32K-token one included. Above
  weights and KV it is the working memory a request needs; `table.py` adds
  `margin_gib` (config.json) to it as the entry's headroom, and uses the fixed
  `headroom_gib` for entries without a peak.
- `memory_ar`: draft entries only; `load_gib`, `load_context`,
  `kv_bytes_per_token`, `peak_gib` and `peak_context` measured with plain
  decoding (no draft model loaded).
- `smoke`: served greedy known-answer set (one miss is tolerated). `draft_matches_ar`: greedy output
  with MTP or DFlash2 equals plain decoding; `null` when the model has no draft.
- `gates`: G4/G5/G8 verdicts (`pass`/`fail`) against the committed envelope;
  empty when the quant has no envelope.
- `speed`: tokens/s, one session, at depth 0 and 32768: prefill of a 2K-token
  prompt and of a 32K-token one, and decode of the 128 tokens after each.
- `notes`: optional details, such as which answers a draft changed.
- `status`: `passed` or `failed`, decided by the arm; `reason` says why a run
  failed (load error, smoke miss, gate fail, draft mismatch).

An extension release is certified when all its entries passed, for that
release only.
