# Distribution tooling

What a Strycast release declares and what was tested on it. User-facing
policy: [docs/internal/strycast-distribution.md](../../docs/internal/strycast-distribution.md).

| File | Role |
|---|---|
| `config.json` | Registry URL, toolchain, architectures, memory tiers and headroom |
| `extensions.json` | The declared extension set (path B) |
| `lock.py` | Writes `distribution.json` from the release commit, the registry and the nightly results |
| `table.py` | Renders the release-notes section from `distribution.json` |
| `test_distribution.py` | Unit tests (`python3 -m unittest discover -s tools/distribution`) |

`tools/ci/strycast-release.sh` runs both scripts when the `nightly` pre-release
it takes the bundle from also carries `distribution-results.json`. Without
that file the release has no distribution section and nothing else changes.

```sh
python3 tools/distribution/lock.py --release v0.41.0-strycast.2 \
  --results distribution-results.json --out distribution.json
python3 tools/distribution/table.py distribution.json
```

## Results file

The nightly extension arm writes `distribution-results.json`; the nightly
launcher attaches it to the `nightly` pre-release next to the bundle it
tested. Schema `strycast-distribution-results/1`:

```json
{
  "schema": "strycast-distribution-results/1",
  "nightly": {"run": "2026-12-12-601d6cb8", "host": "athena", "commit": "<staging sha>"},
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
  Path A rows come from this file too: the nightly benchmark artifacts on the
  host don't record load memory or KV per token.
- `version`, `digest`: the registry release the arm installed. A digest that
  isn't the registry's fails certification.
- `load_gib`: GPU memory used after loading one session at `load_context`.
  `kv_bytes_per_token`: KV cost of one more token of context, measured (two
  loads at different contexts) or derived from the model's KV layout.
- `smoke`: served greedy known-answer set. `draft_matches_ar`: greedy output
  with MTP or DFlash2 equals plain decoding; `null` when the model has no draft.
- `gates`: G4/G5/G8 verdicts (`pass`/`fail`) against the committed envelope;
  empty when the quant has no envelope.
- `speed`: tokens/s, one session, at depth 0 and 32768.
- `status`: `passed` or `failed`, decided by the arm; `reason` says why a run
  failed (load error, smoke miss, gate fail, draft mismatch).

An extension release is certified when all its entries passed, for that
release only.
