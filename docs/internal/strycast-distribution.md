# Strycast as a distribution

Strycast tests Gufo on Strix hardware and publishes what it tested. Each
release says exactly what it contains and which parts passed the nightly run
on real hardware. The tooling is in `tools/distribution/`.

## Two ways to install

| | Path A: the Strycast build | Path B: stock Gufo plus extensions |
|---|---|---|
| What you install | the release's Linux bundle or OCI image | Gufo's own release for the same tag, then the listed extensions |
| Model code | built in: Qwen3.6 35B-A3B, Ornith 122B, Flash-Next Dynamic 3.1, 27B 8-bit KV, gfx1150 support | in the extensions, maintained by their authors |
| Owned by | Strycast | the extension authors; Strycast only tests |

Path A is what Strycast has always shipped. Path B is where the project is
heading: as Strycast's changes land in Gufo or move behind extensions, path A
gets smaller and path B covers more.

### Path B

Install Gufo at the tag the release names (see Gufo's
[install guide](../install.md)), then each extension at the listed version:

```sh
gufo extension install strycast_qwen35moe@0.4.0
```

A name and version come from the
[Gufo extension registry](https://github.com/gufo-org/gufo-extension), and
Gufo refuses the download unless it matches the reviewed digest. The release's
`distribution.json` records the same digest, so you can check that what you
installed is what Strycast tested.

## What "Strycast-tested" means

An extension release is **certified** for one Strycast release when the
nightly run that tested that release's commit ran these checks on it, on Strix
Halo (`gfx1151`). Strix Point (`gfx1150`) isn't checked for extensions: the
gfx1150 row of the nightly tests the Strycast build only, so certification says
nothing about extensions on Strix Point. That row does measure its Strycast
entries for the per-quant table.

The checks:

1. **Load:** installs by digest on the Gufo tag and loads the model. GPU memory
   is recorded.
2. **Smoke:** a served greedy known-answer set, and, for models with MTP or
   DFlash2 drafting, greedy output identical to plain decoding.
3. **Gates:** the G4/G5 quality gates against llama.cpp, where a calibration
   exists for the quant. Otherwise the table says "smoke only".
4. **Speed:** prefill and decode at depth 0 and 32K, for the table.

Certification lasts for that release only. The next release tests again.

Each declared extension has one of these statuses:

| Status | Meaning |
|---|---|
| certified | every check above passed on this release |
| failed | a check failed; the reason is shown |
| untested | the nightly has no result for it yet |
| not-certified | Strycast can't test it, for the reason shown (for example, it doesn't build on this Gufo) |

A failure stays visible with its reason. Strycast doesn't patch extensions:
problems go to the extension's own repository.

## The per-quant table

Each release's notes carry a table with one row per tested model and quant:
file size, GPU memory at load, KV cost per token, the largest context that
fits one session on a 96 GB and on a 128 GB machine, prefill and decode speed,
gate results and status. The largest context is computed from the measured
memory: weights, KV per token, and the working memory the nightly saw while
serving a 32K-token request, plus a 1 GiB margin (`tools/distribution/config.json`). The
prompt cache in host RAM (`--cache-ram-bytes`) comes out of the same memory
and isn't counted.

Rows marked "on gfx1150" come from the Strix Point row of the nightly, on a
Radeon 890M host. They show that host's measured memory and speed; the 96 and
128 GB columns are Strix Halo budgets, so those rows leave them empty.

The README's [Supported quants](../../README.md#supported-quants) list shows
the same entries without numbers. Both come from
[`tools/distribution/arm.json`](../../tools/distribution/arm.json), the one
list of what the nightly tests.

## The experiment and when it ends

The distribution format is an experiment, decided in the project's
[direction discussion](https://github.com/slimsami/strycast/issues/97). It is
reviewed around **2027-02-09**. It stops if either of these holds:

- nobody outside the maintainers files issues or PRs about it, and downloads
  stay flat;
- maintenance per release hasn't gone down.

In that case Strycast goes back to being a Strix lab that sends its work
upstream, and says so.
