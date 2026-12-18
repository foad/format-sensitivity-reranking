# data/

The built corpus and the result artefacts.

Licensed CC BY-SA 3.0 (see [`LICENSE`](LICENSE))

The result JSONs and their run logs are in the repository. The corpus and the
trained adapters are not: download them from the release and unpack each archive
from the repository root, or build them manually. `corpus.tar.gz` holds the
corpus, `corpus-redraws.tar.gz` the splits of the other four draws, and each
`adapters-<model>.tar.gz` one model's adapters (see
[`../adapters/README.md`](../adapters/README.md)).

| Path | Contents | Built by |
|---|---|---|
| `nq/parsed_{train,validation}.json` | Infobox `(k,v)` pairs, body text, and quality flags | `scripts/corpus/parse.py` |
| `nq/splits/` | Article-level 80/10/10 splits, and the BM25 hard negatives | `scripts/corpus/split.py`, `negatives.py` |
| `nq/h1/*.json` | Per-model H1 results, both axes and both modes. Tracked | `scripts/h1/run.sh` |
| `nq/h1/*_candidates*.json` | Candidate lists, rebuilt by the measurement | `scripts/within_query.py` |
| `nq/prose.json`, `nq/prose_eval.json` | The prose corpus, Wikipedia paragraphs with no metadata | `scripts/corpus/prose.py`, `prose_eval.py` |
| `nq_s{seed}/splits/` | The splits of the draws with seeds 1 to 4. Release asset `corpus-redraws.tar.gz` | `scripts/corpus/split.py` |
| `nq_s{seed}/h1/*.json` | H1 results on the test split of those draws. Tracked | `scripts/h1/run.sh` with `DATA_ROOT` |
| `nq/h2/{split}_{axis}_{model}_{arm}.json` | H2 results of the untrained model (`base`) and every trained arm on `dev` and `test`, both axes. Tracked | `scripts/h2/run.sh`, `seed_sweep.sh` |
| `nq/h2/prose_mrr_*.json` | Prose ranking of the untrained model and every Phase 2 arm. Tracked | `scripts/h2/prose.sh` |
| `nq/h2/selection/`, `nq/h2/comparison/` | H2 weight selection and arm comparisons. Tracked | `scripts/h2/run.sh` |
| `nq/h2/train/*/train.jsonl` | The training log of every arm. Tracked | `scripts/h2/train.py` |
| `nq/h2/train/*/adapter/` | Trained adapters. Release assets `adapters-<model>.tar.gz` | `scripts/h2/run.sh` and the study drivers |
| `nq/h2/pooler/`, `head_weight_change.json`, `format_geometry/`, `standardisation/` | Supporting-study results. Tracked | see [`../docs/reproduction.md`](../docs/reproduction.md) |
| `nq/h2/head_probe/` | Cached representations for the representation study. The `.npy` arrays are neither tracked nor released and are rebuilt by the capture; their descriptions and logs are tracked | `scripts/h2/representation_capture.sh` |
| `nq/matched_{train,validation}.json` | The raw Wikipedia HTML cache (2.9 GB). Not released; only needed to re-parse without re-streaming | `scripts/corpus/fetch.py` |

## Result file names

```
nq/h1/{split}_{axis}_{mode}_{model}.json
```

| Part | Values |
|---|---|
| `split` | `test` for the reported result, `nq_val` for the independent check, `all` for the pooled descriptive run |
| `axis` | `cross` for score-axis comparisons between queries, `within` for the answer axis inside one query's candidate list |
| `mode` | `with_body` for metadata and body text, `metadata_only` for the ablation |
| `model` | the registry slug, such as `bge_base` |

Each file also records its split and mode, so the name is an index rather than
the only description. A `.log` beside it holds the run output.
A `.progress` file holds the live state of a running job and is not kept.

`all` (pooled) is `train`, `dev` and `test` from `nq_train` together.
It overlaps the H2 training data, so is only used to describe the effect at scale as part of the robustness checks.

`nq_val` is a separate article set from `nq_train` and is used for independent robustness checks.

## Building manually

The dataset revision is pinned so a build reproduces the same corpus. See
[`../docs/reproduction.md`](../docs/reproduction.md).

## Checking a download

`nq/manifest.json` records the build parameters and the size, record count
and SHA-256 of every corpus file, so a downloaded corpus can be checked
against the one the results came from:

```bash
uv run python scripts/corpus/validate.py
```
