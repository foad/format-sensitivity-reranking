# scripts/

Pipeline entry points, run via `uv run`

See [`../docs/reproduction.md`](../docs/reproduction.md) for exact commands and outputs.

## Watching a run

`watch.py` draws one progress bar per job from the progress log lines.

```sh
uv run python scripts/watch.py
uv run python scripts/watch.py --pattern 'all_cross_*.log'
```

## `corpus/`
 - `build_corpus.py`: run the stages below in order, then validate. `fetch` runs only with `--fetch` and the two prose stages only with `--prose`. Stops at the first stage that fails.
 - `fetch.py`: stream Natural Questions and cache the raw infobox HTML. Optional.
 - `parse.py`: extract `(k, v)` pairs and body text, apply the quality gate. Reads the stream directly by default.
 - `split.py`: article-level 80/10/10 partition.
 - `negatives.py`: BM25 hard-negative mining.
 - `prose.py`: collect the records whose answer is a prose paragraph with no metadata.
 - `prose_eval.py`: attach mined negatives to the prose records for the capability check.
 - `validate.py`: check the built corpus for issues.

## `runners/`

`local.sh` launches a measurement locally on the device named by `GPU`, falling back to `CUDA_VISIBLE_DEVICES`. Setting `FSR_RUNNER` uses a different runner.

`dispatch.sh` spreads jobs across `GPUS` in waves, skipping a job whose output is present. A job is named by a key the caller chooses: a model slug for the H1 passes, a trained arm for the H2 waves. With several GPUs the screen shows one line per job and each job's detail goes to its own log.

## Shared measurements

`within_query.py` measures the answer axis: how far the ranking inside one query's candidate list moves with the metadata format. H1 runs it on the untrained roster and H2 runs it on each trained adapter.

## `h1/`
 - `run.sh`: the full H1 pass.
 - `cross_query.sh`: the score axis for one split, one model per GPU.
 - `within_query.sh`: the answer axis for one split. Builds the shared candidate cache once, then scores one model per GPU.
 - `cross_query.py`: the score axis measurement.
 - `overflow.py`: find the passages that exceed a model's context after budgeting. Tokenizers only.
 - `rescore_overflow.sh`, `rescore_overflow.py`: score those passages again with a body that fits every tokenizer.

## `h2/`
 - `run.sh`: the full H2 pass for one model, Phase 1 and Phase 2.
 - `seed_sweep.sh`: Phase 2 again under training seeds 1 to 4, at the weight chosen under seed 0.
 - `prose.sh`: rank the prose corpus with every Phase 2 arm and compare each with its untrained model.
 - `train.py`: train one adapter under the ranking and invariance objective.
 - `cross_query.py`: the score axis for one arm, with the ranking guardrail. The answer axis for the same arm comes from `../within_query.py`.
 - `select.py`: choose the invariance weight, or the adapter rank.
 - `compare.py`: one trained fold against the untrained baseline.
 - `eval_prose.py`, `compare_prose.py`: the capability check on ordinary prose.
 - `pooler_comparison.py`: a variant that also trains the pooler against its base model.
 - `head_weight_change.py`: how far training moved the head layers from their pretrained values.
 - `representation_capture.sh`: the representation supporting study's captures, for the untrained models or every fold's trained arm.
 - `capture_features.py`: cache the final-layer representation of every candidate under all five formats, untrained or with a trained arm's adapter.
 - `representation_separation.py`: how far each pair of formats separates the gold passages, in every adapter, raw and whitened.
 - `representation_robustness.py`: the representation study's whitened results across whitening settings.
 - `standardisation_train.sh`: train the single-format arms of the standardisation study, and the five-format arms under each seed.
 - `standardisation.sh`, `capture_standardisation.py`: score every candidate under every format, for the untrained model and each of those arms.

## `release/`
 - `package.sh`: build the release assets (the corpus, the split draws, and one adapter archive per model), with their checksums.
