# Format Sensitivity in Metadata-Enriched Cross-Encoder Reranking

Companion code and artefacts for the MSc dissertation *Evaluating and Mitigating Format Sensitivity in Metadata-Enriched Cross-Encoder Reranking* (Dan Foad, University of Bath, 2026).

The study runs in two phases:

- **H1 (characterisation).** Does a pointwise cross-encoder reranker score the same passage differently when its metadata is serialised as YAML, JSON, TOML, inline key-value, or Markdown? Measured across six models on a refined Natural Questions corpus.
- **H2 (mitigation).** Can a LoRA adapter trained with a composite ranking-plus-invariance objective (`L_total = L_rank + lambda*L_inv`) reduce that sensitivity without harming ranking quality? Evaluated on six models with a five-fold hold-one-out design over the five formats, under a fixed training budget, and repeated under five training seeds.

## Results

Sensitivity is measured on two axes: the shift in a passage's absolute score, as the maximum pairwise Cohen's |d| across format pairs, and the disturbance to ranking (which I call conditional inconsistency), the share of answerable queries whose gold passage ranks first under some formats but not all.

### H1: characterisation

- Format choice shifts a passage's score by up to **Cohen's |d| = 0.97** (MiniLM-L12, mean over five draws of the evaluation sample), above the medium-effect threshold on four of the six models (MiniLM-L6, MiniLM-L12, mxbai-v1, jina-v2). The two BGE models fall below it on average (|d| < 0.5).
- Ranking disturbance does not track that ordering. Conditional inconsistency peaks at **17.1%** on `bge-reranker-base` (the model least sensitive by |d|), and the three most inconsistent models separate from the other three on non-overlapping intervals. The two axes are therefore near-independent across the six models and capture distinct failure modes.

Every value is the mean over the five draws, with intervals that resample the draws as well as the records or queries within each. Figures and intervals are in [`notebooks/h1/h1_analysis.ipynb`](notebooks/h1/h1_analysis.ipynb).

**Supporting studies**

- Metadata-only ablation: whether the sensitivity comes from the metadata block or from its interaction with the surrounding prose. [Notebook](notebooks/h1/h1_ablation_metadata_only.ipynb)
- Split-draw sweep: how far the characterisation varies between the five draws of the evaluation sample it is averaged over, and how intervals from a single draw would understate that variation. [Notebook](notebooks/h1/h1_seed_sweep.ipynb)
- Truncation check: whether the few passages that still exceed a model's context after budgeting change the result, by scoring them again with a body that fits every tokenizer. [Notebook](notebooks/h1/h1_truncation.ipynb)

### H2: mitigation

Results are means over five training seeds, with intervals that resample both the seeds and the test records, and claims across the six models are Holm-corrected.

- The invariance term reduces out-of-distribution sensitivity on **five of the six** models, by **0.051** (mxbai-v1) to **0.213** (bge-v2-m3) in maximum pairwise |d| on the held-out format, and every seed reduces on all five. MiniLM-L6 does not: its mean change is -0.021 and its interval spans zero. The reduction is measured against a rank-only control, so it is the contribution of the invariance term rather than of LoRA fine-tuning.
- The answer axis moves less. Conditional inconsistency falls on average on all six models, but only MiniLM-L12 (-0.37 pp) survives the correction, with MiniLM-L6 at the boundary (adjusted p = 0.052).
- Ranking quality is preserved on all 150 arms (six models, five folds, five seeds), well inside the non-inferiority margin of -0.03 in MRR. Capability transfers to the unseen format in full, while invariance transfers only partly and unevenly across models, which is the clearest limit on the intervention.

Figures and intervals are in [`notebooks/h2/h2_analysis.ipynb`](notebooks/h2/h2_analysis.ipynb).

**Supporting studies**

 - Representation study: determining whether the models represent the metadata formats as distinct directions in their final representation, and whether that is what format sensitivity and the invariance term act on. [Notebook](notebooks/h2/h2_representation.ipynb)

 - Prose (nonbox) study: determining whether the LoRA training on infobox content has a negative effect on non-infobox, prose-only content. [Notebook](notebooks/h2/h2_ablation_nonbox.ipynb)

 - Standardisation study: determining whether converting every record to a single serialisation, with or without fine-tuning on that serialisation, removes the need to train for format invariance. [Notebook](notebooks/h2/h2_standardisation.ipynb)

### Pipeline demo

A constructed upload-limit scenario showing how format sensitivity can change which passages reach the generator in a RAG pipeline, before and after mitigation. It lives on the `demo` branch; tag [`demo-v1`](../../tree/demo-v1) is the version used, with the analysis in `notebooks/demo/demo_pipeline.ipynb`.

## Repository layout

```
src/fsr/           # library code (module list in src/fsr/README.md)
  formats.py       #   the five metadata renderers under study
  passages.py      #   tokenizer contract, body budgeting, truncation
  scoring.py       #   cross-encoder scoring primitives
  metrics.py       #   score-axis statistics and bootstrap intervals
  within_query.py  #   answer-axis statistics over one query's candidates
  selection.py     #   the sweep rule that picks the invariance weight
  comparison.py    #   a trained arm against the untrained baseline, both axes
  h1_results.py    #   H1 notebook readers and table builders
  h2_results.py    #   H2 notebook readers and table builders
  corpus/          #   corpus construction
  models/          #   model roster, loading, and the jina-v2 patch
  training/        #   batch construction and the composite objective
  representation/  #   the representation study
  standardisation/ #   the standardisation study
scripts/           # runnable pipeline entry points
notebooks/         # analysis notebooks
tests/             # unit tests
data/              # result artefacts and run logs; the corpus is a release asset
adapters/          # how to download, license, and load the trained adapters
docs/              # reproduction guide
```

## Prerequisites

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/).

A CUDA GPU is recommended, results were gathered on RTX 3090 and RTX A5000 GPUs.

*This research made use of Hex, the GPU Cloud in the Department of Computer Science at the University of Bath*

## Reproducing Results

See [`docs/reproduction.md`](docs/reproduction.md) for the full H1 and H2 pipelines and instructions.

## Models

H1 scores six models: 
 - [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
 - [`cross-encoder/ms-marco-MiniLM-L12-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2)
 - [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base)
 - [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3)
 - [`mixedbread-ai/mxbai-rerank-base-v1`](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1)
 - [`jinaai/jina-reranker-v2-base-multilingual`](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual)

H2 fine-tunes every H1 model.

## Licensing

Multi-licensed (full breakdown in [`SOURCES.md`](SOURCES.md)):

- Code (`src/`, `scripts/`, `notebooks/`): MIT.
- Derived corpora (`data/`): CC BY-SA 3.0, inherited from Natural Questions and Wikipedia.
- LoRA adapters (release assets, unpacked into `data/nq/h2/train/`): each inherits its base model's licence. The jina adapters are CC BY-NC 4.0, the bge-base adapters MIT, and the others Apache-2.0.

## Citation

See [`CITATION.cff`](CITATION.cff).
