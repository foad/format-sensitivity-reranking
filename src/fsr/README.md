# src/fsr/

Library code for the format-sensitivity study.

| Module | Contents |
|---|---|
| `candidates.py` | Candidate lists for the within-query measurement, budgeted per candidate. |
| `cli.py` | The arguments, the skip rule and the reporting shared by the pipeline scripts. |
| `reporting.py` | Progress and summary output shared by the measurement scripts. |
| `formats.py` | The five metadata renderers under study, and the `FORMATS` registry. |
| `passages.py` | The tokenizer contract, body-token budgeting, and semantic truncation. |
| `scoring.py` | Cross-encoder scoring primitives and the XLM-RoBERTa compatibility patch. |
| `features.py` | The final-layer representation the head reads, captured during scoring. |
| `metrics.py` | Score-axis statistics: Cohen's d across formats, reciprocal ranks, bootstrap intervals. |
| `within_query.py` | Answer-axis statistics. |
| `overflow.py` | Passages that exceed a model's context after budgeting, and a body cut to fit every tokenizer. |
| `answer_location.py` | Classification of a corpus record by where its short answer appears. |
| `selection.py` | The rule that chooses the value of a sweep, such as the invariance weight. |
| `comparison.py` | A trained arm against the untrained baseline, on both axes. |
| `h2_layout.py` | The directory layout and file names of the H2 artefacts. |
| `h1_results.py`, `h2_results.py` | Result readers and table builders for the notebooks. |
| `h2_pooler.py` | The pooler study: each variant that also trains the pooler against its base model. |
| `corpus/` | Infobox location, Wikipedia text extraction, the build parameters, the consistency checks, and the build and run records. |
| `models/` | The model roster, model loading, the LoRA-adapted model, and the jina-v2 architecture patch. |
| `training/` | Batch construction, the composite ranking-plus-invariance objective, and the training loop. |
| `representation/` | The representation study: whitening, the separation of formats, and its robustness. |
| `standardisation/` | The standardisation study: its conditions, scoring, and metrics. |
