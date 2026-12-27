# ReasonLens AI

**Exploratory analysis of mathematical reasoning failures in a small language model.**

**Author:** Bavana P G · B.Tech Information Technology, Sri Sairam Engineering College  
**Status:** Independent exploratory project; not peer-reviewed and not affiliated with NUS or the GSM8K authors.

## Research question

Do final-layer representations of generated answers contain useful structure for grouping visible mathematical-answer failures, compared with prompt representations and a TF–IDF text baseline?

The pilot uses **Qwen2.5-0.5B-Instruct** on a 100-question subset of the GSM8K test split. A conservative final-answer parser separates correct answers, parseable numerical errors, format failures, and truncation. For the 29 parseable numerical-error cases, the experiment compares:

- **Response hidden states:** mean-pooled final-layer response-token vectors (896 dimensions).
- **Prompt control:** mean-pooled prompt representations.
- **TF–IDF baseline:** response unigrams and bigrams (up to 2,000 features).

K-means uses three clusters, ten initializations per run, and ten random seeds. Agreement with provisional error-category annotations is summarized using adjusted Rand index (ARI) and normalized mutual information (NMI). Pairwise ARI measures consistency between seed-specific clusterings.

## Exploratory results

| Outcome | Count |
|---|---:|
| Correct by parser | 23 |
| Parseable numerical error | 29 |
| Format / parsing failure | 47 |
| Truncated | 1 |

Strict parser-based accuracy: **23/100 (23%)**. Conditional accuracy among the 52 parsed responses: **23/52 (44.23%)**. Format failures are not counted as mathematical errors.

| Representation | Silhouette (seed 42) | ARI (seed 42) | NMI (seed 42) | Mean ARI ± SD | Mean NMI ± SD | Pairwise stability |
|---|---:|---:|---:|---:|---:|---:|
| Response hidden states | 0.0966 | 0.0848 | 0.2500 | 0.1096 ± 0.0276 | 0.2606 ± 0.0141 | 0.5334 |
| Prompt control | 0.0925 | 0.0227 | 0.1141 | 0.0104 ± 0.0727 | 0.1123 ± 0.0429 | 0.4810 |
| TF–IDF text | 0.0171 | 0.1828 | 0.2528 | 0.0909 ± 0.0685 | 0.2210 ± 0.0635 | 0.3181 |

TF–IDF has the strongest seed-42 agreement with the provisional labels. Response hidden states have the highest mean NMI and pairwise stability across the ten seeds. All silhouette scores are low, indicating weak cluster separation. These mixed results are descriptive, not statistically significant evidence that one representation is generally superior.

**Annotation caveat:** labels are AI-assisted preliminary annotations and have not undergone independent human review. They must not be treated as validated ground truth.

## Reproduce the offline analysis

The analysis script operates on the exported prediction, embedding, and annotation files. It does not rerun model inference or download model weights.

```bash
python -m pip install -r requirements.txt
python analyze.py
```

It recomputes K-means, ARI, NMI, and pairwise stability, then writes results to `results/`. The archived seed-42 cluster assignments are reproduced exactly up to arbitrary cluster-label permutation (ARI = 1.0) for all three representations.

## Current repository contents

- `README.md` — project overview, methodology, preliminary results, and limitations.
- `analyze.py` — offline clustering and evaluation script.
- `requirements.txt` — pinned analysis dependencies.
- `.gitignore` — excludes local environments, editor files, and common secret files.
- `CITATION.cff` — citation metadata.
- `notebooks/ReasonLens_AI_Phase1.ipynb` — historical Phase 1 pilot/starter notebook.
- `report/Research_Report_Text.md` — accessible text edition of the three-page technical report.
- `research_data/annotations_completed.csv` — provisional AI-assisted labels for the 29 error cases.

**Publication status:** the source code, documentation, historical notebook, text report, and completed annotation table are public. The original PDF binary, predictions CSV, embedding archive, archived cluster assignments, annotation template, metrics JSON, PCA plot, and multi-seed result exports have not yet been uploaded. The analysis script requires the prediction table, embeddings, annotation table, and archived cluster assignments under `research_data/` to run; until those exports are added, the reproduction command is not yet runnable from a fresh clone.

The original Phase 1 notebook is a historical starter, not the final notebook that generated the 100-question evaluation. Its pilot defaults (10 questions and a 256-token generation cap) differ from the later 100-question, 512-token experiment. The exact final inference notebook, exact model/dataset revisions, and generation-runtime package lockfile were not present in the supplied archive. Therefore, full inference reproducibility is not currently claimed.

## Limitations and next steps

- Only 29 parseable numerical-error examples from one 100-question subset and one small model are clustered.
- 47/100 outputs failed the conservative format parser; parser failure may introduce selection bias.
- Silhouette scores are close to zero; clusters should not be interpreted as naturally distinct semantic classes.
- Four provisional error categories are compared with three clusters; the selected cluster count is exploratory.
- Pooled hidden states may encode topic, length, style, or lexical overlap rather than reasoning mechanisms.
- Next steps include independent human annotation, parser auditing, larger samples, additional models, cluster-count sensitivity analysis, and step-level representations.

## References

- Cobbe et al. (2021), [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168).
- [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- [Hugging Face Transformers model outputs](https://huggingface.co/docs/transformers/en/main_classes/output).
- [scikit-learn clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

The repository contains no original GSM8K dataset distribution or model weights. Follow the upstream dataset and model cards for terms and attribution.