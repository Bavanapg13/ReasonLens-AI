# ReasonLens AI — Research Report

**A comparative analysis of latent-space and textual representations for LLM reasoning failures**

Bavana P G · B.Tech Information Technology, Sri Sairam Engineering College  
December 2026 · Exploratory prototype; not peer-reviewed

## Abstract

This pilot investigates whether generated-response hidden states reveal recurring mathematical reasoning error categories better than lexical features or prompt representations. Qwen2.5-0.5B-Instruct was evaluated on 100 GSM8K questions reserved from a 10-question development subset. The parser identified 23 correct responses, 29 numerical errors, 47 unparsed responses and one truncation. Three representations were clustered using K-means. On the 29 parsed errors, response hidden states attained mean adjusted Rand index (ARI) 0.1096, normalized mutual information (NMI) 0.2606 and mean pairwise cluster stability 0.5334 over ten seeds. These exceed the corresponding average TF-IDF values, but absolute agreement is weak and the error annotations are AI-assisted. Results motivate larger studies with independent human annotation and step-level features.

## 1. Research question and motivation

Can a Transformer representation of a generated answer group recurring visible reasoning mistakes more consistently than a text-only representation? GSM8K provides a mathematical word-problem benchmark. The study compares a learned representation with a low-cost lexical baseline and a prompt-only control.

## 2. Experimental design

| Component | Configuration |
|---|---|
| Model and benchmark | Qwen2.5-0.5B-Instruct; GSM8K main test split |
| Development/evaluation | 10 development queries; next 100 from seed-42 shuffled test set; no overlap |
| Generation | Greedy decoding; 512-token cap; concise calculation prompt; no reference answer in prompt |
| Representations | Mean final-layer generated-token vectors (896 dimensions, excluding special tokens); mean prompt vectors; TF-IDF unigrams/bigrams, max 2,000 features |
| Clustering | L2 normalization for hidden vectors; K-means, k=3, n_init=10; seeds 42, 10, 20, 30, 50, 60, 70, 80, 90, 100 |
| Validation | Silhouette, ARI and NMI; mean pairwise ARI across 45 seed pairs; preliminary AI-assisted first-visible-error labels |

Evaluation uses the same held-out examples across clustering seeds. A seed changes initialization, not the underlying sample; seed variation is not uncertainty over a population.

## 3. Benchmark outcomes

| Outcome | Count | Interpretation |
|---|---:|---|
| Correct | 23 | Numerically correct parsed final answer |
| Numerical error | 29 | Parsed value differs from reference |
| Format failure | 47 | Unparsed; mathematical correctness unresolved |
| Truncated | 1 | Generation reached the token cap |

Observed accuracy is 23/100 (23%). Among the 52 successfully parsed answers, it is 23/52 (44.23%). In the development set, parser revision recovered valid answer formats; that is an evaluation change, not improved model reasoning.

## 4. Cluster comparison

| Representation | Silhouette (seed 42) | ARI (seed 42) | NMI (seed 42) | Mean ARI ± SD | Mean NMI ± SD | Stability |
|---|---:|---:|---:|---:|---:|---:|
| Response hidden | 0.0966 | 0.0848 | 0.2500 | 0.1096 ± 0.0276 | 0.2606 ± 0.0141 | 0.5334 |
| Prompt control | 0.0925 | 0.0227 | 0.1141 | 0.0104 ± 0.0727 | 0.1123 ± 0.0429 | 0.4810 |
| TF-IDF | 0.0171 | 0.1828 | 0.2528 | 0.0909 ± 0.0685 | 0.2210 ± 0.0635 | 0.3181 |

Silhouette, ARI and NMI columns marked seed 42 are from that initialization. Stability is mean pairwise ARI across 45 initialization pairs. Standard deviations for annotation agreement summarize ten seeds. Silhouette scores are within-representation measures and do not directly establish semantic agreement.

TF-IDF leads at seed 42. Across ten initializations, response embeddings show higher mean ARI and NMI and higher pairwise stability. However, all silhouettes are near zero and agreement with provisional error labels is weak; the results do not establish statistical significance or superiority across models.

## 5. Preliminary error taxonomy

| Earliest visible failure category | Count | Share of 29 |
|---|---:|---:|
| Interpretation | 15 | 51.7% |
| Incorrect operation | 7 | 24.1% |
| Omission | 5 | 17.2% |
| Unsupported answer | 2 | 6.9% |

Categories describe the first consequential error visible in the generated text, not the model's actual hidden reasoning process. The current labels were assigned with AI assistance and have not been independently verified by human annotators. One problem has ambiguous wording and a negative currency-sign parsing issue was flagged.

## 6. Limitations

- **Selection bias:** nearly half the outputs are unparsed, potentially changing the subset of failures studied.
- **Sample size:** only 29 eligible errors, one model and one benchmark; four observed error categories but three clusters.
- **Confounds:** whole-response vector means can encode topic, length and wording.
- **No step-level localization:** automatic earliest-failure-step detection is not demonstrated.
- **Reproducibility:** exact inference software and dataset/model revisions were absent from the export; embeddings were matched to predictions in saved row order.
- **Annotation validity:** AI-assisted labels are provisional and require independent human review.

## 7. Conclusion and next work

The available evidence supports a tentative observation: generated-response hidden representations may yield more stable clusters than conventional text features under repeated initialization. A stronger study should review the annotations independently, measure inter-annotator agreement, audit parse failures on separately reserved data, compare more models and layers, and extract step-level representations. Confidence intervals over independent examples and cluster-count sensitivity should be reported.

## 8. Evidence and references

The research archive contains the 100 predictions, 896-dimensional vectors, stored cluster assignments and PCA visualization. The accompanying offline analysis reproduced all three archived cluster partitions up to label permutation (ARI=1.0), and reproduced the reported multi-seed summaries and stability values to the displayed precision.

1. Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems*. arXiv:2110.14168.
2. Qwen. *Qwen2.5-0.5B-Instruct* model card.
3. OpenAI. *GSM8K* dataset.
4. scikit-learn. *Clustering performance evaluation*.
