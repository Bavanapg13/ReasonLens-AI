"""Reproduce ReasonLens AI cluster analyses from exported predictions and vectors.
No model or dataset download required. Annotations are AI-assisted, not human validated.
"""
import argparse
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize


def run(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(data_dir / "predictions.csv", dtype={"sample_id": str})
    archived = pd.read_csv(data_dir / "error_clusters.csv", dtype={"sample_id": str})
    annotations = pd.read_csv(
        data_dir / "annotations_completed.csv", dtype={"sample_id": str}
    )
    with np.load(data_dir / "embeddings.npz", allow_pickle=False) as vectors:
        response, prompt = vectors["response"], vectors["prompt"]

    assert len(predictions) == len(response) == len(prompt) == 100
    assert predictions.sample_id.is_unique
    assert archived.sample_id.is_unique
    assert annotations.sample_id.is_unique

    mask = (
        predictions.status.eq("numeric_error").to_numpy()
        & np.isfinite(response).all(axis=1)
    )
    subset = predictions.loc[mask].copy().reset_index(drop=True)
    assert len(subset) == 29

    # The archived vectors do not include sample IDs. Preserve export order,
    # then verify the error-subset order against the archived cluster table.
    assert subset.sample_id.tolist() == archived.sample_id.tolist()
    assert set(subset.sample_id) == set(annotations.sample_id)
    labels = subset[["sample_id"]].merge(
        annotations[["sample_id", "human_category"]],
        on="sample_id",
        validate="one_to_one",
    )["human_category"]

    features = {
        "response_hidden": normalize(response[mask]),
        "prompt_control": normalize(prompt[mask]),
        "tfidf_text": TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2000,
            token_pattern=r"(?u)\b\w+\b",
        ).fit_transform(subset.response),
    }
    seeds = [42, 10, 20, 30, 50, 60, 70, 80, 90, 100]
    rows, stability, single = [], {}, {}

    for method, matrix in features.items():
        labels_by_seed = []
        for seed in seeds:
            predicted = KMeans(
                n_clusters=3, random_state=seed, n_init=10
            ).fit_predict(matrix)
            labels_by_seed.append(predicted)
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "ARI": adjusted_rand_score(labels, predicted),
                    "NMI": normalized_mutual_info_score(labels, predicted),
                }
            )
            if seed == 42:
                archived_labels = archived[f"{method}_cluster"]
                single[method] = {
                    "silhouette_recomputed": float(
                        silhouette_score(matrix, predicted)
                    ),
                    "silhouette_archived": float(
                        silhouette_score(matrix, archived_labels)
                    ),
                    "ARI_archived": float(
                        adjusted_rand_score(labels, archived_labels)
                    ),
                    "NMI_archived": float(
                        normalized_mutual_info_score(labels, archived_labels)
                    ),
                    "archive_reproduction_ARI": float(
                        adjusted_rand_score(archived_labels, predicted)
                    ),
                }

        pair_scores = [
            adjusted_rand_score(a, b)
            for a, b in combinations(labels_by_seed, 2)
        ]
        stability[method] = {
            "mean_pairwise_ARI": float(np.mean(pair_scores)),
            "sd_pairwise_ARI": float(np.std(pair_scores)),
            "pairs": len(pair_scores),
        }

    multi = pd.DataFrame(rows)
    summary = multi.groupby("method")[["ARI", "NMI"]].agg(["mean", "std"])
    multi.to_csv(out_dir / "multi_seed_results.csv", index=False)
    summary.to_csv(out_dir / "multi_seed_summary.csv")
    result = {
        "status_counts": {
            key: int(value)
            for key, value in predictions.status.value_counts().items()
        },
        "annotations": {
            key: int(value)
            for key, value in annotations.human_category.value_counts().items()
        },
        "single_seed": single,
        "stability": stability,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "seeds": seeds,
        "annotation_provenance": "AI-assisted, pending independent human review",
    }
    (out_dir / "recomputed_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    print(summary.round(4))


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=base / "research_data")
    parser.add_argument("--out-dir", type=Path, default=base / "results")
    arguments = parser.parse_args()
    run(arguments.data_dir, arguments.out_dir)
