import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_PROTOTYPES = {
    "overhead_clean": ["scene-0003", "scene-0006"],
    "overhead_occluded": ["scene-0008"],
    "other_view": ["scene-0001", "scene-0002", "scene-0004", "scene-0005", "scene-0007"],
}


def _normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def reduce_pca(values: np.ndarray, max_components: int = 64) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or len(values) < 2:
        return values.copy()
    centered = values - values.mean(axis=0, keepdims=True)
    components = min(max_components, values.shape[0] - 1, values.shape[1])
    u, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    return (u[:, :components] * singular_values[:components]).astype(np.float32)


def assign_prototype_labels(
    scene_ids: list[str],
    values: np.ndarray,
    prototypes: dict[str, list[str]],
    *,
    uncertainty_margin: float = 0.03,
):
    id_to_row = {scene_id: index for index, scene_id in enumerate(scene_ids)}
    names = []
    vectors = []
    for name, members in prototypes.items():
        rows = [id_to_row[member] for member in members if member in id_to_row]
        if rows:
            names.append(name)
            vectors.append(values[rows].mean(axis=0))
    if not vectors:
        return ["uncertain"] * len(scene_ids), [0.0] * len(scene_ids)
    similarities = _normalize(values) @ _normalize(np.stack(vectors)).T
    order = np.argsort(similarities, axis=1)
    labels = []
    scores = []
    declared = {member: name for name, members in prototypes.items() for member in members}
    for row_index, ranked in enumerate(order):
        best = ranked[-1]
        best_score = float(similarities[row_index, best])
        margin = best_score - float(similarities[row_index, ranked[-2]]) if len(names) > 1 else 1.0
        inferred = names[best] if margin >= uncertainty_margin else "uncertain"
        labels.append(declared.get(scene_ids[row_index], inferred))
        scores.append(best_score)
    return labels, scores


def cluster_embeddings(values: np.ndarray, min_cluster_size: int = 10, min_samples: int = 5):
    reduced = reduce_pca(values)
    if len(values) < min_cluster_size:
        return np.zeros(len(values), dtype=int), reduced
    import hdbscan

    labels = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min(min_samples, min_cluster_size - 1),
        metric="euclidean",
        core_dist_n_jobs=-1,
    ).fit_predict(reduced)
    return labels, reduced


def run_clustering(
    feature_dir: str | Path,
    output_csv: str | Path,
    *,
    prototypes: dict[str, list[str]] | None = None,
    min_cluster_size: int = 10,
    min_samples: int = 5,
    uncertainty_margin: float = 0.03,
):
    feature_dir = Path(feature_dir)
    values = np.load(feature_dir / "scene_embeddings.npy", allow_pickle=False)
    with (feature_dir / "scene_index.csv").open(newline="", encoding="utf-8") as handle:
        scene_ids = [row["scene"] for row in csv.DictReader(handle)]
    clusters, reduced = cluster_embeddings(values, min_cluster_size, min_samples)
    labels, scores = assign_prototype_labels(
        scene_ids,
        values,
        prototypes or DEFAULT_PROTOTYPES,
        uncertainty_margin=uncertainty_margin,
    )
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    partial = output_csv.with_name(f"{output_csv.name}.partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("scene", "cluster", "label", "prototype_score"))
        writer.writeheader()
        writer.writerows(
            {
                "scene": scene,
                "cluster": int(cluster),
                "label": label,
                "prototype_score": f"{score:.6f}",
            }
            for scene, cluster, label, score in zip(scene_ids, clusters, labels, scores)
        )
    os.replace(partial, output_csv)
    np.save(output_csv.with_suffix(".pca.npy"), reduced, allow_pickle=False)
    return {
        "scenes": len(scene_ids),
        "clusters": len(set(clusters.tolist())),
        "label_counts": dict(Counter(labels)),
    }
