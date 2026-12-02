"""Phân cụm bài hát: K-Means, DBSCAN, Hierarchical + giảm chiều PCA, UMAP."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RS = config.RANDOM_STATE

FEATURE_VI = {
    "danceability": "dễ nhảy", "energy": "năng lượng", "loudness": "độ lớn",
    "speechiness": "lời nói", "acousticness": "acoustic", "instrumentalness": "không lời",
    "liveness": "biểu diễn live", "valence": "tích cực", "tempo": "tempo",
}


def _scores(X, labels, sample=10000) -> dict:
    mask = labels >= 0                           # bỏ nhiễu (DBSCAN = -1)
    X, labels = X[mask], labels[mask]
    if len(np.unique(labels)) < 2:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    if len(X) > sample:
        idx = np.random.default_rng(RS).choice(len(X), sample, replace=False)
        Xs, ls = X[idx], labels[idx]
    else:
        Xs, ls = X, labels
    return {
        "silhouette": float(silhouette_score(Xs, ls)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def evaluate_kmeans(X, k_range=range(2, 13)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(X)
        s = _scores(X, km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, **s})
        print(f"[kmeans] k={k:2d} inertia={km.inertia_:,.0f} silhouette={s['silhouette']:.3f}")
    return pd.DataFrame(rows)


def knee_point(y: np.ndarray) -> int:
    """Tìm điểm khuỷu (kneedle) của đường cong tăng dần."""
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    return int(np.argmax(x - yn))  # khoảng cách lớn nhất tới đường chéo


def name_clusters(profile_z: pd.DataFrame) -> dict:
    """Đặt tên cụm tự động dựa trên 2 đặc trưng nổi bật nhất (theo z-score)."""
    names = {}
    for c, row in profile_z.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        parts = [("cao " if row[f] > 0 else "thấp ") + FEATURE_VI.get(f, f) for f in top]
        names[c] = f"Cụm {c}: " + ", ".join(parts)
    return names


def run(df: pd.DataFrame | None = None) -> dict:
    t0 = time.time()
    if df is None:
        df = pd.read_parquet(config.CLEAN_PARQUET)
    feats = config.CLUSTER_FEATURES
    scaler = StandardScaler().fit(df[feats])
    X = scaler.transform(df[feats])

    # ---------------- PCA ----------------
    pca_full = PCA(random_state=RS).fit(X)
    pca = PCA(n_components=3, random_state=RS).fit(X)
    P = pca.transform(X)
    pca_info = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(feats))],
        "explained_variance_ratio": pca_full.explained_variance_ratio_,
        "cumulative": np.cumsum(pca_full.explained_variance_ratio_),
    })
    loadings = pd.DataFrame(pca_full.components_[:3].T, index=feats, columns=["PC1", "PC2", "PC3"])

    # ---------------- K-Means ----------------
    k_eval = evaluate_kmeans(X)
    cand = k_eval[k_eval["k"] >= 3]
    best_k = int(cand.loc[cand["silhouette"].idxmax(), "k"])
    print(f"[kmeans] Chọn k = {best_k}")
    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=RS).fit(X)
    df_full = df[["track_id"]].copy()
    df_full["kmeans"] = kmeans.labels_
    df_full[["pca1", "pca2", "pca3"]] = P

    # ---------------- Mẫu cho UMAP / DBSCAN / Hierarchical ----------------
    rng = np.random.default_rng(RS)
    s_idx = np.sort(rng.choice(len(df), min(config.UMAP_SAMPLE, len(df)), replace=False))
    Xs = X[s_idx]

    import umap
    print("[umap] Đang chạy UMAP ...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.05, n_components=2, random_state=RS)
    U = reducer.fit_transform(Xs)

    # ---------------- DBSCAN (trên không gian UMAP) ----------------
    min_samples = 30
    nn = NearestNeighbors(n_neighbors=min_samples).fit(U)
    kdist = np.sort(nn.kneighbors(U)[0][:, -1])
    eps = float(kdist[knee_point(kdist)])
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(U)
    db_labels = db.labels_
    n_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    print(f"[dbscan] eps={eps:.3f} -> {n_db} cụm, nhiễu={np.mean(db_labels == -1):.1%}")

    # ---------------- Hierarchical (Ward) ----------------
    h_n = min(config.HIER_SAMPLE, len(s_idx))
    h_pos = np.sort(rng.choice(len(s_idx), h_n, replace=False))
    Z = linkage(Xs[h_pos], method="ward")
    h_labels = fcluster(Z, t=best_k, criterion="maxclust") - 1
    hier = np.full(len(s_idx), -2)
    hier[h_pos] = h_labels

    sample = df.iloc[s_idx][["track_id"]].copy()
    sample["umap1"], sample["umap2"] = U[:, 0], U[:, 1]
    sample["dbscan"] = db_labels
    sample["hierarchical"] = hier
    sample["in_hier_sample"] = hier >= 0

    # ---------------- Đánh giá & so sánh ----------------
    metrics = {
        "kmeans": {"n_clusters": best_k, "n_samples": len(X), **_scores(X, kmeans.labels_)},
        "dbscan": {"n_clusters": n_db, "eps": eps, "min_samples": min_samples,
                   "noise_ratio": float(np.mean(db_labels == -1)), "n_samples": len(Xs),
                   "space": "UMAP-2D", **_scores(Xs, db_labels)},
        "hierarchical": {"n_clusters": best_k, "linkage": "ward", "n_samples": h_n,
                         **_scores(Xs[h_pos], h_labels)},
    }

    # Hồ sơ cụm K-Means
    prof = df.assign(cluster=kmeans.labels_).groupby("cluster")[feats + ["popularity"]].mean()
    prof_z = pd.DataFrame(kmeans.cluster_centers_, columns=feats)
    names = name_clusters(prof_z)
    prof["name"] = prof.index.map(names)
    prof["size"] = pd.Series(kmeans.labels_).value_counts().sort_index()

    # ---------------- Lưu kết quả ----------------
    d = config.CLUSTER_DIR
    df_full.to_parquet(d / "kmeans_full.parquet", index=False)
    sample.to_parquet(d / "sample_embeddings.parquet", index=False)
    k_eval.to_csv(d / "kmeans_eval.csv", index=False)
    pca_info.to_csv(d / "pca_variance.csv", index=False)
    loadings.to_csv(d / "pca_loadings.csv")
    prof.to_csv(d / "kmeans_profiles.csv")
    prof_z.to_csv(d / "kmeans_centers_z.csv")
    np.save(d / "hier_linkage.npy", Z)
    np.save(d / "dbscan_kdist.npy", kdist)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "pca": pca, "features": feats,
                 "names": names}, d / "cluster_models.joblib")
    with open(d / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[cluster] Hoàn tất sau {time.time()-t0:.0f}s")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    run()

