"""
Dashboard tương tác – Phân tích, khai phá & trực quan hóa đặc trưng âm nhạc Spotify.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from ui.theme import (COLORS, empty_state, inject_theme, kpi_row, nav_label, page_header,
                      section, sidebar_brand)

st.set_page_config(page_title="Spotify Music Analytics", page_icon=":material/graphic_eq:", layout="wide")
inject_theme()

FEATURE_LABELS = {
    "danceability": "Danceability (dễ nhảy)", "energy": "Energy (năng lượng)",
    "loudness": "Loudness (dB)", "speechiness": "Speechiness (lời nói)",
    "acousticness": "Acousticness", "instrumentalness": "Instrumentalness (không lời)",
    "liveness": "Liveness (live)", "valence": "Valence (cảm xúc tích cực)",
    "tempo": "Tempo (BPM)", "duration_min": "Thời lượng (phút)", "key": "Key (tông)",
    "mode": "Mode (Major=1)", "time_signature": "Nhịp", "explicit": "Explicit",
    "genre_popularity_te": "Độ phổ biến TB của thể loại", "popularity": "Popularity",
}
RADAR_FEATS = ["danceability", "energy", "speechiness", "acousticness",
               "instrumentalness", "liveness", "valence"]
SPOTIFY_GREEN = COLORS["primary"]  # tên cũ giữ lại để tương thích


def lbl(f):
    return FEATURE_LABELS.get(f, f)


# --------------------------------------------------------------------------- #
# Tải dữ liệu (cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Đang tải dữ liệu ...")
def load_data():
    df = pd.read_parquet(config.CLEAN_PARQUET)
    km_path = config.CLUSTER_DIR / "kmeans_full.parquet"
    if km_path.exists():
        df = df.merge(pd.read_parquet(km_path), on="track_id", how="left")
    return df


@st.cache_data
def load_cluster_artifacts():
    d = config.CLUSTER_DIR
    if not (d / "metrics.json").exists():
        return None
    return {
        "metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8")),
        "k_eval": pd.read_csv(d / "kmeans_eval.csv"),
        "pca_var": pd.read_csv(d / "pca_variance.csv"),
        "loadings": pd.read_csv(d / "pca_loadings.csv", index_col=0),
        "profiles": pd.read_csv(d / "kmeans_profiles.csv", index_col=0),
        "centers_z": pd.read_csv(d / "kmeans_centers_z.csv", index_col=0),
        "sample": pd.read_parquet(d / "sample_embeddings.parquet"),
        "linkage": np.load(d / "hier_linkage.npy"),
        "kdist": np.load(d / "dbscan_kdist.npy"),
    }


@st.cache_resource
def load_cluster_models():
    p = config.CLUSTER_DIR / "cluster_models.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_data
def load_model_artifacts():
    d = config.MODEL_DIR
    if not (d / "metrics.json").exists():
        return None
    return {
        "metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8")),
        "fi": pd.read_csv(d / "feature_importance.csv"),
        "pred": pd.read_parquet(d / "test_predictions.parquet"),
        "X_xgb": pd.read_parquet(d / "shap_X_xgb.parquet"),
        "X_rf": pd.read_parquet(d / "shap_X_rf.parquet"),
        "sv_xgb": np.load(d / "shap_values_xgb.npy"),
        "sv_rf": np.load(d / "shap_values_rf.npy"),
    }


@st.cache_resource
def load_models():
    d = config.MODEL_DIR
    if not (d / "xgboost.joblib").exists():
        return None
    return {"xgboost": joblib.load(d / "xgboost.joblib"),
            "random_forest": joblib.load(d / "random_forest.joblib"),
            "encoder": joblib.load(d / "genre_encoder.joblib")}


@st.cache_resource
def nn_index(_X, n):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=11).fit(_X)


if not config.CLEAN_PARQUET.exists():
    st.error("Chưa có dữ liệu đã xử lý. Hãy chạy: `python run_pipeline.py`")
    st.stop()

df = load_data()
# Chỉ gọi hàm cache khi file kết quả đã tồn tại (tránh cache giá trị None)
CA = load_cluster_artifacts() if (config.CLUSTER_DIR / "metrics.json").exists() else None
MA = load_model_artifacts() if (config.MODEL_DIR / "metrics.json").exists() else None

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
sidebar_brand()
PAGES = {
    "Tổng quan": ("dashboard", "Phân tích"),
    "Khám phá dữ liệu": ("bar_chart", "Phân tích"),
    "Phân cụm bài hát": ("hub", "Phân tích"),
    "Dự đoán độ phổ biến": ("model_training", "Mô hình"),
    "Tra cứu & gợi ý": ("search", "Mô hình"),
    "Spotify Web API": ("cloud_sync", "Dữ liệu"),
}
nav_label("Điều hướng")
_qp = st.query_params.get("page", "")
_idx = list(PAGES).index(_qp) if _qp in PAGES else 0
page = st.sidebar.radio("Điều hướng", list(PAGES), index=_idx, label_visibility="collapsed",
                        format_func=lambda p: f":material/{PAGES[p][0]}: {p}")
st.query_params["page"] = page
nav_label("Bộ lọc dữ liệu")
all_genres = sorted(df["track_genre"].unique())
sel_genres = st.sidebar.multiselect("Thể loại", all_genres, placeholder="Tất cả thể loại")
pop_range = st.sidebar.slider("Độ phổ biến", 0, 100, (0, 100))
fdf = df[df["popularity"].between(*pop_range)]
if sel_genres:
    fdf = fdf[fdf["track_genre"].isin(sel_genres)]
st.sidebar.caption(f"Đang hiển thị **{len(fdf):,}** / {len(df):,} bài hát")
if fdf.empty:
    page_header(page, eyebrow=PAGES[page][1])
    empty_state("Không có bài hát phù hợp bộ lọc", "Mở rộng khoảng độ phổ biến hoặc bỏ bớt thể loại ở thanh bên.")
    st.stop()
st.sidebar.divider()
st.sidebar.caption("Nguồn: Spotify Web API · " + config.DATASET_INFO["name"])


# =========================================================================== #
# 1. TỔNG QUAN
# =========================================================================== #
if page == "Tổng quan":
    page_header("Tổng quan đặc trưng âm nhạc", "Phân tích, khai phá và trực quan hóa dữ liệu Spotify bằng học máy.", "Tổng quan")
    st.markdown(
        "Ứng dụng các kỹ thuật học máy: **K-Means, DBSCAN, Hierarchical Clustering** kết hợp "
        "**PCA, UMAP** để khám phá nhóm bài hát tương đồng; **Random Forest, XGBoost + SHAP** "
        "để dự đoán và giải thích độ phổ biến.")
    kpi_row([("Số bài hát", f"{len(fdf):,}"), ("Nghệ sĩ", f"{fdf['main_artist'].nunique():,}"),
             ("Thể loại", f"{fdf['track_genre'].nunique()}"), ("Popularity TB", f"{fdf['popularity'].mean():.1f}"),
             ("Tempo TB", f"{fdf['tempo'].mean():.0f} BPM")])
    section("Nguồn dữ liệu", "Toàn bộ dữ liệu bắt nguồn từ Spotify Web API chính thức.")
    with st.expander("Nguồn dữ liệu chính thống", expanded=True):
        st.markdown(f"""
- **Spotify Web API** (chính thức): {config.DATASET_INFO['source']}
  – endpoint `/tracks` (metadata, popularity) và `/audio-features` (danceability, energy, tempo, valence, ...).
- **Bộ dữ liệu**: *{config.DATASET_INFO['name']}* – 114 thể loại, được thu thập bằng Spotify Web API.
  Bản gốc: [Kaggle]({config.DATASET_INFO['kaggle']}) · Bản sao: [Hugging Face]({config.DATASET_INFO['mirror']}) · Giấy phép {config.DATASET_INFO['license']}.
- Mọi `track_id` đều là mã định danh chính thức của Spotify và có thể kiểm chứng trực tiếp tại trang **Spotify Web API**.

> **Lưu ý:** từ 27/11/2024, Spotify đã ngừng cung cấp `/audio-features` cho ứng dụng mới,
> vì vậy các đặc trưng âm thanh được lấy từ bộ dữ liệu đã thu thập qua API trước thời điểm này.
""")
    section("Mẫu dữ liệu", "200 bản ghi đầu tiên theo bộ lọc hiện tại.")
    st.dataframe(fdf[["track_name", "artists", "track_genre", "popularity", "energy",
                      "valence", "tempo", "danceability", "mood"]].head(200), width="stretch")
    section("Thống kê mô tả", "Trung bình, độ lệch chuẩn và phân vị của các đặc trưng âm thanh.")
    st.dataframe(fdf[config.AUDIO_FEATURES + ["popularity", "duration_min"]].describe().T
                 .style.format("{:.3f}"), width="stretch")

# =========================================================================== #
# 2. EDA
# =========================================================================== #
elif page == "Khám phá dữ liệu":
    page_header("Khám phá dữ liệu", "Phân phối, tương quan, thể loại, cảm xúc và nghệ sĩ.", "Phân tích")
    t1, t2, t3, t4 = st.tabs(["Phân phối & tương quan", "Thể loại", "Cảm xúc & tempo",
                              "Nghệ sĩ & độ phổ biến"])
    with t1:
        c1, c2 = st.columns(2)
        feat = c1.selectbox("Đặc trưng", config.AUDIO_FEATURES + ["popularity", "duration_min"],
                            format_func=lbl)
        fig = px.histogram(fdf, x=feat, nbins=60, color_discrete_sequence=[SPOTIFY_GREEN],
                           marginal="box", title=f"Phân phối {lbl(feat)}")
        c1.plotly_chart(fig, width="stretch")
        corr = fdf[config.AUDIO_FEATURES + ["popularity", "duration_min"]].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Ma trận tương quan")
        fig.update_layout(height=520)
        c2.plotly_chart(fig, width="stretch")

        section("Quan hệ giữa hai đặc trưng", "Chọn hai đặc trưng và biến dùng để tô màu.")
        c1, c2, c3 = st.columns(3)
        xf = c1.selectbox("Trục X", config.AUDIO_FEATURES, index=1, format_func=lbl)
        yf = c2.selectbox("Trục Y", config.AUDIO_FEATURES + ["popularity"], index=8, format_func=lbl)
        colf = c3.selectbox("Màu theo", ["mood", "popularity", "mode_name", "tempo_category"])
        s = fdf.sample(min(8000, len(fdf)), random_state=1)
        fig = px.scatter(s, x=xf, y=yf, color=colf, opacity=0.5,
                         hover_data=["track_name", "artists", "track_genre"])
        st.plotly_chart(fig, width="stretch")

    with t2:
        g = (fdf.groupby("track_genre")
             .agg(popularity=("popularity", "mean"), energy=("energy", "mean"),
                  valence=("valence", "mean"), tempo=("tempo", "mean"),
                  danceability=("danceability", "mean"), n=("track_id", "count"))
             .reset_index())
        n_top = st.slider("Số thể loại hiển thị", 5, min(60, len(g)), min(25, len(g)))
        top = g.sort_values("popularity", ascending=False).head(n_top)
        fig = px.bar(top, x="track_genre", y="popularity", color="energy",
                     color_continuous_scale="Viridis",
                     title="Thể loại có độ phổ biến trung bình cao nhất (màu = năng lượng)")
        st.plotly_chart(fig, width="stretch")
        fig = px.scatter(g, x="valence", y="energy", size="n", color="popularity",
                         hover_name="track_genre", text="track_genre",
                         color_continuous_scale="Turbo",
                         title="Bản đồ thể loại theo Valence – Energy")
        fig.update_traces(textposition="top center", textfont_size=8)
        fig.update_layout(height=650)
        st.plotly_chart(fig, width="stretch")

        section("So sánh hồ sơ âm thanh", "Chọn một hoặc nhiều thể loại để so sánh trên biểu đồ radar.")
        cmp = st.multiselect("Chọn thể loại", all_genres,
                             default=[x for x in ["pop", "rock", "classical", "hip-hop"] if x in all_genres])
        if cmp:
            fig = go.Figure()
            for gname in cmp:
                vals = df[df["track_genre"] == gname][RADAR_FEATS].mean()
                fig.add_trace(go.Scatterpolar(r=list(vals) + [vals.iloc[0]],
                                              theta=RADAR_FEATS + [RADAR_FEATS[0]],
                                              fill="toself", name=gname))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=500)
            st.plotly_chart(fig, width="stretch")
            bf = st.selectbox("Phân phối đặc trưng theo thể loại", config.AUDIO_FEATURES +
                              ["popularity"], format_func=lbl)
            fig = px.box(df[df["track_genre"].isin(cmp)], x="track_genre", y=bf, color="track_genre")
            st.plotly_chart(fig, width="stretch")

    with t3:
        c1, c2 = st.columns(2)
        m = fdf["mood"].value_counts().reset_index()
        fig = px.pie(m, names="mood", values="count", hole=0.45,
                     title="Sắc thái cảm xúc (mô hình Valence × Energy)")
        c1.plotly_chart(fig, width="stretch")
        fig = px.box(fdf, x="mood", y="popularity", color="mood", title="Độ phổ biến theo cảm xúc")
        c2.plotly_chart(fig, width="stretch")
        s = fdf.sample(min(10000, len(fdf)), random_state=2)
        fig = px.scatter(s, x="valence", y="energy", color="mood", opacity=0.45,
                         hover_data=["track_name", "artists"], title="Bản đồ cảm xúc bài hát")
        fig.add_hline(y=0.5, line_dash="dash"); fig.add_vline(x=0.5, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        order = ["Chậm (<76)", "Vừa (76-108)", "Trung bình nhanh (108-120)",
                 "Nhanh (120-168)", "Rất nhanh (>168)"]
        tc = fdf.groupby("tempo_category").agg(n=("track_id", "count"),
                                               popularity=("popularity", "mean")).reindex(order).reset_index()
        fig = px.bar(tc, x="tempo_category", y="n", color="popularity", title="Phân bố nhóm tempo")
        c1.plotly_chart(fig, width="stretch")
        km = fdf.groupby(["key_name", "mode_name"]).size().reset_index(name="n")
        fig = px.bar(km, x="key_name", y="n", color="mode_name", barmode="group",
                     title="Phân bố tông (key) & điệu thức (mode)")
        c2.plotly_chart(fig, width="stretch")

    with t4:
        c1, c2 = st.columns(2)
        a = (fdf.groupby("main_artist").agg(popularity=("popularity", "mean"),
                                            n=("track_id", "count")).query("n >= 5")
             .sort_values("popularity", ascending=False).head(20).reset_index())
        fig = px.bar(a, x="popularity", y="main_artist", orientation="h", color="n",
                     title="Top 20 nghệ sĩ (≥5 bài) theo popularity TB")
        fig.update_layout(yaxis=dict(autorange="reversed"), height=600)
        c1.plotly_chart(fig, width="stretch")
        lv = fdf["popularity_level"].value_counts().reset_index()
        fig = px.bar(lv, x="popularity_level", y="count", color="popularity_level",
                     title="Phân bố mức độ phổ biến")
        c2.plotly_chart(fig, width="stretch")
        fig = px.box(fdf, x="explicit", y="popularity", color="explicit",
                     title="Popularity: bài có nội dung explicit (1) vs không (0)")
        c2.plotly_chart(fig, width="stretch")
        section("Top 50 bài hát phổ biến nhất")
        st.dataframe(fdf.nlargest(50, "popularity")[["track_name", "artists", "track_genre",
                                                     "popularity", "energy", "valence", "tempo"]],
                     width="stretch")

# =========================================================================== #
# 3. PHÂN CỤM
# =========================================================================== #
elif page == "Phân cụm bài hát":
    page_header("Phân cụm bài hát", "K-Means, DBSCAN và Hierarchical kết hợp PCA, UMAP.", "Phân tích")
    if CA is None:
        empty_state("Chưa có kết quả phân cụm", "Chạy `python run_pipeline.py` rồi tải lại trang."); st.stop()
    M = CA["metrics"]
    names = load_cluster_models()["names"]
    samp = CA["sample"].merge(df, on="track_id", how="left")
    samp["kmeans_name"] = samp["kmeans"].map(names)

    tk, tdb, th, tdr, tcmp = st.tabs(["K-Means", "DBSCAN", "Hierarchical", "PCA vs UMAP", "So sánh"])

    with tk:
        ke = CA["k_eval"]
        c1, c2 = st.columns(2)
        fig = px.line(ke, x="k", y="inertia", markers=True, title="Phương pháp Elbow (Inertia)")
        c1.plotly_chart(fig, width="stretch")
        fig = px.line(ke, x="k", y="silhouette", markers=True, title="Silhouette Score theo k")
        fig.add_vline(x=M["kmeans"]["n_clusters"], line_dash="dash", line_color="red")
        c2.plotly_chart(fig, width="stretch")
        st.info(f"Số cụm được chọn: **k = {M['kmeans']['n_clusters']}** (silhouette cao nhất với k ≥ 3).")

        c1, c2 = st.columns([3, 2])
        emb = c1.radio("Không gian hiển thị", ["UMAP 2D", "PCA 2D", "PCA 3D"], horizontal=True)
        if emb == "UMAP 2D":
            fig = px.scatter(samp, x="umap1", y="umap2", color="kmeans_name", opacity=0.6,
                             hover_data=["track_name", "artists", "track_genre"])
        elif emb == "PCA 2D":
            fig = px.scatter(samp, x="pca1", y="pca2", color="kmeans_name", opacity=0.6,
                             hover_data=["track_name", "artists", "track_genre"])
        else:
            fig = px.scatter_3d(samp.sample(min(8000, len(samp)), random_state=0), x="pca1", y="pca2",
                                z="pca3", color="kmeans_name", opacity=0.6,
                                hover_data=["track_name", "artists"])
            fig.update_traces(marker_size=2)
        fig.update_layout(height=600, legend=dict(orientation="h", y=-0.15))
        c1.plotly_chart(fig, width="stretch")

        prof = CA["profiles"]
        c2.markdown("**Hồ sơ cụm (giá trị trung bình)**")
        c2.dataframe(prof[["name", "size", "popularity", "energy", "valence", "tempo",
                           "danceability", "acousticness"]].style.format(precision=2),
                     width="stretch")
        fig = px.imshow(CA["centers_z"].rename(index=names), text_auto=".1f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-2, zmax=2,
                        title="Tâm cụm (z-score) – đặc trưng nổi bật của từng cụm")
        st.plotly_chart(fig, width="stretch")

        c1, c2 = st.columns(2)
        fig = go.Figure()
        for cid, row in prof.iterrows():
            v = row[RADAR_FEATS].astype(float)
            fig.add_trace(go.Scatterpolar(r=list(v) + [v.iloc[0]], theta=RADAR_FEATS + [RADAR_FEATS[0]],
                                          fill="toself", name=str(row["name"])))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=520,
                          title="Radar đặc trưng các cụm", legend=dict(font_size=9))
        c1.plotly_chart(fig, width="stretch")
        cid = c2.selectbox("Xem thành phần thể loại của cụm", sorted(df["kmeans"].dropna().unique()),
                           format_func=lambda x: names[int(x)])
        sub = df[df["kmeans"] == cid]
        tg = sub["track_genre"].value_counts().head(15).reset_index()
        fig = px.bar(tg, x="count", y="track_genre", orientation="h", title="Top 15 thể loại trong cụm")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        c2.plotly_chart(fig, width="stretch")
        st.markdown(f"**Bài hát phổ biến nhất trong {names[int(cid)]}**")
        st.dataframe(sub.nlargest(20, "popularity")[["track_name", "artists", "track_genre",
                                                     "popularity", "mood"]], width="stretch")

    with tdb:
        m = M["dbscan"]
        c = st.columns(4)
        c[0].metric("Số cụm", m["n_clusters"]); c[1].metric("eps", f"{m['eps']:.3f}")
        c[2].metric("min_samples", m["min_samples"]); c[3].metric("Tỷ lệ nhiễu", f"{m['noise_ratio']:.1%}")
        c1, c2 = st.columns([1, 2])
        kd = CA["kdist"]
        fig = px.line(y=kd, title=f"Đồ thị k-distance (k={m['min_samples']}) để chọn eps",
                      labels={"x": "Điểm (sắp xếp)", "y": "Khoảng cách tới láng giềng thứ k"})
        fig.add_hline(y=m["eps"], line_dash="dash", line_color="red")
        c1.plotly_chart(fig, width="stretch")
        samp["dbscan_lbl"] = samp["dbscan"].map(lambda x: "Nhiễu" if x == -1 else f"Cụm {x}")
        fig = px.scatter(samp, x="umap1", y="umap2", color="dbscan_lbl", opacity=0.6,
                         hover_data=["track_name", "artists", "track_genre"],
                         title="DBSCAN trên không gian UMAP (phát hiện cụm mật độ & nhiễu)")
        fig.update_layout(height=600)
        c2.plotly_chart(fig, width="stretch")
        dbp = samp[samp["dbscan"] >= 0].groupby("dbscan_lbl").agg(
            n=("track_id", "count"), popularity=("popularity", "mean"),
            energy=("energy", "mean"), valence=("valence", "mean"),
            acousticness=("acousticness", "mean"), instrumentalness=("instrumentalness", "mean"),
            speechiness=("speechiness", "mean"),
            top_genre=("track_genre", lambda s: s.value_counts().index[0]))
        st.dataframe(dbp.style.format(precision=2), width="stretch")

    with th:
        from scipy.cluster.hierarchy import dendrogram
        m = M["hierarchical"]
        st.markdown(f"Ward linkage trên mẫu **{m['n_samples']:,}** bài hát, cắt thành **{m['n_clusters']}** cụm.")
        c1, c2 = st.columns(2)
        p = c1.slider("Số nhánh hiển thị (truncate)", 10, 60, 30)
        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(CA["linkage"], truncate_mode="lastp", p=p, ax=ax, color_threshold=None,
                   leaf_rotation=90)
        ax.set_title("Dendrogram (Ward)"); ax.set_ylabel("Khoảng cách")
        c1.pyplot(fig)
        hs = samp[samp["in_hier_sample"]].copy()
        hs["hier_lbl"] = "Cụm " + hs["hierarchical"].astype(str)
        fig = px.scatter(hs, x="umap1", y="umap2", color="hier_lbl", opacity=0.7,
                         hover_data=["track_name", "artists", "track_genre"],
                         title="Hierarchical Clustering trên UMAP")
        c2.plotly_chart(fig, width="stretch")
        ct = pd.crosstab(hs["hierarchical"], hs["kmeans"])
        fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Greens",
                        labels=dict(x="K-Means", y="Hierarchical"),
                        title="Bảng chéo: Hierarchical vs K-Means")
        st.plotly_chart(fig, width="stretch")

    with tdr:
        c1, c2 = st.columns(2)
        pv = CA["pca_var"]
        fig = go.Figure()
        fig.add_bar(x=pv["component"], y=pv["explained_variance_ratio"], name="Từng thành phần")
        fig.add_scatter(x=pv["component"], y=pv["cumulative"], name="Tích lũy", mode="lines+markers")
        fig.update_layout(title="PCA – tỷ lệ phương sai giải thích")
        c1.plotly_chart(fig, width="stretch")
        fig = px.imshow(CA["loadings"], text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="PCA loadings (đóng góp của đặc trưng)")
        c2.plotly_chart(fig, width="stretch")
        colby = st.selectbox("Tô màu theo", ["track_genre", "mood", "popularity", "energy",
                                             "acousticness", "kmeans_name"])
        top_g = df["track_genre"].value_counts().index[:12]
        s = samp if colby != "track_genre" else samp[samp["track_genre"].isin(top_g)]
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.scatter(s, x="pca1", y="pca2", color=colby, opacity=0.5,
                                   title="PCA 2D", hover_data=["track_name"]), width="stretch")
        c2.plotly_chart(px.scatter(s, x="umap1", y="umap2", color=colby, opacity=0.5,
                                   title="UMAP 2D", hover_data=["track_name"]), width="stretch")
        st.caption("PCA là phép chiếu tuyến tính giữ phương sai toàn cục; UMAP là phép chiếu phi tuyến "
                   "giữ cấu trúc lân cận cục bộ nên tách cụm rõ hơn.")

    with tcmp:
        rows = []
        for k, v in M.items():
            rows.append({"Thuật toán": k, "Số cụm": v["n_clusters"], "Số mẫu": v["n_samples"],
                         "Silhouette ↑": v["silhouette"], "Davies-Bouldin ↓": v["davies_bouldin"],
                         "Calinski-Harabasz ↑": v["calinski_harabasz"]})
        st.dataframe(pd.DataFrame(rows).style.format(precision=3), width="stretch")
        st.caption("Silhouette & Davies-Bouldin được tính trong không gian đặc trưng đã chuẩn hóa "
                   "(DBSCAN tính trong không gian UMAP và loại điểm nhiễu).")
        c = st.columns(3)
        hs = samp[samp["in_hier_sample"]]
        c[0].plotly_chart(px.scatter(hs, x="umap1", y="umap2", color=hs["kmeans"].astype(str),
                                     title="K-Means"), width="stretch")
        c[1].plotly_chart(px.scatter(hs, x="umap1", y="umap2", color=hs["dbscan"].astype(str),
                                     title="DBSCAN"), width="stretch")
        c[2].plotly_chart(px.scatter(hs, x="umap1", y="umap2", color=hs["hierarchical"].astype(str),
                                     title="Hierarchical"), width="stretch")

# =========================================================================== #
# 4. DỰ ĐOÁN & SHAP
# =========================================================================== #
elif page == "Dự đoán độ phổ biến":
    import shap
    page_header("Dự đoán độ phổ biến", "Random Forest, XGBoost và giải thích bằng SHAP.", "Mô hình")
    if MA is None:
        empty_state("Chưa có mô hình được huấn luyện", "Chạy `python run_pipeline.py` rồi tải lại trang."); st.stop()
    M = MA["metrics"]; feats = M["features"]
    tm, ts, tw = st.tabs(["Hiệu năng mô hình", "Giải thích SHAP", "Dự đoán thử (What-if)"])

    with tm:
        rows = [{"Mô hình": n, **M[k]} for n, k in
                [("Baseline (trung bình)", "baseline_mean"), ("Random Forest", "random_forest"),
                 ("XGBoost", "xgboost")]]
        st.dataframe(pd.DataFrame(rows).style.format(precision=3)
                     .highlight_max(subset=["R2"], color="#DBEAFE"), width="stretch")
        if "xgb_best_params" in M:
            st.caption(f"Tham số XGBoost tốt nhất (RandomizedSearchCV): {M['xgb_best_params']}")
        st.caption(f"Train: {M['n_train']:,} · Test: {M['n_test']:,} bài hát")
        pr = MA["pred"].sample(min(5000, len(MA["pred"])), random_state=0)
        c1, c2 = st.columns(2)
        for col, key, name in [(c1, "rf_pred", "Random Forest"), (c2, "xgb_pred", "XGBoost")]:
            fig = px.scatter(pr, x="y_true", y=key, opacity=0.3, title=f"{name}: thực tế vs dự đoán",
                             labels={"y_true": "Popularity thực tế", key: "Dự đoán"})
            fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color="red"))
            col.plotly_chart(fig, width="stretch")
        fi = MA["fi"].melt(id_vars="feature", var_name="model", value_name="importance")
        fi["feature"] = fi["feature"].map(lbl)
        fig = px.bar(fi, x="importance", y="feature", color="model", barmode="group",
                     orientation="h", title="Feature importance (impurity/gain)", height=550)
        st.plotly_chart(fig, width="stretch")

    with ts:
        mname = st.radio("Mô hình", ["XGBoost", "Random Forest"], horizontal=True)
        if mname == "XGBoost":
            X = MA["X_xgb"]; sv = MA["sv_xgb"]; base = M["shap_expected_value"]["xgboost"]
        else:
            X = MA["X_rf"]; sv = MA["sv_rf"]; base = M["shap_expected_value"]["random_forest"]
        tids = X["track_id"].values
        Xf = X[feats]
        c1, c2 = st.columns(2)
        imp = pd.DataFrame({"feature": [lbl(f) for f in feats],
                            "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap")
        c1.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h",
                               title="Mức ảnh hưởng trung bình |SHAP|",
                               color_discrete_sequence=[SPOTIFY_GREEN], height=520), width="stretch")
        fig = plt.figure()
        shap.summary_plot(sv, Xf, feature_names=[lbl(f) for f in feats], show=False, max_display=15)
        plt.title("SHAP summary (beeswarm)")
        c2.pyplot(plt.gcf(), clear_figure=True)

        section("Biểu đồ phụ thuộc SHAP", "Cách giá trị một đặc trưng làm thay đổi dự đoán.")
        c1, c2 = st.columns(2)
        fsel = c1.selectbox("Đặc trưng", feats, index=feats.index("genre_popularity_te")
                            if "genre_popularity_te" in feats else 0, format_func=lbl)
        cby = c2.selectbox("Tô màu theo", feats, index=feats.index("energy"), format_func=lbl)
        i = feats.index(fsel)
        fig = px.scatter(x=Xf[fsel], y=sv[:, i], color=Xf[cby], opacity=0.6,
                         labels={"x": lbl(fsel), "y": f"SHAP({fsel})", "color": cby},
                         color_continuous_scale="RdBu_r")
        st.plotly_chart(fig, width="stretch")

        section("Giải thích một bài hát", "Đóng góp của từng đặc trưng vào dự đoán cho bài được chọn.")
        info = df.set_index("track_id").loc[tids, ["track_name", "artists", "popularity"]]
        opts = list(range(len(tids)))
        j = st.selectbox("Chọn bài hát", opts,
                         format_func=lambda k: f"{info.iloc[k]['track_name']} – {info.iloc[k]['artists']}"
                                               f" (pop={info.iloc[k]['popularity']})")
        exp = shap.Explanation(values=sv[j], base_values=base, data=Xf.iloc[j].values,
                               feature_names=[lbl(f) for f in feats])
        fig = plt.figure()
        shap.plots.waterfall(exp, max_display=12, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption(f"Giá trị cơ sở E[f(x)] = {base:.2f}; dự đoán = {base + sv[j].sum():.2f}; "
                   f"thực tế = {info.iloc[j]['popularity']}")

    with tw:
        models = load_models()
        DEFAULTS = {"w_genre": "pop" if "pop" in all_genres else all_genres[0], "w_danceability": .6, "w_energy": .65,
                    "w_valence": .5, "w_acousticness": .2, "w_instrumentalness": 0., "w_speechiness": .06,
                    "w_liveness": .15, "w_loudness": -6., "w_tempo": 120., "w_duration_min": 3.5,
                    "w_key": 0, "w_mode": 1, "w_time_signature": 4, "w_explicit": False}
        for k_, v_ in DEFAULTS.items():
            st.session_state.setdefault(k_, v_)

        left, right = st.columns([3, 2], gap="large")
        with left:
            section("Thông tin chung", "Thể loại là yếu tố ảnh hưởng mạnh nhất tới độ phổ biến.")
            g1, g2 = st.columns([2, 1])
            g1.selectbox("Thể loại", all_genres, key="w_genre",
                         help="Mã hóa bằng độ phổ biến trung bình của thể loại (target encoding).")
            g2.checkbox("Nội dung explicit", key="w_explicit")
            section("Cảm xúc và năng lượng")
            a, b, c = st.columns(3)
            a.slider(lbl("energy"), 0., 1., key="w_energy")
            b.slider(lbl("valence"), 0., 1., key="w_valence")
            c.slider(lbl("danceability"), 0., 1., key="w_danceability")
            section("Đặc tính âm học")
            a, b, c = st.columns(3)
            a.slider(lbl("acousticness"), 0., 1., key="w_acousticness")
            b.slider(lbl("instrumentalness"), 0., 1., key="w_instrumentalness")
            c.slider(lbl("speechiness"), 0., 1., key="w_speechiness")
            a.slider(lbl("liveness"), 0., 1., key="w_liveness")
            b.slider(lbl("loudness"), -40., 2., key="w_loudness")
            section("Cấu trúc nhạc")
            a, b, c = st.columns(3)
            a.slider(lbl("tempo"), 50., 220., key="w_tempo")
            b.slider(lbl("duration_min"), 0.5, 10., key="w_duration_min")
            c.selectbox("Nhịp (time signature)", [3, 4, 5, 1], key="w_time_signature")
            a.selectbox("Tông (key)", list(range(12)), key="w_key")
            b.selectbox("Điệu thức (mode)", [1, 0], key="w_mode", format_func=lambda x: "Major" if x else "Minor")
            st.button("Đặt lại giá trị mặc định", icon=":material/restart_alt:",
                      on_click=lambda: st.session_state.update(DEFAULTS))

        ss = st.session_state
        vals = {f: ss[f"w_{f}"] for f in ["danceability", "energy", "valence", "acousticness", "instrumentalness",
                                         "speechiness", "liveness", "loudness", "tempo", "duration_min",
                                         "key", "mode", "time_signature"]}
        vals["explicit"] = int(ss["w_explicit"])
        vals["genre_popularity_te"] = models["encoder"].transform(pd.Series([ss["w_genre"]]))[0]
        x = pd.DataFrame([vals])[feats].astype(float)
        p_x = float(models["xgboost"].predict(x)[0]); p_r = float(models["random_forest"].predict(x)[0])
        with right:
            section("Kết quả dự đoán", "Cập nhật ngay khi bạn thay đổi đầu vào.")
            k1, k2 = st.columns(2)
            k1.metric("XGBoost", f"{p_x:.1f}")
            k2.metric("Random Forest", f"{p_r:.1f}")
            st.caption("Thang điểm 0–100. Sai số trung bình tuyệt đối (MAE) của mô hình khoảng 10 điểm.")
            ex = shap.TreeExplainer(models["xgboost"])
            e = ex(x)
            e.feature_names = [lbl(f) for f in feats]
            plt.figure()
            shap.plots.waterfall(e[0], max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)

# =========================================================================== #
# 5. TRA CỨU & GỢI Ý
# =========================================================================== #
elif page == "Tra cứu & gợi ý":
    page_header("Tra cứu & gợi ý", "Tìm bài hát và xem 10 bài tương đồng theo đặc trưng âm thanh.", "Mô hình")
    cm = load_cluster_models()
    q = st.text_input("Nhập tên bài hát hoặc nghệ sĩ", "Shape of You")
    res = df[df["track_name"].str.contains(q, case=False, na=False, regex=False) |
             df["artists"].str.contains(q, case=False, na=False, regex=False)] if q else df.head(0)
    if res.empty:
        st.info("Không tìm thấy bài hát.")
    else:
        res = res.sort_values("popularity", ascending=False).head(50)
        tid = st.selectbox("Chọn bài hát", res["track_id"],
                           format_func=lambda t: f"{res.set_index('track_id').loc[t, 'track_name']} – "
                                                 f"{res.set_index('track_id').loc[t, 'artists']}")
        row = df[df["track_id"] == tid].iloc[0]
        c1, c2 = st.columns([1, 1])
        with c1:
            st.iframe(f"https://open.spotify.com/embed/track/{tid}", height=160)
            st.markdown(f"**Thể loại:** {row['all_genres']}  \n**Popularity:** {row['popularity']}  \n"
                        f"**Cảm xúc:** {row['mood']}  \n**Tempo:** {row['tempo']:.0f} BPM ({row['tempo_category']})  \n"
                        f"**Tông:** {row['key_name']} {row['mode_name']}  \n"
                        f"**Cụm K-Means:** {cm['names'][int(row['kmeans'])] if cm is not None else '—'}")
        with c2:
            v = row[RADAR_FEATS].astype(float)
            fig = go.Figure(go.Scatterpolar(r=list(v) + [v.iloc[0]], theta=RADAR_FEATS + [RADAR_FEATS[0]],
                                            fill="toself", line_color=SPOTIFY_GREEN))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=350,
                              title="Hồ sơ âm thanh")
            st.plotly_chart(fig, width="stretch")
        if cm is not None:
            Xall = cm["scaler"].transform(df[cm["features"]])
            nn = nn_index(Xall, len(df))
            pos = df.index[df["track_id"] == tid][0]
            dist, idx = nn.kneighbors(Xall[pos:pos + 1], n_neighbors=11)
            sim = df.iloc[idx[0][1:]].assign(distance=dist[0][1:])
            section("10 bài hát tương đồng nhất", "Khoảng cách Euclid trên đặc trưng âm thanh đã chuẩn hóa; càng nhỏ càng giống.")
            st.dataframe(sim[["track_name", "artists", "track_genre", "popularity", "energy",
                              "valence", "tempo", "distance"]], width="stretch")

# =========================================================================== #
# 6. SPOTIFY WEB API
# =========================================================================== #
elif page == "Spotify Web API":
    from src import data_collection as dc
    page_header("Spotify Web API", "Kết nối API chính thức để tìm kiếm và kiểm chứng dữ liệu.", "Dữ liệu")
    HEX32 = re.compile(r"^[0-9a-fA-F]{32}$")
    section("Xác thực", "Client Credentials Flow. Tạo ứng dụng tại developer.spotify.com/dashboard để lấy Client ID và Client Secret. "
                        "Thông tin chỉ lưu trong phiên làm việc hiện tại.")
    env_ok = bool(os.getenv("SPOTIFY_CLIENT_ID") and os.getenv("SPOTIFY_CLIENT_SECRET"))
    with st.form("spotify_auth"):
        c1, c2 = st.columns(2)
        cid_in = c1.text_input("Client ID *", os.getenv("SPOTIFY_CLIENT_ID", ""), type="password",
                               placeholder="32 ký tự hexa", help="Bắt buộc. Lấy từ Spotify Developer Dashboard.")
        sec_in = c2.text_input("Client Secret *", os.getenv("SPOTIFY_CLIENT_SECRET", ""), type="password",
                               placeholder="32 ký tự hexa", help="Bắt buộc. Không chia sẻ giá trị này.")
        submitted = st.form_submit_button("Kết nối", type="primary", icon=":material/link:")
    if submitted:
        errs = []
        if not cid_in: errs.append("Client ID là bắt buộc.")
        elif not HEX32.match(cid_in.strip()): errs.append("Client ID phải gồm 32 ký tự hexa (0-9, a-f).")
        if not sec_in: errs.append("Client Secret là bắt buộc.")
        elif not HEX32.match(sec_in.strip()): errs.append("Client Secret phải gồm 32 ký tự hexa (0-9, a-f).")
        if errs:
            for m_ in errs: st.error(m_, icon=":material/error:")
            st.session_state.pop("sp_creds", None)
        else:
            try:
                with st.spinner("Đang xác thực với Spotify..."):
                    dc.get_spotify_client(cid_in.strip(), sec_in.strip()).search(q="a", type="track", limit=1)
                st.session_state["sp_creds"] = (cid_in.strip(), sec_in.strip())
                st.success("Kết nối thành công.", icon=":material/check_circle:")
            except Exception as e:  # noqa: BLE001
                st.session_state.pop("sp_creds", None)
                st.error(f"Xác thực thất bại: {e}. Kiểm tra lại Client ID/Secret.", icon=":material/error:")
    creds = st.session_state.get("sp_creds")
    if creds is None and env_ok and not submitted:
        creds = (os.getenv("SPOTIFY_CLIENT_ID"), os.getenv("SPOTIFY_CLIENT_SECRET"))
        st.caption("Đang dùng thông tin trong file `.env`.")
    if creds is None:
        empty_state("Chưa kết nối Spotify Web API", "Nhập Client ID và Client Secret ở trên, hoặc khai báo trong file `.env`.")
        st.stop()
    try:
        sp = dc.get_spotify_client(*creds)
    except Exception as e:  # noqa: BLE001
        st.error(f"Lỗi xác thực: {e}", icon=":material/error:"); st.stop()

    t1, t2 = st.tabs(["Tìm kiếm bài hát", "Kiểm chứng bộ dữ liệu"])
    with t1:
        with st.form("spotify_search"):
            q = st.text_input("Từ khóa", "Sơn Tùng M-TP", placeholder="Tên bài hát, nghệ sĩ hoặc genre:pop year:2024",
                              help="Hỗ trợ cú pháp tìm kiếm của Spotify.")
            go_ = st.form_submit_button("Tìm kiếm", type="primary", icon=":material/search:")
        if go_:
            if not q.strip():
                st.error("Nhập từ khóa tìm kiếm.", icon=":material/error:")
            else:
                try:
                    with st.spinner("Đang tìm kiếm..."):
                        st.session_state["api_res"] = dc.search_tracks(sp, q.strip(), limit=10)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Lỗi API: {e}", icon=":material/error:")
        r = st.session_state.get("api_res")
        if r is not None and r.empty:
            empty_state("Không có kết quả", "Thử từ khóa khác hoặc bỏ bớt bộ lọc cú pháp.")
        elif r is not None:
            st.dataframe(r[["track_name", "artists", "album_name", "release_date", "popularity",
                            "explicit", "spotify_url"]], width="stretch",
                         column_config={"spotify_url": st.column_config.LinkColumn("Spotify", display_text="Mở"),
                                        "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100)})
            tid = st.selectbox("Nghe thử", r["track_id"],
                               format_func=lambda t: r.set_index("track_id").loc[t, "track_name"])
            st.iframe(f"https://open.spotify.com/embed/track/{tid}", height=160)
            in_ds = df[df["track_id"].isin(r["track_id"])]
            st.caption(f"{len(in_ds)} / {len(r)} bài có trong bộ dữ liệu phân tích.")
            if st.button("Thử lấy audio-features từ API", icon=":material/graphic_eq:"):
                f = dc.try_audio_features(sp, r["track_id"].tolist())
                if f is None:
                    st.warning("Ứng dụng của bạn không có quyền truy cập `/audio-features` "
                               "(Spotify hạn chế từ 27/11/2024).", icon=":material/lock:")
                else:
                    st.dataframe(f, width="stretch")
    with t2:
        n = st.slider("Số bài hát ngẫu nhiên cần đối chiếu", 20, 500, 100, step=20)
        if st.button("Đối chiếu với Spotify", type="primary"):
            s = df.sample(n, random_state=None)
            with st.spinner("Đang gọi /tracks ..."):
                live = dc.fetch_tracks(sp, s["track_id"].tolist())
            if live.empty:
                st.error("Không nhận được dữ liệu từ API.")
            else:
                mg = s[["track_id", "track_name", "artists", "popularity"]].merge(
                    live[["track_id", "track_name", "popularity", "release_date"]], on="track_id",
                    how="left", suffixes=("_dataset", "_api"))
                found = mg["track_name_api"].notna().mean()
                c = st.columns(2)
                c[0].metric("Tồn tại trên Spotify", f"{found:.1%}")
                if mg["popularity_api"].notna().any():
                    c[1].metric("Tương quan popularity",
                                f"{mg[['popularity_dataset', 'popularity_api']].corr().iloc[0, 1]:.3f}")
                    st.plotly_chart(px.scatter(mg, x="popularity_dataset", y="popularity_api",
                                               hover_data=["track_name_dataset"],
                                               title="Popularity: bộ dữ liệu vs hiện tại trên Spotify"),
                                    width="stretch")
                st.dataframe(mg, width="stretch")

