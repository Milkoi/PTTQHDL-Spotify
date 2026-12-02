"""Làm sạch dữ liệu & kỹ thuật đặc trưng."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def mood_quadrant(valence: pd.Series, energy: pd.Series) -> pd.Series:
    """Sắc thái cảm xúc theo mô hình Russell (valence × arousal/energy)."""
    conds = [
        (valence >= 0.5) & (energy >= 0.5),
        (valence < 0.5) & (energy >= 0.5),
        (valence < 0.5) & (energy < 0.5),
        (valence >= 0.5) & (energy < 0.5),
    ]
    labels = ["Vui tươi / Hưng phấn", "Căng thẳng / Mạnh mẽ",
              "Buồn / U sầu", "Thư giãn / Bình yên"]
    return pd.Series(np.select(conds, labels, default="Khác"), index=valence.index)


def tempo_category(tempo: pd.Series) -> pd.Series:
    bins = [-1, 76, 108, 120, 168, 1000]
    labels = ["Chậm (<76)", "Vừa (76-108)", "Trung bình nhanh (108-120)",
              "Nhanh (120-168)", "Rất nhanh (>168)"]
    return pd.cut(tempo, bins=bins, labels=labels).astype(str)


def popularity_level(pop: pd.Series) -> pd.Series:
    return pd.cut(pop, bins=[-1, 20, 40, 60, 80, 100],
                  labels=["Rất thấp", "Thấp", "Trung bình", "Cao", "Rất cao"]).astype(str)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_CSV)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=df.columns[0])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["track_id", "track_name", "artists"]).copy()
    # Mỗi bài có thể xuất hiện ở nhiều thể loại -> ghi nhận danh sách thể loại, giữ 1 dòng
    genres = df.groupby("track_id")["track_genre"].agg(lambda s: ";".join(sorted(set(s))))
    df = df.drop_duplicates("track_id", keep="first").copy()
    df["all_genres"] = df["track_id"].map(genres)
    df["n_genres"] = df["all_genres"].str.count(";") + 1
    # Loại bản ghi bất thường (tempo = 0, time_signature = 0, thời lượng quá ngắn)
    df = df[(df["tempo"] > 0) & (df["time_signature"] > 0) & (df["duration_ms"] >= 30_000)]

    df["explicit"] = df["explicit"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df["duration_min"] = df["duration_ms"] / 60_000
    df["key_name"] = df["key"].map(lambda k: KEY_NAMES[int(k)] if 0 <= k < 12 else "N/A")
    df["mode_name"] = df["mode"].map({1: "Major", 0: "Minor"})
    df["mood"] = mood_quadrant(df["valence"], df["energy"])
    df["tempo_category"] = tempo_category(df["tempo"])
    df["popularity_level"] = popularity_level(df["popularity"])
    df["main_artist"] = df["artists"].str.split(";").str[0]
    df = df.reset_index(drop=True)
    print(f"[prep] {n0:,} dòng gốc -> {len(df):,} bài hát duy nhất sau làm sạch")
    return df


def run() -> pd.DataFrame:
    from src.data_collection import download_dataset
    download_dataset()
    df = clean(load_raw())
    df.to_parquet(config.CLEAN_PARQUET, index=False)
    print(f"[prep] Đã lưu {config.CLEAN_PARQUET}")
    return df


if __name__ == "__main__":
    run()

