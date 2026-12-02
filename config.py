"""Cấu hình chung cho toàn bộ dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
CLUSTER_DIR = ARTIFACTS / "clustering"
MODEL_DIR = ARTIFACTS / "models"

for _p in (DATA_RAW, DATA_PROCESSED, CLUSTER_DIR, MODEL_DIR):
    _p.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / "spotify_tracks.csv"
API_CSV = DATA_RAW / "spotify_api_tracks.csv"          # dữ liệu thu thập trực tiếp từ Spotify Web API
CLEAN_PARQUET = DATA_PROCESSED / "tracks_clean.parquet"

# Bộ dữ liệu "Spotify Tracks Dataset" (114 thể loại, ~114k bài hát) được thu thập
# bằng Spotify Web API chính thức (endpoint /tracks và /audio-features).
DATASET_URLS = [
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv",
]
DATASET_INFO = {
    "name": "Spotify Tracks Dataset",
    "source": "Spotify Web API (https://developer.spotify.com/documentation/web-api)",
    "mirror": "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset",
    "kaggle": "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset",
    "license": "BSD",
}

RANDOM_STATE = 42

# Các đặc trưng âm thanh do Spotify Web API cung cấp (endpoint audio-features)
AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
EXTRA_NUMERIC = ["duration_min", "key", "mode", "time_signature", "explicit"]

# Đặc trưng dùng cho phân cụm (chỉ đặc trưng âm thanh liên tục)
CLUSTER_FEATURES = AUDIO_FEATURES

# Đặc trưng dùng cho mô hình dự đoán độ phổ biến
MODEL_FEATURES = AUDIO_FEATURES + EXTRA_NUMERIC + ["genre_popularity_te"]
TARGET = "popularity"

# Kích thước mẫu cho các thuật toán tốn kém
UMAP_SAMPLE = 20000
DBSCAN_SAMPLE = 20000
HIER_SAMPLE = 5000
SHAP_SAMPLE = 2000

