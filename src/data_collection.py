"""
Thu thập dữ liệu Spotify từ nguồn chính thống.

Nguồn dữ liệu:
1. Spotify Web API chính thức (https://developer.spotify.com/documentation/web-api)
   - Xác thực OAuth2 Client Credentials qua thư viện `spotipy`.
   - Endpoint sử dụng: /search, /tracks, /artists, /audio-features.
2. "Spotify Tracks Dataset" (~114k bài hát, 114 thể loại) – được thu thập bằng chính
   Spotify Web API (endpoint /tracks + /audio-features) và công bố công khai (BSD).

LƯU Ý QUAN TRỌNG: từ 27/11/2024 Spotify đã ngừng cấp quyền endpoint /audio-features
và /audio-analysis cho các ứng dụng mới đăng ký (trả về HTTP 403). Do đó, các đặc trưng
âm thanh (energy, tempo, valence, ...) được lấy từ bộ dữ liệu đã thu thập qua API trước
thời điểm đó, còn Web API được dùng để thu thập metadata mới, đối chiếu/kiểm chứng
track_id, độ phổ biến và tra cứu bài hát trực tiếp trên dashboard.

Cách dùng:
    python -m src.data_collection download
    python -m src.data_collection verify --n 300
    python -m src.data_collection collect --genres pop rock edm --per-genre 50
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
# 1. Tải bộ dữ liệu được thu thập từ Spotify Web API
# --------------------------------------------------------------------------- #
def download_dataset(force: bool = False) -> Path:
    """Tải Spotify Tracks Dataset về data/raw/spotify_tracks.csv."""
    if config.RAW_CSV.exists() and not force:
        print(f"[data] Đã có {config.RAW_CSV} – bỏ qua tải lại.")
        return config.RAW_CSV
    last_err = None
    for url in config.DATASET_URLS:
        try:
            print(f"[data] Đang tải từ {url} ...")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(config.RAW_CSV, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            print(f"[data] Đã lưu {config.RAW_CSV} ({config.RAW_CSV.stat().st_size/1e6:.1f} MB)")
            return config.RAW_CSV
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[data] Lỗi: {e}")
    raise RuntimeError(
        "Không tải được dữ liệu. Hãy tải thủ công từ "
        f"{config.DATASET_INFO['kaggle']} và đặt vào {config.RAW_CSV}"
    ) from last_err


# --------------------------------------------------------------------------- #
# 2. Spotify Web API chính thức
# --------------------------------------------------------------------------- #
def has_credentials() -> bool:
    return bool(os.getenv("SPOTIFY_CLIENT_ID") and os.getenv("SPOTIFY_CLIENT_SECRET"))


def get_spotify_client(client_id: str | None = None, client_secret: str | None = None):
    """Tạo client Spotify (OAuth2 Client Credentials Flow)."""
    import spotipy
    from spotipy.oauth2 import SpotifyClientCredentials

    cid = client_id or os.getenv("SPOTIFY_CLIENT_ID")
    secret = client_secret or os.getenv("SPOTIFY_CLIENT_SECRET")
    if not cid or not secret:
        raise RuntimeError(
            "Thiếu SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET. Tạo app tại "
            "https://developer.spotify.com/dashboard rồi khai báo trong file .env"
        )
    auth = SpotifyClientCredentials(client_id=cid, client_secret=secret)
    return spotipy.Spotify(auth_manager=auth, requests_timeout=20, retries=3)


def _track_to_row(t: dict) -> dict:
    album = t.get("album") or {}
    images = album.get("images") or []
    return {
        "track_id": t.get("id"),
        "track_name": t.get("name"),
        "artists": ";".join(a["name"] for a in t.get("artists", [])),
        "artist_ids": ";".join(a["id"] for a in t.get("artists", []) if a.get("id")),
        "album_name": album.get("name"),
        "release_date": album.get("release_date"),
        "popularity": t.get("popularity"),
        "duration_ms": t.get("duration_ms"),
        "explicit": t.get("explicit"),
        "preview_url": t.get("preview_url"),
        "image_url": images[0]["url"] if images else None,
        "spotify_url": (t.get("external_urls") or {}).get("spotify"),
    }


def fetch_tracks(sp, track_ids: list[str]) -> pd.DataFrame:
    """Lấy metadata bài hát theo danh sách track_id (gọi batch 50, fallback từng bài)."""
    rows = []
    ids = [i for i in track_ids if isinstance(i, str)]
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        try:
            res = sp.tracks(batch)
            rows += [_track_to_row(t) for t in res["tracks"] if t]
        except Exception:  # noqa: BLE001 – một số app chỉ được gọi endpoint đơn lẻ
            for tid in batch:
                try:
                    rows.append(_track_to_row(sp.track(tid)))
                except Exception as e:  # noqa: BLE001
                    print(f"[api] Bỏ qua {tid}: {e}")
        time.sleep(0.1)
    return pd.DataFrame(rows)


def try_audio_features(sp, track_ids: list[str]) -> pd.DataFrame | None:
    """Thử gọi /audio-features. Trả về None nếu app không có quyền (HTTP 403)."""
    from spotipy.exceptions import SpotifyException

    out = []
    try:
        for i in range(0, len(track_ids), 100):
            feats = sp.audio_features(track_ids[i:i + 100])
            out += [f for f in feats if f]
    except SpotifyException as e:
        if e.http_status in (401, 403, 404):
            print("[api] Endpoint /audio-features không khả dụng cho app này "
                  f"(HTTP {e.http_status}) – Spotify đã hạn chế từ 27/11/2024.")
            return None
        raise
    return pd.DataFrame(out)


def search_tracks(sp, query: str, limit: int = 10) -> pd.DataFrame:
    """Tìm kiếm bài hát qua endpoint /search."""
    res = sp.search(q=query, type="track", limit=min(limit, 10))
    return pd.DataFrame([_track_to_row(t) for t in res["tracks"]["items"]])


def collect_from_api(genres: list[str], per_genre: int = 50) -> pd.DataFrame:
    """Thu thập bài hát mới theo thể loại trực tiếp từ Spotify Web API."""
    sp = get_spotify_client()
    frames = []
    for g in genres:
        rows = []
        for offset in range(0, per_genre, 10):
            try:
                res = sp.search(q=f'genre:"{g}"', type="track", limit=10, offset=offset)
            except Exception as e:  # noqa: BLE001
                print(f"[api] Lỗi tìm kiếm thể loại {g}: {e}")
                break
            items = res["tracks"]["items"]
            if not items:
                break
            rows += [_track_to_row(t) for t in items]
            time.sleep(0.1)
        df_g = pd.DataFrame(rows)
        df_g["track_genre"] = g
        frames.append(df_g)
        print(f"[api] {g}: {len(df_g)} bài")
    df = pd.concat(frames, ignore_index=True).drop_duplicates("track_id")

    feats = try_audio_features(sp, df["track_id"].tolist())
    if feats is not None and not feats.empty:
        keep = ["id"] + [c for c in config.AUDIO_FEATURES + ["key", "mode", "time_signature"]
                         if c in feats.columns]
        df = df.merge(feats[keep].rename(columns={"id": "track_id"}), on="track_id", how="left")
    df["collected_at"] = pd.Timestamp.now().isoformat()
    df.to_csv(config.API_CSV, index=False)
    print(f"[api] Đã lưu {len(df)} bài vào {config.API_CSV}")
    return df


def verify_with_api(n: int = 300) -> pd.DataFrame:
    """Đối chiếu ngẫu nhiên n bài trong bộ dữ liệu với Spotify Web API chính thức."""
    sp = get_spotify_client()
    df = pd.read_csv(config.RAW_CSV, index_col=0).drop_duplicates("track_id")
    sample = df.sample(min(n, len(df)), random_state=config.RANDOM_STATE)
    live = fetch_tracks(sp, sample["track_id"].tolist())
    merged = sample[["track_id", "track_name", "artists", "popularity"]].merge(
        live[["track_id", "track_name", "popularity", "release_date"]],
        on="track_id", how="left", suffixes=("_dataset", "_api"))
    merged["found_on_spotify"] = merged["track_name_api"].notna()
    merged["name_match"] = (merged["track_name_dataset"].str.lower()
                            == merged["track_name_api"].str.lower())
    out = config.DATA_PROCESSED / "api_verification.csv"
    merged.to_csv(out, index=False)
    print(f"[verify] Tồn tại trên Spotify: {merged['found_on_spotify'].mean():.1%}  |  "
          f"Trùng tên: {merged['name_match'].mean():.1%}")
    if merged["popularity_api"].notna().any():
        corr = merged[["popularity_dataset", "popularity_api"]].corr().iloc[0, 1]
        print(f"[verify] Tương quan popularity (dataset vs hiện tại): {corr:.3f}")
    print(f"[verify] Đã lưu {out}")
    return merged


def main():
    ap = argparse.ArgumentParser(description="Thu thập dữ liệu Spotify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--force", action="store_true")
    v = sub.add_parser("verify"); v.add_argument("--n", type=int, default=300)
    c = sub.add_parser("collect")
    c.add_argument("--genres", nargs="+", default=["pop", "rock", "edm", "hip-hop", "jazz"])
    c.add_argument("--per-genre", type=int, default=50)
    args = ap.parse_args()
    if args.cmd == "download":
        download_dataset(args.force)
    elif args.cmd == "verify":
        verify_with_api(args.n)
    else:
        collect_from_api(args.genres, args.per_genre)


if __name__ == "__main__":
    main()

