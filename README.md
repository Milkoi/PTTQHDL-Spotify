# Phân tích, khai phá và trực quan hóa đặc trưng âm nhạc Spotify bằng học máy

## 1. Nguồn dữ liệu (chính thống)

| Nguồn | Vai trò |
|---|---|
| **Spotify Web API** – https://developer.spotify.com/documentation/web-api | Nguồn gốc của mọi đặc trưng (`/tracks`: popularity, metadata; `/audio-features`: danceability, energy, tempo, valence…). Dùng trực tiếp trong chương trình để thu thập bài hát mới, kiểm chứng `track_id`/popularity và tra cứu trực tiếp trên dashboard. |
| **Spotify Tracks Dataset** (~114.000 bài, 114 thể loại) – [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) / [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset), giấy phép BSD | Được thu thập bằng chính Spotify Web API; dùng làm tập dữ liệu phân tích chính. |

> ⚠️ Từ **27/11/2024** Spotify ngừng cấp endpoint `/audio-features` và `/audio-analysis` cho ứng dụng mới
> (trả về HTTP 403). Vì vậy đặc trưng âm thanh được lấy từ bộ dữ liệu đã thu thập qua API trước thời điểm này;
> chương trình vẫn tự động thử gọi `/audio-features` và dùng nếu ứng dụng của bạn còn quyền.

## 2. Cấu trúc dự án

```
├── config.py               # Cấu hình đường dẫn, đặc trưng, tham số
├── run_pipeline.py         # Chạy toàn bộ pipeline
├── app.py                  # Dashboard Streamlit
├── src/
│   ├── data_collection.py  # Tải dữ liệu + Spotify Web API (spotipy)
│   ├── preprocessing.py    # Làm sạch, khử trùng lặp, tạo đặc trưng (mood, tempo_category…)
│   ├── clustering.py       # K-Means, DBSCAN, Hierarchical + PCA, UMAP
│   └── modeling.py         # Random Forest, XGBoost + SHAP
├── data/                   # raw/ và processed/
└── artifacts/              # Kết quả phân cụm, mô hình, giá trị SHAP
```

## 3. Cài đặt & chạy

```bash
pip install -r requirements.txt
python run_pipeline.py            # thêm --no-tune để bỏ tinh chỉnh XGBoost (nhanh hơn)
streamlit run app.py
```

### Dùng Spotify Web API (tùy chọn)
1. Tạo ứng dụng tại https://developer.spotify.com/dashboard → lấy *Client ID* và *Client Secret*.
2. Sao chép `.env.example` thành `.env` và điền thông tin.
3. Lệnh:
```bash
python -m src.data_collection verify --n 300                         # đối chiếu dữ liệu với API
python -m src.data_collection collect --genres pop rock --per-genre 50  # thu thập bài hát mới
```

## 4. Phương pháp

- **Tiền xử lý**: loại trùng `track_id` (bài thuộc nhiều thể loại), loại bản ghi lỗi (tempo=0, <30s),
  tạo đặc trưng *sắc thái cảm xúc* theo mô hình Russell (valence × energy), nhóm tempo, mức phổ biến.
- **Phân cụm** (9 đặc trưng âm thanh, chuẩn hóa StandardScaler):
  - K-Means: chọn k bằng Elbow + Silhouette (k = 2…12), đặt tên cụm tự động theo z-score tâm cụm.
  - DBSCAN: chạy trên không gian UMAP, chọn `eps` bằng điểm khuỷu đồ thị k-distance.
  - Hierarchical (Ward): dendrogram, cắt cây cùng số cụm với K-Means, so sánh bảng chéo.
  - Đánh giá: Silhouette, Davies-Bouldin, Calinski-Harabasz.
  - Giảm chiều: PCA (phương sai, loadings, 2D/3D) và UMAP (2D).
- **Dự đoán popularity**: Random Forest và XGBoost (RandomizedSearchCV), mã hóa thể loại bằng
  target encoding (fit trên tập train để tránh rò rỉ), đánh giá R², RMSE, MAE so với baseline.
- **Giải thích**: SHAP TreeExplainer – mức ảnh hưởng toàn cục, beeswarm, dependence plot,
  waterfall cho từng bài hát, và công cụ What-if.

## 5. Dashboard

1. Tổng quan – KPI, nguồn dữ liệu, thống kê mô tả
2. EDA – phân phối, tương quan, thể loại, cảm xúc, tempo, nghệ sĩ
3. Phân cụm – K-Means / DBSCAN / Hierarchical / PCA vs UMAP / so sánh chỉ số
4. Dự đoán & SHAP – hiệu năng, giải thích, dự đoán What-if
5. Tra cứu & gợi ý – nghe thử (Spotify Embed), radar, 10 bài tương đồng
6. Spotify Web API – tìm kiếm trực tiếp, kiểm chứng dữ liệu

