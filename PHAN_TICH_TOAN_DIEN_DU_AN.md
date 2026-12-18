# PHÂN TÍCH TOÀN DIỆN DỰ ÁN: PHÂN TÍCH, KHAI PHÁ VÀ TRỰC QUAN HÓA ĐẶC TRƯNG ÂM NHẠC SPOTIFY BẰNG HỌC MÁY

> **Phạm vi kiểm tra thực tế:** Toàn bộ tài liệu này được biên soạn dựa trên việc đọc trực tiếp source code trong `C:\Phan_Tich\PTTQHDL-Spotify` ([config.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/config.py), [data_collection.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/data_collection.py), [preprocessing.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/preprocessing.py), [clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py), [modeling.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/modeling.py), [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py)), chạy script kiểm toán thực tế trên file dữ liệu gốc [spotify_tracks.csv](file:///C:/Phan_Tich/PTTQHDL-Spotify/data/raw/spotify_tracks.csv), dữ liệu đã xử lý [tracks_clean.parquet](file:///C:/Phan_Tich/PTTQHDL-Spotify/data/processed/tracks_clean.parquet), và đối chiếu toàn bộ kết quả thực thi trong thư mục `artifacts/`.

---

## PHẦN 1. TỔNG QUAN VỀ BÀI TOÁN PHÂN TÍCH

### 1.1. Dự án đang nghiên cứu hoặc giải quyết vấn đề gì?
Dưới góc độ **Phân tích và Trực quan hóa dữ liệu (Data Analytics & Visualization)**, dự án giải quyết bài toán **khai phá cấu trúc âm học và giải mã mức độ phổ biến (popularity) của âm nhạc đại chúng trên nền tảng phát trực tuyến Spotify**.

Thay vì đánh giá âm nhạc bằng cảm nhận chủ quan hoặc chỉ nhìn vào nhãn thể loại thủ công (vốn chồng chéo và mơ hồ), dự án tiếp cận mỗi bài hát như một **điểm dữ liệu đa chiều trong không gian 9 đặc trưng âm thanh định lượng** (do thuật toán xử lý tín hiệu của Spotify trích xuất), kết hợp với siêu dữ liệu (thể loại, nghệ sĩ, thời lượng, tông/điệu thức, gắn nhãn explicit) để trả lời hai bài toán khoa học dữ liệu cốt lõi:
1. **Bài toán Khám phá cấu trúc (Unsupervised Learning / Exploratory Analytics):** Các bài hát tự nhiên gom lại thành những nhóm phong cách âm học nào khi không dùng nhãn thể loại?
2. **Bài toán Giải thích & Dự đoán (Supervised Regression + Explainable AI):** Các đặc trưng âm thanh và thể loại giải thích được bao nhiêu phần trăm biến thiên của độ phổ biến (`popularity`), yếu tố nào tác động mạnh nhất và theo chiều hướng nào?

### 1.2. Mục tiêu phân tích dữ liệu
Dự án theo đuổi 4 tầng mục tiêu tăng dần theo chuỗi giá trị phân tích dữ liệu:
1. **Phân tích mô tả (Descriptive Analytics):** Nắm bắt bức tranh tổng thể về phân phối đặc trưng âm thanh, cảm xúc, nhịp độ, tông nhạc, sự phân hóa theo thể loại và nghệ sĩ trên 89.566 bài hát duy nhất.
2. **Phân tích chẩn đoán & khai phá cấu trúc (Diagnostic & Exploratory Mining):** Tìm mối tương quan giữa các thuộc tính âm thanh, giảm chiều dữ liệu (PCA, UMAP) và phân cụm tự động (K-Means, DBSCAN, Hierarchical) để phát hiện các "chân dung âm học" ẩn sau dữ liệu.
3. **Phân tích dự đoán (Predictive Analytics):** Xây dựng và so sánh các mô hình hồi quy cây quyết định tổng hợp (Random Forest, XGBoost) để ước lượng `popularity` trên thang 0–100.
4. **Phân tích giải thích & mô phỏng kịch bản (Explainable & Prescriptive Analytics):** Sử dụng SHAP để lượng hóa tác động của từng đặc trưng ở cả mức toàn cục lẫn từng bài hát cụ thể, cho phép người dùng thử kịch bản *What-if* (thay đổi thông số âm thanh/thể loại để xem dự đoán biến động ra sao) và tìm bài hát tương đồng theo khoảng cách không gian đặc trưng.

### 1.3. Tại sao cần thực hiện phân tích này?
- **Đặc thù dữ liệu đa chiều khó quan sát trực tiếp:** Mỗi bài hát có 9 chỉ số âm học liên tục và 5 thuộc tính cấu trúc — mắt thường không thể nhìn ra quy luật hay ranh giới giữa ~90.000 bản ghi nếu không có thống kê, giảm chiều và trực quan hóa tương tác.
- **Nhãn thể loại truyền thống có độ chồng lấn cao:** Thực tế dữ liệu cho thấy **18,19%** bài hát (16.296 bài) xuất hiện ở từ 2 đến 9 thể loại khác nhau. Phân cụm dựa trên đặc trưng âm học cung cấp một hệ phân loại khách quan dựa trên tín hiệu âm thanh.
- **Kiểm chứng giả thuyết thị trường bằng bằng chứng định lượng:** Một câu hỏi phổ biến là *"Liệu chỉ cần phối nhạc sôi động, dễ nhảy thì có thành Hit không?"*. Phân tích tương quan và SHAP giúp chứng minh khách quan vai trò thực sự của đặc trưng âm thanh so với yếu tố thể loại và các yếu tố ngoài dữ liệu (marketing, độ nổi tiếng nghệ sĩ).

### 1.4. Đối tượng và hiện tượng được nghiên cứu
- **Đơn vị quan sát (Observation unit):** Từng **bản thu âm/bài hát duy nhất** được định danh bởi mã `track_id` của Spotify (sau làm sạch là **89.566 bài hát**).
- **Hiện tượng nghiên cứu:** (a) Phân bố và sự đồng biến/nghịch biến của các đặc trưng âm học giữa các dòng nhạc; (b) Mối liên hệ giữa cấu trúc âm thanh – cảm xúc – thể loại với chỉ số mức độ phổ biến `popularity`.

### 1.5. Các câu hỏi phân tích mà dự án muốn trả lời
1. Phân phối của các đặc trưng âm thanh (danceability, energy, loudness, tempo, valence...) trên Spotify có hình dạng như thế nào? Có bị lệch mạnh hay nhiều ngoại lệ không?
2. Giữa các đặc trưng âm thanh tồn tại những cặp tương quan mạnh nào? Đặc trưng âm thanh nào có tương quan tuyến tính rõ nhất với `popularity`?
3. Thể loại nào, sắc thái cảm xúc nào (mô hình Russell), nhóm nhịp độ nào, và nhóm nội dung explicit/non-explicit có độ phổ biến cao nhất và thấp nhất?
4. Khi loại bỏ nhãn thể loại, ~90.000 bài hát tự tách thành bao nhiêu nhóm âm học rõ rệt? Các thuật toán phân cụm khác nhau (K-Means, DBSCAN, Hierarchical) có đồng thuận về cấu trúc cụm hay không?
5. Mô hình học máy (Random Forest, XGBoost) dự đoán được bao nhiêu phần trăm độ phổ biến từ đặc trưng âm thanh và thể loại? Yếu tố nào quyết định mạnh nhất (theo Feature Importance và SHAP)?
6. Với một bài hát cụ thể (ví dụ *Shape of You*), những bài hát nào gần nó nhất về mặt cấu trúc âm thanh?

### 1.6. Kết quả cuối cùng dự án hướng tới
- Một **tập dữ liệu đã làm sạch, chuẩn hóa và làm giàu đặc trưng** (`tracks_clean.parquet`) không còn trùng `track_id` hay bản ghi lỗi vật lý.
- Một **bộ bằng chứng định lượng** gồm các chỉ số đánh giá phân cụm (Silhouette, Davies-Bouldin, Calinski-Harabasz), hiệu năng dự đoán ($R^2$, RMSE, MAE) và giá trị giải thích SHAP.
- Một **Dashboard trực quan hóa tương tác 6 trang** cho phép người xem tự lọc, đối chiếu và kiểm chứng từng phát hiện trên dữ liệu thực tế.

---

## PHẦN 2. PHÂN TÍCH CHI TIẾT NGUỒN DỮ LIỆU

### 2.1. Nguồn gốc dữ liệu
- **Tên dataset chính:** **Spotify Tracks Dataset** (114 thể loại, 114.000 dòng gốc).
- **Nguồn gốc ban đầu:** Thu thập trực tiếp từ **Spotify Web API chính thức** (`https://developer.spotify.com/documentation/web-api`), kết hợp 2 endpoint `/tracks` (metadata, `popularity`) và `/audio-features` (`danceability`, `energy`, `valence`, `tempo`, ...).
- **Tác giả / Tổ chức phát hành dataset:** Công bố công khai bởi **Maharshi Pandya** trên [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) và bản sao [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) dưới giấy phép mở **BSD**. Code trong [config.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/config.py#L20-L22) tự động tải từ URL Hugging Face.
- **Dữ liệu có sẵn hay tự xây dựng?** Dataset chính là **dữ liệu công khai có sẵn** (thu thập trước ngày 27/11/2024). Ngoài ra, dự án có module [data_collection.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/data_collection.py) kết nối trực tiếp Spotify Web API (OAuth 2.0 Client Credentials qua `spotipy`) để **kiểm chứng `track_id`/popularity trực tiếp** hoặc **thu thập bài hát mới** (lưu vào `data/raw/spotify_api_tracks.csv` và `data/processed/api_verification.csv` nếu người dùng cung cấp Client ID/Secret).
  - *Lưu ý thực tế:* Hiện tại trong thư mục dự án **chưa có** file `spotify_api_tracks.csv` hay `api_verification.csv` (vì chưa chạy xác thực API với tài khoản thật). Ngoài ra từ **27/11/2024**, Spotify đã khóa endpoint `/audio-features` (trả về HTTP 403) đối với ứng dụng mới đăng ký — vì vậy việc dùng bộ *Spotify Tracks Dataset* đã thu thập trước thời điểm đó là bắt buộc và có căn cứ.
- **Định dạng & vị trí lưu trữ trong dự án:**
  Dự án lưu trữ dữ liệu ở 2 dạng: **dữ liệu thô/sạch** trong `data/` và **dữ liệu kết quả phân tích (artifacts)** trong `artifacts/`:

| Nhóm | File trong dự án | Định dạng | Dung lượng | Vai trò |
| :--- | :--- | :---: | :---: | :--- |
| **Dữ liệu chính (Thô)** | [data/raw/spotify_tracks.csv](file:///C:/Phan_Tich/PTTQHDL-Spotify/data/raw/spotify_tracks.csv) | CSV | 20,23 MB | Tập dữ liệu gốc tải về (114.000 dòng × 21 cột) |
| **Dữ liệu chính (Sạch)** | [data/processed/tracks_clean.parquet](file:///C:/Phan_Tich/PTTQHDL-Spotify/data/processed/tracks_clean.parquet) | Parquet | 8,58 MB | **Dataset phân tích chính** dùng xuyên suốt pipeline & dashboard (89.566 dòng × 29 cột) |
| **Artifacts Phân cụm** | `artifacts/clustering/kmeans_full.parquet` | Parquet | 4,82 MB | Nhãn cụm K-Means + tọa độ `pca1`, `pca2`, `pca3` cho đủ 89.566 bài |
| **Artifacts Phân cụm** | `artifacts/clustering/sample_embeddings.parquet` | Parquet | 0,86 MB | Mẫu 20.000 bài chứa tọa độ `umap1`, `umap2`, nhãn `dbscan`, nhãn `hierarchical` (5.000 bài) |
| **Artifacts Phân cụm** | `kmeans_eval.csv`, `kmeans_profiles.csv`, `kmeans_centers_z.csv`, `pca_variance.csv`, `pca_loadings.csv`, `metrics.json`, `hier_linkage.npy`, `dbscan_kdist.npy`, `cluster_models.joblib` | CSV/JSON/NPY/Joblib | ~0,7 MB | Bảng đánh giá k=2..12, hồ sơ 7 cụm, tâm cụm z-score, PCA variance/loadings, ma trận liên kết dendrogram |
| **Artifacts Mô hình** | `test_predictions.parquet`, `feature_importance.csv`, `metrics.json`, `shap_X_xgb.parquet`, `shap_X_rf.parquet`, `shap_values_xgb.npy`, `shap_values_rf.npy`, `random_forest.joblib`, `xgboost.joblib`, `genre_encoder.joblib` | Parquet/CSV/JSON/NPY/Joblib | ~113 MB | Dự đoán tập test (17.914 bài), chỉ số $R^2$/RMSE/MAE, tầm quan trọng đặc trưng, giá trị SHAP (2.000 mẫu XGB, 500 mẫu RF) và 2 mô hình đã huấn luyện |

### 2.2. Cấu trúc dataset và Data Dictionary đầy đủ

#### A. Tập dữ liệu gốc (`data/raw/spotify_tracks.csv`)
- **Kích thước:** **114.000 dòng × 21 cột** (1 cột chỉ mục `Unnamed: 0` + 20 thuộc tính thực).

#### B. Tập dữ liệu sạch (`data/processed/tracks_clean.parquet`) + cột ghép từ `kmeans_full.parquet`
- **Kích thước file `tracks_clean.parquet`:** **89.566 dòng × 29 cột** (20 cột gốc + 9 cột phái sinh tạo mới trong `preprocessing.py`).
- Khi `app.py` nạp dữ liệu (`load_data()`), hệ thống ghép thêm 4 cột (`kmeans`, `pca1`, `pca2`, `pca3`) → thành bảng **89.566 dòng × 33 cột**.

#### C. Bảng Data Dictionary đầy đủ

| # | Tên thuộc tính | Nguồn | Kiểu dữ liệu | Phân loại | Đơn vị / Miền | Giá trị mẫu (dòng 0) | Ý nghĩa thực tế | Vai trò trong phân tích |
| :-: | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| 0 | `Unnamed: 0` | Gốc (bị xóa) | `int64` | Chỉ mục | 0 – 113.999 | `0` | Chỉ số thứ tự dòng khi xuất CSV | Bị loại bỏ ngay khi đọc file |
| 1 | `track_id` | Gốc | `string` | Định danh (ID) | 22 ký tự Base62 | `5SuOikwiRyPMVoIQDJUgSV` | Mã định danh duy nhất của bài hát trên Spotify | Khóa chính để khử trùng lặp, ghép bảng, nhúng Spotify Embed và đối chiếu API |
| 2 | `artists` | Gốc | `string` | Định tính (văn bản) | Tên cách nhau bằng `;` | `Gen Hoshino` | Danh sách toàn bộ nghệ sĩ trình bày bài hát | Tách ra `main_artist`, tìm kiếm và hiển thị tooltip |
| 3 | `album_name` | Gốc | `string` | Định tính (văn bản) | Chuỗi | `Comedy` | Tên album chứa bài hát | Thông tin mô tả (không dùng trong ML) |
| 4 | `track_name` | Gốc | `string` | Định tính (văn bản) | Chuỗi | `Comedy` | Tên bài hát | Tìm kiếm, hiển thị bảng top và tooltip biểu đồ |
| 5 | `popularity` | Gốc | `int64` | Định lượng rời rạc | Điểm `[0, 100]` | `73` | Độ phổ biến hiện tại do thuật toán Spotify tính (dựa trên tổng lượt nghe & độ mới) | **Biến mục tiêu (Target)** cho mô hình hồi quy; biến so sánh trong EDA và phân cụm |
| 6 | `duration_ms` | Gốc | `int64` | Định lượng liên tục | Mili-giây (ms) | `230666` | Thời lượng bài hát tính bằng ms | Dùng lọc bài lỗi (`< 30.000 ms`) và chuyển sang `duration_min` |
| 7 | `explicit` | Gốc (chuyển kiểu) | `bool` → `int64` | Nhị phân / Phân loại | `{0, 1}` | `0` (`False`) | Bài hát có chứa ngôn từ nhạy cảm (1) hay không (0) | So sánh boxplot trong EDA; **đầu vào mô hình dự đoán** |
| 8 | `danceability` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.676` | Độ phù hợp để nhảy (dựa trên nhịp độ, độ ổn định phách, cường độ nhịp) | EDA, Radar, **Phân cụm (9D)**, PCA/UMAP, **Dự đoán**, Gợi ý tương đồng |
| 9 | `energy` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.461` | Cường độ và mức độ sôi động cảm nhận được (nhanh, ồn, dày âm) | EDA, tạo `mood`, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 10 | `key` | Gốc | `int64` | Định tính danh định (mã số) | Số nguyên `0..11` | `1` (`C#`) | Cao độ/tông chính theo ký hiệu Pitch Class (0=C, 1=C#, ..., 11=B) | Tạo `key_name` cho EDA; **đầu vào mô hình dự đoán** |
| 11 | `loudness` | Gốc | `float64` | Định lượng liên tục | Decibel (dB), `[-46.6, +4.5]` | `-6.746` | Độ lớn âm thanh trung bình toàn bài (thường âm; càng gần 0 càng to) | EDA, **Phân cụm**, PCA/UMAP, **Dự đoán**, Gợi ý |
| 12 | `mode` | Gốc | `int64` | Nhị phân / Phân loại | `{0, 1}` | `0` (`Minor`) | Điệu thức: 1 = Trưởng (Major), 0 = Thứ (Minor) | Tạo `mode_name` cho EDA; **đầu vào mô hình dự đoán** |
| 13 | `speechiness` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.143` | Tỉ lệ xuất hiện lời nói (>0,66: thuần nói/hài kịch; 0,33–0,66: rap; <0,33: hát) | EDA, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 14 | `acousticness` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.0322` | Xác suất bài hát dùng nhạc cụ mộc (không qua điện tử) | EDA, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 15 | `instrumentalness` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `1.01e-06` | Xác suất bài hát không có giọng hát (càng gần 1 càng thuần khí nhạc) | EDA, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 16 | `liveness` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.358` | Xác suất có tiếng khán giả/biểu diễn trực tiếp (>0,8: gần như chắc chắn live) | EDA, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 17 | `valence` | Gốc | `float64` | Định lượng liên tục | Tỉ lệ `[0, 1]` | `0.715` | Mức độ tích cực của cảm xúc âm nhạc (gần 1: vui tươi; gần 0: buồn, giận dữ) | EDA, tạo `mood`, Radar, **Phân cụm**, **Dự đoán**, Gợi ý |
| 18 | `tempo` | Gốc | `float64` | Định lượng liên tục | BPM `[30.2, 243.4]` | `87.917` | Tốc độ trung bình tính bằng số nhịp mỗi phút (Beats Per Minute) | Lọc lỗi (`>0`), EDA, tạo `tempo_category`, **Phân cụm**, **Dự đoán**, Gợi ý |
| 19 | `time_signature` | Gốc | `int64` | Phân loại rời rạc | Số phách/ô nhịp `{1,3,4,5}` | `4` | Loại nhịp ước lượng (phổ biến nhất là nhịp 4/4) | Lọc lỗi (`>0`); **đầu vào mô hình dự đoán** |
| 20 | `track_genre` | Gốc | `string` | Định tính phân loại | 113 nhãn (sau sạch) | `acoustic` | Thể loại chính đầu tiên được giữ lại của bài hát | Bộ lọc sidebar, EDA theo thể loại, **Target Encoding cho mô hình dự đoán** |
| 21 | `all_genres` | Tạo mới | `string` | Định tính (đa nhãn) | Chuỗi nối `;` | `acoustic;j-pop;singer-songwriter` | Toàn bộ các thể loại mà bài hát từng xuất hiện trong file gốc | Hiển thị đầy đủ thể loại ở Trang 5 (Tra cứu & gợi ý) |
| 22 | `n_genres` | Tạo mới | `int64` | Định lượng rời rạc | `1..9` | `3` | Số lượng thể loại mà một bài hát thuộc về | Thống kê mức độ giao thoa thể loại |
| 23 | `duration_min` | Tạo mới | `float64` | Định lượng liên tục | Phút `[0.50, 87.29]` | `3.844` | Thời lượng bài hát quy đổi sang phút (`duration_ms / 60000`) | EDA (histogram, tương quan), **đầu vào mô hình dự đoán** |
| 24 | `key_name` | Tạo mới | `string` | Định tính phân loại | `C, C#, ..., B` | `C#` | Tên nốt nhạc tương ứng với mã `key` | Trực quan hóa phân bố tông (Tab 3 EDA) & Trang 5 |
| 25 | `mode_name` | Tạo mới | `string` | Định tính phân loại | `Major`, `Minor` | `Minor` | Tên điệu thức dễ đọc từ cột `mode` | Trực quan hóa tông & điệu thức, tô màu scatter |
| 26 | `mood` | Tạo mới | `string` | Định tính phân loại | 4 góc phần tư | `Thư giãn / Bình yên` | Nhóm cảm xúc theo mô hình Russell (`valence` × `energy`, ngưỡng 0,5) | EDA (Donut, Boxplot, Bản đồ cảm xúc), tô màu PCA/UMAP |
| 27 | `tempo_category` | Tạo mới | `string` | Định tính thứ bậc | 5 khoảng BPM | `Vừa (76-108)` | Nhóm tốc độ nhịp từ `Chậm (<76)` đến `Rất nhanh (>168)` | EDA (Bar chart phân bố tempo), tô màu scatter |
| 28 | `popularity_level` | Tạo mới | `string` | Định tính thứ bậc | 5 mức điểm | `Cao` | Phân bậc độ phổ biến: Rất thấp (0–20), Thấp (21–40), TB (41–60), Cao (61–80), Rất cao (81–100) | EDA (Bar chart phân bố mức độ phổ biến) |
| 29 | `main_artist` | Tạo mới | `string` | Định tính phân loại | 17.635 nghệ sĩ | `Gen Hoshino` | Nghệ sĩ đầu tiên tách từ chuỗi `artists` | Tính KPI số nghệ sĩ & biểu đồ Top 20 nghệ sĩ |
| 30 | `genre_popularity_te` | Tạo khi train | `float64` | Định lượng liên tục | Điểm `[~2, ~60]` | `42.10` (pop) | Trung bình `popularity` của `track_genre` (có làm trơn $m=20$, fit trên train) | **Đặc trưng quan trọng nhất trong Random Forest & XGBoost** |
| 31–34 | `kmeans`, `pca1..3` | Artifacts | `int32` / `float64` | Nhãn cụm & tọa độ | Cụm `0..6`; tọa độ thực | `2` | Nhãn cụm K-Means và 3 tọa độ chính PCA | Trực quan hóa phân cụm 2D/3D và tra cứu bài hát |

*(Lưu ý: Dataset không có cột thuộc tính thời gian `release_date` trong dữ liệu tĩnh `spotify_tracks.csv`; `release_date` chỉ xuất hiện khi gọi trực tiếp Spotify Web API ở Trang 6.)*

### 2.3. Đặc điểm và chất lượng dữ liệu (Số liệu kiểm toán thực tế)

Kết quả thực thi script kiểm tra trực tiếp trên `spotify_tracks.csv` và `tracks_clean.parquet`:

1. **Dữ liệu thiếu (Missing Values):**
   - Trong 114.000 dòng gốc chỉ có **đúng 1 dòng duy nhất bị thiếu** (3 ô null ở `artists`, `album_name`, `track_name`, ứng với `track_id = 1kR4gIb7nGxHPI3D2ifs59`, thể loại `k-pop`), tỷ lệ thiếu cực thấp **0,00088%**. Sau làm sạch: **0 ô thiếu**.
2. **Dữ liệu trùng lặp (Duplicates):**
   - Đây là **vấn đề lớn nhất của dataset gốc**: có **24.259 dòng trùng `track_id`** (chiếm **21,28%** tổng số dòng), chỉ có **89.741 `track_id` duy nhất**. Trong đó có **450 dòng trùng hoàn toàn mọi cột** (kể cả cùng thể loại), phần còn lại (~23.809 dòng) là bài hát xuất hiện ở nhiều thể loại cùng lúc (**16.296 bài = 18,19%** thuộc từ 2 đến tối đa **9 thể loại**).
3. **Giá trị bất thường (Anomalies & Outliers):**
   - **Lỗi vật lý đã bị lọc bỏ (174 dòng):** `tempo <= 0` (157 bài — thường là tiếng ồn trắng/tiếng mưa/hiệu ứng không có nhịp), `time_signature <= 0` (162 bài, giao nhiều với `tempo = 0`), và `duration_ms < 30.000` (14 bài dưới 30 giây).
   - **Ngoại lệ vẫn tồn tại sau làm sạch (phản ánh bản chất tự nhiên hoặc đặc thù nền tảng):**
     - **`popularity == 0`:** Có **9.432 bài (10,53%)** có điểm phổ biến đúng bằng **0** (nhiều bản thu cũ, bản gỡ khỏi khu vực, hoặc bản nhạc trong album tổng hợp ít người nghe). Đây là nguồn gây nhiễu lớn cho mô hình hồi quy!
     - **`duration_min`:** Độ lệch cực dương (**skew = +10,84**), trung vị 3,56 phút nhưng max lên tới **87,29 phút** (các bản mix dài/nhạc ngủ/hài kịch), tỷ lệ ngoại lệ IQR = **4,70%**.
     - **`speechiness`:** Lệch phải rất mạnh (**skew = +4,55**), 11,88% ngoại lệ IQR — do sự hiện diện của thể loại `comedy` (~0,85–0,96).
     - **`instrumentalness`:** Phân bố 2 đỉnh cực đoan (trung vị = **0,000**, Q3 = 0,094 nhưng max = 1,000), skew = +1,57, 21,89% IQR outliers (phân tách nhạc có lời vs nhạc không lời).
     - **`liveness`:** Lệch phải (**skew = +2,07**), 7,78% ngoại lệ IQR (do các bản thu sân khấu/live).
     - **`loudness`:** Lệch trái (**skew = -1,94**), có các giá trị âm rất sâu (-46,59 dB ở nhạc cổ điển/ngủ) và thậm chí **dương tới +4,532 dB** (clipping khi master).
4. **Phân bố dữ liệu (Thống kê mô tả thực tế trên 89.566 bài):**

| Đặc trưng | Trung bình (Mean) | Độ lệch chuẩn (Std) | Min | 25% (Q1) | Trung vị (50%) | 75% (Q3) | Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `danceability` | 0,563 | 0,175 | 0,051 | 0,451 | 0,576 | 0,692 | 0,985 | -0,37 |
| `energy` | 0,635 | 0,256 | 0,000 | 0,459 | 0,677 | 0,853 | 1,000 | -0,56 |
| `loudness` (dB) | -8,473 | 5,176 | -46,591 | -10,304 | -7,177 | -5,103 | +4,532 | -1,94 |
| `speechiness` | 0,088 | 0,113 | 0,022 | 0,036 | 0,049 | 0,086 | 0,965 | +4,55 |
| `acousticness` | 0,328 | 0,338 | 0,000 | 0,017 | 0,187 | 0,624 | 0,996 | +0,66 |
| `instrumentalness` | 0,173 | 0,323 | 0,000 | 0,000 | 0,000 | 0,094 | 1,000 | +1,57 |
| `liveness` | 0,217 | 0,194 | 0,009 | 0,098 | 0,132 | 0,278 | 1,000 | +2,07 |
| `valence` | 0,470 | 0,262 | 0,000 | 0,250 | 0,458 | 0,683 | 0,995 | +0,13 |
| `tempo` (BPM) | 122,273 | 29,707 | 30,200 | 99,519 | 122,022 | 140,088 | 243,372 | +0,29 |
| `popularity` | 33,196 | 20,591 | 0,000 | 19,000 | 33,000 | 49,000 | 100,000 | +0,07 |
| `duration_min` | 3,821 | 1,862 | 0,501 | 2,886 | 3,557 | 4,406 | 87,288 | +10,84 |

5. **Mức độ chênh lệch giữa các nhóm (Phát hiện rất quan trọng!):**
   - Trong file gốc, cả 114 thể loại đều có **đúng 1.000 bài/thể loại** (cân bằng tuyệt đối).
   - Sau khi khử trùng lặp `drop_duplicates("track_id", keep="first")` theo thứ tự bảng chữ cái A→Z của `track_genre`:
     - Thể loại **`songwriter` biến mất hoàn toàn** (còn **113 thể loại** thay vì 114) vì 100% bài hát của nó đã xuất hiện trước đó trong `singer-songwriter`!
     - Mất cân bằng rõ rệt xuất hiện theo bảng chữ cái: các thể loại đầu bảng giữ gần đủ 1.000 bài (`acoustic`: 1.000, `afrobeat`: 999, `cantopop`: 999), trong khi các thể loại cuối bảng và giao thoa mạnh mất đa số bài (`reggaeton`: **74 bài**, `indie`: **134 bài**, `house`: **210 bài**, `punk`: **226 bài**, `metal`: **232 bài**, `rock`: **342 bài**).
   - **Mất cân bằng nhóm khác:** `explicit = 1` chỉ chiếm **8,60%** (7.704 bài); `Major` chiếm **63,69%** vs `Minor` **36,31%**; nhóm cảm xúc *Thư giãn / Bình yên* chỉ chiếm **8,12%** so với *Vui tươi / Hưng phấn* **37,09%**.
6. **Những cặp thuộc tính có mối quan hệ đáng chú ý (Pearson $r$):**
   - `energy` ↔ `loudness`: **$r = +0,759$** (tương quan dương rất mạnh — nhạc càng sôi động càng ồn/lớn).
   - `energy` ↔ `acousticness`: **$r = -0,735$** (tương quan âm rất mạnh — nhạc mộc thường ít năng lượng).
   - `loudness` ↔ `acousticness`: **$r = -0,585$** (nhạc mộc có âm lượng nhỏ hơn nhạc điện tử).
   - `danceability` ↔ `valence`: **$r = +0,488$** (nhạc vui tươi thường dễ nhảy hơn).
   - `loudness` ↔ `instrumentalness`: **$r = -0,434$** (nhạc không lời thường có âm lượng nhỏ hơn).
   - **Với `popularity`:** Mọi tương quan tuyến tính đơn biến đều **rất yếu**: mạnh nhất chỉ là `instrumentalness` ($r = -0,128$), `loudness` ($r = +0,073$), `danceability` ($r = +0,066$), `speechiness` ($r = -0,047$), `acousticness` ($r = -0,039$), `tempo` ($r = +0,009$).

---

## PHẦN 3. QUY TRÌNH TIỀN XỬ LÝ VÀ BIẾN ĐỔI DỮ LIỆU

Toàn bộ quy trình được triển khai trong [src/preprocessing.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/preprocessing.py), bổ sung chuẩn hóa trong [src/clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py) và mã hóa mục tiêu trong [src/modeling.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/modeling.py).

### 3.1. Truy vết từng bước thực sự được triển khai

| Bước | Vị trí code | 1. Dữ liệu ban đầu | 2. Tại sao phải làm | 3. Phương pháp sử dụng | 4. Kết quả sau xử lý | 5. Dùng ở đâu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Đọc & xóa cột chỉ mục thừa** | `preprocessing.py` L41-45 | CSV 114.000 × 21 có cột `Unnamed: 0` | Cột chỉ mục lưu thừa từ pandas không có ý nghĩa phân tích | `pd.read_csv()` + xóa cột bắt đầu bằng `Unnamed` | 114.000 × 20 cột | Đầu vào hàm `clean()` |
| **2. Xử lý dữ liệu thiếu** | `preprocessing.py` L50 | 1 dòng thiếu `artists`, `album_name`, `track_name` (`k-pop`) | Không thể định danh bài hát/nghệ sĩ; chỉ 1 dòng nên xóa không mất thông tin | `dropna(subset=["track_id", "track_name", "artists"])` | 113.999 dòng (0 null ở các cột chính) | Bước khử trùng lặp |
| **3. Gộp đa thể loại & khử trùng `track_id`** | `preprocessing.py` L51-55 | 24.259 dòng trùng `track_id` (bài xuất hiện ở nhiều thể loại) | Nếu giữ nguyên sẽ đếm trùng bài hát trong EDA, lệch tâm cụm K-Means và **rò rỉ dữ liệu (data leakage)** khi cùng 1 bài vừa nằm ở train vừa nằm ở test! | Gom `groupby("track_id")["track_genre"]` thành chuỗi `all_genres` (sắp xếp, cách `;`), đếm `n_genres`, rồi `drop_duplicates("track_id", keep="first")` | Còn **89.740** bài duy nhất; thêm 2 cột `all_genres`, `n_genres` (113 `track_genre` duy nhất) | Toàn bộ bước sau |
| **4. Lọc bản ghi bất thường vật lý** | `preprocessing.py` L57 | 157 bài `tempo<=0`, 162 bài `time_signature<=0`, 14 bài `<30s` | Bài không có nhịp (tiếng ồn/âm thanh môi trường) hoặc quá ngắn (<30s, intro/skit) không đại diện cho ca khúc và làm méo phân bố `tempo` | Lọc điều kiện `(tempo > 0) & (time_signature > 0) & (duration_ms >= 30_000)` | Loại **174 bài** → còn đúng **89.566 bài hát** | Toàn bộ dataset sạch |
| **5. Chuyển đổi kiểu & đơn vị** | `preprocessing.py` L59-62 | `explicit` kiểu bool; `duration_ms` tính bằng ms; `key` là 0..11; `mode` là 0/1 | Mô hình ML cần số (`0/1`), con người dễ đọc phút hơn ms, đọc `C# Minor` dễ hơn `key=1, mode=0` | `explicit` → `int` (0/1); `duration_min = duration_ms / 60_000`; map `key` → `key_name`, `mode` → `mode_name` | Tạo `duration_min`, `key_name`, `mode_name`; `explicit` dạng `int64` | EDA, Modeling, Tra cứu |
| **6. Tạo thuộc tính mới (Feature Engineering)** | `preprocessing.py` L16-39, L63-66 | Chỉ có các số liên tục rời rạc (`valence`, `energy`, `tempo`, `popularity`, `artists`) | Chuyển đổi biến liên tục thành nhóm ngữ nghĩa (tâm lý học, nhạc lý, phân khúc thị trường) để trực quan hóa so sánh nhóm | • `mood`: 4 góc phần tư Russell (`valence` × `energy`, ngưỡng 0,5)<br>• `tempo_category`: `pd.cut` 5 mức BPM<br>• `popularity_level`: `pd.cut` 5 bậc điểm<br>• `main_artist`: tách nghệ sĩ đầu trước `;` | Thêm 4 cột phân loại giàu ngữ nghĩa → tổng 29 cột, lưu `tracks_clean.parquet` | Toàn bộ Dashboard EDA, Phân cụm, Tra cứu |
| **7. Chuẩn hóa Z-score** | `clustering.py` L80-81 | 9 đặc trưng âm thanh có thang đo rất khác (`tempo` ~30–243, `loudness` ~-46–+4, còn lại 0–1) | K-Means, PCA, UMAP, Ward và k-NN đều dựa trên khoảng cách Euclidean/phương sai — không chuẩn hóa thì `tempo` sẽ chi phối 99% kết quả | `StandardScaler`: $z = (x - \mu) / \sigma$ trên 9 biến `AUDIO_FEATURES` | Ma trận `X` (89.566 × 9) có $\mu = 0, \sigma = 1$ cho mỗi cột | PCA, K-Means, UMAP, DBSCAN, Ward, Gợi ý k-NN |
| **8. Mã hóa Target Encoding cho thể loại** | `modeling.py` L23-37, L53-55 | `track_genre` có 113 nhãn chuỗi | One-Hot 113 cột làm thưa dữ liệu và chậm cây quyết định; cần chuyển về 1 biến số giữ thông tin mức độ phổ biến thể loại mà **không rò rỉ nhãn từ tập test** | `GenreTargetEncoder(smoothing=20.0)` **chỉ `fit` trên tập train** (71.652 bài): $\hat{y}_g = \frac{n_g \bar{y}_g + m \bar{y}}{n_g + m}$ | Tạo cột `genre_popularity_te` (15 đặc trưng đầu vào) | Random Forest, XGBoost, SHAP, What-if |

### 3.2. Ví dụ cụ thể Trước và Sau khi xử lý
Xét bài hát thực tế **`Comedy` – `Gen Hoshino`** (`track_id = 5SuOikwiRyPMVoIQDJUgSV`):
- **Trước xử lý (raw CSV):** Xuất hiện lặp lại **3 dòng** ở 3 thể loại `acoustic`, `j-pop`, `singer-songwriter`; `duration_ms = 230666`; `explicit = False`; `key = 1`; `mode = 0`; `valence = 0.715`, `energy = 0.461`, `tempo = 87.917`, `popularity = 73`.
- **Sau xử lý (`tracks_clean.parquet`):** Chỉ còn **1 dòng duy nhất**; `track_genre = 'acoustic'`; `all_genres = 'acoustic;j-pop;singer-songwriter'`; `n_genres = 3`; `duration_min = 3.844`; `explicit = 0`; `key_name = 'C#'`; `mode_name = 'Minor'`; `mood = 'Thư giãn / Bình yên'` (do `valence >= 0.5` và `energy < 0.5`); `tempo_category = 'Vừa (76-108)'`; `popularity_level = 'Cao'` (61–80); `main_artist = 'Gen Hoshino'`.

### 3.3. Phân biệt bước ĐÃ triển khai vs bước ĐỀ XUẤT chuyên môn (chưa làm trong code)
- **Đã triển khai thực tế:** Xóa cột thừa, xóa 1 dòng thiếu, khử trùng `track_id`, lọc lỗi vật lý (`tempo`, `time_signature`, `<30s`), đổi kiểu/đơn vị, tạo 6 đặc trưng ngữ nghĩa, `StandardScaler` cho phân cụm, `GenreTargetEncoder` (fit trên train) cho mô hình hồi quy.
- **Chưa triển khai (Đề xuất chuyên môn nên biết để trao đổi khi bảo vệ):**
  1. **Sắp xếp trước khi `drop_duplicates`:** Hiện code giữ dòng đầu theo bảng chữ cái (`acoustic` trước `rock`, làm mất sạch `songwriter`). Đề xuất: ưu tiên giữ thể loại theo độ phổ biến cao nhất hoặc xử lý đa nhãn (Multi-label encoding) từ `all_genres`.
  2. **Xử lý ngoại lệ cực đoan (`duration_min` tới 87 phút, `loudness > 0 dB`) và phân bố lệch (`speechiness`, `liveness`):** Hiện không winsorize hay log-transform trước khi chạy `StandardScaler` + K-Means (dù điều này giúp K-Means tách riêng được Cụm 0 Comedy có z-score `speechiness = +6,69`).
  3. **Out-of-Fold (OOF) Target Encoding trên tập train:** Hiện `GenreTargetEncoder` fit trên toàn bộ `train` rồi transform lại chính `train`. Dùng 5-fold OOF encoding trên tập train sẽ triệt tiêu hoàn toàn nguy cơ overfit nhẹ vào biến thể loại.
  4. **Phân tích riêng nhóm `popularity == 0` (10,53% dữ liệu):** Hiện vẫn giữ nguyên vào mô hình hồi quy, khiến MAE tăng mạnh trên nhóm này.

---

## PHẦN 4. PHÂN TÍCH DỮ LIỆU VÀ CÁC PHƯƠNG PHÁP ĐƯỢC SỬ DỤNG

Dự án **không** sử dụng phân tích chuỗi thời gian (vì dataset chính là ảnh chụp tĩnh tại một thời điểm) và **không** làm bài toán phân loại (Classification). Dự án triển khai **9 nhóm phương pháp thực tế** dưới đây:

### 4.1. Thống kê mô tả & Phân tích phân phối (Descriptive Statistics & Distribution)
- **Nguyên lý:** Tính các đại lượng vị trí (mean, median, Q1, Q3, min, max), độ phân tán (std, IQR) và biểu diễn tần suất liên tục (Histogram + Boxplot) hoặc tần suất nhóm (Bar/Donut chart).
- **Mục đích:** Hiểu quy mô, độ lệch, hình dạng phân bố và phát hiện ngoại lệ trước khi mô hình hóa.
- **Thuộc tính sử dụng:** 9 đặc trưng âm thanh, `popularity`, `duration_min`, `mood`, `tempo_category`, `key_name`, `mode_name`, `popularity_level`, `explicit`.
- **Kết quả & Ý nghĩa:** `popularity` trung bình **33,20** (trung vị 33,0; có 10,53% bằng 0); `tempo` tập trung ở **Nhanh (120–168 BPM)** với 39.433 bài (44,0%); điệu thức **Major chiếm 63,69%** gấp gần đôi Minor (36,31%); tông phổ biến nhất là **G** (10.542 bài) và **C** (10.335 bài), hiếm nhất là **D#** (2.763 bài).
- **Vị trí code:** [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L164-L297).

### 4.2. Phân tích tương quan (Pearson Correlation Analysis)
- **Nguyên lý & Công thức:** Đo lường mức độ và chiều hướng của mối quan hệ **tuyến tính** giữa hai biến định lượng $X, Y$:
  $$r_{XY} = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2}\sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}} \in [-1, 1]$$
- **Thuộc tính sử dụng:** 11 biến định lượng (`AUDIO_FEATURES` + `popularity` + `duration_min`).
- **Kết quả & Ý nghĩa:** Phát hiện 2 trục cấu trúc mạnh: cặp đồng biến `energy–loudness` ($r = +0,76$) và cặp nghịch biến `energy–acousticness` ($r = -0,74$), `loudness–acousticness` ($r = -0,59$). Quan trọng nhất: tương quan tuyến tính với `popularity` cực yếu (mạnh nhất là `instrumentalness` $r = -0,13$), chứng tỏ **không thể dùng hồi quy tuyến tính đơn giản** mà cần mô hình phi tuyến.
- **Vị trí code:** [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L200-L204) và [data_collection.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/data_collection.py#L207).

### 4.3. Phân tích so sánh & Phân tích theo nhóm (Group-by / Comparative Analysis)
- **Nguyên lý:** Nhóm dữ liệu theo biến phân loại (`track_genre`, `mood`, `tempo_category`, `main_artist`, `explicit`) rồi tính trung bình/trung vị/số lượng (`groupby().agg()`).
- **Kết quả nổi bật thực tế:**
  - **Theo thể loại:** Top 3 popularity cao nhất là **`k-pop` (59,42)**, **`pop-film` (59,10)**, **`metal` (56,42)**, tiếp theo `chill` (53,74), `latino` (51,79). Thấp nhất là **`iranian` (2,25)**, **`romance` (3,52)**, **`jazz` (9,69)**, **`latin` (9,86)**, **`detroit-techno` (11,13)**, **`classical` (13,41)**.
  - **Theo cảm xúc (`mood`):** *Vui tươi / Hưng phấn* chiếm đông nhất (**37,09%**, pop TB 33,39); *Căng thẳng / Mạnh mẽ* đứng nhì (**33,71%**, pop TB cao nhất **33,98**); *Buồn / U sầu* (**21,08%**, pop TB 32,94); *Thư giãn / Bình yên* ít nhất (**8,12%**, pop TB thấp nhất **29,70**).
  - **Theo Explicit:** Bài có nội dung explicit (8,60%) có popularity trung bình **36,89** (trung vị 37), cao hơn bài sạch **32,85** (trung vị 33) khoảng **+4 điểm**.
  - **Top nghệ sĩ ($\ge 5$ bài):** Dẫn đầu là **Olivia Rodrigo** (TB 87,40; 5 bài), **One Direction** (83,00; 5 bài), **Lil Nas X** (82,75; 8 bài), **Eminem** (82,73; 11 bài), **Måneskin** (82,60; 5 bài), **Bad Bunny** (80,62; tới 42 bài).
- **Vị trí code:** [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L217-L297).

### 4.4. Giảm chiều tuyến tính PCA (Principal Component Analysis)
- **Nguyên lý:** Tìm các trục trực giao mới (Principal Components) là tổ hợp tuyến tính của 9 đặc trưng đã chuẩn hóa sao cho phương sai chiếu lên từng trục giảm dần. Hệ số tải (**loadings**) cho biết đặc trưng gốc nào đóng góp vào từng trục.
- **Thuộc tính sử dụng:** 9 biến `AUDIO_FEATURES` (đã qua `StandardScaler`, đủ 89.566 bài).
- **Kết quả thực tế (`pca_variance.csv` & `pca_loadings.csv`):**
  - **PC1 (31,91% phương sai):** Tải dương mạnh bởi `loudness` (+0,52), `energy` (+0,51) và âm mạnh bởi `acousticness` (-0,44) → **Trục "Cường độ / Điện tử vs Mộc mạc"**.
  - **PC2 (15,99% phương sai):** Tải dương mạnh bởi `danceability` (+0,57), `valence` (+0,53) và âm bởi `instrumentalness` (-0,32) → **Trục "Vui tươi, dễ nhảy vs Trầm lắng, không lời"**.
  - **PC3 (13,91% phương sai):** Tải dương mạnh bởi `liveness` (+0,68) và `speechiness` (+0,64) → **Trục "Biểu diễn trực tiếp & Lời nói (Live/Comedy)"**.
  - Tổng **3 thành phần đầu giải thích 61,82%**, **6 thành phần đầu giải thích 89,76%** phương sai toàn dữ liệu.
- **Vị trí code:** [src/clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py#L84-L92).

### 4.5. Giảm chiều phi tuyến UMAP (Uniform Manifold Approximation and Projection)
- **Nguyên lý:** Xây dựng đồ thị lân cận mờ trong không gian 9D (`n_neighbors=30`) rồi tối ưu bố cục trong không gian 2D (`min_dist=0.05`) để giữ nguyên cấu trúc cục bộ (những bài giống nhau ở 9D tiếp tục đứng sát nhau ở 2D).
- **Mục đích:** Khắc phục hạn chế tuyến tính của PCA (2 trục đầu PCA chỉ giữ 47,9% thông tin nên cụm bị chồng lên nhau), tạo không gian 2D tách cụm rõ để trực quan hóa và làm đầu vào cho DBSCAN.
- **Dữ liệu sử dụng:** Mẫu ngẫu nhiên cố định **20.000 bài** (`UMAP_SAMPLE = 20000`, `random_state = 42`) trên 9 đặc trưng đã chuẩn hóa.
- **Vị trí code:** [src/clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py#L105-L112).

### 4.6. Phân cụm không giám sát (3 thuật toán & 3 chỉ số đánh giá)

#### A. K-Means (Thuật toán phân cụm chính)
- **Nguyên lý & Công thức:** Phân chia $N = 89.566$ bài thành $k$ cụm sao cho tổng bình phương khoảng cách trong cụm (Inertia / WCSS) nhỏ nhất:
  $$J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|^2$$
- **Cách chọn $k$:** Chạy thử $k \in [2, 12]$ (`n_init=10`). Dù $k=2$ có Silhouette cao nhất (0,257) nhưng quá thô (chỉ tách nhạc mộc/không lời vs phần còn lại), nên code ràng buộc `k >= 3` và chọn **$k = 7$** (Silhouette đạt đỉnh địa phương **0,196**, inertia = 376.586). Sau đó huấn luyện lại mô hình cuối với `n_init=20`.
- **Đặt tên cụm tự động:** Dựa vào 2 đặc trưng có trị tuyệt đối z-score tâm cụm lớn nhất (`name_clusters()`), đảm bảo khách quan 100%.
- **Kết quả 7 cụm thực tế (`kmeans_profiles.csv`):**

| Cụm | Tên tự động (theo z-score tâm cụm) | Số bài | Tỷ lệ | Pop TB | Đặc điểm nổi bật & Thể loại chủ đạo |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **0** | Cao lời nói, cao biểu diễn live | 1.043 | 1,2% | **24,58** | `speechiness = 0,85` ($z=+6,69$), `liveness = 0,67` ($z=+2,33$). Chủ yếu `comedy` (802 bài), hài độc thoại/nói |
| **1** | Cao không lời, thấp acoustic | 10.093 | 11,3% | 27,35 | `instrumentalness = 0,80` ($z=+1,93$), `energy = 0,74`, `acoustic = 0,11`. Nhạc điện tử/không lời mạnh (`minimal-techno`, `detroit-techno`, `study`, `grindcore`) |
| **2** | Cao tích cực, cao dễ nhảy | **27.486** | **30,7%** | 34,47 | Cụm **lớn nhất**: `valence = 0,70` ($z=+0,87$), `danceability = 0,71` ($z=+0,81$). Nhạc đại chúng vui tươi (`dancehall`, `salsa`, `kids`, `pop`) |
| **3** | Thấp độ lớn, cao không lời | 6.455 | 7,2% | 28,56 | `loudness = -21,25 dB` ($z=-2,47$), `acoustic = 0,87`, `instrumental = 0,79`, `energy = 0,17`. Nhạc êm dịu không lời (`new-age`, `ambient`, `sleep`, `classical`) |
| **4** | Thấp acoustic, cao năng lượng | 20.192 | 22,5% | **35,46** | Pop TB **cao nhất**: `energy = 0,82` ($z=+0,71$), `loudness = -5,34 dB`, `tempo = 140,5 BPM`, `acoustic = 0,08`. Nhạc bốc lửa (`heavy-metal`, `hardstyle`, `grunge`, `metalcore`) |
| **5** | Cao biểu diễn live, cao năng lượng | 6.211 | 6,9% | 35,01 | `liveness = 0,74` ($z=+2,71$), `energy = 0,75`. Nhạc sân khấu/live sôi động (`pagode`, `sertanejo`, `samba`, `mpb` — đặc trưng nhạc Brazil thu live!) |
| **6** | Cao acoustic, thấp năng lượng | 18.086 | 20,2% | 33,53 | `acousticness = 0,69` ($z=+1,06$), `energy = 0,38` ($z=-1,02$), có lời (`instrumental = 0,03`). Nhạc mộc có giọng hát (`tango`, `honky-tonk`, `romance`, `cantopop`, ballad) |

#### B. DBSCAN (trên không gian UMAP 2D)
- **Nguyên lý:** Gom các điểm nằm trong vùng mật độ cao (ít nhất `min_samples = 30` điểm trong bán kính `eps`) mà không cần biết trước số cụm; các điểm cô lập bị gắn nhãn `-1` (Nhiễu).
- **Cách chọn `eps` tự động:** Tính khoảng cách từ mỗi điểm (trong 20.000 mẫu UMAP) đến láng giềng thứ 30 (`NearestNeighbors`), sắp xếp tăng dần và tìm điểm khuỷu bằng thuật toán **Kneedle** (`knee_point()`) → tự động tìm ra **`eps = 0,285`**.
- **Kết quả thực tế:** Tách được **4 cụm mật độ** + **174 điểm nhiễu (0,87%)**: Cụm 0 (14.344 bài nhạc đại chúng có lời, pop TB 34,43), Cụm 1 (1.291 bài live cao `liveness=0,75`, pop TB 36,00), Cụm 2 (4.003 bài không lời `instrumental=0,78`, pop TB 27,81), Cụm 3 (188 bài hài kịch/nói `speech=0,91`, pop TB 23,47), và Nhiễu (174 bài, pop TB 19,06).

#### C. Hierarchical Clustering (Ward Linkage)
- **Nguyên lý:** Phân cụm phân cấp từ dưới lên (Agglomerative); mỗi bước gộp 2 cụm sao cho mức tăng tổng phương sai nội cụm (Ward) là nhỏ nhất. Do chi phí bộ nhớ $O(n^2)$, chạy trên mẫu con **5.000 bài** và cắt cây tại $t = 7$ cụm để đối chiếu với K-Means.
- **Kết quả đối chiếu (Crosstab):** Đồng thuận rất chặt ở các cụm đặc trưng rõ (ví dụ: 50/50 bài Cụm 5 Hierarchical trùng Cụm 0 K-Means Comedy; 297/332 bài Cụm 6 trùng Cụm 5 K-Means Live; 422/471 bài Cụm 2 trùng Cụm 1 K-Means Không lời điện tử).

#### D. 3 Chỉ số đánh giá phân cụm nội bộ (`artifacts/clustering/metrics.json`)
- **Silhouette Score** ($\in [-1, 1]$, càng cao càng tốt): $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$ (đo mức gắn kết trong cụm $a(i)$ so với khoảng cách tới cụm láng giềng gần nhất $b(i)$).
- **Davies-Bouldin Index** ($\ge 0$, càng thấp càng tốt): Tỷ số trung bình giữa độ rộng cụm và khoảng cách giữa tâm cụm.
- **Calinski-Harabasz Index** ($\ge 0$, càng cao càng tốt): Tỷ số giữa phương sai giữa các cụm và phương sai trong cụm.

| Thuật toán | Số cụm | Số mẫu đánh giá | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Không gian tính điểm |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **K-Means** | 7 | 89.566 (Sil mẫu 10k) | 0,195 | **1,384** | **17.024,16** | 9D chuẩn hóa (`X`) |
| **DBSCAN** | 4 (+0,9% nhiễu) | 20.000 (bỏ nhiễu) | **0,217** | 1,491 | 2.360,03 | Chạy trên UMAP-2D, chấm điểm trên 9D (`Xs`) |
| **Hierarchical (Ward)** | 7 | 5.000 | 0,149 | 1,601 | 774,90 | 9D chuẩn hóa (`Xs`) |

- **Vị trí code:** [src/clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py).

### 4.7. Hồi quy dự đoán độ phổ biến (Random Forest & XGBoost)
- **Nguyên lý:** Chia dữ liệu 80/20 (**71.652 train / 17.914 test**, `random_state=42`). Dùng 15 đặc trưng đầu vào (9 đặc trưng âm thanh + 5 biến cấu trúc + `genre_popularity_te`).
  - **Baseline:** Luôn dự đoán trung bình tập train ($\bar{y}_{\text{train}} \approx 33,15$).
  - **Random Forest Regressor:** 300 cây độc lập (`max_depth=20`, `min_samples_leaf=3`, `max_features=0.5`), lấy trung bình (Bagging) để giảm phương sai.
  - **XGBoost Regressor:** Xây dựng cây tuần tự sửa sai số phần dư bằng đạo hàm bậc 1 & bậc 2 (`tree_method="hist"`), tinh chỉnh siêu tham số bằng `RandomizedSearchCV` (10 tổ hợp × 3-fold CV theo `neg_root_mean_squared_error`) → tham số tốt nhất: `n_estimators=600, max_depth=10, learning_rate=0.03, subsample=1.0, colsample_bytree=0.8, min_child_weight=1`.
- **Công thức 3 độ đo:**
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}, \quad \text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|$$
- **Kết quả thực tế (`artifacts/models/metrics.json`):**

| Mô hình | $R^2$ ↑ | RMSE ↓ | MAE ↓ | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (trung bình)** | -0,0001 | 20,536 | 17,211 | Mốc cơ sở (không giải thích được gì) |
| **Random Forest** | **0,470** | **14,953** | 10,383 | Cao nhất về $R^2$ và RMSE |
| **XGBoost (tuned)** | 0,468 | 14,975 | **10,327** | Tốt nhất về MAE, gần như ngang bằng RF |

- **Ý nghĩa quan trọng:** Hai mô hình giải thích được **~47% phương sai** của `popularity`, giảm sai số trung bình tuyệt đối từ **17,21 xuống ~10,33 điểm**. Tuy nhiên, 53% phương sai còn lại không thể giải thích từ dữ liệu hiện có (do danh tiếng nghệ sĩ, chiến dịch quảng bá, xu hướng mạng xã hội, và đặc biệt là nhóm 10,25% bài test có `y_true == 0` có MAE lên tới **17,53**, so với chỉ **9,50** trên nhóm `y_true > 0`!).
- **Vị trí code:** [src/modeling.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/modeling.py#L23-L102).

### 4.8. Giải thích mô hình bằng SHAP (TreeExplainer)
- **Nguyên lý:** Dựa trên giá trị Shapley trong lý thuyết trò chơi, phân rã chính xác dự đoán của mỗi bài hát thành tổng giá trị cơ sở và phần đóng góp cộng dồn của 15 đặc trưng:
  $$f(x) = E[f(X)] + \sum_{j=1}^{15} \phi_j(x)$$
  trong đó $E[f(X)] \approx 33,15$ (độ phổ biến trung bình kỳ vọng).
- **Kết quả thực tế (tính trên 2.000 mẫu test cho XGBoost và 500 mẫu cho RF):**
  - **`genre_popularity_te` áp đảo tuyệt đối:** $\text{mean}|\text{SHAP}| = \mathbf{8,627}$ điểm ở XGBoost (và **8,626** ở RF) — lớn gấp **9 lần** đặc trưng âm thanh mạnh nhất kế tiếp!
  - Nhóm đặc trưng âm học/cấu trúc có tác động tinh chỉnh quanh mốc $\pm 0,5$ đến $\pm 1,0$ điểm: `energy` (0,945), `acousticness` (0,814), `duration_min` (0,771), `loudness` (0,768), `valence` (0,760), `danceability` (0,731).
  - Nhóm tác động rất nhỏ: `time_signature` (0,140), `mode` (0,202), `key` (0,309).
- **Vị trí code:** [src/modeling.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/modeling.py#L105-L128).

### 4.9. Tìm kiếm láng giềng gần nhất (k-Nearest Neighbors Content-Based Recommender)
- **Nguyên lý:** Dùng `NearestNeighbors(n_neighbors=11)` tính **khoảng cách Euclidean** trong không gian 9 đặc trưng âm thanh đã chuẩn hóa `StandardScaler`, bỏ bản thân bài hát (khoảng cách = 0) để lấy **10 bài tương đồng nhất** (khoảng cách càng nhỏ càng giống).
- **Ví dụ thực tế với *Shape of You* (Ed Sheeran, pop, pop=86, tempo=96, valence=0,93):** Bài gần nhất là *Brujeria* (El Gran Combo De Puerto Rico, salsa, `distance = 0,602`), *Tene* (dancehall, `distance = 0,626`) — chứng minh thuật toán gợi ý thuần túy dựa trên **nhịp điệu và chất âm** xuyên thể loại!
- **Vị trí code:** [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L106-L109) và [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L625-L633).

---

## PHẦN 5. PHÂN TÍCH TOÀN BỘ BIỂU ĐỒ VÀ KẾT QUẢ TRỰC QUAN HÓA

Khảo sát toàn bộ [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py) cho thấy dự án có **39 biểu đồ/nhóm biểu đồ** cùng **11 bảng thống kê/khối KPI** trải đều trên 6 trang. Dưới đây là phân tích chi tiết toàn bộ từng biểu đồ (không bỏ sót bất kỳ hình thức trực quan hóa nào).

### 5.1. Trang 1: Tổng quan (`app.py` L158–185)
- **KPI Row (5 chỉ số):** `Số bài hát` (89.566), `Nghệ sĩ` (17.635 `main_artist`), `Thể loại` (113), `Popularity TB` (33,2), `Tempo TB` (122 BPM) — tính trực tiếp trên bảng đã lọc `fdf`.
- **Bảng Mẫu dữ liệu (200 dòng × 9 cột)** & **Bảng Thống kê mô tả (`describe().T`, 11 biến × 8 chỉ số):** Cung cấp cái nhìn định lượng sơ khởi về thang đo, độ phân tán và phân vị dữ liệu.

### 5.2. Trang 2: Khám phá dữ liệu – EDA (`app.py` L189–298) — 15 Biểu đồ

| # | Tên & Loại biểu đồ | Trục X / Y / Màu & Dữ liệu đầu vào | Phép tính & Lý do chọn | Cách đọc & Kết quả thực tế | Trả lời câu hỏi gì? |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Phân phối {đặc trưng}**<br>*(Histogram 60 bins + Marginal Boxplot)* | **X:** Giá trị 1 trong 11 biến định lượng (`fdf`); **Y:** Tần suất (`count`). Boxplot phía trên đánh dấu Q1, Median, Q3, outliers. | Chia 60 khoảng bằng nhau. Kết hợp Histogram + Boxplot giúp thấy đồng thời **hình dạng phân bố** (lệch, nhiều đỉnh) và **ngoại lệ/tứ phân vị**. | `danceability` gần chuẩn lệch trái nhẹ (đỉnh ~0,6); `instrumentalness` chữ U lệch cực mạnh ở 0; `popularity` có cột nhọn bất thường ở 0 (10,53% bài). | Đặc trưng âm thanh phân bố tập trung hay lệch? Có ngoại lệ không? |
| **2** | **Ma trận tương quan**<br>*(Heatmap 11×11, thang màu phân kỳ `RdBu_r` [-1, 1])* | **X, Y:** 9 biến âm thanh + `popularity` + `duration_min` (`fdf`). **Màu:** Hệ số $r$ (Đỏ = dương, Xanh = âm, Trắng = 0). | Tính ma trận tương quan Pearson `corr()`. Heatmap là cách tối ưu để quét nhanh 55 cặp tương quan cùng lúc. | Nhìn ô đậm nhất: `energy–loudness` (+0,76 đỏ đậm), `energy–acousticness` (-0,74 xanh đậm), `danceability–valence` (+0,49). Hàng `popularity` gần như trắng tinh ($|r| \le 0,13$). | Những cặp đặc trưng nào liên hệ tuyến tính mạnh với nhau và với độ phổ biến? |
| **3** | **Quan hệ giữa hai đặc trưng**<br>*(Scatter plot tương tác, mẫu 8.000 bài)* | **X:** Đặc trưng 1 (mặc định `energy`); **Y:** Đặc trưng 2 (mặc định `tempo`); **Màu:** `mood` / `popularity` / `mode_name` / `tempo_category`. | Lấy mẫu 8.000 điểm (`opacity=0.5`) tránh đè điểm (overplotting) trên 90k dòng. Scatter thể hiện quan hệ **phi tuyến** và phân bố đám mây điểm. | Với X=`energy`, Y=`tempo`, màu=`mood`: các nhóm cảm xúc tách rạch ròi theo ranh giới `energy=0,5`; nhạc năng lượng cao trải rộng tempo 100–180 BPM. | Quan hệ giữa 2 đặc trưng bất kỳ là tuyến tính, phi tuyến hay phân mảng? |
| **4** | **Thể loại có độ phổ biến TB cao nhất**<br>*(Bar chart + mã hóa màu liên tục)* | **X:** Top $N$ thể loại (`track_genre`, slider 5–60, mặc định 25); **Y:** `popularity` TB; **Màu:** `energy` TB (`Viridis`). | `groupby("track_genre").agg(mean)` rồi sort giảm dần. Bar chart so sánh thứ hạng chính xác theo chiều cao cột; màu bổ sung chiều thứ 3 (năng lượng). | Dẫn đầu là `k-pop` (59,4), `pop-film` (59,1), `metal` (56,4, màu vàng năng lượng cực cao), `chill` (53,7, màu tím năng lượng thấp) — chứng minh cả nhạc cực sôi động lẫn nhạc chill đều có thể rất phổ biến! | Thể loại nào phổ biến nhất và năng lượng của chúng ra sao? |
| **5** | **Bản đồ thể loại theo Valence – Energy**<br>*(Bubble / Scatter chart với nhãn văn bản)* | **X:** `valence` TB; **Y:** `energy` TB; **Kích thước bong bóng:** Số bài (`n`); **Màu:** `popularity` TB (`Turbo`). | Tổng hợp trung bình từng thể loại (`g`). Cho phép quan sát đồng thời **4 chiều dữ liệu** của 113 thể loại trên 1 mặt phẳng. | Góc dưới trái (buồn & êm): `classical`, `sleep`, `ambient`; Góc trên trái (căng thẳng/mạnh): `metal`, `grindcore`, `hardstyle`; Góc trên phải (vui & bốc): `salsa`, `dancehall`, `forro`, `k-pop`. | Các thể loại âm nhạc định vị ở đâu trên bản đồ cảm xúc – năng lượng? |
| **6** | **So sánh hồ sơ âm thanh**<br>*(Radar / Polar Chart)* | **7 trục góc:** `RADAR_FEATS` (7 biến thang `[0,1]`); **Bán kính:** Giá trị trung bình từng thể loại (mặc định `pop`, `rock`, `classical`, `hip-hop`). | Lấy trung bình 7 biến thang `[0,1]` trên toàn bộ `df` (bỏ `loudness`, `tempo` vì khác đơn vị). Radar tạo "dấu vân tay hình học" dễ so sánh đa chiều giữa 2–5 nhóm. | `classical` nhọn vút về `acousticness` và `instrumentalness`; `rock` mạnh `energy`; `pop` và `hip-hop` phình rộng về `danceability` và `valence` (`hip-hop` cao hơn ở `speechiness`). | Dấu ấn âm học của các thể loại khác nhau thế nào trên 7 chiều? |
| **7** | **Phân phối đặc trưng theo thể loại**<br>*(Boxplot nhóm)* | **X:** Các thể loại đã chọn ở Radar; **Y:** Đặc trưng được chọn (9 biến + `popularity`). | Hiển thị Min, Q1, Median, Q3, Outliers trên `df`. Bổ khuyết cho Radar (Radar chỉ hiện trung bình, Boxplot cho thấy **độ phân tán và chồng lấn**). | `pop` có trung vị `popularity` cao hơn hẳn `classical`, nhưng `classical` vẫn có đuôi ngoại lệ lên tới >60. | Sự khác biệt giữa các thể loại có ổn định hay chồng lấn lớn? |
| **8** | **Sắc thái cảm xúc (Valence × Energy)**<br>*(Donut Chart, `hole=0.45`)* | **Miếng:** 4 nhóm `mood`; **Giá trị:** Tỷ lệ phần trăm số bài (`fdf`). | Đếm `value_counts()`. Chỉ có 4 nhóm rời nhau nên Donut chart thể hiện trực quan tỷ trọng cơ cấu tổng thể. | *Vui tươi / Hưng phấn* (37,1%) và *Căng thẳng / Mạnh mẽ* (33,7%) chiếm **70,8%** kho nhạc; *Thư giãn / Bình yên* chỉ 8,1%. | Cơ cấu cảm xúc trên Spotify nghiêng về thái cực nào? |
| **9** | **Độ phổ biến theo cảm xúc**<br>*(Boxplot)* | **X:** 4 nhóm `mood`; **Y:** `popularity`. | So sánh phân bố điểm phổ biến giữa 4 vùng cảm xúc. | Trung vị của 3 nhóm năng lượng cao/buồn khá ngang nhau (33–34 điểm), riêng *Thư giãn / Bình yên* thấp hơn rõ (trung vị 28, TB 29,7). | Nhạc vui có thực sự phổ biến hơn nhạc buồn hay nhạc căng thẳng không? |
| **10** | **Bản đồ cảm xúc bài hát**<br>*(Scatter plot + 2 đường ngưỡng 0,5)* | **X:** `valence`; **Y:** `energy`; **Màu:** `mood` (mẫu 10.000 bài). | Vẽ thêm đường đứt nét $x=0,5$ và $y=0,5$ chia đúng 4 góc phần tư Russell. | Cho thấy mật độ bài hát tập trung dày ở nửa trên ($energy > 0,5$) và thưa rõ ở góc dưới phải (*Thư giãn / Bình yên*). | Các bài hát phân bố dày đặc ở vùng cảm xúc nào? |
| **11** | **Phân bố nhóm tempo**<br>*(Bar chart + màu liên tục)* | **X:** 5 nhóm `tempo_category` theo thứ tự tăng dần; **Y:** Số bài (`n`); **Màu:** `popularity` TB. | `groupby("tempo_category").agg(count, mean)` + sắp xếp đúng thứ tự nhạc lý. | **Nhanh (120–168 BPM)** đông nhất (39.433 bài = 44%), kế đến **Vừa (76–108)** (26.859 bài). Độ phổ biến cao nhất ở nhóm 76–168 BPM (~33,3–33,5), thấp hơn ở **Chậm (<76)** (31,0). | Nhịp độ nào phổ biến nhất trong sáng tác âm nhạc? |
| **12** | **Phân bố tông (key) & điệu thức (mode)**<br>*(Grouped Bar Chart)* | **X:** 12 nốt `C..B`; **Y:** Số bài (`n`); **Màu nhóm:** `Major` vs `Minor`. | Đếm tần suất tổ hợp `(key_name, mode_name)`. Grouped bar giúp so sánh trực tiếp tỷ lệ Trưởng/Thứ tại từng tông. | Mọi tông (trừ B và F#) đều có **Major áp đảo Minor** (tổng 63,7% Major); tông **G** và **C** phổ biến nhất (dễ chơi trên guitar/piano), **D#** ít nhất (2.763 bài). | Nhạc sĩ ưu tiên sáng tác ở tông và điệu thức nào? |
| **13** | **Top 20 nghệ sĩ ($\ge 5$ bài) theo popularity TB**<br>*(Horizontal Bar Chart)* | **X:** `popularity` TB; **Y:** `main_artist` (đảo ngược để cao nhất trên cùng); **Màu:** Số bài (`n`). | Lọc `n >= 5` để tránh nghệ sĩ chỉ có 1 bài hit ăn may; thanh ngang giúp đọc tên nghệ sĩ dài không bị chồng chữ. | Dẫn đầu là **Olivia Rodrigo** (87,4), **One Direction** (83,0), **Lil Nas X** (82,8), **Eminem** (82,7). **Bad Bunny** nổi bật với màu sáng nhất (**42 bài** mà TB vẫn đạt 80,6!). | Những nghệ sĩ nào giữ phong độ độ phổ biến cao nhất? |
| **14** | **Phân bố mức độ phổ biến**<br>*(Bar Chart)* | **X:** 5 bậc `popularity_level`; **Y:** Số lượng bài (`count`). | Đếm tần suất sau `pd.cut`. | Đa số bài nằm ở mức *Thấp* (29.917), *Trung bình* (25.745), *Rất thấp* (25.074). Chỉ có **8.331 bài Cao (9,3%)** và **499 bài Rất cao (>80 điểm, 0,56%)** — quy luật đuôi dài của thị trường Hit! | Tỷ lệ bài hát thực sự đạt mức "Hit" (>80 điểm) là bao nhiêu? |
| **15** | **Popularity: Explicit (1) vs Không (0)**<br>*(Boxplot)* | **X:** `explicit` (`0` vs `1`); **Y:** `popularity`. | So sánh phân phối giữa bài có ngôn từ nhạy cảm và bài sạch. | Nhóm Explicit (`1`) có trung vị **37** (TB 36,9), cao hơn nhóm Clean (`0`) trung vị **33** (TB 32,9) — chủ yếu do explicit tập trung ở dòng nhạc đương đại hot như Hip-Hop, Rap, Pop, Latin. | Nội dung explicit có tương quan với độ phổ biến cao hơn không? |

*(Cộng thêm Bảng `Top 50 bài hát phổ biến nhất` — đứng đầu là *Unholy* của Sam Smith & Kim Petras đạt **100 điểm**.)*

### 5.3. Trang 3: Phân cụm bài hát (`app.py` L302–457) — 15 Biểu đồ (Biểu đồ 16–30)

| # | Tab | Tên & Loại biểu đồ | Trục X / Y / Màu | Phép tính & Cách đọc / Kết quả thực tế | Trả lời câu hỏi gì? |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **16** | K-Means | **Phương pháp Elbow (Inertia)** *(Line + markers)* | **X:** $k \in [2, 12]$; **Y:** `inertia` (632k → 301k). | Đường giảm cong trơn, tốc độ giảm chậm rõ sau $k=6..7$, cho thấy điểm khuỷu mềm quanh 6–7 cụm. | Tăng số cụm giảm sai số nội cụm đến đâu thì bão hòa? |
| **17** | K-Means | **Silhouette Score theo k** *(Line + vline đỏ)* | **X:** $k \in [2, 12]$; **Y:** `silhouette`; **Vạch đỏ:** $k=7$. | $k=2$ đạt 0,257 (quá thô), tụt xuống 0,163 ở $k=3$, tăng dần lên **đỉnh 0,196 tại $k=7$** rồi giảm lại. Chứng minh trực quan lý do chọn $k=7$. | Tại sao chọn đúng 7 cụm mà không phải 5 hay 10? |
| **18** | K-Means | **Không gian hiển thị cụm** *(Scatter UMAP 2D / PCA 2D / PCA 3D)* | **X, Y (, Z):** `umap1/2` hoặc `pca1/2(/3)` (20k mẫu; 3D lấy 8k mẫu); **Màu:** 7 cụm K-Means. | Trên **UMAP 2D**, 7 cụm tách thành các đảo rất rõ: Cụm 0 (Comedy) tách hẳn thành 1 đảo nhỏ cô lập, Cụm 1 & 3 (Không lời) tạo khối riêng phía trên. | 7 cụm âm nhạc phân tách hình học trong không gian ra sao? |
| **19** | K-Means | **Tâm cụm (z-score)** *(Heatmap 7×9, `RdBu_r` [-2, 2])* | **X:** 9 đặc trưng; **Y:** 7 cụm; **Màu:** Giá trị z-score tâm cụm. | **Biểu đồ giải thích cụm tốt nhất!** Nhìn ngay ô đỏ/xanh đậm: Cụm 0 (`speechiness = +6,7`, `liveness = +2,3`); Cụm 5 (`liveness = +2,7`); Cụm 3 (`loudness = -2,5`, `acoustic = +1,6`, `instrumental = +1,9`). | Đặc trưng nào định danh từng cụm khác biệt với trung bình toàn bộ? |
| **20** | K-Means | **Radar đặc trưng các cụm** *(Radar Chart 7 cụm × 7 trục)* | **Góc:** 7 `RADAR_FEATS`; **Bán kính:** Trung bình thực [0,1]. | Nhìn thấy hình dáng 7 cụm chồng lên nhau: Cụm 0 vọt lên `speechiness`+`liveness`, Cụm 3 vọt `acousticness`+`instrumentalness`, Cụm 2 đầy đặn ở `danceability`+`valence`. | Hình thái tổng thể của 7 cụm đối chiếu trực tiếp ra sao? |
| **21** | K-Means | **Top 15 thể loại trong cụm** *(Horizontal Bar)* | **X:** Số bài; **Y:** `track_genre` (tính trên đủ 89.566 bài của cụm chọn). | Chọn Cụm 0 thấy `comedy` áp đảo (802/1.043 bài); Cụm 3 là `new-age`, `ambient`, `sleep`, `classical`; Cụm 4 là `heavy-metal`, `hardstyle`, `grunge`. | Mỗi cụm học máy tương ứng với những dòng nhạc thực tế nào? |
| **22** | DBSCAN | **Đồ thị k-distance (k=30)** *(Line + hline đỏ)* | **X:** 20.000 điểm sắp xếp tăng dần; **Y:** Khoảng cách tới láng giềng thứ 30. | Đường gần như phẳng sát 0 cho đa số điểm rồi bẻ gập thẳng đứng ở đuôi phải; vạch đỏ cắt đúng điểm gãy **`eps = 0,285`**. | Tham số `eps` của DBSCAN được chọn có cơ sở hay đoán mò? |
| **23** | DBSCAN | **DBSCAN trên không gian UMAP** *(Scatter 2D)* | **X, Y:** `umap1`, `umap2`; **Màu:** Cụm 0..3 & `Nhiễu`. | Tách được 4 đảo mật độ tự nhiên (Nhạc có lời, Live, Không lời, Hài kịch) và 174 điểm `Nhiễu` (0,9%) rải ở vùng rìa thưa. | Nếu không ép số cụm trước, dữ liệu tự hình thành bao nhiêu đảo mật độ? |
| **24** | Hierarchical | **Dendrogram (Ward)** *(Matplotlib Tree, slider 10–60 nhánh)* | **X:** Nhánh cụm (rút gọn `lastp`); **Y:** Khoảng cách gộp Ward (5.000 bài). | Thấy rõ 2 siêu nhánh lớn nhất tách ở đỉnh (Nhạc mộc/không lời vs Nhạc sôi động/có lời), và nhánh Hài kịch tách ở khoảng cách cao riêng biệt. | Cấu trúc phân cấp lồng nhau giữa các nhóm âm nhạc như thế nào? |
| **25** | Hierarchical | **Hierarchical Clustering trên UMAP** *(Scatter 2D)* | **X, Y:** `umap1`, `umap2` (5.000 bài); **Màu:** 7 cụm Ward. | Hình dạng phân vùng trên UMAP rất tương đồng với K-Means. | Kết quả cắt 7 cụm từ cây phân cấp trông thế nào trên UMAP? |
| **26** | Hierarchical | **Bảng chéo: Hierarchical vs K-Means** *(Heatmap `Greens` 7×7)* | **X:** Cụm K-Means (0..6); **Y:** Cụm Hierarchical (0..6); **Số:** Số bài trùng. | Các ô xanh đậm tập trung vào 1 ô chính mỗi hàng (vd: H5→K0: 50/50; H6→K5: 297/332; H0→K6: 714/842) → chứng tỏ 2 thuật toán khác bản chất nhưng **đồng thuận mạnh** về cấu trúc cụm! | Phân cụm tìm được là cấu trúc thật hay chỉ là sản phẩm ngẫu nhiên của K-Means? |
| **27** | PCA vs UMAP | **PCA – tỷ lệ phương sai giải thích** *(Combo Bar + Line)* | **X:** `PC1..PC9`; **Cột:** Tỷ lệ từng PC; **Đường:** Tích lũy. | PC1=31,9%, PC2=16,0%, PC3=13,9% (tổng 3 PC = **61,8%**; 6 PC = **89,8%**). Giải thích vì sao PCA 2D mất hơn 52% thông tin. | Giữ lại bao nhiêu thành phần chính là đủ? |
| **28** | PCA vs UMAP | **PCA loadings** *(Heatmap 9×3, `RdBu_r` [-1, 1])* | **X:** `PC1, PC2, PC3`; **Y:** 9 đặc trưng; **Màu:** Hệ số tải. | Đọc ngay ý nghĩa 3 trục: PC1 = Cường độ (`loudness/energy` vs `acoustic`), PC2 = Vui/dễ nhảy (`danceability/valence`), PC3 = Live/Lời nói (`liveness/speechiness`). | 3 trục trừu tượng PC1, PC2, PC3 đại diện cho yếu tố âm nhạc nào? |
| **29** | PCA vs UMAP | **So sánh PCA 2D vs UMAP 2D** *(2 Scatter song song)* | **X, Y:** `pca1/2` (trái) vs `umap1/2` (phải); **Màu:** Tùy chọn (`track_genre` top 12, `mood`, `popularity`, `energy`, `acousticness`, `kmeans_name`). | Đặt cạnh nhau thấy ngay: PCA 2D trải đều như 1 đám mây liền khối (giữ khoảng cách toàn cục), còn UMAP 2D tách các thể loại/cụm thành từng vùng ranh giới sắc nét (giữ lân cận cục bộ). | Phép chiếu tuyến tính (PCA) và phi tuyến (UMAP) khác nhau thế nào? |
| **30** | So sánh | **So sánh 3 thuật toán trên cùng mẫu 5.000 bài** *(3 Scatter UMAP song song)* | **X, Y:** `umap1/2`; **Màu:** K-Means / DBSCAN / Hierarchical. | Nhìn trực diện: K-Means và Hierarchical chia mịn vùng nhạc đại chúng thành nhiều phân khúc (Pop vui, Rock bốc, Acoustic êm), còn DBSCAN gộp toàn bộ đám mây liên thông đó thành 1 cụm mật độ lớn (Cụm 0). | Điểm khác biệt trực quan giữa 3 họ thuật toán phân cụm là gì? |

*(Cộng thêm 3 bảng: Hồ sơ 7 cụm K-Means, Top 20 bài của cụm, Hồ sơ cụm DBSCAN, và Bảng so sánh 3 chỉ số Silhouette/DB/CH.)*

### 5.4. Trang 4: Dự đoán độ phổ biến & SHAP (`app.py` L461–593) — 7 Biểu đồ (Biểu đồ 31–37)

| # | Tab | Tên & Loại biểu đồ | Trục X / Y / Màu | Phép tính & Cách đọc / Kết quả thực tế | Trả lời câu hỏi gì? |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **31** | Hiệu năng | **Thực tế vs Dự đoán (RF & XGBoost)** *(2 Scatter + đường $y=x$ đỏ, mẫu 5.000 test)* | **X:** `y_true` (0–100); **Y:** `rf_pred` / `xgb_pred`. | Đám mây bám theo đường chéo $y=x$ ở khoảng 15–70, nhưng có **1 cột dọc rất rõ tại $x = 0$** (bài thực tế = 0 nhưng bị dự đoán từ 0–60) và xu hướng **dự đoán thấp hơn thực tế** ở vùng siêu hit $x > 80$ (hiện tượng hồi quy về trung bình). | Mô hình dự đoán tốt ở khoảng nào và sai nhiều nhất ở đâu? |
| **32** | Hiệu năng | **Feature importance (impurity/gain)** *(Grouped Horizontal Bar)* | **X:** Độ quan trọng (tổng = 1); **Y:** 15 đặc trưng; **Màu:** `random_forest` vs `xgboost`. | `genre_popularity_te` dài vượt trội (**0,465** ở RF và **0,403** ở XGBoost). Đặc biệt, ở XGBoost `explicit` đứng thứ 2 (**0,088** theo gain) trong khi ở RF chỉ 0,006 — cho thấy sự khác biệt giữa chỉ số Gain và Impurity! | Đặc trưng nào đóng góp nhiều nhất vào việc tách nhánh cây quyết định? |
| **33** | Giải thích SHAP | **Mức ảnh hưởng trung bình \|SHAP\|** *(Horizontal Bar)* | **X:** $\text{mean}|\phi_j|$ (đơn vị: điểm popularity); **Y:** 15 đặc trưng. | `genre_popularity_te` đạt **8,63 điểm** — tức trung bình riêng thể loại đã kéo điểm bài hát lệch $\pm 8,6$ điểm khỏi mức nền 33,15! Các biến âm thanh chỉ ~0,4–0,95 điểm. | Trung bình mỗi đặc trưng làm thay đổi điểm dự đoán bao nhiêu điểm? |
| **34** | Giải thích SHAP | **SHAP summary (Beeswarm)** *(Matplotlib SHAP Beeswarm, 2.000 mẫu XGB / 500 RF)* | **X:** Giá trị SHAP (âm = kéo xuống, dương = đẩy lên); **Y:** 15 đặc trưng; **Màu chấm:** Giá trị biến (Đỏ = cao, Xanh = thấp). | **Biểu đồ giải thích sâu nhất toàn dự án!** Thấy rõ `genre_popularity_te` đỏ nằm hết bên phải (+20 đến +30), xanh nằm bên trái (-25); `instrumentalness` cao (đỏ) kéo mạnh sang trái (giảm popularity); `explicit` cao (đỏ) đẩy sang phải. | Đặc trưng tăng lên thì đẩy độ phổ biến LÊN hay XUỐNG? |
| **35** | Giải thích SHAP | **Biểu đồ phụ thuộc SHAP** *(Dependence Scatter tương tác)* | **X:** Giá trị 1 đặc trưng chọn (mặc định `genre_popularity_te`); **Y:** `SHAP(feat)`; **Màu:** Biến tương tác chọn (mặc định `energy`). | Quan sát được **hình dạng phi tuyến** và **tương tác giữa 2 biến** (vd: chọn `energy` hoặc `duration_min` sẽ thấy điểm tối ưu nằm ở khoảng giữa, quá dài hay quá ngắn đều giảm điểm). | Mối quan hệ giữa giá trị 1 đặc trưng và tác động SHAP có tuyến tính không? |
| **36** | Giải thích SHAP | **Giải thích một bài hát** *(SHAP Waterfall Plot)* | Bắt đầu từ đáy $E[f(x)] = 33,15$, từng thanh đỏ (+)/xanh (-) cộng dồn lên đỉnh $f(x)$. | Ví dụ bài đầu tiên (*Her Gash I Did Slash* – Gorerotted, `grindcore`, thực tế = 13): từ gốc 33,15, riêng `genre_popularity_te` kéo xuống **-14,72**, `instrumentalness` **-1,13**, `energy` **-0,93** → dự đoán **14,43** (cực sát thực tế 13!). | Cụ thể TẠI SAO mô hình dự đoán bài hát này đạt số điểm đó? |
| **37** | What-if | **SHAP Waterfall thời gian thực** *(Waterfall Plot động cho XGBoost)* | Giống biểu đồ 36 nhưng tính ngay khi người dùng kéo 15 thanh trượt/chọn thể loại. | Cho phép kiểm chứng nhân quả mô hình tức thì: đổi `pop` → `k-pop` thấy ngay thanh đỏ `genre_popularity_te` phình to đẩy dự đoán từ **50,1** lên **63,4**. | Nếu thay đổi cấu hình âm thanh/thể loại, mô hình phản ứng ra sao? |

### 5.5. Trang 5 (Tra cứu & gợi ý) & Trang 6 (Spotify Web API) — Biểu đồ 38 & 39
- **Biểu đồ 38 — Radar `Hồ sơ âm thanh`** (`app.py` L619–624): Polar chart 7 trục `RADAR_FEATS` cho đúng 1 bài hát đang tra cứu, đặt cạnh trình phát Spotify Embed và bảng `10 bài hát tương đồng nhất` (kèm cột `distance`). Giúp đối chiếu trực giác tai nghe với số liệu âm học.
- **Biểu đồ 39 — Scatter `Popularity: bộ dữ liệu vs hiện tại trên Spotify`** (`app.py` L735–738, Trang 6 Tab 2, kích hoạt khi có API key): **X:** `popularity_dataset`; **Y:** `popularity_api` (trên mẫu 20–500 bài ngẫu nhiên). Kiểm chứng tính chính thống và mức độ "trôi theo thời gian" (concept drift) của độ phổ biến giữa thời điểm thu thập dataset và hiện tại.

### 5.6. Đánh giá tổng thể chất lượng trực quan hóa
- **Biểu đồ quan trọng nhất (Top 5 "xương sống" của đồ án):**
  1. **Ma trận tương quan Heatmap (Biểu đồ 2):** Khẳng định cấu trúc âm học và chứng minh tương quan tuyến tính với popularity gần như bằng 0.
  2. **Heatmap Tâm cụm z-score (Biểu đồ 19):** Giải mã trọn vẹn bản chất 7 cụm K-Means chỉ trong 1 ánh nhìn.
  3. **UMAP 2D so sánh với PCA 2D (Biểu đồ 18 & 29):** Chứng minh hiệu quả trực quan vượt trội của giảm chiều phi tuyến.
  4. **Scatter Thực tế vs Dự đoán (Biểu đồ 31):** Lộ rõ cả năng lực lẫn điểm yếu lớn nhất của mô hình (cột dọc `popularity == 0`).
  5. **SHAP Beeswarm & Waterfall (Biểu đồ 34 & 36):** Trả lời câu hỏi "Yếu tố nào quyết định độ phổ biến và tác động theo chiều nào?".
- **Biểu đồ giá trị phân tích cao:** Bubble chart Valence–Energy theo thể loại (Biểu đồ 5), Elbow & Silhouette (16–17), Bảng chéo Hierarchical vs K-Means (26), PCA Loadings (28), SHAP Dependence (35).
- **Biểu đồ thiên về minh họa/bổ trợ:** Donut cảm xúc (Biểu đồ 8), Radar 7 cụm chồng lên nhau (Biểu đồ 20 — 7 đa giác chồng lên nhau khá rối mắt!), Bar phân bố `popularity_level` (Biểu đồ 14).
- **Đề xuất cải thiện trực quan hóa (nếu nâng cấp):**
  - Biểu đồ 20 (Radar 7 cụm) hơi rối khi vẽ 7 đa giác chồng đè → Heatmap z-score (Biểu đồ 19) hoặc Small Multiples (7 radar nhỏ xếp lưới) dễ đọc hơn nhiều.
  - Biểu đồ 5 (Bubble 113 thể loại có nhãn text cho tất cả 113 điểm) dễ bị chồng chữ ở vùng trung tâm → chỉ nên gắn nhãn cho Top/Extreme genres, còn lại xem qua hover tooltip.
  - Biểu đồ 14 (`popularity_level` dùng `value_counts()` không reindex thứ tự) có thể sắp cột theo số lượng thay vì đúng thứ tự bậc `Rất thấp → Rất cao` → nên `reindex` giống như đã làm rất chuẩn ở `tempo_category` (Biểu đồ 11).

---

## PHẦN 6. PHÂN TÍCH DEMO THEO GÓC ĐỘ DỮ LIỆU & HƯỚNG DẪN THAO TÁC TỪNG BƯỚC

### 6.1. Phạm vi tác động của Bộ lọc Sidebar (Chi tiết cực quan trọng cần biết!)
Qua đọc trực tiếp [app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L140-L150), thanh bên trái có 2 bộ lọc toàn cục: **`Thể loại`** (multiselect) và **`Độ phổ biến`** (slider 0–100), tạo ra biến `fdf`. Tuy nhiên:
- **Chịu tác động của bộ lọc Sidebar (`fdf`):** Toàn bộ **Trang 1 (Tổng quan)** và **hầu hết Trang 2 (EDA)** (Tab 1, 2 phần trên, Tab 3, Tab 4).
- **KHÔNG chịu tác động của bộ lọc Sidebar (dùng `df` hoặc artifacts tính sẵn):**
  - 2 biểu đồ cuối của Tab 2 EDA ("So sánh hồ sơ âm thanh" Radar & Boxplot — dùng `df`).
  - Toàn bộ **Trang 3 (Phân cụm)**, **Trang 4 (Dự đoán & SHAP)**, **Trang 5 (Tra cứu & gợi ý)** và **Trang 6 (Spotify Web API)** (vì mô hình phân cụm và ML đã được huấn luyện cố định trên toàn tập 89.566 bài).
- *Lưu ý môi trường thực tế:* Hiện tại trên máy của bạn, các thư viện chạy Trang 1–5 (`streamlit`, `plotly`, `shap`, `umap`, `xgboost`, `pyarrow`, `matplotlib`, `scipy`) đều đã cài đặt đầy đủ (**OK**). Riêng `spotipy` và `python-dotenv` (dùng khi bấm kết nối ở Trang 6) đang **chưa cài**, nên Trang 6 hiện chỉ xem được form xác thực nếu chưa cài thêm `pip install spotipy python-dotenv` và chưa có Client ID/Secret.

> **Lệnh khởi động demo:** Mở terminal tại `C:\Phan_Tich\PTTQHDL-Spotify` và chạy `streamlit run app.py` (giao diện có theme sáng `#F8FAFC` kết hợp màu xanh dương đậm `#1E40AF` theo [ui/theme.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/ui/theme.py), bảng màu an toàn cho người mù màu).

---

### 6.2. Kịch bản & Hướng dẫn thao tác Demo chi tiết từng bước

Trình tự demo chuẩn 10–12 phút: **Mở demo → Tổng quan dữ liệu → EDA & lọc động → Phân cụm & giảm chiều → Dự đoán & giải thích SHAP / What-if → Tra cứu & Gợi ý → API kiểm chứng → Tổng kết.**

#### BƯỚC 1: Giới thiệu quy mô dữ liệu và lọc thử
1. **Vị trí:** Mở ứng dụng → mặc định vào trang **`Tổng quan`** (thanh điều hướng bên trái).
2. **Thao tác:** Quan sát 5 thẻ KPI trên cùng, mở rộng mục `Nguồn dữ liệu chính thống`, cuộn xuống xem `Mẫu dữ liệu` và `Thống kê mô tả`. Sau đó ở thanh bên trái mục **`Bộ lọc dữ liệu`**, kéo thanh trượt **`Độ phổ biến`** từ `(0, 100)` thành **`(60, 100)`** (nhóm bài phổ biến cao).
3. **Dữ liệu:** Tác động trực tiếp lên `tracks_clean.parquet` (89.566 dòng) tạo thành `fdf`.
4. **Xử lý:** Lọc `popularity.between(60, 100)` và tính lại tức thời 5 KPI + bảng `describe()`.
5. **Kết quả:** Dòng chữ dưới thanh trượt đổi từ `89,566 / 89,566` xuống còn khoảng **9.000+ bài hát** (chỉ ~10% kho nhạc!); KPI `Popularity TB` nhảy từ `33.2` lên ~`69`, `Thể loại` và `Nghệ sĩ` thu hẹp tương ứng. (Xong bước này, nhớ **kéo trả slider về `(0, 100)`** để tiếp tục phân tích toàn tập!).
6. **Giải thích với giảng viên:** *"Đây là bức tranh tổng thể 89.566 bài hát duy nhất đã làm sạch từ 114.000 dòng gốc Spotify Tracks Dataset. Khi em lọc độ phổ biến từ 60 trở lên, chỉ khoảng 10% bài hát đạt ngưỡng này — cho thấy thị trường âm nhạc phân hóa rất mạnh theo quy luật số ít bài Hit."*

#### BƯỚC 2: Khám phá phân phối và tương quan (EDA – Tab 1)
1. **Vị trí:** Thanh bên trái chọn **`Khám phá dữ liệu`** → đang ở tab **`Phân phối & tương quan`**.
2. **Thao tác:**
   - Tại ô **`Đặc trưng`** (bên trái): xem mặc định `Danceability (dễ nhảy)`, sau đó đổi sang **`Popularity`** và **`Instrumentalness (không lời)`**.
   - Quan sát **`Ma trận tương quan`** (bên phải).
   - Cuộn xuống mục **`Quan hệ giữa hai đặc trưng`**: đổi **`Trục X`** thành `Energy (năng lượng)`, **`Trục Y`** thành `Loudness (dB)`, **`Màu theo`** để `mood`.
3. **Dữ liệu:** `fdf` (89.566 bài cho Histogram & Heatmap; lấy mẫu 8.000 bài cho Scatter).
4. **Xử lý:** Tính Histogram 60 bin + Boxplot, ma trận Pearson $r$ 11×11 và vẽ Scatter tương tác.
5. **Kết quả:** Ở Histogram `Popularity`, thấy cột cao đột biến tại 0 (9.432 bài = 10,53%). Ở Heatmap, thấy `energy–loudness` = `+0.76` (đỏ đậm), `energy–acousticness` = `-0.74` (xanh đậm), còn hàng `popularity` gần bằng 0. Ở Scatter `Energy vs Loudness`, đám mây dốc lên theo đường chéo rất rõ.
6. **Giải thích với giảng viên:** *"Phân phối các đặc trưng âm thanh rất khác nhau — `danceability` gần chuẩn nhưng `instrumentalness` lệch cực mạnh và `popularity` có hơn 10% giá trị bằng 0. Ma trận tương quan chỉ ra 2 phát hiện quan trọng: các đặc trưng âm học liên hệ rất chặt với nhau (`energy–loudness` +0,76), nhưng tương quan tuyến tính với `popularity` gần như bằng 0 (cao nhất chỉ -0,13). Điều này khẳng định không thể dùng mô hình tuyến tính đơn giản để dự đoán độ phổ biến."*

#### BƯỚC 3: So sánh thể loại & cảm xúc (EDA – Tab 2, 3, 4)
1. **Vị trí:** Trong trang **`Khám phá dữ liệu`**, lần lượt bấm 3 tab **`Thể loại`**, **`Cảm xúc & tempo`**, **`Nghệ sĩ & độ phổ biến`**.
2. **Thao tác:**
   - Tab **`Thể loại`**: kéo slider **`Số thể loại hiển thị`** về `15` để cột rõ hơn; rê chuột lên `Bản đồ thể loại theo Valence – Energy`; xuống phần **`So sánh hồ sơ âm thanh`** giữ 4 thể loại mặc định (`pop`, `rock`, `classical`, `hip-hop`) và chọn `acousticness` ở dropdown Boxplot bên dưới.
   - Tab **`Cảm xúc & tempo`**: xem Donut cảm xúc, Boxplot Popularity theo cảm xúc, Bản đồ cảm xúc (có 2 đường ngưỡng 0,5) và 2 biểu đồ cột Tempo, Tông/Điệu thức.
   - Tab **`Nghệ sĩ & độ phổ biến`**: xem Top 20 nghệ sĩ (chú ý Bad Bunny có 42 bài mà TB >80), Boxplot Explicit (1) vs Clean (0) và bảng Top 50 bài.
3. **Dữ liệu & Xử lý:** `groupby` tính trung bình, số lượng và tứ phân vị theo từng phân nhóm.
4. **Kết quả & Giải thích với giảng viên:** *"Sự chênh lệch giữa các thể loại cực kỳ lớn: `k-pop` (59,4) và `pop-film` (59,1) cao gấp gần 5 lần `classical` (13,4) và hơn 20 lần `iranian` (2,2). Trên Radar, mỗi dòng nhạc mang một dấu ấn hình học khác hẳn nhau. Về cảm xúc, hơn 70% kho nhạc nằm ở nửa năng lượng cao (Vui tươi/Hưng phấn 37% và Căng thẳng/Mạnh mẽ 34%), còn bài có nhãn explicit có trung vị phổ biến cao hơn bài sạch 4 điểm."*

#### BƯỚC 4: Phân cụm K-Means, DBSCAN, Hierarchical & PCA vs UMAP
1. **Vị trí:** Thanh bên trái chọn **`Phân cụm bài hát`**.
2. **Thao tác lần lượt 5 tab:**
   - Tab **`K-Means`**: Chỉ vào biểu đồ `Elbow` và `Silhouette` (đường đỏ tại `k = 7`); chuyển radio **`Không gian hiển thị`** từ `UMAP 2D` → `PCA 2D` → `PCA 3D` (xoay thử 3D bằng chuột); cuộn xuống chỉ vào **`Tâm cụm (z-score)`**; cuối cùng đổi dropdown **`Xem thành phần thể loại của cụm`** sang **`Cụm 0: cao lời nói, cao biểu diễn live`** rồi sang **`Cụm 4: thấp acoustic, cao năng lượng`**.
   - Tab **`DBSCAN`**: Chỉ vào 4 thẻ metric (`4 cụm`, `eps = 0.285`, `min_samples = 30`, `nhiễu = 0.9%`), đồ thị `k-distance` và scatter 4 đảo mật độ.
   - Tab **`Hierarchical`**: Kéo thử slider `Số nhánh hiển thị` sang `20` để Dendrogram thoáng hơn; chỉ vào **`Bảng chéo: Hierarchical vs K-Means`**.
   - Tab **`PCA vs UMAP`**: Chỉ vào biểu đồ tích lũy phương sai (3 PC = 61,8%, 6 PC = 89,8%), Heatmap `PCA loadings` và đổi **`Tô màu theo`** sang `acousticness` hoặc `kmeans_name` để so sánh PCA 2D với UMAP 2D.
   - Tab **`So sánh`**: Xem bảng chỉ số và 3 biểu đồ Scatter đặt cạnh nhau.
3. **Dữ liệu & Xử lý:** Đọc artifacts phân cụm đã tính trên 9 đặc trưng âm học chuẩn hóa (89.566 bài cho K-Means/PCA, 20.000 mẫu cho UMAP/DBSCAN, 5.000 mẫu cho Ward).
4. **Giải thích với giảng viên:** *"Nhóm không chọn số cụm cảm tính mà dựa trên đỉnh Silhouette tại $k=7$ (khi $k \ge 3$). Nhìn vào Heatmap z-score tâm cụm, 7 cụm tách ra 7 bản sắc âm nhạc rất rõ mà không cần dùng nhãn thể loại: Cụm 0 gần như thuần hài kịch/nói (`speechiness` z=+6,7, popularity thấp nhất 24,6), Cụm 4 là nhạc năng lượng cực cao (`heavy-metal`, `grunge`, popularity cao nhất 35,5), Cụm 2 là nhạc vui dễ nhảy lớn nhất (27.486 bài, pop TB 34,5). Bảng chéo Hierarchical vs K-Means có đường chéo đậm chứng minh cấu trúc cụm ổn định giữa các thuật toán khác nhau."*

#### BƯỚC 5: Đánh giá mô hình dự đoán, Giải thích SHAP & Thử What-if
1. **Vị trí:** Thanh bên trái chọn **`Dự đoán độ phổ biến`**.
2. **Thao tác lần lượt 3 tab:**
   - Tab **`Hiệu năng mô hình`**: Chỉ vào bảng so sánh Baseline ($R^2 = 0$, MAE = 17,21) với Random Forest ($R^2 = 0,470$, MAE = 10,38) và XGBoost ($R^2 = 0,468$, MAE = 10,33). Chỉ vào 2 biểu đồ `thực tế vs dự đoán` (đặc biệt chỉ ra cột dọc ở $x=0$) và biểu đồ `Feature importance`.
   - Tab **`Giải thích SHAP`**: Giữ radio `XGBoost`; so sánh biểu đồ cột `mean |SHAP|` và biểu đồ `Beeswarm`; xuống phần **`Biểu đồ phụ thuộc SHAP`** đổi **`Đặc trưng`** sang `instrumentalness` (màu theo `energy`); xuống phần **`Giải thích một bài hát`** chọn bài đầu tiên (*Her Gash I Did Slash* – `grindcore`, pop=13) xem biểu đồ Waterfall.
   - Tab **`Dự đoán thử (What-if)`**:
     - Ban đầu mặc định là `pop` → quan sát 2 metric bên phải: **XGBoost = 50.1**, **Random Forest = 50.2**.
     - **Thao tác thử 1:** Đổi dropdown **`Thể loại`** từ `pop` sang **`k-pop`** (giữ nguyên mọi thanh trượt âm thanh) → kết quả lập tức tăng lên **XGBoost = 63.4 / RF = 63.1** (+13 điểm!), biểu đồ Waterfall bên dưới hiện thanh đỏ `Độ phổ biến TB của thể loại` rất dài.
     - **Thao tác thử 2:** Đổi **`Thể loại`** sang **`classical`**, kéo `Acousticness` lên `0.90`, `Instrumentalness` lên `0.85`, `Energy` xuống `0.15`, `Loudness` xuống `-20` → dự đoán tụt mạnh xuống **XGBoost = 7.4 / RF = 10.5**!
     - Ấn nút **`Đặt lại giá trị mặc định`** để khôi phục.
3. **Giải thích với giảng viên:** *"Cả Random Forest và XGBoost đều giải thích được ~47% phương sai độ phổ biến và giảm sai số MAE từ 17,2 xuống ~10,3 điểm. Tuy nhiên SHAP tiết lộ một sự thật cực kỳ quan trọng: riêng yếu tố thể loại (`genre_popularity_te`) có mức ảnh hưởng trung bình 8,63 điểm — lớn gấp 9 lần bất kỳ đặc trưng âm thanh nào (`energy` chỉ 0,95 điểm). Qua phần What-if, thầy có thể thấy ngay chỉ cần đổi cùng một bản phối từ `pop` sang `k-pop`, dự đoán tăng hơn 13 điểm. 53% phương sai chưa giải thích được đến từ yếu tố ngoài âm thanh như danh tiếng nghệ sĩ, marketing và 10,5% bài có popularity bằng 0."*

#### BƯỚC 6: Tra cứu & Gợi ý bài hát tương đồng
1. **Vị trí:** Thanh bên trái chọn **`Tra cứu & gợi ý`**.
2. **Thao tác:** Ô tìm kiếm đang điền sẵn **`Shape of You`**, chọn **`Shape of You – Ed Sheeran`** (nếu muốn có thể gõ thử `Bad Bunny` hoặc `Billie Eilish`). Quan sát trình phát Spotify Embed, thông số tóm tắt, biểu đồ Radar và bảng `10 bài hát tương đồng nhất`.
3. **Dữ liệu & Xử lý:** Chuẩn hóa 9 đặc trưng âm học của toàn bộ 89.566 bài bằng `StandardScaler` đã lưu, chạy `NearestNeighbors` tìm 10 điểm có khoảng cách Euclidean nhỏ nhất.
4. **Kết quả & Giải thích với giảng viên:** *"Bài *Shape of You* có `popularity = 86`, thuộc Cụm 2 (cao tích cực, cao dễ nhảy), Radar phình mạnh về `danceability` và `valence`. Hệ thống tìm ra các bài gần nhất trong không gian 9D như *Brujeria* (`salsa`, `distance = 0,602`) và *Tene* (`dancehall`, `distance = 0,626`) — khác thể loại nhưng cực giống về nhịp phách (~95 BPM) và năng lượng vui tươi."*

#### BƯỚC 7: Giới thiệu trang Spotify Web API (Minh bạch về giới hạn)
1. **Vị trí:** Thanh bên trái chọn **`Spotify Web API`**.
2. **Thao tác:** Giới thiệu giao diện xác thực Client Credentials Flow và 2 tính năng thiết kế sẵn (`Tìm kiếm bài hát` trực tuyến và `Kiểm chứng bộ dữ liệu` bằng cách đối chiếu mẫu ngẫu nhiên 20–500 bài `track_id` với máy chủ Spotify). *(Lưu ý: Nếu chưa có Client ID/Secret hoặc chưa cài `spotipy`, nói rõ đây là mô-đun mở rộng để xác thực trực tuyến và nhắc lại hạn chế `/audio-features` sau 27/11/2024).*

---

## PHẦN 7. MỐI LIÊN HỆ GIỮA DỮ LIỆU – PHÂN TÍCH – TRỰC QUAN HÓA

Trong dự án thực tế, dữ liệu đi theo **kiến trúc 2 giai đoạn rõ ràng**: (1) **Pipeline xử lý ngoại tuyến (`run_pipeline.py`)** tính toán nặng và lưu xuống đĩa (`data/processed/` + `artifacts/`); (2) **Ứng dụng trực quan hóa tương tác (`app.py`)** đọc các kết quả đã lưu để hiển thị tức thì và tính động các thống kê/bộ lọc nhẹ.

```mermaid
flowchart TD
    A["1. Nguồn dữ liệu\nSpotify Web API -> Spotify Tracks Dataset\n(114.000 dòng x 21 cột, CSV)"] --> B["2. Đọc & Tiền xử lý (preprocessing.py)\nXóa Unnamed:0, 1 dòng null\nKhử 24.259 trùng track_id (giữ all_genres)\nLọc 174 bài lỗi vật lý (tempo, nhịp, <30s)\nTạo 9 cột phái sinh (mood, tempo_cat, pop_level...)"]
    B --> C["3. Tập dữ liệu sạch trung tâm\ntracks_clean.parquet\n(89.566 bài x 29 cột)"]

    C --> D1["4A. Luồng EDA trực tiếp (app.py)\nBộ lọc Sidebar (fdf)\nThống kê mô tả, Tương quan Pearson,\nGroupby Thể loại / Cảm xúc / Nghệ sĩ"]
    C --> D2["4B. Luồng Học không giám sát (clustering.py)\nStandardScaler (9 Audio Features)\nPCA (9D->3D) | K-Means (k=2..12 -> k=7)\nUMAP (20k mẫu) -> DBSCAN (eps=0.285)\nHierarchical Ward (5k mẫu)"]
    C --> D3["4C. Luồng Học có giám sát (modeling.py)\nSplit 80/20 (71.652 / 17.914)\nGenreTargetEncoder (fit trên train)\nRandom Forest (300 cây) & XGBoost (tuned)\nSHAP TreeExplainer (2.000 / 500 mẫu)"]
    C --> D4["4D. Luồng Gợi ý & Kiểm chứng\nk-NN Euclidean (9D chuẩn hóa)\nSpotify Web API (Client Credentials)"]

    D2 --> E2["Artifacts Phân cụm\nkmeans_full.parquet, sample_embeddings.parquet,\nkmeans_eval/profiles/centers_z, pca_*, metrics.json"]
    D3 --> E3["Artifacts Mô hình\nrf/xgb.joblib, test_predictions.parquet,\nfeature_importance.csv, shap_*.npy, metrics.json"]

    D1 --> F["5. Trực quan hóa tương tác (Streamlit + Plotly + Matplotlib)\n6 Trang · 39 Biểu đồ · 11 Bảng/KPI\nTổng quan | EDA | Phân cụm | Dự đoán & SHAP | Tra cứu | API"]
    E2 --> F
    E3 --> F
    D4 --> F

    F --> G["6. Diễn giải & Tri thức rút ra\n• 7 chân dung âm nhạc tự nhiên (Pop/Rock phổ biến nhất, Hài kịch/Không lời thấp nhất)\n• Đặc trưng âm thanh tương quan chặt với nhau nhưng tuyến tính rất yếu với Popularity\n• Thể loại chi phối 8,63 điểm SHAP (gấp 9x biến âm thanh), giải thích 47% Popularity"]
```

**Giải thích sự chuyển tiếp giữa các giai đoạn:**
1. **Nguồn dữ liệu → Tiền xử lý:** Đầu vào là `spotify_tracks.csv` (20,2 MB). Nếu không khử 24.259 dòng trùng `track_id`, giai đoạn phân tích (4B, 4C) sẽ bị sai lệch nặng do đếm trùng bài hát và rò rỉ train/test. Kết quả chuyển sang giai đoạn sau là file nhị phân `tracks_clean.parquet` (8,58 MB, đọc nhanh gấp ~10 lần CSV).
2. **Dữ liệu sạch → 3 nhánh Phân tích song song:**
   - *Nhánh EDA* dùng trực tiếp 29 cột của `tracks_clean.parquet` để tính thống kê mô tả, tương quan và so sánh nhóm theo thời gian thực khi người dùng kéo bộ lọc.
   - *Nhánh Phân cụm* chỉ lấy đúng **9 đặc trưng âm thanh liên tục**, chuẩn hóa Z-score, rồi xuất ra nhãn cụm, tọa độ PCA/UMAP và các bảng hồ sơ để `app.py` ghép lại theo `track_id`.
   - *Nhánh Dự đoán* chia 80/20 trước, chỉ tính `GenreTargetEncoder` trên 80% train để chống rò rỉ, huấn luyện RF & XGBoost, rồi chạy SHAP trên tập test và xuất ra file `.npy`/`.parquet`/`.joblib`.
3. **Tổng hợp kết quả → Trực quan hóa → Diễn giải:** `app.py` nạp dữ liệu qua `@st.cache_data` và `@st.cache_resource` nên không phải chạy lại 11 phút huấn luyện (94s clustering + 664s modeling trong `pipeline.log`). Mọi biểu đồ đều liên kết trực tiếp với câu hỏi nghiên cứu: từ nhìn thấy sự chênh lệch (EDA) → thấy cấu trúc ẩn (Phân cụm) → định lượng nguyên nhân (SHAP) → ứng dụng cụ thể (What-if & Recommender).

---

## PHẦN 8. ĐÁNH GIÁ CHUYÊN MÔN DỰ ÁN (GÓC ĐỘ GIẢNG VIÊN)

### 8.1. Những điểm mạnh nổi bật (Đánh giá cao)
1. **Tính toàn vẹn và chiều sâu học thuật cao:** Hiếm có đồ án môn học nào làm trọn vẹn cả 3 thuật toán phân cụm + 2 kỹ thuật giảm chiều (PCA & UMAP) + 2 mô hình hồi quy có tinh chỉnh tham số + giải thích SHAP đầy đủ cả 4 cấp độ (Bar, Beeswarm, Dependence, Waterfall) + What-if tương tác.
2. **Kỷ luật khoa học dữ liệu rất tốt:**
   - Khử trùng lặp `track_id` trước khi chia train/test (tránh leakage nghiêm trọng).
   - Lưu lại toàn bộ đa nhãn thể loại vào `all_genres` trước khi xóa dòng trùng.
   - Fit `GenreTargetEncoder` (có smoothing $m=20$) **chỉ trên tập train**, tránh rò rỉ biến mục tiêu từ tập test.
   - Đánh giá mô hình luôn so với **Baseline trung bình** ($R^2 = 0$, MAE = 17,21) và dùng nhiều độ đo đồng thời (Silhouette + DB + CH; $R^2$ + RMSE + MAE).
   - Chọn tham số tự động có căn cứ toán học (Silhouette $k \ge 3$ cho K-Means; Kneedle k-distance cho `eps` của DBSCAN; 3-fold `RandomizedSearchCV` cho XGBoost).
   - Đặt tên cụm tự động dựa trên z-score tâm cụm, tránh gán nhãn cảm tính.
3. **Chất lượng trực quan hóa xuất sắc:** Giao diện sạch sẽ, dùng bảng màu an toàn cho người mù màu (`ui/theme.py`), chọn đúng loại biểu đồ cho từng mục đích (Boxplot đi kèm Histogram, Heatmap z-score giải thích cụm, Đường $y=x$ trên scatter dự đoán, Crosstab kiểm chứng đồng thuận phân cụm).

### 8.2. Những hạn chế, lỗi nhỏ & điểm cần lưu ý (Bằng chứng khách quan từ code & dữ liệu)
1. **Thiên lệch do thứ tự bảng chữ cái khi khử trùng lặp (`preprocessing.py` L53):** Dùng `drop_duplicates("track_id", keep="first")` trên file gốc đang xếp theo A→Z làm **biến mất hoàn toàn thể loại `songwriter`** (114 → 113 thể loại) và làm `reggaeton` chỉ còn 74 bài, `indie` 134 bài, trong khi `acoustic` còn đủ 1.000 bài. Điều này ảnh hưởng trực tiếp tới thống kê thể loại và `genre_popularity_te`!
2. **Dữ liệu tĩnh không có biến thời gian và yếu tố ngoài âm thanh:** Dataset thiếu `release_date`, số lượng follower của nghệ sĩ, độ viral mạng xã hội. Do đó chỉ giải thích được ~47% phương sai `popularity` (nhiều bài hát cùng chất âm nhưng khác nghệ sĩ sẽ có độ phổ biến chênh nhau 60–70 điểm).
3. **Nhóm `popularity == 0` chiếm tới 10,53% (9.432 bài):** Gây ra cột sai số dọc lớn ở $x=0$ trên biểu đồ dự đoán (MAE = 17,53 trên nhóm này so với 9,50 trên nhóm > 0). Không có phân tích hay xử lý riêng cho nhóm bài điểm 0 (nhiều bài thực tế là bản phát hành cũ/trùng phiên bản bị Spotify đặt về 0).
4. **Target Encoding trên tập train không dùng Out-of-Fold (OOF):** Dù không rò rỉ sang test, nhưng fit và transform trên cùng tập train có thể tạo một chút thiên lệch nhẹ cho cây ưu tiên biến `genre_popularity_te`.
5. **Sai lệch nhỏ giữa chú thích giao diện và code (`app.py` L447 vs `clustering.py` L143):**
   - Giao diện Trang 3 Tab "So sánh" ghi: *"(DBSCAN tính trong không gian UMAP và loại điểm nhiễu)"*.
   - Thực tế code [clustering.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/src/clustering.py#L143) gọi `_scores(Xs, db_labels)` — tức là **chấm điểm trong không gian 9D chuẩn hóa `Xs`**, giống hệt K-Means và Hierarchical (chỉ có thuật toán DBSCAN chạy trên UMAP-2D). Thực chất cách code làm lại **công bằng hơn** để so sánh!
6. **Phạm vi bộ lọc Sidebar chưa nhất quán hoàn toàn ở Tab 2 EDA:** Biểu đồ Radar và Boxplot theo thể loại ([app.py](file:///C:/Phan_Tich/PTTQHDL-Spotify/app.py#L242-L250)) lấy dữ liệu từ `df` thay vì `fdf`, nên kéo thanh trượt Độ phổ biến ở sidebar không ảnh hưởng 2 biểu đồ này. Ngoài ra, ở Biểu đồ 14 (`popularity_level`), thứ tự cột không được sắp theo bậc tăng dần (`Rất thấp → Rất cao`).
7. **Một số kết luận cần diễn giải thận trọng:**
   - Explicit có popularity TB cao hơn (36,9 vs 32,9) **không có nghĩa là thêm từ ngữ nhạy cảm sẽ giúp bài hát nổi tiếng hơn** — đó là tương quan do nhiễu thể loại (confounding variable: Hip-Hop/Pop hiện đại vừa phổ biến vừa hay gắn explicit).
   - Silhouette của K-Means = 0,195 là thấp theo chuẩn phân cụm rời rạc, nhưng **phù hợp với bản chất liên tục của âm nhạc** — không nên khẳng định các cụm tách biệt hoàn toàn mà nên diễn giải là các "vùng tập trung phong cách" (soft personas).

### 8.3. Đề xuất cải thiện
1. **Cải thiện khử trùng lặp:** Chọn thể loại đại diện theo độ phổ biến cao nhất hoặc dùng Multi-label Target Encoding trên `all_genres` thay vì giữ `track_genre` đầu tiên theo bảng chữ cái.
2. **Nâng cấp mô hình dự đoán:** Bổ sung biến cấp nghệ sĩ (số bài của nghệ sĩ, hoặc lấy `artist_followers` qua Spotify API), áp dụng 5-fold OOF Target Encoding, và thử mô hình 2 tầng (phân loại `popularity > 0` trước, rồi hồi quy trên nhóm `> 0`).
3. **Tối ưu giao diện:** Sửa chú thích DBSCAN cho đúng với code, reindex thứ tự 5 cột `popularity_level`, thay Radar 7 cụm chồng đè bằng lưới Small Multiples.

---

## PHẦN 9. BỘ CÂU HỎI VÀ KIẾN THỨC CHUẨN BỊ BẢO VỆ

### Nhóm 1: Dữ liệu
1. **Dataset lấy từ đâu? Có đáng tin không?**
   - *Trả lời mẫu:* Dữ liệu là bộ *Spotify Tracks Dataset* (114.000 dòng, 114 thể loại, giấy phép BSD trên Kaggle/Hugging Face), được thu thập trực tiếp bằng Spotify Web API chính thức (endpoint `/tracks` và `/audio-features`). Mỗi bài đều có mã `track_id` chuẩn 22 ký tự của Spotify, có thể đối chiếu kiểm chứng trực tiếp bằng Trang 6 của hệ thống.
   - *Bản chất:* Nhấn mạnh nguồn gốc là Spotify Web API và giải thích được lý do dùng bộ dữ liệu tĩnh (từ 27/11/2024 Spotify ngừng cấp `/audio-features` cho ứng dụng mới).
2. **Tại sao chọn dataset này? Có bao nhiêu bản ghi và thuộc tính?**
   - *Trả lời mẫu:* Chọn vì quy mô lớn, đa dạng (114 thể loại), giàu thuộc tính định lượng chuẩn hóa phù hợp cho cả học không giám sát (phân cụm) và có giám sát (hồi quy). Bản gốc có 114.000 dòng × 21 cột; sau làm sạch còn **89.566 bài hát duy nhất × 29 cột** (20 gốc + 9 cột phái sinh).
3. **Ý nghĩa của `valence`, `energy`, `acousticness`, `speechiness`, `instrumentalness`?**
   - *Trả lời mẫu:* `valence` (0–1) là sắc thái cảm xúc tích cực/vui tươi; `energy` (0–1) là cường độ sôi động; `acousticness` (0–1) là mức độ dùng nhạc cụ mộc; `speechiness` (0–1) là tỷ lệ lời nói (>0,66 là hài kịch/podcast, 0,33–0,66 là rap); `instrumentalness` (0–1) là xác suất nhạc không có giọng hát.
4. **Dữ liệu có vấn đề gì lớn nhất?**
   - *Trả lời mẫu:* Có 3 vấn đề thực tế: (1) **Trùng lặp `track_id`** rất nhiều (24.259 dòng = 21,3%) do 1 bài thuộc nhiều thể loại; (2) **10,53% bài có `popularity == 0`** gây nhiễu khi dự đoán; (3) **Lệch phân bố mạnh** ở `duration_min` (max 87 phút), `speechiness`, `instrumentalness` và **174 bản ghi lỗi** (`tempo=0`, `time_signature=0`, `<30s`).

### Nhóm 2: Tiền xử lý
5. **Tại sao phải khử trùng `track_id`? Nếu không làm thì hậu quả là gì?**
   - *Trả lời mẫu:* Nếu không khử 24.259 dòng trùng: (1) Thống kê EDA bị đếm gấp 2–9 lần cho các bài đa thể loại; (2) Tâm cụm K-Means bị kéo lệch về phía các bài lặp nhiều lần; (3) Nghiêm trọng nhất là **rò rỉ dữ liệu (data leakage)**: cùng một bài hát có thể vừa nằm ở tập Train vừa nằm ở tập Test khiến điểm $R^2$ tăng ảo!
   - *Bản chất:* Khi khử trùng, dự án vẫn bảo toàn thông tin đa thể loại bằng cách gộp vào cột `all_genres` và `n_genres`.
6. **Xử lý dữ liệu thiếu như thế nào? Có làm thay đổi dữ liệu gốc không?**
   - *Trả lời mẫu:* Kiểm tra thực tế chỉ có đúng 1 dòng duy nhất bị thiếu (3 ô null ở `artists`, `album_name`, `track_name`, thuộc `k-pop`), tỷ lệ 0,00088%, nên xóa dòng này là an toàn tuyệt đối. Quy trình **không bao giờ ghi đè dữ liệu gốc** (`data/raw/spotify_tracks.csv` giữ nguyên 100%), kết quả sạch được lưu riêng sang `data/processed/tracks_clean.parquet`.
7. **Tại sao phân cụm phải dùng `StandardScaler`, còn Random Forest/XGBoost lại không cần chuẩn hóa?**
   - *Trả lời mẫu:* K-Means, PCA, UMAP, Ward và k-NN đều dựa trên **khoảng cách Euclidean / phương sai** — không chuẩn hóa thì `tempo` (30–243) sẽ lấn át hoàn toàn `danceability` (0–1). Ngược lại, Random Forest và XGBoost là mô hình **cây quyết định** cắt theo ngưỡng từng biến đơn lẻ (`tempo <= 125`), nên bất biến với phép co giãn đơn điệu, giữ nguyên thang đo gốc còn giúp đọc biểu đồ SHAP Dependence dễ hiểu trực tiếp theo đơn vị thật (BPM, dB, phút).

### Nhóm 3: Phân tích & Mô hình
8. **Tại sao chọn $k=7$ cho K-Means trong khi $k=2$ có Silhouette cao hơn (0,257 vs 0,196)?**
   - *Trả lời mẫu:* Ở $k=2$, dữ liệu chỉ bị chẻ làm 2 khối quá thô (nhạc mộc/không lời vs nhạc hiện đại), mất hết sắc thái chi tiết như Hài kịch, Live hay Rock. Do đó dự án đặt ràng buộc $k \ge 3$ để có độ phân giải âm học hữu ích, và trong khoảng $k=3..12$, **$k=7$ đạt đỉnh Silhouette (0,196)** đồng thời khớp vùng khuỷu mềm trên đồ thị Elbow.
9. **Silhouette = 0,195 có phải phân cụm kém không?**
   - *Trả lời mẫu:* Nếu so với dữ liệu phân tách rời rạc thì 0,195 là thấp, nhưng với **dữ liệu âm nhạc thì hoàn toàn hợp lý**: âm nhạc là một không gian liên tục (một bài Pop-Rock hay Acoustic-Pop nằm ở vùng chuyển tiếp giữa các phong cách). Bằng chứng là bảng tâm cụm z-score và bảng chéo với Hierarchical đều cho thấy 7 cụm mang đặc trưng âm nhạc cực kỳ nhất quán và có ý nghĩa thực tế.
10. **Tại sao dùng Target Encoding có làm trơn (`smoothing=20`) cho `track_genre` mà không dùng One-Hot Encoding?**
    - *Trả lời mẫu:* `track_genre` có 113 nhãn; One-Hot sẽ sinh thêm 113 cột nhị phân thưa làm chậm và giảm hiệu quả tách nhánh của cây. Target Encoding nén vào 1 cột số duy nhất. Tham số `smoothing=20` kéo trung bình của các thể loại ít mẫu (như `reggaeton` 74 bài) về gần trung bình toàn cục để giảm phương sai, và quan trọng nhất là **chỉ `fit` trên tập Train** để tránh data leakage.
11. **Tại sao $R^2$ chỉ đạt ~0,47? Mô hình có thất bại không?**
    - *Trả lời mẫu:* Không hề thất bại — so với Baseline ($R^2 = 0$, MAE = 17,21), mô hình cải thiện rất mạnh (MAE giảm còn 10,33). Việc $R^2$ dừng ở 0,47 chính là một **phát hiện khoa học trung thực**: âm thanh và thể loại chỉ quyết định khoảng một nửa độ phổ biến; nửa còn lại phụ thuộc vào yếu tố xã hội/thương mại ngoài dataset (tên tuổi nghệ sĩ, truyền thông, TikTok, danh sách phát biên tập).
12. **Tại sao cần dùng SHAP khi đã có Feature Importance của Random Forest và XGBoost?**
    - *Trả lời mẫu:* Feature Importance mặc định (impurity/gain) chỉ cho biết biến nào quan trọng nhưng **không cho biết chiều hướng tác động** (tăng hay giảm `popularity`), dễ thiên vị giữa biến liên tục và biến rời rạc (bằng chứng: `explicit` đứng thứ 2 ở XGBoost gain nhưng áp chót ở RF impurity), và không giải thích được từng bài hát cụ thể. SHAP giải quyết cả 3 nhược điểm: có đơn vị trực tiếp bằng điểm `popularity`, thể hiện rõ chiều âm/dương (Beeswarm) và giải thích từng bài hát riêng lẻ (Waterfall).

### Nhóm 4: Trực quan hóa
13. **Histogram khác Bar Chart (Biểu đồ cột) như thế nào?**
    - *Trả lời mẫu:* **Histogram** dùng cho **biến định lượng liên tục** (như `danceability`, `tempo`), các cột dính liền nhau thể hiện mật độ phân bố theo khoảng chia (`bins`). **Bar Chart** dùng cho **biến phân loại rời rạc** (như `track_genre`, `tempo_category`), giữa các cột có khe hở và có thể sắp xếp lại theo thứ hạng.
14. **Correlation có đồng nghĩa với Causation (Nhân quả) không? Cho ví dụ ngay trong dự án!**
    - *Trả lời mẫu:* **Tuyệt đối không!** Ví dụ ngay trong dự án: Boxplot ở Tab 4 EDA cho thấy bài `explicit = 1` có độ phổ biến cao hơn bài `explicit = 0` (+4 điểm). Nhưng điều đó **không chứng minh** cứ chèn từ ngữ nhạy cảm vào bài hát là sẽ nổi tiếng hơn! Nguyên nhân thực sự là biến nhiễu thể loại (Hip-Hop, Rap, Latin, Pop hiện đại vừa phổ biến cao vừa thường có explicit), còn nhạc Cổ điển/Nhạc ngủ ít phổ biến và không bao giờ có explicit.
15. **Tại sao cần vẽ cả PCA 2D lẫn UMAP 2D? Chúng khác gì nhau?**
    - *Trả lời mẫu:* PCA là phép chiếu tuyến tính bảo toàn **phương sai toàn cục**, nhưng 2 trục đầu chỉ giữ 47,9% phương sai nên các cụm bị nén chồng lên nhau. UMAP là phép chiếu phi tuyến bảo toàn **cấu trúc lân cận cục bộ** nên tách các cụm/thể loại thành các đảo sắc nét dễ quan sát; tuy nhiên khoảng cách giữa các đảo xa nhau trên UMAP không mang ý nghĩa tuyệt đối như PCA.
16. **Nếu kéo bộ lọc `Độ phổ biến` ở Sidebar, những biểu đồ nào thay đổi và biểu đồ nào không?**
    - *Trả lời mẫu:* Toàn bộ KPI/bảng ở Trang 1 và hầu hết biểu đồ EDA ở Trang 2 thay đổi ngay lập tức theo tập con `fdf`. Riêng Trang 3 (Phân cụm), Trang 4 (Dự đoán & SHAP) và Trang 5 (Gợi ý) giữ cố định theo toàn bộ 89.566 bài vì mô hình học máy đã được huấn luyện ngoại tuyến trên toàn tập dữ liệu.

### Nhóm 5: Phản biện & Mở rộng
17. **Nếu thay bộ dữ liệu này bằng dữ liệu Spotify năm 2026 thì điều gì thay đổi?**
    - *Trả lời mẫu:* Cấu trúc tương quan vật lý âm học (`energy–loudness`, `energy–acousticness`) và các cụm âm thanh cơ bản sẽ rất bền vững vì đó là đặc tính vật lý của âm nhạc. Tuy nhiên, thứ hạng độ phổ biến theo thể loại (`genre_popularity_te`) và trọng số mô hình dự đoán sẽ thay đổi theo thị hiếu từng năm (concept drift) — chính vì thế Trang 6 có tính năng kiểm chứng tương quan `popularity` dataset vs hiện tại!
18. **Nếu dữ liệu bị thiếu nhiều (ví dụ 20% thiếu `tempo` hoặc `loudness`) thì xử lý thế nào?**
    - *Trả lời mẫu:* Không thể dùng `dropna()` nữa vì sẽ mất quá nhiều dữ liệu. Khi đó cần điền khuyết (imputation): dùng **trung vị theo từng thể loại (`track_genre`)** hoặc **KNN Imputer / Iterative Imputer** dựa vào các biến tương quan mạnh (vd: dự đoán `loudness` thiếu từ `energy` và `acousticness`), đồng thời tạo thêm cột cờ đánh dấu giá trị bị khuyết nếu cần.
19. **Có thể thay Random Forest / XGBoost hoặc K-Means bằng phương pháp nào khác?**
    - *Trả lời mẫu:* Với hồi quy có thể thay/thêm **LightGBM**, **CatBoost** (xử lý biến phân loại `track_genre` trực tiếp cực tốt không cần tự viết Target Encoding) hoặc **MLP (Neural Network)**. Với phân cụm có thể dùng **Gaussian Mixture Model (GMM)** để cho phép phân cụm mềm (soft clustering — mỗi bài có xác suất thuộc nhiều cụm, rất hợp với âm nhạc lai thể loại) hoặc **HDBSCAN** (tự thích nghi mật độ thay đổi không cần chọn `eps` cố định).
20. **Dự án còn hạn chế gì lớn nhất nếu đánh giá một cách khách quan?**
    - *Trả lời mẫu:* (1) Khử trùng lặp theo thứ tự bảng chữ cái làm mất thể loại `songwriter` và làm mất cân bằng số lượng bài giữa các thể loại; (2) Thiếu dữ liệu ngoại sinh (độ nổi tiếng nghệ sĩ, ngày phát hành) và chưa tách riêng nhóm 10,5% bài `popularity == 0`; (3) Từ 27/11/2024 Spotify khóa `/audio-features` nên không tự động trích xuất đặc trưng cho bài mới trực tiếp qua API được nữa.

---

## PHẦN 10. TỔNG KẾT NHANH CHO NGƯỜI MỚI NẮM BẮT DỰ ÁN

1. **Bài toán:** Khai phá cấu trúc âm học và dự đoán – giải thích độ phổ biến (`popularity`) của bài hát trên Spotify.
2. **Dataset:** *Spotify Tracks Dataset* (Maharshi Pandya, Kaggle/Hugging Face, giấy phép BSD).
3. **Nguồn gốc:** Thu thập từ **Spotify Web API chính thức** (`/tracks` + `/audio-features`).
4. **Quy mô:** **114.000 dòng × 21 cột** (gốc) → **89.566 bài hát duy nhất × 29 cột** (sạch), **17.635 nghệ sĩ chính**, **113 thể loại**.
5. **Thuộc tính quan trọng:** 9 đặc trưng âm thanh liên tục (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`), 5 biến cấu trúc (`duration_min`, `key`, `mode`, `time_signature`, `explicit`), biến `track_genre` (mã hóa `genre_popularity_te`) và biến mục tiêu `popularity` (0–100).
6. **Quy trình tiền xử lý:** Xóa cột thừa → xóa 1 dòng null → gộp đa thể loại (`all_genres`) và khử 24.259 dòng trùng `track_id` → lọc 174 bài lỗi vật lý → tạo `mood` (Russell), `tempo_category`, `popularity_level`, `duration_min`, `main_artist` → `StandardScaler` (cho phân cụm) & `GenreTargetEncoder` (fit trên train).
7. **Phương pháp phân tích:** Thống kê mô tả, Tương quan Pearson, So sánh nhóm, Giảm chiều (**PCA, UMAP**), Phân cụm (**K-Means, DBSCAN, Hierarchical Ward**), Hồi quy (**Random Forest, XGBoost + RandomizedSearchCV**), Giải thích (**SHAP TreeExplainer**), Gợi ý (**k-NN Euclidean**).
8. **Trực quan hóa:** Dashboard Streamlit **6 trang** gồm **39 biểu đồ** (Histogram+Boxplot, Heatmap tương quan/tâm cụm/loadings/crosstab, Scatter 2D/3D, Bar/Grouped Bar, Bubble, Radar, Donut, Boxplot, Elbow/Silhouette/k-distance Line, Dendrogram, SHAP Beeswarm/Dependence/Waterfall) và **11 bảng/khối KPI**.
9. **Phát hiện quan trọng nhất:**
   - `energy–loudness` (+0,76) và `energy–acousticness` (-0,74) tương quan rất mạnh, nhưng **đặc trưng âm thanh gần như không tương quan tuyến tính với `popularity`** ($|r| \le 0,13$).
   - 89.566 bài hát tự tách thành **7 chân dung âm học rõ rệt** (K-Means): nhóm năng lượng cao/rock (TB 35,5), live sôi động (35,0) và vui tươi dễ nhảy (34,5) phổ biến nhất; hài kịch/lời nói (24,6) và nhạc không lời (27,3–28,6) thấp nhất.
   - RF ($R^2 = 0,470$, MAE = 10,38) và XGBoost ($R^2 = 0,468$, MAE = 10,33) dự đoán tốt hơn nhiều so với baseline (MAE = 17,21), và **SHAP chứng minh thể loại (`genre_popularity_te`, mean|SHAP| = 8,63 điểm) chi phối gấp ~9 lần bất kỳ đặc trưng âm thanh nào**.
10. **Ý nghĩa kết quả:** Chứng minh bằng số liệu rằng đặc trưng âm học quyết định **phong cách và sự tương đồng giữa các bài hát** (rất mạnh cho phân cụm & gợi ý), còn **độ phổ biến thương mại** bị chi phối lớn bởi thể loại và các yếu tố thị trường ngoài âm thanh.
11. **5 điểm PHẢI nắm chắc khi demo & bảo vệ:**
    - Nắm chắc con số chuyển đổi: `114.000` → khử trùng `24.259` + `1` null + `174` lỗi → `89.566` bài, `113` thể loại (mất `songwriter`).
    - Giải thích trôi chảy Heatmap z-score của 7 cụm K-Means và lý do chọn $k=7$ ($k \ge 3$ max Silhouette).
    - Nói rõ tại sao `R² = 0,47` là hợp lý (53% đến từ yếu tố ngoài âm thanh + 10,5% bài `popularity == 0`).
    - Demo ăn điểm nhất: kéo **What-if** đổi `pop` → `k-pop` → `classical` để thấy SHAP Waterfall nhảy trực tiếp, và tra cứu *Shape of You* ở Trang 5.
    - Trung thực và chủ động nêu điểm hạn chế (thứ tự khử trùng A→Z, hạn chế `/audio-features` từ 27/11/2024, correlation $\neq$ causation).

### Sơ đồ tổng quan: Dữ liệu — Phương pháp — Trực quan hóa

```mermaid
flowchart LR
    subgraph DATA["DỮ LIỆU (89.566 bài x 29 cột)"]
        D1["9 Audio Features\n(danceability, energy,\nloudness, valence, tempo...)"]
        D2["Metadata & Phái sinh\n(track_genre, mood,\ntempo_cat, explicit...)"]
        D3["Target\n(popularity 0-100)"]
    end

    subgraph METHODS["PHƯƠNG PHÁP PHÂN TÍCH"]
        M1["Thống kê mô tả &\nTương quan Pearson &\nSo sánh theo nhóm"]
        M2["Giảm chiều & Phân cụm\nPCA, UMAP\nK-Means, DBSCAN, Ward"]
        M3["Hồi quy & Giải thích\nRF, XGBoost (Tuned)\nTarget Encoding + SHAP"]
        M4["Tìm láng giềng\nk-NN Euclidean (9D)"]
    end

    subgraph VIZ["TRỰC QUAN HÓA & KẾT QUẢ"]
        V1["Trang 1-2: Tổng quan & EDA\nHistogram, Heatmap 11x11,\nBubble Thể loại, Donut Mood,\nBoxplot Explicit/Cảm xúc"]
        V2["Trang 3: Phân cụm\nElbow/Silhouette, UMAP 2D/PCA 3D,\nHeatmap z-score 7 cụm,\nDendrogram, Crosstab"]
        V3["Trang 4: Dự đoán & SHAP\nScatter Thực tế vs Dự đoán,\nSHAP Beeswarm/Dependence,\nWaterfall & What-if"]
        V4["Trang 5-6: Ứng dụng\nSpotify Embed, Radar bài hát,\nTop 10 tương đồng,\nKiểm chứng API"]
    end

    D1 --> M1 & M2 & M3 & M4
    D2 --> M1 & M3
    D3 --> M1 & M3
    M1 --> V1
    M2 --> V2
    M3 --> V3
    M4 --> V4
```
