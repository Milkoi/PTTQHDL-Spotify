"""
Chạy toàn bộ pipeline:
    1. Tải dữ liệu (thu thập từ Spotify Web API) & làm sạch
    2. Phân cụm (K-Means, DBSCAN, Hierarchical) + PCA, UMAP
    3. Dự đoán độ phổ biến (Random Forest, XGBoost) + SHAP

Sau đó mở dashboard:  streamlit run app.py
"""
import argparse

from src import clustering, modeling, preprocessing

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tune", action="store_true", help="Bỏ qua tinh chỉnh XGBoost (nhanh hơn)")
    ap.add_argument("--skip-cluster", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    df = preprocessing.run()
    if not args.skip_cluster:
        clustering.run(df)
    if not args.skip_model:
        modeling.run(df, tune=not args.no_tune)
    print("\n✅ Pipeline hoàn tất. Chạy dashboard: streamlit run app.py")

