"""Dự đoán & giải thích độ phổ biến bài hát: Random Forest, XGBoost + SHAP."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RS = config.RANDOM_STATE


class GenreTargetEncoder:
    """Mã hóa thể loại bằng trung bình popularity (có làm trơn), fit chỉ trên tập train."""

    def __init__(self, smoothing: float = 20.0):
        self.smoothing = smoothing

    def fit(self, genre: pd.Series, y: pd.Series):
        self.global_mean_ = float(y.mean())
        stats = y.groupby(genre).agg(["mean", "count"])
        w = stats["count"] / (stats["count"] + self.smoothing)
        self.mapping_ = (w * stats["mean"] + (1 - w) * self.global_mean_).to_dict()
        return self

    def transform(self, genre: pd.Series) -> pd.Series:
        return genre.map(self.mapping_).fillna(self.global_mean_).astype(float)


def _metrics(y, p) -> dict:
    return {"R2": float(r2_score(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p))}


def run(df: pd.DataFrame | None = None, tune: bool = True) -> dict:
    import shap

    t0 = time.time()
    if df is None:
        df = pd.read_parquet(config.CLEAN_PARQUET)
    train, test = train_test_split(df, test_size=0.2, random_state=RS)
    te = GenreTargetEncoder().fit(train["track_genre"], train[config.TARGET])
    train = train.assign(genre_popularity_te=te.transform(train["track_genre"]))
    test = test.assign(genre_popularity_te=te.transform(test["track_genre"]))

    feats = config.MODEL_FEATURES
    Xtr, ytr = train[feats].astype(float), train[config.TARGET].astype(float)
    Xte, yte = test[feats].astype(float), test[config.TARGET].astype(float)

    results = {"baseline_mean": _metrics(yte, np.full(len(yte), ytr.mean()))}

    # ---------------- Random Forest ----------------
    print("[rf] Huấn luyện Random Forest ...")
    rf = RandomForestRegressor(n_estimators=300, max_depth=20, min_samples_leaf=3,
                               max_features=0.5, n_jobs=-1, random_state=RS)
    rf.fit(Xtr, ytr)
    p_rf = rf.predict(Xte)
    results["random_forest"] = _metrics(yte, p_rf)
    print(f"[rf] {results['random_forest']}")

    # ---------------- XGBoost ----------------
    print("[xgb] Huấn luyện XGBoost ...")
    base = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                        n_jobs=-1, random_state=RS)
    if tune:
        grid = {
            "n_estimators": [400, 600, 800],
            "max_depth": [6, 8, 10],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "min_child_weight": [1, 5, 10],
        }
        search = RandomizedSearchCV(base, grid, n_iter=10, cv=KFold(3, shuffle=True, random_state=RS),
                                    scoring="neg_root_mean_squared_error", random_state=RS,
                                    n_jobs=1, verbose=0)
        search.fit(Xtr, ytr)
        xgb = search.best_estimator_
        results["xgb_best_params"] = search.best_params_
        print(f"[xgb] Tham số tốt nhất: {search.best_params_}")
    else:
        xgb = base.set_params(n_estimators=600, max_depth=8, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8).fit(Xtr, ytr)
    p_xgb = xgb.predict(Xte)
    results["xgboost"] = _metrics(yte, p_xgb)
    print(f"[xgb] {results['xgboost']}")

    # ---------------- Feature importance ----------------
    fi = pd.DataFrame({"feature": feats,
                       "random_forest": rf.feature_importances_,
                       "xgboost": xgb.feature_importances_})

    # ---------------- SHAP ----------------
    print("[shap] Tính giá trị SHAP ...")
    Xs = Xte.sample(min(config.SHAP_SAMPLE, len(Xte)), random_state=RS)
    ex_xgb = shap.TreeExplainer(xgb)
    sv_xgb = ex_xgb.shap_values(Xs)
    Xs_rf = Xs.iloc[:500]
    ex_rf = shap.TreeExplainer(rf)
    sv_rf = ex_rf.shap_values(Xs_rf, check_additivity=False)

    # ---------------- Lưu ----------------
    d = config.MODEL_DIR
    joblib.dump(rf, d / "random_forest.joblib", compress=3)
    joblib.dump(xgb, d / "xgboost.joblib")
    joblib.dump(te, d / "genre_encoder.joblib")
    fi.to_csv(d / "feature_importance.csv", index=False)
    pd.DataFrame({"track_id": test["track_id"].values, "y_true": yte.values,
                  "rf_pred": p_rf, "xgb_pred": p_xgb}).to_parquet(d / "test_predictions.parquet")
    Xs.assign(track_id=test.loc[Xs.index, "track_id"].values).to_parquet(d / "shap_X_xgb.parquet")
    Xs_rf.assign(track_id=test.loc[Xs_rf.index, "track_id"].values).to_parquet(d / "shap_X_rf.parquet")
    np.save(d / "shap_values_xgb.npy", np.asarray(sv_xgb))
    np.save(d / "shap_values_rf.npy", np.asarray(sv_rf))
    results["shap_expected_value"] = {
        "xgboost": float(np.ravel(ex_xgb.expected_value)[0]),
        "random_forest": float(np.ravel(ex_rf.expected_value)[0]),
    }
    results["features"] = feats
    results["n_train"], results["n_test"] = len(train), len(test)
    with open(d / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"[model] Hoàn tất sau {time.time()-t0:.0f}s")
    return results


if __name__ == "__main__":
    run(tune="--no-tune" not in sys.argv)

