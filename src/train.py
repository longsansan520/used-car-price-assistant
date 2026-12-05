"""训练回归候选模型、进行参数对比并导出最佳验证模型。"""

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, TARGET, TRAIN_PATH, prepare_directories
from .data_processing import build_preprocessor, build_tree_preprocessor, load_training_data, split_features_target

MAX_TRAIN_ROWS = 40000
PRODUCT_FEATURES = [
    "regDate",
    "bodyType",
    "fuelType",
    "gearbox",
    "power",
    "kilometer",
    "notRepairedDamage",
]


def score_model(model, features, target):
    """计算统一验证指标。"""
    prediction = model.predict(features)
    mse = mean_squared_error(target, prediction)
    return {
        "mae": float(mean_absolute_error(target, prediction)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(target, prediction)),
    }


def build_experiments(features):
    """定义至少三类算法及每类两组参数配置。"""
    experiments = []
    linear_configs = [
        ("ridge_alpha_1", Ridge(alpha=1.0, solver="lsqr")),
        ("ridge_alpha_10", Ridge(alpha=10.0, solver="lsqr")),
    ]
    for name, estimator in linear_configs:
        experiments.append(("Ridge线性回归", name, Pipeline([("preprocess", build_preprocessor(features)), ("model", estimator)])))

    tree_configs = [
        ("decision_tree_depth_12_leaf_10", DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE)),
        ("decision_tree_depth_20_leaf_20", DecisionTreeRegressor(max_depth=20, min_samples_leaf=20, random_state=RANDOM_STATE)),
    ]
    for name, estimator in tree_configs:
        experiments.append(("决策树回归", name, Pipeline([("preprocess", build_tree_preprocessor(features)), ("model", estimator)])))

    forest_configs = [
        ("random_forest_20_depth_12", RandomForestRegressor(n_estimators=20, max_depth=12, min_samples_leaf=5, max_features=0.7, n_jobs=-1, random_state=RANDOM_STATE)),
        ("random_forest_40_depth_16", RandomForestRegressor(n_estimators=40, max_depth=16, min_samples_leaf=5, max_features=0.7, n_jobs=-1, random_state=RANDOM_STATE)),
    ]
    for name, estimator in forest_configs:
        experiments.append(("随机森林集成", name, Pipeline([("preprocess", build_tree_preprocessor(features)), ("model", estimator)])))

    boosting_configs = [
        ("hist_gradient_lr_0.08_iter_150", HistGradientBoostingRegressor(learning_rate=0.08, max_iter=150, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_STATE)),
        ("hist_gradient_lr_0.05_iter_250", HistGradientBoostingRegressor(learning_rate=0.05, max_iter=250, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_STATE)),
    ]
    for name, estimator in boosting_configs:
        experiments.append(("直方图梯度提升集成", name, Pipeline([("preprocess", build_tree_preprocessor(features)), ("model", estimator)])))
    return experiments


def main():
    """划分训练验证数据，运行模型实验并保存结果。"""
    prepare_directories()
    warnings.filterwarnings("ignore", category=UserWarning)
    frame = load_training_data(TRAIN_PATH)
    features, target = split_features_target(frame)
    x_train, x_valid, y_train, y_valid = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE
    )
    if len(x_train) > MAX_TRAIN_ROWS:
        x_train = x_train.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE)
        y_train = y_train.loc[x_train.index]
    print(f"训练样本：{len(x_train)}；完整验证样本：{len(x_valid)}", flush=True)
    results_path = OUTPUT_DIR / "model_comparison.csv"
    if results_path.exists():
        results_path.unlink()
    results = []
    best_score = float("inf")
    best_model = None
    best_name = None
    for family, name, model in build_experiments(features):
        start = time.time()
        print(f"开始训练：{family} / {name}", flush=True)
        model.fit(x_train, y_train)
        metrics = score_model(model, x_valid, y_valid)
        row = {"model_family": family, "configuration": name, **metrics, "fit_seconds": round(time.time() - start, 2)}
        results.append(row)
        pd.DataFrame(results).sort_values("mae").to_csv(results_path, index=False, encoding="utf-8-sig")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if metrics["mae"] < best_score:
            best_score = metrics["mae"]
            best_model = model
            best_name = name

    results_frame = pd.DataFrame(results).sort_values("mae")
    summary = {
        "target": TARGET,
        "train_rows": len(x_train),
        "validation_rows": len(x_valid),
        "training_sample_limit": MAX_TRAIN_ROWS,
        "random_state": RANDOM_STATE,
        "best_configuration": best_name,
        "best_validation_metrics": results_frame.iloc[0][["mae", "mse", "rmse", "r2"]].to_dict(),
        "feature_columns": list(features.columns),
        "data_note": "历史天池交易数据，主要集中于2016年附近；不代表当前市场报价。",
    }
    (OUTPUT_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print("最佳模型:", best_name)
    print(results_frame.to_string(index=False))


def train_product_model():
    """仅使用用户可提供的明确车辆字段训练产品专用模型。"""
    prepare_directories()
    frame = load_training_data(TRAIN_PATH)
    features, target = split_features_target(frame)
    missing_product_features = [column for column in PRODUCT_FEATURES if column not in features.columns]
    if missing_product_features:
        raise ValueError(f"训练数据缺少产品字段：{missing_product_features}")
    product_features = features[PRODUCT_FEATURES].copy()
    product_excluded = [column for column in features.columns if column not in PRODUCT_FEATURES]
    x_train, x_valid, y_train, y_valid = train_test_split(
        product_features, target, test_size=0.2, random_state=RANDOM_STATE
    )
    if len(x_train) > MAX_TRAIN_ROWS:
        x_train = x_train.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE)
        y_train = y_train.loc[x_train.index]
    configurations = [
        ("product_hist_gradient_lr_0.08_iter_150", HistGradientBoostingRegressor(learning_rate=0.08, max_iter=150, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_STATE)),
        ("product_hist_gradient_lr_0.05_iter_250", HistGradientBoostingRegressor(learning_rate=0.05, max_iter=250, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_STATE)),
    ]
    rows = []
    best_model = None
    best_name = None
    best_mae = float("inf")
    for name, estimator in configurations:
        model = Pipeline([("preprocess", build_tree_preprocessor(product_features)), ("model", estimator)])
        start = time.time()
        model.fit(x_train, y_train)
        metrics = score_model(model, x_valid, y_valid)
        row = {"model_family": "产品字段直方图梯度提升", "configuration": name, **metrics, "fit_seconds": round(time.time() - start, 2)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_model = model
            best_name = name
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "product_model_comparison.csv", index=False, encoding="utf-8-sig")
    joblib.dump(best_model, MODEL_DIR / "product_model.joblib")
    metadata = {
        "best_configuration": best_name,
        "best_validation_metrics": rows[[row["configuration"] for row in rows].index(best_name)],
        "feature_columns": list(product_features.columns),
        "excluded_anonymous_features": product_excluded,
        "train_rows": len(x_train),
        "validation_rows": len(x_valid),
        "training_sample_limit": MAX_TRAIN_ROWS,
        "data_note": "历史交易数据，主要集中于2016年附近；不可代表当前市场报价。",
    }
    (MODEL_DIR / "product_model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print("产品字段模型最佳配置：", best_name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--product-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.product_only:
        train_product_model()
    else:
        main()
