"""分析候选模型在固定验证集上的误差与特征重要性。"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from .config import FIGURE_DIR, MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, TARGET, TRAIN_PATH, prepare_directories
from .data_processing import load_training_data, split_features_target


def main():
    """复现模型验证划分并输出分段误差和置换重要性。"""
    prepare_directories()
    frame = load_training_data(TRAIN_PATH)
    features, target = split_features_target(frame)
    _, x_valid, _, y_valid = train_test_split(features, target, test_size=0.2, random_state=RANDOM_STATE)
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    prediction = np.maximum(0, model.predict(x_valid))
    errors = pd.DataFrame({"actual_price": y_valid, "predicted_price": prediction})
    errors["residual"] = errors["predicted_price"] - errors["actual_price"]
    errors["absolute_error"] = errors["residual"].abs()
    errors["price_band"] = pd.cut(
        errors["actual_price"],
        bins=[-np.inf, 1000, 3000, 7500, 20000, np.inf],
        labels=["≤1,000", "1,001–3,000", "3,001–7,500", "7,501–20,000", ">20,000"],
    )
    band_summary = errors.groupby("price_band", observed=False).agg(
        sample_count=("actual_price", "size"),
        mae=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        mean_residual=("residual", "mean"),
    ).reset_index()
    band_summary.to_csv(OUTPUT_DIR / "error_by_price_band.csv", index=False, encoding="utf-8-sig")
    errors.sample(min(10000, len(errors)), random_state=RANDOM_STATE).to_csv(
        OUTPUT_DIR / "validation_residual_sample.csv", index=False, encoding="utf-8-sig"
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=errors.sample(min(6000, len(errors)), random_state=RANDOM_STATE), x="actual_price", y="predicted_price", alpha=0.35, s=18)
    limit = float(errors[["actual_price", "predicted_price"]].quantile(0.99).max())
    plt.plot([0, limit], [0, limit], color="red", linestyle="--", linewidth=1)
    plt.xlim(left=0, right=limit)
    plt.ylim(bottom=0, top=limit)
    plt.xlabel("真实价格（数据集单位）")
    plt.ylabel("预测价格（数据集单位）")
    plt.title("验证集真实价格与预测价格（显示至 99 分位范围）")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    sns.barplot(data=band_summary, x="price_band", y="mae", color="#3478c8")
    plt.xlabel("真实价格区间")
    plt.ylabel("平均绝对误差（数据集价格单位）")
    plt.title("不同价格区间的验证集 MAE")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "error_by_price_band.png", dpi=160)
    plt.close()

    importance_rows = []
    validation_subset = x_valid.sample(min(3000, len(x_valid)), random_state=RANDOM_STATE)
    target_subset = y_valid.loc[validation_subset.index]
    result = permutation_importance(
        model,
        validation_subset,
        target_subset,
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance_rows = [
        {"feature": name, "mae_increase": float(mean), "std": float(std)}
        for name, mean, std in zip(features.columns, result.importances_mean, result.importances_std)
    ]
    importance = pd.DataFrame(importance_rows).sort_values("mae_increase", ascending=False)
    importance.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    top = importance.head(15).sort_values("mae_increase")
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["mae_increase"], color="#e47732")
    plt.xlabel("打乱该特征后 MAE 的增加量")
    plt.title("验证子样本置换重要性（预测关联，不代表因果）")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "permutation_importance.png", dpi=160)
    plt.close()

    summary = {
        "validation_rows": int(len(errors)),
        "prediction_negative_before_clipping": int((model.predict(x_valid) < 0).sum()),
        "price_band_metrics": band_summary.to_dict(orient="records"),
        "top_permutation_features": importance.head(10).to_dict(orient="records"),
        "importance_method": "3,000 validation samples, 3 repeats, scoring=negative MAE",
        "interpretation_note": "置换重要性表示模型预测依赖度，不代表因果关系；匿名特征不作业务含义解释。",
    }
    (OUTPUT_DIR / "error_analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print("价格区间误差：")
    print(band_summary.to_string(index=False))
    print("置换重要性前十：")
    print(importance.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
