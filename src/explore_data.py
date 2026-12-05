"""生成数据质量摘要和探索性分析图表。"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FIGURE_DIR, OUTPUT_DIR, SAMPLE_PATH, TARGET, TEST_PATH, TRAIN_PATH, prepare_directories
from .data_processing import normalize_columns, read_table


def main():
    """检查数据文件、缺失情况、目标分布和燃料类型分布。"""
    prepare_directories()
    raw_train = read_table(TRAIN_PATH)
    train = normalize_columns(raw_train)
    test = read_table(TEST_PATH)
    sample = read_table(SAMPLE_PATH)
    fuel_counts = train["fuelType"].value_counts(dropna=False).sort_index()
    summary = {
        "train_shape": list(train.shape),
        "train_source_rows": raw_train.attrs.get("source_row_count"),
        "train_dropped_malformed_rows": raw_train.attrs.get("invalid_row_count"),
        "test_shape": list(test.shape),
        "test_dropped_malformed_rows": test.attrs.get("invalid_row_count"),
        "sample_shape": list(sample.shape),
        "target": {
            "count": int(train[TARGET].count()),
            "mean": float(train[TARGET].mean()),
            "median": float(train[TARGET].median()),
            "min": float(train[TARGET].min()),
            "max": float(train[TARGET].max()),
            "quantiles": train[TARGET].quantile([0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict(),
        },
        "missing_values": {key: int(value) for key, value in train.isna().sum().items() if value},
        "fuel_type_counts": {str(key): int(value) for key, value in fuel_counts.items()},
        "duplicate_rows": int(train.duplicated().sum()),
        "train_columns": list(train.columns),
        "test_has_target": TARGET in test.columns,
    }
    (OUTPUT_DIR / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.histplot(train[TARGET], bins=80, log_scale=(False, True))
    plt.title("二手车历史交易价格分布（纵轴对数显示）")
    plt.xlabel("数据集价格单位")
    plt.ylabel("样本数（对数刻度）")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "price_distribution.png", dpi=160)
    plt.close()

    fuel_frame = train.assign(fuelType=train["fuelType"].fillna(-1))
    fuel_plot = fuel_frame["fuelType"].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    sns.barplot(x=fuel_plot.index.astype(str), y=fuel_plot.values, color="#3478c8")
    plt.title("燃料类型样本数量（-1 表示缺失）")
    plt.xlabel("fuelType 编码")
    plt.ylabel("样本数量")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "fuel_type_counts.png", dpi=160)
    plt.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
