"""二手车数据读取、字段检查及特征预处理。"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ID_COLUMN, TARGET


DROP_COLUMNS = {ID_COLUMN, "name", "seller", "offerType"}


def read_table(path):
    """按表头分隔符读取文件并保留原始缺失字段位置。"""
    with open(path, "r", encoding="utf-8-sig") as source:
        header_line = source.readline()
    if not header_line:
        raise ValueError(f"文件为空：{path}")
    if "," in header_line:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        frame = pd.read_csv(path, sep=" ", engine="python", dtype=str, keep_default_na=False)
    frame.replace("-", pd.NA, inplace=True)
    frame.attrs["invalid_row_count"] = 0
    frame.attrs["source_row_count"] = len(frame)
    return frame


def normalize_columns(frame):
    """转换类型并将数据中的横线缺失标记统一为缺失值。"""
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_training_data(path):
    """读取训练数据并检查目标字段。"""
    frame = normalize_columns(read_table(path))
    if TARGET not in frame.columns:
        raise ValueError(f"训练数据缺少目标字段：{TARGET}")
    return frame


def split_features_target(frame):
    """分离目标值和建模特征，并排除标识及不纳入的字段。"""
    drop_columns = [column for column in DROP_COLUMNS if column in frame.columns]
    features = frame.drop(columns=[TARGET, *drop_columns])
    target = frame[TARGET].astype(float)
    return features, target


def infer_feature_types(features):
    """根据字段名区分类别编码字段与连续数值字段。"""
    categorical_columns = [
        column
        for column in features.columns
        if column in {"model", "brand", "bodyType", "fuelType", "gearbox", "notRepairedDamage", "regionCode"}
    ]
    numerical_columns = [column for column in features.columns if column not in categorical_columns]
    return numerical_columns, categorical_columns


def build_preprocessor(features, scale_numeric=True):
    """构建仅在训练数据拟合的缺失值填补、编码与数值缩放流程。"""
    numerical_columns, categorical_columns = infer_feature_types(features)
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def build_tree_preprocessor(features):
    """构建供树模型使用的轻量数值编码与中位数填补流程。"""
    return Pipeline([("imputer", SimpleImputer(strategy="median"))])
