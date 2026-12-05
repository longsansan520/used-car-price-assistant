"""使用保存的模型对无标签车辆数据生成预测。"""

import joblib
import pandas as pd

from .config import ID_COLUMN, MODEL_DIR, OUTPUT_DIR, SAMPLE_PATH, TEST_PATH, prepare_directories
from .data_processing import normalize_columns, read_table


def predict_file(input_path=TEST_PATH, output_path=None):
    """读取无标签车辆特征并导出与样例格式一致的预测文件。"""
    prepare_directories()
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    frame = normalize_columns(read_table(input_path))
    sale_ids = frame[ID_COLUMN] if ID_COLUMN in frame.columns else pd.Series(range(len(frame)))
    features = frame.drop(columns=[ID_COLUMN, "name", "seller", "offerType", "price"], errors="ignore")
    predictions = model.predict(features).clip(min=0)
    result = pd.DataFrame({ID_COLUMN: sale_ids, "price": predictions})

    sample = read_table(SAMPLE_PATH)
    if list(sample.columns) != list(result.columns):
        raise ValueError(f"输出列与样例不一致：期望 {list(sample.columns)}，实际 {list(result.columns)}")
    destination = output_path or OUTPUT_DIR / "testA_predictions.csv"
    result.to_csv(destination, index=False, encoding="utf-8-sig")
    return result


if __name__ == "__main__":
    output = predict_file()
    print(f"已生成 {len(output)} 条预测，文件：{OUTPUT_DIR / 'testA_predictions.csv'}")
