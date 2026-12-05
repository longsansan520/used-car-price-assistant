"""二手车价格评估助手课程演示原型。"""

import json

import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_DIR


@st.cache_resource
def load_artifacts():
    """加载演示所需的产品模型及其特征和验证指标。"""
    model = joblib.load(MODEL_DIR / "product_model.joblib")
    metadata_path = MODEL_DIR / "product_model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


st.set_page_config(page_title="二手车价格评估助手", page_icon="🚗", layout="centered")
st.title("二手车价格评估助手")
st.caption("课程实践原型：基于历史交易数据的机器学习价格估算")
st.warning("本模型基于主要集中于 2016 年附近的历史数据训练，输出仅供课程演示与历史数据参考，不代表当前市场报价。")

try:
    model, metadata = load_artifacts()
except FileNotFoundError:
    st.error("缺少产品模型或模型元数据。请下载完整项目，或准备原始数据后运行 python -m src.train --product-only。")
    st.stop()

st.subheader("填写车辆信息（历史数据实验估值）")
with st.form("vehicle_form"):
    reg_year = st.number_input("注册年份", min_value=1980, max_value=2026, value=2012)
    kilometer = st.number_input("行驶里程（万公里）", min_value=0.0, max_value=100.0, value=8.0, step=0.5)
    power = st.number_input("功率（数据集记录值）", min_value=0, max_value=600, value=100)
    body_type = st.number_input("车身类型编码（数据集编码）", min_value=0, max_value=10, value=1)
    fuel_type = st.selectbox("燃料类型编码", options=[0, 1, 2, 3, 4, 5, 6], format_func=lambda value: {0: "0 - 汽油", 1: "1 - 柴油", 2: "2 - 液化石油气", 3: "3 - 天然气", 4: "4 - 混合动力", 5: "5 - 其他", 6: "6 - 电动"}[value])
    gearbox = st.selectbox("变速箱编码", options=[0, 1], format_func=lambda value: "0 - 手动" if value == 0 else "1 - 自动")
    damage = st.selectbox("未修复损伤", options=["未知", "否", "是"])
    submitted = st.form_submit_button("生成历史数据模型估值")

if submitted:
    input_row = pd.DataFrame(
        [{
            "regDate": int(reg_year) * 10000 + 101,
            "bodyType": float(body_type),
            "fuelType": float(fuel_type),
            "gearbox": float(gearbox),
            "power": float(power),
            "kilometer": float(kilometer),
            "notRepairedDamage": {"未知": None, "否": 1.0, "是": 0.0}[damage],
        }]
    )
    input_row = input_row.reindex(columns=metadata["feature_columns"])
    prediction = max(0.0, float(model.predict(input_row)[0]))
    st.success(f"历史数据模型参考值：{prediction:,.0f}（数据集价格单位）")
    metrics = metadata["best_validation_metrics"]
    st.write(f"验证集 MAE：{metrics['mae']:,.1f}；RMSE：{metrics['rmse']:,.1f}。误差因价格区间而异，高价车辆误差更大。")
    st.warning("此估值基于约 2016 年历史交易数据，不代表当前市场价格；训练未使用品牌、车型和匿名特征，预测误差较完整模型更高。燃油类型组样本极不均衡，尤其不建议根据电动车结果做市场判断。")

st.caption("本原型不判断当前市场成交价、电池健康或车辆真实检测状态；预测关联不代表因果关系。")
