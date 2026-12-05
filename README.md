# 二手车价格评估助手

本项目使用阿里云天池二手车历史交易数据，完成数据探索、回归模型比较和 Streamlit 估值演示。完整特征模型在验证集上的 MAE 为 704.2、RMSE 为 1,483.9。演示使用只依赖七项车辆信息的模型，验证集 MAE 为 1,570.4、RMSE 为 3,142.3，误差以原数据集价格单位计。

项目实施规范、目录说明、逐步验收和实验日志统一记录在 `docs/二手车价格评估助手工程实施记录.md`。

## 启动演示

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

仓库提供已训练的模型和元数据。启动后可填写注册年份、里程、功率等车辆信息，查看历史数据模型给出的参考估值。

## 复现实验

从阿里云天池「零基础入门数据挖掘 - 二手车交易价格预测」赛事下载原始数据，并将训练集、测试集和提交样例分别放在 `data/raw/car_train.csv`、`data/raw/car_testA.csv` 和 `data/raw/car_sample.csv`。 [天池赛事与数据下载](https://tianchi.aliyun.com/competition/entrance/231784/information)

```bash
python -m src.explore_data
python -m src.train
python -m src.analyze_model
python -m src.train --product-only
python -m src.predict
```

## 产物

- `outputs/data_summary.json`：数据概览与质量摘要。
- `outputs/figures/`：目标价格分布与燃料类型数量图。
- `outputs/model_comparison.csv`：候选模型参数与验证指标对比。
- `outputs/product_model_comparison.csv`：面向产品输入字段的模型参数对比。
- `outputs/error_analysis_summary.json`：分价格区间误差和置换重要性摘要。
- `outputs/experiment_summary.json`：最佳验证配置及实验信息。
- `models/best_model.joblib`：预处理与模型组成的可复用 Pipeline。
- `models/product_model.joblib`：仅使用用户可填写字段的课程原型模型；误差更高。
- `outputs/testA_predictions.csv`：运行 `python -m src.predict` 后生成的无标签测试集预测文件。
- `deliverables/`：项目答辩演示文稿。
- `docs/`：项目立项、产品技术架构、课程总结和工程实施记录。

## 使用边界

训练数据主要集中于 2016 年附近。演示估值仅适用于课程实践和历史数据参考。电动车样本数量不足，无法支持新能源与燃油车保值率对比。
