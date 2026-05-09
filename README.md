# 基于机器学习的供应链需求预测与库存协同优化

本项目用于解决超市场景下「需求波动大、预测不准、库存积压与缺货并存」的问题，提供端到端的可运行方案：

- 需求数据清洗与特征工程
- 多模型预测对比（LLM、LSTM、XGBoost、RF）
- 融合模型训练与评估
- 基于预测结果的多周期库存优化求解

## 1. 项目结构

```text
.
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
├── scripts/
│   ├── generate_demo_data.py
│   └── run_project.py
└── src/
    └── supply_chain_ml/
        ├── __init__.py
        ├── data.py
        ├── evaluate.py
        ├── features.py
        ├── inventory.py
        ├── llm_baseline.py
        ├── lstm_model.py
        ├── modeling.py
        └── pipeline.py
```

## 2. 快速开始

### 2.1 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2.2 生成示例数据

```bash
python scripts/generate_demo_data.py --output data/raw/demand_data.csv
```

### 2.3 运行完整流水线

```bash
python scripts/run_project.py \
  --config configs/default.yaml \
  --input data/raw/demand_data.csv
```

运行后会输出：

- `outputs/reports/model_comparison.csv`：模型对比结果（MAE/RMSE/MAPE）
- `outputs/reports/best_model_summary.json`：最优模型摘要
- `outputs/reports/inventory_plan.csv`：多周期库存订货计划
- `outputs/models/`：训练后的模型文件

## 3. 输入数据字段说明

默认需要以下字段：

- `date`：日期
- `store_id`：门店ID
- `sku_id`：商品ID
- `demand`：销量/需求量
- `price`：价格
- `promo`：是否促销（0/1）
- `holiday`：是否节假日（0/1）
- `temperature`：温度（可选业务特征）

## 4. 关于 LLM / LSTM

- LSTM：依赖 `torch`，若未安装会自动跳过并给出提示。
- LLM：默认关闭。开启后可使用 OpenAI API 做 LLM 基线预测（用于小样本对比验证）。
  - 需设置环境变量：`OPENAI_API_KEY`
  - 在 `configs/default.yaml` 中将 `models.llm.enabled` 设为 `true`

## 5. 真实业务接入建议

- 将示例数据替换为美团快乐猴实际历史交易明细（SKU-门店-日期粒度）。
- 增加更多业务特征：缺货标记、活动力度、配送延迟、商圈天气、竞品活动等。
- 使用滚动窗口回测（按月/周）替代单次切分，评估模型稳定性。
- 库存优化可进一步加入 MOQ、箱规、保质期、供应商提前期与仓容约束。
