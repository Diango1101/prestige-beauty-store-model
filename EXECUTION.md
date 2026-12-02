# EXECUTION.md — 运行、复现与验证手册

## 运行环境

- **工作目录**：`D:\CodeXPRogtams\prestige-beauty-store-model`
- **Python 版本**：Python 3.10+（已验证：Python 3.14.6）
- **依赖包**：`numpy`、`pandas`、`openpyxl`（如缺失可通过清华镜像安装）：
  ```powershell
  pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy pandas openpyxl
  ```

## 目录与文件说明

- `store_quadrant_model.py`：核心数学模型、数据清洗、主客观权重融合（先验 / CRITIC 混合）、三层打标引擎。
- `report_exporter.py`：导出多 Sheet Excel 报告与独立离线交互式 HTML 四象限看板。
- `run_demo.py`：生成高端美妆 40 店×2 周期仿真数据集，运行模型、校验典型场景并输出报告与标准输入模板。
- `templates/input_template.xlsx`：真实业务数据填写模板（运行 `run_demo.py` 自动生成）。
- `outputs/store_quadrant_results.xlsx`：最新一期及历史期四象限评分与三层打标明细。
- `outputs/store_quadrant_report.html`：离线可直接在浏览器打开的交互式四象限散点看板。
- `outputs/algorithm_data_flow.html`：独立的算法数据流与 KPI 计算说明，可离线直接在浏览器打开。
- `outputs/algorithm_data_flow.archify.json`：可复现该流程图的 Archify 数据流图规格。

## 标准执行命令

### 1. 运行内置仿真验证与报告生成

在工作目录 `D:\CodeXPRogtams\prestige-beauty-store-model` 下执行：

```powershell
python run_demo.py
```

预期产出：
- 控制台打印四象限分布、核心校验用例断言结果（全部 PASS）以及各指标权重明细；
- 生成 `templates/input_template.xlsx`；
- 生成 `outputs/store_quadrant_results.xlsx` 与 `outputs/store_quadrant_report.html`。

运行边界与回归测试：

```powershell
python -m unittest discover -s tests -v
```

### 2. 使用真实业务数据运行

将数据按 `templates/input_template.xlsx` 的两个 Sheet（`store_period_metrics`、`hourly_entry_traffic`）填好后运行：

```powershell
python run_demo.py --input path\to\your_real_data.xlsx --weight-mode prior
```

可选参数：
- `--weight-mode prior|hybrid`：默认 `prior`（高端美妆先验权重）；`hybrid` 按每个周期的数据计算 60% 业务先验 + 40% CRITIC 权重。周期内门店少于 10 家时，客观权重回退为均分。
- `--output-dir outputs`：指定报告输出目录。

门店周期汇总表至少一行。周期必须使用 `YYYY-MM`；必填数值必须为有限值；可选销售额允许空值但不允许负值。小时字段是 `0`–`23` 的整数，只提交实际营业时段。明确填入的实际销售额 `0` 会保留为实值；本店或竞品任一比较期销售为零时，竞品对数增速差留空并标记不可比较。

## 常见异常与处理

| 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| 报错 `Missing required columns` | Excel/CSV 表头与模板字段名不一致 | 对照 `templates/input_template.xlsx` 核对列名 |
| 某店出现 `硬件客流异常(E>P)` | 客流设备标定偏差或过店/进店传感器装反 | 检查硬件点位；模型已自动将 $AR$ 截断保护防止污染其他门店 |
| 竞品校验显示 `竞品数据存疑` | 竞品填报环比/同比变动与商场/楼层客流背离过大 | 人工复核店长填报口径，模型已自动屏蔽该条竞品结论 |
| 同分组门店数少于 5 家 | `peer_group` 划分过细导致组内中位数/MAD 不稳 | 合并相近城市线级或将全网设为同一 `peer_group` |
