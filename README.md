# 高端美妆门店 Performance 四象限评估与打标模型

面向 **高端美妆（Prestige Beauty）** 线下专柜及精品店的门店经营评估数学模型与 Python 落地工具。基于 9 项零售核心指标，解耦**外部场域流量势能（X 轴，TPI）**与**门店经营效能（Y 轴，OEI）**，输出经典四象限定位及三层精准打标。

## 核心特性

- **双轴正交解耦**：
  - **X 轴（外部场域势能 $TPI$）**：融合商场客流、楼层客流、门店过店客流，规避单点传感器漂移与共线性。
  - **Y 轴（门店经营效能 $OEI$）**：融合销售达成率（25%）、成交转化率（22%）、客单价（20%）、客群健康力（18%）、吸客力（15%），支持纯行业先验（`prior`）与先验 + CRITIC 客观赋权混合模式（`hybrid`）。
- **高端美妆行业精调**：
  - 1F 主通道大客流防稀释：门店数 ≥ 20 时采用对数幂律弹性残差评估吸客力。
  - 按小时进店客流深度利用：自动按同组时段曲线插补掉线/尖峰异常，识别 **`BA排班错配/高峰拥堵漏单`**。
  - 新老客分店龄双维评估：结合自然拉新效率与分店龄老客目标基准（成熟店 48%），精准预警 **`吃老本/自然拉新枯竭`** 与 **`VIP留存流失预警`**。
  - 竞品防操纵校验层：竞品数据不入主轴，通过本店/竞品增速差与商场客观客流一致性审计，自动屏蔽虚报。
- **开箱即用交付**：仅依赖 `numpy`、`pandas`、`openpyxl`，一键输出 5-Sheet Excel 分析报告与零依赖离线交互式 HTML 四象限看板。

未平滑轴分按当期样本进行稳健标准化，50 表示当期相对中心；展示分经过 EWMA 平滑，跨期可能偏离当前中心，因此不是固定业绩目标。Q1 几何位置与“明星标杆”资格分开：明星需同时满足销售达成率 ≥90%。缺失实际销售额时才用代理值；销售额为零的周期不计算竞品对数增速。

模型配置只接受 `prior` / `hybrid` 权重模式；先验融合系数和 EWMA 平滑系数必须为 `[0, 1]` 内的有限数值。

## 快速开始

### 1. 安装依赖（Python 3.10+）

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy pandas openpyxl
```

### 2. 运行内置 40 店×2 周期仿真验证

```bash
python run_demo.py
```

运行后将自动生成：
- `templates/input_template.xlsx`：真实业务数据填写模板
- `outputs/store_quadrant_results.xlsx`：最新期打标、四象限汇总、全周期历史、权重配置与异常审计日志
- `outputs/store_quadrant_report.html`：浏览器直接打开的交互式四象限看板

### 3. 运行真实业务数据

按 `templates/input_template.xlsx` 填入两个 Sheet（`store_period_metrics`、`hourly_entry_traffic`）后运行：

```bash
python run_demo.py --input path/to/your_real_data.xlsx --weight-mode prior
```

可选参数：`--weight-mode hybrid`（启用先验 + CRITIC 组合赋权）、`--output-dir outputs`。

## 算法数据流图

打开 [outputs/algorithm_data_flow.html](outputs/algorithm_data_flow.html)，查看从原始数据、清洗与指标计算，到四象限定位、三层打标和报表输出的完整链路。该页面为独立 HTML 文件，可离线直接打开；其 Archify 源规格保存在 `outputs/algorithm_data_flow.archify.json`。

## 项目结构

```text
├── store_quadrant_model.py   # 核心数学模型、数据清洗、CRITIC赋权与三层打标引擎
├── report_exporter.py        # 多Sheet Excel报告 & 离线交互式HTML四象限看板导出
├── run_demo.py               # 40店×2周期高化仿真数据、自动化验收与CLI入口
├── templates/
│   └── input_template.xlsx   # 标准输入模板
├── outputs/                  # 演示报告与算法说明
│   ├── algorithm_data_flow.html        # 算法数据流与 KPI 计算说明
│   └── algorithm_data_flow.archify.json # 流程图源规格
├── AGENT.md                  # 项目边界、9指标数据契约与行业建模约束
└── EXECUTION.md              # 运行环境、命令与异常处理手册
```
