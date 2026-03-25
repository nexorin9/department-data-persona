# CLI 使用指南

科室数据人格健康度画像工具的命令行界面（CLI）提供完整的数据分析、人格画像、漂移检测和报告生成功能。

## 目录

- [快速开始](#快速开始)
- [全局选项](#全局选项)
- [analyze 命令](#analyze-命令)
- [compare 命令](#compare-命令)
- [baseline 命令](#baseline-命令)
- [report 命令](#report-命令)
- [输出文件说明](#输出文件说明)
- [示例](#示例)

---

## 快速开始

```bash
# 进入项目目录
cd department-data-persona

# 安装依赖
pip install -r requirements.txt

# 生成示例数据
python scripts/generate_sample_data.py

# 分析科室数据人格画像
python main.py analyze data/sample_department_reporting.csv --output output/report

# 对比多个科室
python main.py compare data/sample_department_reporting.csv --departments 心内,呼吸,消化
```

---

## 全局选项

| 选项 | 说明 |
|------|------|
| `-h`, `--help` | 显示帮助信息 |
| `-v`, `--verbose` | 输出详细日志 |

---

## analyze 命令

分析科室数据，生成人格画像、漂移检测报告和可视化图表。

### 命令格式

```bash
python main.py analyze <data_file> [options]
```

### 位置参数

| 参数 | 说明 |
|------|------|
| `data_file` | 输入数据文件路径（CSV 或 Excel 格式） |

### 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `--output`, `-o` | `output/` | 输出目录 |
| `--baseline-window` | `6` | 基线窗口大小（月数） |
| `--departments` | 全部科室 | 要分析的科室列表，用逗号分隔 |
| `--format` | `all` | 输出格式：`json`、`markdown`、`all` |
| `--no-visualize` | False | 禁用可视化图表生成 |
| `--config` | None | YAML 配置文件路径 |
| `--clean` | False | 清理输出目录后再生成 |

### 输出文件

| 文件 | 说明 |
|------|------|
| `report.md` | 综合分析报告（Markdown 格式） |
| `results.json` | 结构化分析结果（JSON 格式） |
| `visualizations/` | 可视化图表目录 |

### 示例

```bash
# 分析全部科室
python main.py analyze data/sample_department_reporting.csv --output output/full

# 只分析指定科室
python main.py analyze data/sample_department_reporting.csv \
  --departments 心内,呼吸,神内 \
  --output output/selected

# 只生成 JSON 输出
python main.py analyze data/sample_department_reporting.csv \
  --format json \
  --output output/json_only

# 禁用可视化
python main.py analyze data/sample_department_reporting.csv \
  --no-visualize \
  --output output/text_only

# 使用自定义配置
python main.py analyze data/sample_department_reporting.csv \
  --config config/example.yaml \
  --output output/custom

# 调整基线窗口
python main.py analyze data/sample_department_reporting.csv \
  --baseline-window 3 \
  --output output/short_window
```

---

## compare 命令

对比多个科室的人格画像，生成横向对比报告和可视化图表。

### 命令格式

```bash
python main.py compare <data_file> [options]
```

### 位置参数

| 参数 | 说明 |
|------|------|
| `data_file` | 输入数据文件路径（CSV 或 Excel 格式） |

### 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `--output`, `-o` | `output/compare/` | 输出目录 |
| `--departments` | 必需 | 要对比的科室列表，用逗号分隔（至少2个） |
| `--baseline-window` | `6` | 基线窗口大小（月数） |

### 输出文件

| 文件 | 说明 |
|------|------|
| `comparison_report.md` | 科室对比报告（Markdown 格式） |
| `visualizations/comparison_radar.png` | 多科室雷达对比图 |
| `visualizations/comparison_scatter.png` | 保守度 vs 激进度散点图 |
| `visualizations/comparison_trend.png` | 稳定性趋势对比图 |

### 示例

```bash
# 对比三个科室
python main.py compare data/sample_department_reporting.csv \
  --departments 心内,呼吸,消化 \
  --output output/compare_3

# 对比内科和外科
python main.py compare data/sample_department_reporting.csv \
  --departments 心内,呼吸,骨科,普外 \
  --output output/medicine_vs_surgery
```

---

## baseline 命令

只为指定科室建立人格特征基线，不进行漂移检测。

### 命令格式

```bash
python main.py baseline <data_file> [options]
```

### 位置参数

| 参数 | 说明 |
|------|------|
| `data_file` | 输入数据文件路径（CSV 或 Excel 格式） |

### 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `--output`, `-o` | `output/baseline/` | 输出目录 |
| `--departments` | 全部科室 | 要建立基线的科室列表 |
| `--method` | `sliding` | 基线方法：`sliding`、`ema`、`quantile` |
| `--window` | `6` | 窗口大小 |

### 输出文件

| 文件 | 说明 |
|------|------|
| `baseline.json` | 基线数据（JSON 格式） |
| `visualizations/` | 基线可视化图表目录 |

### 示例

```bash
# 使用滑动窗口建立基线（默认）
python main.py baseline data/sample_department_reporting.csv \
  --departments 心内,呼吸 \
  --output output/baseline_sliding

# 使用 EMA 方法建立基线
python main.py baseline data/sample_department_reporting.csv \
  --departments 心内,呼吸 \
  --method ema \
  --output output/baseline_ema

# 使用分位数方法建立基线
python main.py baseline data/sample_department_reporting.csv \
  --departments 心内,呼吸 \
  --method quantile \
  --output output/baseline_quantile
```

---

## report 命令

基于已有的分析结果生成报告。

### 命令格式

```bash
python main.py report <results_file> [options]
```

### 位置参数

| 参数 | 说明 |
|------|------|
| `results_file` | 分析结果 JSON 文件路径 |

### 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `--output`, `-o` | `output/report/` | 输出目录 |
| `--type` | `full` | 报告类型：`full`、`summary`、`mutation`、`comparison` |
| `--format` | `markdown` | 输出格式：`markdown`、`json`、`all` |

### 输出文件

| 文件 | 说明 |
|------|------|
| `*.md` | Markdown 格式报告 |

### 示例

```bash
# 生成完整报告
python main.py report output/results.json \
  --output output/full_report \
  --type full

# 生成摘要报告
python main.py report output/results.json \
  --output output/summary_report \
  --type summary

# 生成突变预警报告
python main.py report output/results.json \
  --output output/mutation_report \
  --type mutation
```

---

## 输出文件说明

### analyze 命令输出结构

```
output/
├── report.md                    # 综合分析报告
├── results.json                 # 结构化分析结果
└── visualizations/
    ├── {科室名}_radar.png        # 单科室雷达图
    ├── {科室名}_timeline.png     # 人格突变时间线
    ├── conservatism_vs_aggression.png  # 保守度vs激进度散点图
    ├── stability_trend.png      # 稳定性趋势图
    └── drift_heatmap.png        # 漂移热力图
```

### compare 命令输出结构

```
output/
├── comparison_report.md         # 科室对比报告
└── visualizations/
    ├── comparison_radar.png     # 多科室雷达对比图
    ├── comparison_scatter.png   # 保守度vs激进度散点图
    └── comparison_trend.png     # 稳定性趋势对比图
```

### baseline 命令输出结构

```
output/
├── baseline.json                # 基线数据
└── visualizations/
    ├── {科室名}_{指标}_baseline.png  # 基线趋势图
    └── baseline_summary.png     # 基线汇总图
```

---

## 数据格式要求

### 输入文件格式

支持 CSV 和 Excel 格式，文件应包含以下列：

| 列名 | 说明 | 示例 |
|------|------|------|
| 科室名称 | 科室名称 | 心内、呼吸、骨科 |
| 上报日期 | 数据日期（YYYY-MM-DD） | 2024-01-01 |
| 门诊量 | 门诊患者数量 | 1200 |
| 住院量 | 住院患者数量 | 300 |
| 手术量 | 手术数量 | 50 |
| 床位使用率 | 床位使用百分比 | 85.5 |
| 院内感染率 | 感染发生百分比 | 1.2 |
| 平均住院日 | 平均住院天数 | 7.5 |
| 药品比例 | 药品收入占比 | 30.5 |
| 数据质量评分 | 数据完整度评分（0-100） | 95 |
| 修改频率 | 数据修改次数 | 2 |

详细格式说明请参考 [data_format.md](data_format.md)。

---

## 常见问题

### Q: 如何只分析单个科室？

```bash
python main.py analyze data/sample_department_reporting.csv \
  --departments 心内 \
  --output output/single
```

### Q: 如何生成带事件标注的时间线？

需要先创建事件文件（YAML/JSON/CSV 格式），然后在分析时加载：

```bash
python main.py analyze data/sample_department_reporting.csv \
  --events events.yaml \
  --output output/with_events
```

### Q: 如何调整漂移检测的敏感度？

修改配置文件中的漂移阈值参数：

```yaml
drift:
  psi_threshold: 0.1    # 降低阈值提高敏感度
  ks_alpha: 0.05        # 降低显著性水平提高敏感度
```

### Q: 输出报告是乱码怎么办？

确保终端编码设置为 UTF-8：

```bash
chcp 65001
python main.py analyze data/sample_department_reporting.csv
```

---

## 完整示例

### 1. 生成示例数据

```bash
python scripts/generate_sample_data.py
```

### 2. 快速分析

```bash
python main.py analyze data/sample_department_reporting.csv --output output/quick
```

### 3. 科室对比

```bash
python main.py compare data/sample_department_reporting.csv \
  --departments 心内,呼吸,骨科,普外 \
  --output output/department_compare
```

### 4. 自定义基线分析

```bash
python main.py analyze data/sample_department_reporting.csv \
  --departments 心内,呼吸 \
  --baseline-window 3 \
  --method ema \
  --config config/example.yaml \
  --output output/custom_analysis
```

### 5. 生成敏感性分析报告

```bash
python main.py analyze data/sample_department_reporting.csv \
  --departments 心内 \
  --output output/sensitivity \
  --sensitivity-analysis
```
