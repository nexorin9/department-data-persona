# 科室数据人格健康度画像

将科室数据上报行为拟人化为「数据人格」，建立基线并检测人格特征漂移（drift），帮助医院管理者早期发现科室层面的系统性风险。

## 功能特性

- **多维人格特征提取**：保守度、激进度、稳定性、波动度、异常回避倾向
- **基线建立**：滑动窗口基线、EMA基线、分位数基线三种方法
- **漂移检测**：PSI、KS test、EWMA控制图、CUSUM综合漂移评分
- **人格雷达图**：多维可视化对比
- **根因分析**：自动推断人格突变可能原因
- **Markdown报告**：生成结构化分析报告
- **JSON输出**：方便其他系统集成

## 输入数据

科室数据上报历史报表（CSV/Excel格式），包含：
- 科室名称
- 上报日期
- 各类指标（门诊量/住院量/手术量/床位使用率/院内感染率/平均住院日/药品比例等）
- 数据质量评分、修改频率

## 技术栈

- Python CLI
- pandas / numpy
- matplotlib / seaborn
- scikit-learn / scipy

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
# 生成示例数据
python scripts/generate_sample_data.py

# 分析数据
python main.py analyze data/sample_department_reporting.csv --output output/

# 对比科室（至少2个科室，逗号分隔）
python main.py compare data/sample_department_reporting.csv --departments 心内,呼吸,消化 --output output/compare/
```

## 命令说明

### analyze - 完整分析

```bash
python main.py analyze <数据文件> [选项]

选项:
  -o, --output OUTPUT      输出目录（默认: output）
  -w, --baseline-window WINDOW  基线窗口月数（默认: 6）
  -d, --departments DEPARTMENTS  指定科室（逗号分隔，默认: 所有科室）
  -f, --format {json,markdown,all}  输出格式（默认: all）
  --no-visualize           禁用可视化图表生成
  --clean                   自动清洗数据

示例:
  python main.py analyze data/sample.csv -o output/ -w 12
  python main.py analyze data/sample.csv -d 心内,呼吸 -f markdown
```

### compare - 科室对比

对比多个科室的人格画像，生成对比雷达图、散点图和差异分析报告。

```bash
python main.py compare <数据文件> [选项]

选项:
  -o, --output OUTPUT      输出目录（默认: output/compare）
  -d, --departments DEPARTMENTS  指定科室（逗号分隔，必填）
  -b, --baseline-file FILE  基线数据文件（可选）

示例:
  python main.py compare data/sample.csv -d 心内,呼吸
  python main.py compare data/sample.csv -d 心内,呼吸,消化 -o output/my_compare/
```

**输出文件：**
- `comparison_radar.png` - 多科室人格雷达对比图
- `comparison_scatter.png` - 保守度vs激进度散点图
- `comparison_report.md` - 科室对比报告（含评分表格和差异分析）

### baseline - 建立基线

仅建立人格基线，不进行漂移检测。

```bash
python main.py baseline <数据文件> [选项]

选项:
  -o, --output OUTPUT      输出目录（默认: output/baseline）
  -w, --window WINDOW     基线窗口月数（默认: 6）
  -m, --method {sliding,ema,quantile}  基线方法（默认: sliding）
  -d, --departments DEPARTMENTS  指定科室（逗号分隔，默认: 所有科室）
```

### report - 生成报告

从已有分析结果生成报告。

```bash
python main.py report <结果目录> [选项]

选项:
  -o, --output OUTPUT      输出目录（默认: output/report）
  -f, --format {json,markdown,all}  输出格式（默认: markdown）
```

## 输出说明

分析完成后，`--output` 目录下生成以下文件：

### 可视化图表
- `radar_chart.png` - 人格雷达图（单科室多维特征对比）
- `timeline.png` - 人格突变时间线（标注突变时间点）
- `stability_trend.png` - 稳定性趋势图（各维度评分随时间变化）
- `conservatism_vs_aggression.png` - 保守度vs激进度散点图（全科室分布）

### 报告文件
- `report.md` - Markdown综合报告（包含科室总览、突变预警、对比分析、优化建议）
- `results.json` - 结构化JSON结果（方便其他系统集成）

### compare 命令额外输出
- `comparison_radar.png` - 多科室人格雷达对比图
- `comparison_scatter.png` - 保守度vs激进度散点图
- `comparison_report.md` - 科室对比报告（含评分表格和差异分析）

## 常见问题

**Q: 输入数据格式是什么？**
A: 支持 CSV 或 Excel 格式。必需列：科室名称、日期。指标列为数值型（门诊量、住院量、手术量、床位使用率、院内感染率、平均住院日、药品比例等）。详情见 `docs/data_format.md`。

**Q: 如何选择基线窗口月数？**
A: 默认 6 个月，适用于短期趋势分析。如需检测长期基线漂移，可设置为 12 个月或更长。敏感性分析模块（`src/sensitivity_analyzer.py`）可帮助确定最优窗口。

**Q: 漂移检测的阈值如何调整？**
A: 配置文件 `config/example.yaml` 中可调整各检测方法的阈值（默认 PSI < 0.2 为稳定，0.2-0.25 为预警，> 0.25 为显著漂移）。

**Q: 支持哪些科室？**
A: 任意科室名称均可，只需数据中包含该列即可。内置示例数据包含：内科（心内、呼吸、神内、消化）、外科（骨科、普外、泌尿、神经外科）、急诊、ICU、妇产、儿科。

**Q: 如何理解保守度和激进度？**
- 保守度高：该科室数据变化幅度小，倾向于维持现状
- 激进度高：该科室数据增长/变化积极，倾向于主动调整
- 两者都低：可能是数据质量问题或过度平滑

**Q: 检测到人格突变后如何处理？**
A: 系统会自动生成根因分析报告（`root_cause_analyzer.py`），推断可能原因（人员变动、系统更换、考核压力、季节性因素等）。建议结合实际业务情况人工复核。

**Q: 可以对接其他系统吗？**
A: 可以。使用 `--format json` 输出结构化 JSON，或直接调用 `src/api_output.py` 模块获取分析结果。

**Q: 跨科室对比有什么限制？**
A: 对比命令至少需要 2 个科室，最多建议不超过 8 个（雷达图可视化效果最佳）。科室数据类型应尽量一致。

## 项目结构

```
department-data-persona/
├── src/                    # 源代码
│   ├── data_loader.py      # 数据加载
│   ├── persona_extractor.py # 人格特征提取
│   ├── baseline_builder.py # 基线建立
│   ├── drift_detector.py   # 漂移检测
│   ├── persona_profiler.py # 人格画像生成
│   ├── visualizer.py       # 可视化
│   ├── root_cause_analyzer.py # 根因分析
│   ├── report_generator.py # Markdown报告
│   ├── api_output.py       # JSON输出
│   ├── config.py            # 配置管理
│   └── cli.py              # 命令行入口
├── scripts/                # 脚本
│   ├── generate_sample_data.py # 示例数据生成
│   └── demo.py             # 演示脚本
├── config/                 # 配置文件
│   └── example.yaml
├── tests/                  # 单元测试
├── docs/                   # 文档
├── data/                   # 数据目录
├── output/                 # 输出目录
├── requirements.txt
└── README.md
```

## 算法说明

### 人格维度定义

| 维度 | 说明 |
|------|------|
| 保守度 | 数据变化的保守程度（变动幅度小 vs 激进调整） |
| 激进度 | 数据增长的激进程度（持续高增长 vs 保守持平） |
| 稳定性 | 数据修改频率和离散程度 |
| 波动度 | 指标的标准差/变异系数 |
| 异常回避倾向 | 数据是否刻意平滑异常值 |

### 漂移检测方法

- **PSI (Population Stability Index)**：比较实际分布 vs 基线分布的漂移程度
- **KS test**：非参数检验检测分布变化
- **EWMA**：指数加权移动平均控制图，检测持续小幅度漂移
- **CUSUM**：累积和控制图，检测累积偏移

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
