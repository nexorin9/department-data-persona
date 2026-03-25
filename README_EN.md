# Department Data Persona Health Profile

Anthropomorphizes department data reporting behavior as "data personas," establishing baselines and detecting personality drift to help hospital managers identify systemic risks at the department level early on.

## Features

- **Multi-dimensional Persona Feature Extraction**: Conservatism, aggression, stability, volatility, anomaly avoidance tendency
- **Baseline Establishment**: Sliding window baseline, EMA baseline, quantile baseline
- **Drift Detection**: PSI, KS test, EWMA control chart, CUSUM comprehensive drift score
- **Persona Radar Chart**: Multi-dimensional visualization comparison
- **Root Cause Analysis**: Automatically infer possible reasons for persona changes
- **Markdown Report**: Generate structured analysis reports
- **JSON Output**: Easy integration with other systems

## Input Data

Department data reporting historical reports (CSV/Excel format), containing:
- Department name
- Reporting date
- Various metrics (outpatient volume, inpatient volume, surgery volume, bed occupancy rate, nosocomial infection rate, average hospital stay, drug ratio, etc.)
- Data quality score, modification frequency

## Tech Stack

- Python CLI
- pandas / numpy
- matplotlib / seaborn
- scikit-learn / scipy

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Generate sample data
python scripts/generate_sample_data.py

# Analyze data
python main.py analyze data/sample_department_reporting.csv --output output/

# Compare departments (at least 2 departments, comma-separated)
python main.py compare data/sample_department_reporting.csv --departments 心内,呼吸,消化 --output output/compare/
```

## Command Reference

### analyze - Complete Analysis

```bash
python main.py analyze <data_file> [options]

Options:
  -o, --output OUTPUT      Output directory (default: output)
  -w, --baseline-window WINDOW  Baseline window months (default: 6)
  -d, --departments DEPARTMENTS  Specify departments (comma-separated, default: all)
  -f, --format {json,markdown,all}  Output format (default: all)
  --no-visualize           Disable visualization generation
  --clean                   Auto-clean data

Examples:
  python main.py analyze data/sample.csv -o output/ -w 12
  python main.py analyze data/sample.csv -d 心内,呼吸 -f markdown
```

### compare - Department Comparison

Compare persona profiles of multiple departments, generating comparison radar charts, scatter plots, and difference analysis reports.

```bash
python main.py compare <data_file> [options]

Options:
  -o, --output OUTPUT      Output directory (default: output/compare)
  -d, --departments DEPARTMENTS  Specify departments (comma-separated, required)
  -b, --baseline-file FILE  Baseline data file (optional)

Examples:
  python main.py compare data/sample.csv -d 心内,呼吸
  python main.py compare data/sample.csv -d 心内,呼吸,消化 -o output/my_compare/
```

**Output Files:**
- `comparison_radar.png` - Multi-department persona radar comparison chart
- `comparison_scatter.png` - Conservatism vs. Aggression scatter plot
- `comparison_report.md` - Department comparison report (including scoring table and difference analysis)

### baseline - Establish Baseline

Establish persona baseline only, without drift detection.

```bash
python main.py baseline <data_file> [options]

Options:
  -o, --output OUTPUT      Output directory (default: output/baseline)
  -w, --window WINDOW     Baseline window months (default: 6)
  -m, --method {sliding,ema,quantile}  Baseline method (default: sliding)
  -d, --departments DEPARTMENTS  Specify departments (comma-separated, default: all)
```

### report - Generate Report

Generate reports from existing analysis results.

```bash
python main.py report <results_directory> [options]

Options:
  -o, --output OUTPUT      Output directory (default: output/report)
  -f, --format {json,markdown,all}  Output format (default: markdown)
```

## Output Description

After analysis, the `--output` directory generates the following files:

### Visualization Charts
- `radar_chart.png` - Persona radar chart (single department multi-dimensional comparison)
- `timeline.png` - Persona change timeline (with change time points marked)
- `stability_trend.png` - Stability trend chart (dimension scores over time)
- `conservatism_vs_aggression.png` - Conservatism vs. Aggression scatter plot (all departments)

### Report Files
- `report.md` - Markdown comprehensive report (including department overview, change alerts, comparison analysis, optimization suggestions)
- `results.json` - Structured JSON results (easy integration with other systems)

### compare Command Additional Output
- `comparison_radar.png` - Multi-department persona radar comparison chart
- `comparison_scatter.png` - Conservatism vs. Aggression scatter plot
- `comparison_report.md` - Department comparison report (including scoring table and difference analysis)

## FAQ

**Q: What is the input data format?**
A: Supports CSV or Excel format. Required columns: department name, date. Metric columns should be numeric (outpatient volume, inpatient volume, surgery volume, bed occupancy rate, nosocomial infection rate, average hospital stay, drug ratio, etc.). See `docs/data_format.md` for details.

**Q: How to choose the baseline window months?**
A: Default 6 months, suitable for short-term trend analysis. For long-term baseline drift detection, set to 12 months or longer. The sensitivity analysis module (`src/sensitivity_analyzer.py`) can help determine the optimal window.

**Q: How to adjust drift detection thresholds?**
A: Thresholds for each detection method can be adjusted in the config file `config/example.yaml` (default: PSI < 0.2 stable, 0.2-0.25 warning, > 0.25 significant drift).

**Q: What departments are supported?**
A: Any department name works as long as the data contains that column. Built-in sample data includes: Internal Medicine (Cardiology, Respiratory, Neurology, Gastroenterology), Surgery (Orthopedics, General Surgery, Urology, Neurosurgery), Emergency, ICU, Obstetrics & Gynecology, Pediatrics.

**Q: How to interpret conservatism and aggression?**
- High conservatism: Small data change amplitude, tendency to maintain status quo
- High aggression: Active data growth/change, tendency to proactively adjust
- Both low: May indicate data quality issues or excessive smoothing

**Q: What to do after detecting a persona change?**
A: The system automatically generates a root cause analysis report (`root_cause_analyzer.py`) inferring possible causes (personnel changes, system replacements, assessment pressure, seasonal factors, etc.). It is recommended to manually review combined with actual business conditions.

**Q: Can it integrate with other systems?**
A: Yes. Use `--format json` to output structured JSON, or directly call the `src/api_output.py` module to get analysis results.

**Q: What are the limitations for cross-department comparison?**
A: The compare command requires at least 2 departments, maximum recommended 8 (best visualization effect for radar charts). Department data types should be as consistent as possible.

## Project Structure

```
department-data-persona/
├── src/                    # Source code
│   ├── data_loader.py      # Data loading
│   ├── persona_extractor.py # Persona feature extraction
│   ├── baseline_builder.py # Baseline establishment
│   ├── drift_detector.py   # Drift detection
│   ├── persona_profiler.py # Persona profile generation
│   ├── visualizer.py       # Visualization
│   ├── root_cause_analyzer.py # Root cause analysis
│   ├── report_generator.py # Markdown report
│   ├── api_output.py       # JSON output
│   ├── config.py            # Configuration management
│   └── cli.py              # CLI entry point
├── scripts/                # Scripts
│   ├── generate_sample_data.py # Sample data generation
│   └── demo.py             # Demo script
├── config/                 # Configuration files
│   └── example.yaml
├── tests/                  # Unit tests
├── docs/                   # Documentation
├── data/                   # Data directory
├── output/                 # Output directory
├── requirements.txt
└── README.md
```

## Algorithm Description

### Persona Dimension Definition

| Dimension | Description |
|-----------|-------------|
| Conservatism | Degree of data change conservatism (small variation vs. aggressive adjustment) |
| Aggression | Degree of data growth aggression (sustained high growth vs. conservative flatness) |
| Stability | Data modification frequency and dispersion |
| Volatility | Standard deviation / coefficient of variation of metrics |
| Anomaly Avoidance Tendency | Whether data deliberately smooths anomaly values |

### Drift Detection Methods

- **PSI (Population Stability Index)**: Compares drift degree of actual distribution vs. baseline distribution
- **KS test**: Non-parametric test to detect distribution changes
- **EWMA**: Exponentially Weighted Moving Average control chart, detects sustained small-magnitude drift
- **CUSUM**: Cumulative Sum control chart, detects cumulative shift

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
