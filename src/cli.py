"""
科室数据人格画像 CLI 主入口

命令行接口，支持：
- analyze: 分析数据并生成完整报告
- baseline: 只建立基线不检测漂移
- compare: 对比多个科室人格画像
- report: 生成综合分析报告（Markdown格式）
"""

import argparse
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import load_department_data, get_data_summary, clean_data
from persona_extractor import extract_all_persona_features, compute_persona_scores
from persona_profiler import generate_multi_department_profiles, PersonaProfile
from root_cause_analyzer import analyze_department_root_cause
from visualizer import (
    plot_persona_radar,
    plot_persona_timeline,
    plot_conservatism_vs_aggression,
)


def setup_parser() -> argparse.ArgumentParser:
    """设置命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description="科室数据人格画像分析工具 - 将科室数据上报行为拟人化为「数据人格」",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python -m src.cli analyze data/sample.csv --output output/
  python -m src.cli baseline data/sample.csv --window 12
  python -m src.cli compare data/sample.csv --departments 心内,呼吸
  python -m src.cli report output/ --format markdown
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # analyze 命令
    analyze_parser = subparsers.add_parser("analyze", help="分析数据并生成完整报告")
    analyze_parser.add_argument(
        "data_file", type=str, help="数据文件路径（CSV 或 Excel）"
    )
    analyze_parser.add_argument(
        "--output", "-o", type=str, default="output", help="输出目录（默认: output）"
    )
    analyze_parser.add_argument(
        "--baseline-window",
        "-w",
        type=int,
        default=6,
        help="基线窗口大小（月数，默认: 6）",
    )
    analyze_parser.add_argument(
        "--departments",
        "-d",
        type=str,
        default=None,
        help="指定科室（逗号分隔，默认: 所有科室）",
    )
    analyze_parser.add_argument(
        "--format",
        "-f",
        type=str,
        choices=["json", "markdown", "all"],
        default="all",
        help="输出格式（默认: all）",
    )
    analyze_parser.add_argument(
        "--no-visualize", action="store_true", help="禁用可视化图表生成"
    )
    analyze_parser.add_argument("--clean", action="store_true", help="自动清洗数据")

    # baseline 命令
    baseline_parser = subparsers.add_parser("baseline", help="建立基线不检测漂移")
    baseline_parser.add_argument(
        "data_file", type=str, help="数据文件路径（CSV 或 Excel）"
    )
    baseline_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output/baseline",
        help="输出目录（默认: output/baseline）",
    )
    baseline_parser.add_argument(
        "--window", "-w", type=int, default=6, help="基线窗口大小（默认: 6）"
    )
    baseline_parser.add_argument(
        "--method",
        "-m",
        type=str,
        choices=["sliding", "ema", "quantile"],
        default="sliding",
        help="基线建立方法（默认: sliding）",
    )
    baseline_parser.add_argument(
        "--departments",
        "-d",
        type=str,
        default=None,
        help="指定科室（逗号分隔，默认: 所有科室）",
    )

    # compare 命令
    compare_parser = subparsers.add_parser("compare", help="对比多个科室人格画像")
    compare_parser.add_argument(
        "data_file", type=str, help="数据文件路径（CSV 或 Excel）"
    )
    compare_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output/compare",
        help="输出目录（默认: output/compare）",
    )
    compare_parser.add_argument(
        "--departments",
        "-d",
        type=str,
        required=True,
        help="指定科室（逗号分隔，必填）",
    )
    compare_parser.add_argument(
        "--baseline-file", "-b", type=str, default=None, help="基线数据文件（可选）"
    )

    # report 命令
    report_parser = subparsers.add_parser("report", help="生成综合分析报告")
    report_parser.add_argument("input_dir", type=str, help="分析结果目录")
    report_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output/report",
        help="输出目录（默认: output/report）",
    )
    report_parser.add_argument(
        "--format",
        "-f",
        type=str,
        choices=["json", "markdown", "all"],
        default="markdown",
        help="输出格式（默认: markdown）",
    )

    return parser


def cmd_analyze(args) -> int:
    """执行 analyze 命令"""
    data_file = Path(args.data_file)
    if not data_file.exists():
        print(f"错误: 数据文件不存在: {data_file}")
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] 加载数据: {data_file}")
    df = load_department_data(str(data_file))

    # 数据清洗
    if args.clean:
        print("[*] 清洗数据...")
        df = clean_data(df)

    # 数据摘要
    summary = get_data_summary(df)
    print(
        f"[*] 数据摘要: {summary['departments']} 个科室, {summary['total_rows']} 条记录"
    )
    print(
        f"[*] 日期范围: {summary['date_range']['start']} ~ {summary['date_range']['end']}"
    )

    # 解析科室列表
    if args.departments:
        departments = [d.strip() for d in args.departments.split(",")]
    else:
        departments = df["科室"].unique().tolist()

    print(f"[*] 分析科室: {', '.join(departments)}")

    # 生成画像
    print("[*] 生成人格画像...")
    profiles = generate_multi_department_profiles(df, departments)

    # 构建基线
    print(f"[*] 构建历史基线（窗口={args.baseline_window}）...")
    baseline_scores = _build_baselines(df, departments, args.baseline_window)

    # 漂移检测
    print("[*] 检测人格漂移...")
    drift_results = _detect_drifts(df, departments, baseline_scores)

    # 根因分析
    print("[*] 分析突变根因...")
    causation_results = _analyze_causes(profiles, drift_results, baseline_scores)

    # 生成报告
    print("[*] 生成分析报告...")
    if args.format in ["json", "all"]:
        _save_json_report(profiles, drift_results, causation_results, output_dir)

    if args.format in ["markdown", "all"]:
        _save_markdown_report(profiles, drift_results, causation_results, output_dir)

    # 可视化
    if not args.no_visualize:
        print("[*] 生成可视化图表...")
        _generate_visualizations(profiles, df, drift_results, output_dir)

    print(f"\n[✓] 分析完成！结果保存在: {output_dir}")
    return 0


def cmd_baseline(args) -> int:
    """执行 baseline 命令"""
    data_file = Path(args.data_file)
    if not data_file.exists():
        print(f"错误: 数据文件不存在: {data_file}")
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] 加载数据: {data_file}")
    df = load_department_data(str(data_file))

    # 解析科室列表
    if args.departments:
        departments = [d.strip() for d in args.departments.split(",")]
    else:
        departments = df["科室"].unique().tolist()

    print(f"[*] 科室: {', '.join(departments)}")
    print(f"[*] 基线方法: {args.method}")
    print(f"[*] 窗口大小: {args.window}")

    # 构建基线
    baselines = _build_baselines(df, departments, args.window, method=args.method)

    # 保存基线结果
    baseline_file = output_dir / "baselines.json"
    with open(baseline_file, "w", encoding="utf-8") as f:
        json.dump(baselines, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n[✓] 基线建立完成！结果保存在: {baseline_file}")
    return 0


def cmd_compare(args) -> int:
    """执行 compare 命令"""
    data_file = Path(args.data_file)
    if not data_file.exists():
        print(f"错误: 数据文件不存在: {data_file}")
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    departments = [d.strip() for d in args.departments.split(",")]
    if len(departments) < 2:
        print("错误: 对比至少需要 2 个科室")
        return 1

    print(f"[*] 加载数据: {data_file}")
    df = load_department_data(str(data_file))

    print(f"[*] 对比科室: {', '.join(departments)}")

    # 生成多科室画像
    print("[*] 生成人格画像...")
    profiles = generate_multi_department_profiles(df, departments)

    # 生成对比图
    print("[*] 生成对比可视化...")
    _generate_comparison_visualization(profiles, output_dir)

    # 生成对比报告
    _generate_comparison_report(profiles, output_dir)

    print(f"\n[✓] 对比完成！结果保存在: {output_dir}")
    return 0


def cmd_report(args) -> int:
    """执行 report 命令"""
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"错误: 输入目录不存在: {input_dir}")
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] 从 {input_dir} 加载分析结果...")

    # 加载已有结果
    profiles = {}
    drift_results = {}
    causation_results = {}

    results_file = input_dir / "results.json"
    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            profiles = data.get("profiles", {})
            drift_results = data.get("drift_results", {})
            causation_results = data.get("causation_results", {})

    # 生成报告
    if args.format in ["json", "all"]:
        report_file = output_dir / "report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "profiles": profiles,
                    "drift_results": drift_results,
                    "causation_results": causation_results,
                },
                f,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

    if args.format in ["markdown", "all"]:
        report_file = output_dir / "report.md"
        report_content = _generate_summary_markdown(
            profiles, drift_results, causation_results
        )
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_content)

    print(f"\n[✓] 报告生成完成！结果保存在: {output_dir}")
    return 0


def _build_baselines(
    df, departments: List[str], window_size: int, method: str = "sliding"
) -> Dict[str, Dict[str, float]]:
    """构建科室基线"""
    baselines = {}

    for dept in departments:
        dept_df = df[df["科室"] == dept].copy()
        if len(dept_df) == 0:
            continue

        # 提取特征
        features = extract_all_persona_features(dept_df)
        scores = compute_persona_scores(features)

        # 使用前半部分数据建立基线
        mid = len(dept_df) // 2
        baseline_df = dept_df.iloc[:mid]

        if len(baseline_df) > 0:
            baseline_features = extract_all_persona_features(baseline_df)
            baseline_scores = compute_persona_scores(baseline_features)
            baselines[dept] = baseline_scores
        else:
            baselines[dept] = scores

    return baselines


def _detect_drifts(
    df, departments: List[str], baseline_scores: Dict[str, Dict[str, float]]
) -> Dict[str, Any]:
    """检测人格漂移"""
    results = {}

    for dept in departments:
        dept_df = df[df["科室"] == dept].copy()
        if len(dept_df) == 0:
            continue

        features = extract_all_persona_features(dept_df)
        scores = compute_persona_scores(features)

        baseline = baseline_scores.get(dept)
        if baseline:
            # 计算漂移
            changes = {}
            for dim in scores:
                if dim in baseline:
                    change = scores[dim] - baseline[dim]
                    changes[dim] = {
                        "current": scores[dim],
                        "baseline": baseline[dim],
                        "change": change,
                    }

            # 综合漂移评分
            drift_score = (
                sum(abs(c["change"]) for c in changes.values()) / len(changes) / 100
            )
            has_drift = drift_score > 0.15

            results[dept] = {
                "has_drift": has_drift,
                "drift_score": drift_score,
                "changes": changes,
            }

    return results


def _analyze_causes(
    profiles: Dict[str, PersonaProfile],
    drift_results: Dict[str, Any],
    baseline_scores: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """分析突变根因"""
    results = {}

    for dept, profile in profiles.items():
        drift = drift_results.get(dept, {})
        baseline = baseline_scores.get(dept)

        if drift.get("has_drift", False) and baseline:
            mutation_details = {
                "changes": drift.get("changes", {}),
                "severity": "moderate"
                if drift.get("drift_score", 0) > 0.2
                else "minor",
            }

            causation = analyze_department_root_cause(dept, mutation_details, None)
            results[dept] = {
                "causes": [
                    {
                        "category": cause.category.value,
                        "confidence": cause.confidence,
                        "description": cause.description,
                    }
                    for cause in causation.inferred_causes
                ],
                "primary_cause": causation.primary_cause.category.value
                if causation.primary_cause
                else "unknown",
            }

    return results


def _save_json_report(
    profiles: Dict[str, PersonaProfile],
    drift_results: Dict[str, Any],
    causation_results: Dict[str, Any],
    output_dir: Path,
) -> None:
    """保存 JSON 格式报告"""
    results = {
        "profiles": {
            dept: {
                "scores": profile.scores,
                "radar_data": profile.radar_data,
                "mutation_status": profile.mutation_status,
                "summary": profile.summary,
            }
            for dept, profile in profiles.items()
        },
        "drift_results": drift_results,
        "causation_results": causation_results,
    }

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)


def _save_markdown_report(
    profiles: Dict[str, PersonaProfile],
    drift_results: Dict[str, Any],
    causation_results: Dict[str, Any],
    output_dir: Path,
) -> None:
    """保存 Markdown 格式报告"""
    lines = []
    lines.append("# 科室数据人格分析报告\n")

    # 总览
    lines.append("## 总览\n")
    total = len(profiles)
    drift_count = sum(1 for d in drift_results.values() if d.get("has_drift", False))
    lines.append(f"- 分析科室数: {total}")
    lines.append(f"- 检测到漂移: {drift_count} 个科室")
    lines.append("")

    # 漂移预警
    if drift_count > 0:
        lines.append("## ⚠️ 漂移预警\n")
        for dept, drift in drift_results.items():
            if drift.get("has_drift", False):
                score = drift.get("drift_score", 0)
                lines.append(f"### {dept}")
                lines.append(f"- 漂移评分: {score:.2f}")
                lines.append(
                    f"- 严重程度: {'严重' if score > 0.25 else '中等' if score > 0.15 else '轻度'}"
                )
                lines.append("")

    # 各科室详情
    lines.append("## 科室人格画像\n")
    for dept, profile in profiles.items():
        lines.append(f"### {dept}\n")
        lines.append(f"**人格状态**: {profile.mutation_status}\n")
        lines.append("\n**评分**:\n")
        for dim, score in profile.scores.items():
            lines.append(f"- {dim}: {score:.1f}")
        lines.append("")
        lines.append(profile.summary)
        lines.append("\n---\n")

    # 根因分析
    if causation_results:
        lines.append("## 根因分析\n")
        for dept, cause in causation_results.items():
            lines.append(f"### {dept}\n")
            lines.append(f"**主要原因**: {cause.get('primary_cause', '未知')}\n")
            lines.append("\n**可能原因**:\n")
            for c in cause.get("causes", []):
                lines.append(
                    f"- {c['category']} (置信度: {c['confidence']:.2f}): {c['description']}"
                )
            lines.append("")

    with open(output_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _generate_visualizations(
    profiles: Dict[str, PersonaProfile],
    df,
    drift_results: Dict[str, Any],
    output_dir: Path,
) -> None:
    """生成可视化图表"""
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    # 雷达图 - 每个科室
    for dept, profile in profiles.items():
        radar_path = viz_dir / f"{dept}_radar.png"
        plot_persona_radar(
            profile.radar_data, title=f"{dept}人格画像", output_path=str(radar_path)
        )

    # 漂移科室对比雷达图
    drift_depts = [d for d, r in drift_results.items() if r.get("has_drift", False)]
    if len(drift_depts) > 1:
        compare_data = {dept: profiles[dept].scores for dept in drift_depts[:5]}
        plot_persona_radar(
            profiles[list(compare_data.keys())[0]].radar_data,
            title="漂移科室对比",
            output_path=str(viz_dir / "drift_comparison_radar.png"),
            compare_data=compare_data,
        )

    # 保守度 vs 激进度散点图
    dept_scores = {dept: p.scores for dept, p in profiles.items()}
    plot_conservatism_vs_aggression(
        dept_scores, output_path=str(viz_dir / "conservatism_vs_aggression.png")
    )

    # 时间线图
    for dept in list(profiles.keys())[:3]:
        dept_df = df[df["科室"] == dept].sort_values("上报日期")
        changes = drift_results.get(dept, {}).get("changes", {})
        # 构建漂移点列表（需要 dict 格式）
        drift_pts = []
        for dim, change_info in changes.items():
            if abs(change_info.get("change", 0)) > 10:
                drift_pts.append(
                    {
                        "dimension": dim,
                        "current": change_info.get("current", 0),
                        "baseline": change_info.get("baseline", 0),
                        "severity": abs(change_info.get("change", 0)) / 100,
                    }
                )
        if len(drift_pts) > 0:
            plot_persona_timeline(
                dept_df,
                drift_points=drift_pts,
                department=dept,
                output_path=str(viz_dir / f"{dept}_timeline.png"),
            )


def _generate_comparison_visualization(
    profiles: Dict[str, PersonaProfile], output_dir: Path
) -> None:
    """生成对比可视化"""
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    if len(profiles) < 2:
        return

    compare_data = {dept: p.scores for dept, p in profiles.items()}
    first_dept = list(profiles.keys())[0]

    plot_persona_radar(
        profiles[first_dept].radar_data,
        title="科室人格对比",
        output_path=str(viz_dir / "comparison_radar.png"),
        compare_data=compare_data,
    )

    plot_conservatism_vs_aggression(
        compare_data, output_path=str(viz_dir / "comparison_scatter.png")
    )


def _generate_comparison_report(
    profiles: Dict[str, PersonaProfile], output_dir: Path
) -> str:
    """生成对比报告"""
    lines = []
    lines.append("# 科室人格对比报告\n")

    depts = list(profiles.keys())
    lines.append(f"## 对比科室: {', '.join(depts)}\n")

    # 评分对比表
    lines.append("## 评分对比\n")
    lines.append("| 维度 | " + " | ".join(depts) + " |")
    lines.append("|" + "|".join(["---"] * (len(depts) + 1)) + "|")

    dimensions = [
        "conservatism",
        "aggression",
        "stability",
        "volatility",
        "anomaly_avoidance",
    ]
    for dim in dimensions:
        row = [dim]
        for dept in depts:
            row.append(f"{profiles[dept].scores.get(dim, 0):.1f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")

    # 差异分析
    lines.append("## 差异分析\n")
    for i, dept1 in enumerate(depts):
        for dept2 in depts[i + 1 :]:
            p1, p2 = profiles[dept1], profiles[dept2]
            diffs = []
            for dim in dimensions:
                d1 = p1.scores.get(dim, 0)
                d2 = p2.scores.get(dim, 0)
                if abs(d1 - d2) > 15:
                    diffs.append(f"{dim}: {d1:.1f} vs {d2:.1f}")

            if diffs:
                lines.append(f"### {dept1} vs {dept2}\n")
                for diff in diffs:
                    lines.append(f"- {diff}")
                lines.append("")

    report_path = output_dir / "comparison_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return str(report_path)


def _generate_summary_markdown(
    profiles: Dict[str, PersonaProfile],
    drift_results: Dict[str, Any],
    causation_results: Dict[str, Any],
) -> str:
    """生成汇总 Markdown 报告"""
    lines = []
    lines.append("# 科室数据人格分析汇总报告\n")

    # 汇总信息
    total = len(profiles)
    drift_count = sum(1 for d in drift_results.values() if d.get("has_drift", False))

    lines.append("## 汇总\n")
    lines.append(f"- 分析科室数: {total}")
    lines.append(f"- 检测到漂移: {drift_count}")
    lines.append("")

    # 漂移列表
    if drift_count > 0:
        lines.append("## 漂移科室\n")
        for dept, drift in drift_results.items():
            if drift.get("has_drift", False):
                lines.append(f"- {dept} (评分: {drift.get('drift_score', 0):.2f})")
        lines.append("")

    return "\n".join(lines)


def main():
    """主入口"""
    parser = setup_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    # 根据子命令调用对应函数
    if args.command == "analyze":
        return cmd_analyze(args)
    elif args.command == "baseline":
        return cmd_baseline(args)
    elif args.command == "compare":
        return cmd_compare(args)
    elif args.command == "report":
        return cmd_report(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
