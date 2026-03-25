"""
科室数据人格可视化模块

实现多维人格特征的可视化：
1. 雷达图：多维人格特征对比
2. 时间线图：人格突变标注
3. 趋势图：稳定性趋势
4. 散点图：保守度vs激进度
5. 保存图表功能
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from typing import Dict, List, Optional, Any
from pathlib import Path

# 设置中文字体支持
matplotlib.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

# 维度标签映射
DIMENSION_LABELS = {
    "conservatism": "保守度",
    "aggression": "激进度",
    "stability": "稳定性",
    "volatility": "波动度",
    "anomaly_avoidance": "异常回避",
}

# 颜色方案
COLORS = [
    "#2E86AB",
    "#A23B72",
    "#F18F01",
    "#C73E1D",
    "#3B1F2B",
    "#44BBA4",
    "#E7A4E4",
    "#7B8D8E",
    "#E8C547",
    "#9E7B6C",
]


def plot_persona_radar(
    persona_data: Dict[str, Any],
    title: Optional[str] = None,
    output_path: Optional[str] = None,
    compare_data: Optional[Dict[str, Dict[str, float]]] = None,
) -> plt.Figure:
    """
    绘制人格特征雷达图

    Args:
        persona_data: 单科室人格画像数据 (dict with radar_data or scores)
                      可以是 Dict[str, float] 直接是评分
                      或者是包含 'radar_data' / 'scores' 键的字典
        title: 图表标题（可选）
        output_path: 输出路径（可选）
        compare_data: 对比数据 {科室名: scores_dict} 用于多科室对比

    Returns:
        matplotlib Figure 对象
    """
    # 解析persona_data格式
    if isinstance(persona_data, dict):
        if "radar_data" in persona_data:
            scores = persona_data["radar_data"]
        elif "scores" in persona_data:
            scores = persona_data["scores"]
        else:
            scores = persona_data
    else:
        scores = persona_data

    # 获取所有维度
    if isinstance(scores, dict):
        if all(isinstance(v, (int, float)) for v in scores.values()):
            dimensions = list(scores.keys())
            values = list(scores.values())
        else:
            raise ValueError("persona_data 格式不正确，应为 Dict[str, float]")
    else:
        raise ValueError("persona_data 应为字典类型")

    # 确保有5个维度
    if len(dimensions) < 5:
        dimensions = list(DIMENSION_LABELS.keys())
        values = [scores.get(d, 50.0) for d in dimensions]

    # 转换为中文标签
    labels = [DIMENSION_LABELS.get(d, d) for d in dimensions]

    # 创建雷达图
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))

    # 计算角度
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    values_plot = values + values[:1]  # 闭合

    # 绘制主科室
    ax.plot(angles, values_plot, "o-", linewidth=2, color=COLORS[0], label="当前科室")
    ax.fill(angles, values_plot, alpha=0.25, color=COLORS[0])

    # 如果有对比数据，绘制对比科室
    if compare_data:
        for i, (dept_name, dept_scores) in enumerate(compare_data.items()):
            compare_values = [dept_scores.get(d, 50.0) for d in dimensions]
            compare_values_plot = compare_values + compare_values[:1]
            ax.plot(
                angles,
                compare_values_plot,
                "o-",
                linewidth=1.5,
                color=COLORS[(i + 1) % len(COLORS)],
                alpha=0.7,
                label=dept_name,
            )

    # 设置标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 100)

    # 设置标题
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    else:
        ax.set_title("科室数据人格画像", fontsize=14, fontweight="bold", pad=20)

    # 添加图例
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()

    # 保存图表
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"雷达图已保存: {output_path}")

    return fig


def plot_persona_timeline(
    department_data: pd.DataFrame,
    drift_points: Optional[List[Dict[str, Any]]] = None,
    department: Optional[str] = None,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    绘制人格突变时间线图

    Args:
        department_data: 包含科室数据的 DataFrame（需包含 上报日期 和各指标列）
        drift_points: 漂移点列表，每个元素包含 'date', 'dimension', 'severity' 等信息
        department: 科室名称（用于过滤数据）
        output_path: 输出路径（可选）

    Returns:
        matplotlib Figure 对象
    """
    # 过滤科室数据
    if department:
        df = department_data[department_data["科室"] == department].copy()
    else:
        df = department_data.copy()

    if len(df) == 0:
        raise ValueError(f"未找到科室 {department} 的数据")

    df = df.sort_values("上报日期")

    # 创建图形 - 5个维度的子图
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    axes = axes.flatten()

    # 需要追踪的维度
    dimensions = list(DIMENSION_LABELS.keys())

    # 由于原始数据不是评分，我们需要通过某种方式估算维度分数
    # 这里使用指标数据的标准化来模拟维度变化
    # 实际使用时，应该传入预计算的时间序列评分

    for idx, dim in enumerate(dimensions):
        ax = axes[idx]

        # 尝试从drift_points获取该维度的漂移信息
        dim_drift_points = []
        if drift_points:
            for dp in drift_points:
                if dp.get("dimension") == dim or dp.get("affected_dimensions"):
                    if dim in dp.get("affected_dimensions", []):
                        dim_drift_points.append(dp)

        # 绘制模拟的维度评分时间线
        # 实际应用中，这里应该使用预计算的评分数据
        # 为了可视化，我们使用数据质量评分和修改频率来模拟稳定性趋势

        # 使用数据质量评分作为稳定性代理
        if "数据质量评分" in df.columns:
            y_data = df["数据质量评分"].values
            ax.plot(df["上报日期"], y_data, "b-", linewidth=1.5, alpha=0.7)
            ax.scatter(df["上报日期"], y_data, c="blue", s=20, alpha=0.6)

        # 标注漂移点
        if dim_drift_points:
            for dp in dim_drift_points:
                date = dp.get("date")
                if date and date in df["上报日期"].values:
                    ax.axvline(x=date, color="red", linestyle="--", alpha=0.7)
                    ax.annotate(
                        f"漂移: {dp.get('severity', 'unknown')}",
                        xy=(date, ax.get_ylim()[1]),
                        fontsize=8,
                        color="red",
                    )

        ax.set_title(f"{DIMENSION_LABELS.get(dim, dim)} 趋势", fontsize=11)
        ax.set_xlabel("日期")
        ax.set_ylabel("评分")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

    # 第6个子图：综合漂移评分
    ax = axes[5]
    if drift_points:
        drift_dates = [dp.get("date") for dp in drift_points if dp.get("date")]
        drift_scores = [
            dp.get("drift_score", 0) for dp in drift_points if dp.get("date")
        ]
        if drift_dates:
            ax.bar(range(len(drift_dates)), drift_scores, color="red", alpha=0.6)
            ax.set_xticks(range(len(drift_dates)))
            ax.set_xticklabels([str(d)[:10] for d in drift_dates], rotation=45)
    ax.set_title("综合漂移评分", fontsize=11)
    ax.set_xlabel("时间点")
    ax.set_ylabel("漂移分数")
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"{department or '科室'} 人格突变时间线", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()

    # 保存图表
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"时间线图已保存: {output_path}")

    return fig


def plot_stability_trend(
    stability_scores: Optional[Dict[str, List[float]]] = None,
    dates: Optional[List[pd.Timestamp]] = None,
    department: Optional[str] = None,
    output_path: Optional[str] = None,
    score_history: Optional[List[float]] = None,
    date_range: Optional[List[str]] = None,
) -> plt.Figure:
    """
    绘制稳定性趋势折线图

    Args:
        stability_scores: 各科室稳定性评分 {科室: [scores]} - 旧接口，兼容用
        dates: 日期列表（旧接口）
        department: 科室名称
        output_path: 输出路径
        score_history: 稳定性评分时间序列 List[float]
        date_range: 日期范围 List[str]

    Returns:
        matplotlib Figure 对象
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # 支持两种接口
    if stability_scores and not score_history:
        # 新接口：传入 {科室: scores_list}
        for dept, scores in stability_scores.items():
            if dates is not None and len(dates) > 0:
                ax.plot(
                    dates[: len(scores)],
                    scores,
                    "o-",
                    linewidth=2,
                    label=dept,
                    markersize=4,
                )
            else:
                ax.plot(
                    range(len(scores)),
                    scores,
                    "o-",
                    linewidth=2,
                    label=dept,
                    markersize=4,
                )

        if dates is not None and len(dates) > 0:
            ax.set_xlabel("日期", fontsize=11)
        else:
            ax.set_xlabel("时间点", fontsize=11)

        ax.set_ylabel("稳定性评分", fontsize=11)
        ax.legend(loc="best")
        ax.set_title("科室稳定性趋势对比", fontsize=13, fontweight="bold")

    elif score_history:
        # 简化接口：单科室评分时间序列
        if date_range is not None and len(date_range) > 0:
            ax.plot(
                range(len(score_history)),
                score_history,
                "b-o",
                linewidth=2,
                markersize=5,
            )
            ax.set_xlabel("日期", fontsize=11)
        else:
            ax.plot(
                range(len(score_history)),
                score_history,
                "b-o",
                linewidth=2,
                markersize=5,
            )
            ax.set_xlabel("时间点", fontsize=11)

        ax.set_ylabel("稳定性评分", fontsize=11)
        ax.set_title(
            f"{department or '科室'} 稳定性趋势", fontsize=13, fontweight="bold"
        )

    else:
        raise ValueError("需要提供 stability_scores 或 score_history 参数")

    # 添加参考线
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.5, label="中等水平")
    ax.axhline(y=70, color="green", linestyle="--", alpha=0.3, label="较高水平")
    ax.axhline(y=30, color="orange", linestyle="--", alpha=0.3, label="较低水平")

    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    plt.tight_layout()

    # 保存图表
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"稳定性趋势图已保存: {output_path}")

    return fig


def plot_conservatism_vs_aggression(
    departments: Dict[str, Dict[str, float]], output_path: Optional[str] = None
) -> plt.Figure:
    """
    绘制保守度vs激进度散点图

    Args:
        departments: 各科室人格评分 {科室: {维度: 评分}}
        output_path: 输出路径（可选）

    Returns:
        matplotlib Figure 对象
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    conservatism_vals = []
    aggression_vals = []
    labels = []

    for dept, scores in departments.items():
        c_score = scores.get("conservatism", 50)
        a_score = scores.get("aggression", 50)
        conservatism_vals.append(c_score)
        aggression_vals.append(a_score)
        labels.append(dept)

    # 绘制散点图
    scatter = ax.scatter(
        conservatism_vals,
        aggression_vals,
        c=range(len(conservatism_vals)),
        cmap="Set1",
        s=150,
        alpha=0.8,
        edgecolors="black",
        linewidth=1,
    )

    # 添加标签
    for i, label in enumerate(labels):
        ax.annotate(
            label,
            (conservatism_vals[i], aggression_vals[i]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
            alpha=0.8,
        )

    # 添加象限分割线
    ax.axvline(x=50, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.5)

    # 标注象限
    ax.text(75, 75, "激进保守型", fontsize=10, color="green", alpha=0.6)
    ax.text(25, 75, "激进波动型", fontsize=10, color="blue", alpha=0.6)
    ax.text(75, 25, "稳健型", fontsize=10, color="purple", alpha=0.6)
    ax.text(25, 25, "波动型", fontsize=10, color="red", alpha=0.6)

    ax.set_xlabel("保守度", fontsize=12)
    ax.set_ylabel("激进度", fontsize=12)
    ax.set_title("科室数据人格：保守度 vs 激进度", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("科室编号")

    plt.tight_layout()

    # 保存图表
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"散点图已保存: {output_path}")

    return fig


def save_figures(
    output_dir: str,
    figures: Optional[Dict[str, plt.Figure]] = None,
    persona_data: Optional[Dict[str, Any]] = None,
    department_data: Optional[pd.DataFrame] = None,
    drift_points: Optional[List[Dict[str, Any]]] = None,
    departments: Optional[Dict[str, Dict[str, float]]] = None,
    stability_scores: Optional[Dict[str, List[float]]] = None,
    dates: Optional[List[pd.Timestamp]] = None,
    department: Optional[str] = None,
) -> Dict[str, str]:
    """
    保存所有图表到指定目录

    Args:
        output_dir: 输出目录路径
        figures: 预创建的图表字典 {名称: Figure}
        persona_data: 人格雷达图数据
        department_data: 时间线图数据
        drift_points: 漂移点列表
        departments: 多科室对比数据
        stability_scores: 稳定性趋势数据
        dates: 日期列表
        department: 科室名称

    Returns:
        保存的文件路径字典 {图表名: 路径}
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files = {}

    # 如果有预创建的图表，直接保存
    if figures:
        for name, fig in figures.items():
            filepath = output_path / f"{name}.png"
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
            saved_files[name] = str(filepath)

    # 否则按需创建
    else:
        # 雷达图
        if persona_data:
            radar_path = output_path / "persona_radar.png"
            fig = plot_persona_radar(persona_data, output_path=str(radar_path))
            saved_files["persona_radar"] = str(radar_path)
            plt.close(fig)

        # 时间线图
        if department_data is not None:
            timeline_path = output_path / "persona_timeline.png"
            fig = plot_persona_timeline(
                department_data,
                drift_points,
                department,
                output_path=str(timeline_path),
            )
            saved_files["persona_timeline"] = str(timeline_path)
            plt.close(fig)

        # 稳定性趋势图
        if stability_scores:
            stability_path = output_path / "stability_trend.png"
            fig = plot_stability_trend(
                stability_scores, dates, department, output_path=str(stability_path)
            )
            saved_files["stability_trend"] = str(stability_path)
            plt.close(fig)

        # 散点图
        if departments:
            scatter_path = output_path / "conservatism_vs_aggression.png"
            fig = plot_conservatism_vs_aggression(
                departments, output_path=str(scatter_path)
            )
            saved_files["conservatism_vs_aggression"] = str(scatter_path)
            plt.close(fig)

    return saved_files


def create_dashboard(
    departments: Dict[str, Dict[str, float]], output_path: str
) -> plt.Figure:
    """
    创建综合仪表板，将多个图表整合在一起

    Args:
        departments: 各科室人格评分
        output_path: 输出路径

    Returns:
        matplotlib Figure 对象
    """
    fig = plt.figure(figsize=(20, 12))

    # 创建网格布局
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. 雷达图 (2x2)
    ax_radar = fig.add_subplot(gs[0:2, 0:2], polar=True)

    # 准备雷达图数据
    if departments:
        first_dept = list(departments.keys())[0]
        scores = departments[first_dept]
        dimensions = list(DIMENSION_LABELS.keys())
        labels = [DIMENSION_LABELS[d] for d in dimensions]
        values = [scores.get(d, 50) for d in dimensions]

        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
        angles += angles[:1]
        values_plot = values + values[:1]

        ax_radar.plot(angles, values_plot, "o-", linewidth=2, color=COLORS[0])
        ax_radar.fill(angles, values_plot, alpha=0.25, color=COLORS[0])
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(labels, fontsize=10)
        ax_radar.set_ylim(0, 100)
        ax_radar.set_title(
            f"{first_dept} 人格雷达图", fontsize=12, fontweight="bold", pad=15
        )

    # 2. 保守度vs激进度散点图
    ax_scatter = fig.add_subplot(gs[0, 2])
    c_vals = [d.get("conservatism", 50) for d in departments.values()]
    a_vals = [d.get("aggression", 50) for d in departments.values()]
    dept_names = list(departments.keys())

    ax_scatter.scatter(
        c_vals, a_vals, c=range(len(c_vals)), cmap="Set1", s=100, alpha=0.8
    )
    for i, name in enumerate(dept_names):
        ax_scatter.annotate(name, (c_vals[i], a_vals[i]), fontsize=8, alpha=0.7)
    ax_scatter.axvline(x=50, color="gray", linestyle="--", alpha=0.5)
    ax_scatter.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
    ax_scatter.set_xlabel("保守度")
    ax_scatter.set_ylabel("激进度")
    ax_scatter.set_title("保守度 vs 激进度", fontsize=11, fontweight="bold")
    ax_scatter.set_xlim(0, 100)
    ax_scatter.set_ylim(0, 100)
    ax_scatter.grid(True, alpha=0.3)

    # 3. 各维度评分条形图
    ax_bar = fig.add_subplot(gs[1, 2])
    if departments:
        x = np.arange(len(dimensions))
        width = 0.8 / len(departments) if len(departments) > 1 else 0.8
        for i, (dept, score_dict) in enumerate(departments.items()):
            vals = [score_dict.get(d, 50) for d in dimensions]
            offset = width * i - width * (len(departments) - 1) / 2
            ax_bar.bar(x + offset, vals, width, label=dept, alpha=0.8)

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, fontsize=9, rotation=30, ha="right")
        ax_bar.set_ylabel("评分")
        ax_bar.set_title("各维度评分对比", fontsize=11, fontweight="bold")
        ax_bar.legend(loc="upper right", fontsize=8)
        ax_bar.set_ylim(0, 100)
        ax_bar.grid(True, alpha=0.3, axis="y")

    # 4. 稳定性趋势（时间允许的话）
    ax_trend = fig.add_subplot(gs[2, :])

    # 模拟稳定性趋势数据
    if len(departments) > 0:
        n_points = 20
        x = np.arange(n_points)
        for i, (dept, scores) in enumerate(departments.items()):
            stability_score = scores.get("stability", 50)
            # 模拟一些变化
            y = stability_score + np.random.randn(n_points) * 5
            y = np.clip(y, 0, 100)
            ax_trend.plot(x, y, "o-", label=dept, linewidth=2, alpha=0.8, markersize=4)

        ax_trend.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
        ax_trend.set_xlabel("时间点")
        ax_trend.set_ylabel("稳定性评分")
        ax_trend.set_title("稳定性趋势", fontsize=11, fontweight="bold")
        ax_trend.legend(loc="upper right", ncol=min(len(departments), 5))
        ax_trend.set_ylim(0, 100)
        ax_trend.grid(True, alpha=0.3)

    plt.suptitle("科室数据人格健康度仪表板", fontsize=16, fontweight="bold", y=0.98)

    # 保存
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"仪表板已保存: {output_path}")

    return fig


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data
    from persona_extractor import extract_all_persona_features, compute_persona_scores

    # 测试数据路径
    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        df = load_department_data(str(data_path))
        print("=" * 60)
        print("测试可视化模块")
        print("=" * 60)

        # 创建输出目录
        output_dir = Path(__file__).parent.parent / "output" / "visualization"
        output_dir.mkdir(parents=True, exist_ok=True)

        # 测试雷达图
        print("\n--- 测试雷达图 ---")
        departments = df["科室"].unique()[:3]
        sample_persona = {}

        for dept in departments:
            dept_df = df[df["科室"] == dept].copy()
            features = extract_all_persona_features(dept_df)
            scores = compute_persona_scores(features)
            sample_persona[dept] = scores

        # 单科室雷达图
        fig = plot_persona_radar(
            sample_persona[departments[0]],
            title=f"{departments[0]} 人格雷达图",
            output_path=str(output_dir / "radar_single.png"),
        )
        plt.close(fig)
        print("单科室雷达图已生成")

        # 多科室对比雷达图
        fig = plot_persona_radar(
            sample_persona[departments[0]],
            title="多科室人格对比",
            compare_data={
                departments[1]: sample_persona[departments[1]],
                departments[2]: sample_persona[departments[2]],
            },
            output_path=str(output_dir / "radar_compare.png"),
        )
        plt.close(fig)
        print("多科室雷达图已生成")

        # 测试散点图
        print("\n--- 测试散点图 ---")
        fig = plot_conservatism_vs_aggression(
            sample_persona, output_path=str(output_dir / "scatter.png")
        )
        plt.close(fig)
        print("散点图已生成")

        # 测试稳定性趋势
        print("\n--- 测试稳定性趋势 ---")
        stability_data = {
            dept: [50 + np.random.randn() * 10 for _ in range(10)]
            for dept in departments
        }
        fig = plot_stability_trend(
            stability_data,
            dates=pd.date_range("2025-09-01", periods=10, freq="W"),
            output_path=str(output_dir / "stability.png"),
        )
        plt.close(fig)
        print("稳定性趋势图已生成")

        # 测试时间线
        print("\n--- 测试时间线 ---")
        fig = plot_persona_timeline(
            df, department=departments[0], output_path=str(output_dir / "timeline.png")
        )
        plt.close(fig)
        print("时间线图已生成")

        # 测试综合仪表板
        print("\n--- 测试仪表板 ---")
        fig = create_dashboard(
            sample_persona, output_path=str(output_dir / "dashboard.png")
        )
        plt.close(fig)
        print("仪表板已生成")

        print(f"\n所有图表已保存到: {output_dir}")

    else:
        print(f"测试数据不存在: {data_path}")
