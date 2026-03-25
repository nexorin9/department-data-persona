"""
科室数据人格分析 Markdown 报告生成模块

生成科室人格分析的综合 Markdown 格式报告：
1. 总览摘要
2. 单科室报告
3. 突变预警列表
4. 科室对比表格
5. 优化建议
"""

from typing import Dict, Optional, Any
from pathlib import Path
from datetime import datetime


def generate_overall_summary(persona_results: Dict[str, Any]) -> str:
    """
    生成总览摘要

    Args:
        persona_results: 包含以下键的字典
            - profiles: Dict[str, PersonaProfile] 科室画像
            - drift_results: Dict[str, Any] 漂移检测结果
            - causation_results: Dict[str, Any] 根因分析结果

    Returns:
        str: Markdown 格式的总览摘要
    """
    profiles = persona_results.get("profiles", {})
    drift_results = persona_results.get("drift_results", {})
    causation_results = persona_results.get("causation_results", {})

    lines = []
    lines.append("# 科室数据人格健康度分析报告")
    lines.append("")
    lines.append(f"**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 一、总览摘要")
    lines.append("")

    # 统计信息
    total_departments = len(profiles)
    drift_count = sum(1 for d in drift_results.values() if d.get("has_drift", False))
    causation_count = len(causation_results)

    lines.append(f"- **分析科室数**：{total_departments} 个")
    lines.append(
        f"- **检测到人格漂移**：{drift_count} 个科室（占比 {drift_count / total_departments * 100:.1f}%）"
        if total_departments > 0
        else "- **检测到人格漂移**：0 个"
    )
    lines.append(f"- **完成根因分析**：{causation_count} 个科室")
    lines.append("")

    # 人格类型分布
    if profiles:
        persona_types = {}
        for profile in profiles.values():
            if hasattr(profile, "mutation_status"):
                status = profile.mutation_status
            else:
                status = profile.get("mutation_status", "unknown")
            persona_types[status] = persona_types.get(status, 0) + 1

        lines.append("### 人格状态分布")
        lines.append("")
        for status, count in sorted(persona_types.items()):
            pct = count / total_departments * 100
            lines.append(f"- **{status}**：{count} 个科室（{pct:.1f}%）")
        lines.append("")

    # 漂移严重程度分布
    if drift_results:
        severity_dist = {"major": 0, "moderate": 0, "minor": 0, "none": 0}
        for drift in drift_results.values():
            score = drift.get("drift_score", 0)
            if score > 0.25:
                severity_dist["major"] += 1
            elif score > 0.15:
                severity_dist["moderate"] += 1
            elif score > 0:
                severity_dist["minor"] += 1
            else:
                severity_dist["none"] += 1

        lines.append("### 漂移严重程度分布")
        lines.append("")
        for severity, count in severity_dist.items():
            if count > 0:
                severity_label = {
                    "major": "严重",
                    "moderate": "中等",
                    "minor": "轻度",
                    "none": "无漂移",
                }
                lines.append(
                    f"- **{severity_label.get(severity, severity)}**：{count} 个科室"
                )
        lines.append("")

    # 总体评价
    lines.append("### 总体评价")
    lines.append("")
    if drift_count == 0:
        lines.append("✅ **整体稳定**：所有科室数据人格表现正常，未检测到显著漂移。")
    elif drift_count <= total_departments * 0.2:
        lines.append(
            "⚠️ **需要注意**：少数科室（{:.1f}%）出现人格漂移，建议关注。".format(
                drift_count / total_departments * 100
            )
        )
    elif drift_count <= total_departments * 0.5:
        lines.append(
            "⚠️ **较多漂移**：约 {:.1f}% 的科室出现人格漂移，建议深入分析原因。".format(
                drift_count / total_departments * 100
            )
        )
    else:
        lines.append(
            "🚨 **大范围漂移**：超过半数科室出现人格漂移，可能存在系统性因素，建议全面排查。"
        )
    lines.append("")

    return "\n".join(lines)


def generate_department_report(persona: Any) -> str:
    """
    生成单科室人格报告

    Args:
        persona: PersonaProfile 对象或包含类似属性的字典

    Returns:
        str: Markdown 格式的单科室报告
    """
    lines = []

    # 提取属性（兼容字典和对象）
    if isinstance(persona, dict):
        department = persona.get("department", "未知科室")
        scores = persona.get("scores", {})
        radar_data = persona.get("radar_data", {})
        mutation_status = persona.get("mutation_status", "unknown")
        mutation_details = persona.get("mutation_details", {})
        summary = persona.get("summary", "")
        timestamp = persona.get("timestamp")
    else:
        department = persona.department
        scores = persona.scores
        radar_data = persona.radar_data
        mutation_status = persona.mutation_status
        mutation_details = persona.mutation_details
        summary = persona.summary
        timestamp = persona.timestamp

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 二、科室分析：{department}")
    lines.append("")

    # 基本信息
    lines.append("### 2.1 基本信息")
    lines.append("")
    lines.append(f"- **科室名称**：{department}")
    lines.append(f"- **数据人格状态**：{_get_status_label(mutation_status)}")
    if timestamp:
        if hasattr(timestamp, "strftime"):
            lines.append(f"- **最近数据日期**：{timestamp.strftime('%Y-%m-%d')}")
        else:
            lines.append(f"- **最近数据日期**：{timestamp}")
    lines.append("")

    # 多维评分
    lines.append("### 2.2 人格特征评分")
    lines.append("")

    # 评分维度映射
    dim_labels = {
        "conservatism": "保守度",
        "aggression": "激进度",
        "stability": "稳定性",
        "volatility": "波动度",
        "anomaly_avoidance": "异常回避",
    }

    if scores:
        lines.append("| 维度 | 评分 | 等级 | 说明 |")
        lines.append("|------|------|------|------|")

        for dim, label in dim_labels.items():
            score = scores.get(dim, 50)
            level = _get_score_level(score)
            desc = _get_score_description(dim, score)
            lines.append(f"| {label} | {score:.1f} | {level} | {desc} |")

        lines.append("")

    # 雷达图数据（如果可用）
    if radar_data:
        lines.append("### 2.3 雷达图数据")
        lines.append("")
        lines.append("```")
        for label, value in radar_data.items():
            bar = "█" * int(value / 5)
            lines.append(f"{label}: {value:.1f} {bar}")
        lines.append("```")
        lines.append("")

    # 突变详情
    if mutation_details and mutation_details.get("detected", False):
        lines.append("### 2.4 人格突变详情")
        lines.append("")

        mutation_type = mutation_details.get("mutation_type", "unknown")
        severity = mutation_details.get("severity", "unknown")
        affected_dims = mutation_details.get("affected_dimensions", [])

        type_labels = {
            "sudden": "突发型",
            "gradual": "渐进型",
            "oscillation": "振荡型",
            "none": "无",
        }

        severity_labels = {
            "major": "严重",
            "moderate": "中等",
            "minor": "轻度",
            "none": "无",
        }

        lines.append(f"- **突变类型**：{type_labels.get(mutation_type, mutation_type)}")
        lines.append(f"- **严重程度**：{severity_labels.get(severity, severity)}")
        lines.append(
            f"- **受影响维度**：{', '.join(affected_dims) if affected_dims else '无'}"
        )

        # 变化详情
        changes = mutation_details.get("changes", {})
        if changes:
            lines.append("")
            lines.append("**各维度变化详情**：")
            lines.append("")
            lines.append("| 维度 | 基线值 | 当前值 | 变化 | 变化率 |")
            lines.append("|------|--------|--------|------|--------|")

            for dim, change_info in changes.items():
                if isinstance(change_info, dict):
                    baseline = change_info.get("baseline", 0)
                    current = change_info.get("current", 0)
                    change = change_info.get("change", 0)
                    change_ratio = change_info.get("change_ratio", 0)
                    label = dim_labels.get(dim, dim)
                    change_str = f"+{change:.1f}" if change > 0 else f"{change:.1f}"
                    ratio_str = (
                        f"+{change_ratio * 100:.1f}%"
                        if change_ratio > 0
                        else f"{change_ratio * 100:.1f}%"
                    )
                    lines.append(
                        f"| {label} | {baseline:.1f} | {current:.1f} | {change_str} | {ratio_str} |"
                    )

        lines.append("")

    # 文字摘要
    if summary:
        lines.append("### 2.5 人格画像摘要")
        lines.append("")
        lines.append(summary)
        lines.append("")

    return "\n".join(lines)


def generate_mutation_alerts(drift_results: Dict[str, Any]) -> str:
    """
    生成突变预警列表

    Args:
        drift_results: 漂移检测结果字典 {科室名: 结果}

    Returns:
        str: Markdown 格式的突变预警列表
    """
    lines = []

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、人格突变预警")
    lines.append("")

    if not drift_results:
        lines.append("*暂无漂移数据*")
        return "\n".join(lines)

    # 筛选有漂移的科室
    drift_depts = {
        dept: result
        for dept, result in drift_results.items()
        if result.get("has_drift", False)
    }

    if not drift_depts:
        lines.append("✅ **未检测到显著人格漂移**")
        lines.append("")
        lines.append("所有科室的数据人格表现均在正常范围内。")
        return "\n".join(lines)

    # 按严重程度排序
    sorted_depts = sorted(
        drift_depts.items(), key=lambda x: x[1].get("drift_score", 0), reverse=True
    )

    # 预警统计
    major_count = sum(1 for _, r in sorted_depts if r.get("drift_score", 0) > 0.25)
    moderate_count = sum(
        1 for _, r in sorted_depts if 0.15 < r.get("drift_score", 0) <= 0.25
    )
    minor_count = sum(1 for _, r in sorted_depts if r.get("drift_score", 0) <= 0.15)

    lines.append("### 3.1 预警统计")
    lines.append("")
    lines.append(f"- 🚨 **严重预警**：{major_count} 个科室")
    lines.append(f"- ⚠️ **中等预警**：{moderate_count} 个科室")
    lines.append(f"- 📊 **轻度预警**：{minor_count} 个科室")
    lines.append("")

    # 预警列表
    lines.append("### 3.2 预警详情")
    lines.append("")

    for i, (dept, result) in enumerate(sorted_depts, 1):
        score = result.get("drift_score", 0)
        changes = result.get("changes", {})

        # 严重程度标签
        if score > 0.25:
            severity_icon = "🚨"
            severity_label = "严重"
        elif score > 0.15:
            severity_icon = "⚠️"
            severity_label = "中等"
        else:
            severity_icon = "📊"
            severity_label = "轻度"

        lines.append(f"#### {severity_icon} {i}. {dept}（{severity_label}）")
        lines.append("")
        lines.append(f"- **漂移评分**：{score:.3f}（0-1，越高表示漂移越严重）")

        # 主要变化维度
        if changes:
            sorted_changes = sorted(
                changes.items(),
                key=lambda x: abs(x[1].get("change", 0))
                if isinstance(x[1], dict)
                else 0,
                reverse=True,
            )[:3]

            lines.append("- **主要变化**：")
            for dim, change_info in sorted_changes:
                if isinstance(change_info, dict):
                    change = change_info.get("change", 0)
                    dim_label = {
                        "conservatism": "保守度",
                        "aggression": "激进度",
                        "stability": "稳定性",
                        "volatility": "波动度",
                        "anomaly_avoidance": "异常回避",
                    }.get(dim, dim)
                    change_str = f"+{change:.1f}" if change > 0 else f"{change:.1f}"
                    lines.append(f"  - {dim_label}：{change_str}")
        lines.append("")

    # 高风险科室提醒
    if major_count > 0:
        lines.append("### 3.3 高风险科室提醒")
        lines.append("")
        lines.append("以下科室漂移严重，建议优先进行根因分析：")
        lines.append("")
        for dept, result in sorted_depts:
            if result.get("drift_score", 0) > 0.25:
                lines.append(
                    f"- **{dept}**（评分：{result.get('drift_score', 0):.3f}）"
                )
        lines.append("")

    return "\n".join(lines)


def generate_comparison_table(profiles: Dict[str, Any]) -> str:
    """
    生成科室对比表格

    Args:
        profiles: 科室画像字典 {科室名: PersonaProfile}

    Returns:
        str: Markdown 格式的对比表格
    """
    lines = []

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 四、科室人格对比")
    lines.append("")

    if not profiles:
        lines.append("*暂无科室数据*")
        return "\n".join(lines)

    departments = list(profiles.keys())

    # 维度标签
    dim_labels = {
        "conservatism": "保守度",
        "aggression": "激进度",
        "stability": "稳定性",
        "volatility": "波动度",
        "anomaly_avoidance": "异常回避",
    }

    # 评分对比表
    lines.append("### 4.1 人格特征评分对比")
    lines.append("")

    # 表头
    header = (
        ["| 科室 |"]
        + [f"{label} |" for label in dim_labels.values()]
        + ["| 人格类型 |"]
    )
    separator = ["|------|"] + [":------:|" for _ in dim_labels] + ["|------|"]
    lines.append("".join(header))
    lines.append("".join(separator))

    # 数据行
    for dept in departments:
        profile = profiles[dept]
        if isinstance(profile, dict):
            scores = profile.get("scores", {})
        else:
            scores = profile.scores

        # 计算人格类型
        persona_type = _classify_persona_type(scores)

        row = [f"| {dept} |"]
        for dim in dim_labels.keys():
            score = scores.get(dim, 50)
            row.append(f" {score:.1f} |")
        row.append(f" {persona_type} |")
        lines.append("".join(row))

    lines.append("")

    # 差异分析
    lines.append("### 4.2 显著差异维度")
    lines.append("")

    if len(departments) >= 2:
        # 计算两两之间的最大差异
        pairwise_diffs = _analyze_pairwise_differences(profiles, dim_labels)
        if pairwise_diffs:
            for dept_pair, diffs in pairwise_diffs.items():
                lines.append(f"**{dept_pair}**：")
                for dim, values in diffs.items():
                    lines.append(
                        f"- {dim}：{values[0]:.1f} vs {values[1]:.1f}（差值 {abs(values[0] - values[1]):.1f}）"
                    )
                lines.append("")
        else:
            lines.append("*各科室人格特征无显著差异*")
            lines.append("")
    else:
        lines.append("*对比需要至少2个科室*")
        lines.append("")

    # 人格类型分布
    lines.append("### 4.3 人格类型分布")
    lines.append("")

    type_counts = {}
    for profile in profiles.values():
        if isinstance(profile, dict):
            scores = profile.get("scores", {})
        else:
            scores = profile.scores
        persona_type = _classify_persona_type(scores)
        type_counts[persona_type] = type_counts.get(persona_type, 0) + 1

    for ptype, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        pct = count / len(profiles) * 100
        lines.append(f"- **{ptype}**：{count} 个科室（{pct:.1f}%）")

    lines.append("")

    return "\n".join(lines)


def generate_recommendations(analysis: Dict[str, Any]) -> str:
    """
    生成优化建议

    Args:
        analysis: 分析结果字典，包含：
            - drift_results: 漂移检测结果
            - causation_results: 根因分析结果
            - profiles: 科室画像

    Returns:
        str: Markdown 格式的优化建议
    """
    lines = []

    drift_results = analysis.get("drift_results", {})
    causation_results = analysis.get("causation_results", {})

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 五、优化建议")
    lines.append("")

    # 无漂移时的建议
    drift_count = sum(1 for d in drift_results.values() if d.get("has_drift", False))

    if drift_count == 0:
        lines.append("### 5.1 保持优势")
        lines.append("")
        lines.append("✅ 所有科室数据人格表现稳定，建议：")
        lines.append("")
        lines.append("- 继续保持当前数据上报规范")
        lines.append("- 定期监控人格特征变化")
        lines.append("- 关注季节性业务波动对数据的影响")
        lines.append("")
        return "\n".join(lines)

    # 有漂移时的建议
    lines.append("### 5.1 针对科室的建议")
    lines.append("")

    # 按根因分类建议
    cause_categories = {}
    for dept, causation in causation_results.items():
        if isinstance(causation, dict):
            primary = causation.get("primary_cause", "unknown")
        else:
            primary = (
                causation.primary_cause.category.value
                if causation.primary_cause
                else "unknown"
            )

        if primary not in cause_categories:
            cause_categories[primary] = []
        cause_categories[primary].append(dept)

    # 按原因类别生成建议
    category_suggestions = {
        "人员变动": {
            "icon": "👤",
            "suggestion": "建议与科室数据负责人确认近期是否有人员变动，若有新人员入职，建议安排数据上报培训。",
        },
        "系统更换": {
            "icon": "💻",
            "suggestion": "建议确认科室近期是否有HIS/报表系统升级，如有较大变更，建议重新建立数据人格基线。",
        },
        "考核压力": {
            "icon": "📊",
            "suggestion": "建议关注该科室考核指标完成情况，必要时进行数据真实性核查。",
        },
        "季节性因素": {
            "icon": "📅",
            "suggestion": "建议结合日历分析突变时间点是否与节假日、季度交替等时间吻合，确认为正常波动后可作为基线调整依据。",
        },
        "政策变化": {
            "icon": "📋",
            "suggestion": "建议向医院管理部门确认是否有新的数据上报要求或考核政策变化，如有政策变更需同步更新基线。",
        },
        "数据口径变化": {
            "icon": "📐",
            "suggestion": "建议核查该科室是否有收到关于指标定义或计算口径变更的通知，如有口径变化需要重新校准基线。",
        },
        "未知原因": {
            "icon": "❓",
            "suggestion": "建议深入调查突变原因，可结合科室访谈、历史数据回顾等方式分析。",
        },
    }

    for cause, depts in cause_categories.items():
        info = category_suggestions.get(cause, category_suggestions["未知原因"])
        lines.append(f"#### {info['icon']} {cause}")
        lines.append("")
        lines.append(f"涉及科室：{', '.join(depts)}")
        lines.append("")
        lines.append(f"**建议措施**：{info['suggestion']}")
        lines.append("")

    # 整体建议
    lines.append("### 5.2 整体改进建议")
    lines.append("")

    suggestions = [
        (
            "完善数据上报规范",
            "建议在全院范围内强调数据上报的规范性和一致性，减少因理解差异导致的数据人格差异。",
        ),
        ("建立定期监控机制", "建议每月进行一次数据人格健康度检查，及早发现潜在问题。"),
        (
            "加强数据质量培训",
            "建议针对数据上报频繁出问题的科室开展专项培训，提升数据管理水平。",
        ),
        (
            "优化基线更新策略",
            "建议在发生重大事件（如系统升级、政策变化）后及时更新基线，确保监控有效性。",
        ),
    ]

    for title, desc in suggestions:
        lines.append(f"- **{title}**：{desc}")

    lines.append("")

    # 后续行动建议
    lines.append("### 5.3 建议后续行动")
    lines.append("")
    lines.append("| 优先级 | 行动项 | 负责部门 | 完成时限 |")
    lines.append("|--------|--------|----------|----------|")

    high_priority = [
        dept for dept, r in drift_results.items() if r.get("drift_score", 0) > 0.25
    ]
    if high_priority:
        lines.append(
            f"| 高 | 根因分析：{', '.join(high_priority)} | 医务科/信息科 | 1周内 |"
        )

    if drift_count > 0:
        lines.append(f"| 中 | 更新基线：{drift_count}个科室 | 信息科 | 2周内 |")

    lines.append("| 低 | 完善上报规范 | 医务科 | 1个月内 |")
    lines.append("")

    return "\n".join(lines)


def generate_full_report(
    persona_results: Dict[str, Any], output_path: Optional[str] = None
) -> str:
    """
    生成完整的 Markdown 分析报告

    Args:
        persona_results: 包含 profiles, drift_results, causation_results 的字典
        output_path: 可选，输出文件路径

    Returns:
        str: 完整的 Markdown 报告内容
    """
    sections = []

    # 1. 总览摘要
    sections.append(generate_overall_summary(persona_results))

    # 2. 各科室详情
    profiles = persona_results.get("profiles", {})
    for dept, profile in profiles.items():
        sections.append(generate_department_report(profile))

    # 3. 突变预警
    drift_results = persona_results.get("drift_results", {})
    sections.append(generate_mutation_alerts(drift_results))

    # 4. 科室对比
    sections.append(generate_comparison_table(profiles))

    # 5. 优化建议
    sections.append(generate_recommendations(persona_results))

    # 页脚
    sections.append("---")
    sections.append("")
    sections.append(
        "*报告生成时间：{}*".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    sections.append("")
    sections.append("---")

    full_report = "\n".join(sections)

    # 如果指定了输出路径，保存文件
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(full_report)

    return full_report


def save_report_to_file(
    content: str, output_dir: str, filename: str = "department_persona_report.md"
) -> str:
    """
    保存报告内容到文件

    Args:
        content: 报告内容
        output_dir: 输出目录
        filename: 文件名

    Returns:
        str: 保存的文件路径
    """
    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return str(output_path)


# ============ 辅助函数 ============


def _get_status_label(status: str) -> str:
    """获取状态标签"""
    labels = {
        "stable": "✅ 稳定",
        "minor_drift": "📊 轻度漂移",
        "major_drift": "🚨 严重漂移",
        "unknown": "❓ 未知",
    }
    return labels.get(status, status)


def _get_score_level(score: float) -> str:
    """获取评分等级"""
    if score >= 70:
        return "高"
    elif score >= 40:
        return "中"
    else:
        return "低"


def _get_score_description(dim: str, score: float) -> str:
    """获取评分描述"""
    descriptions = {
        "conservatism": {
            "high": "数据调整谨慎，变动幅度小",
            "mid": "调整幅度适中",
            "low": "数据调整大胆，敢于大幅修改",
        },
        "aggression": {
            "high": "增长追求激进，持续高目标",
            "mid": "增长预期适中",
            "low": "增长保守，倾向于维持现状",
        },
        "stability": {
            "high": "数据表现非常稳定",
            "mid": "数据稳定性中等",
            "low": "数据波动较大",
        },
        "volatility": {
            "high": "数据起伏剧烈",
            "mid": "波动程度适中",
            "low": "波动平缓",
        },
        "anomaly_avoidance": {
            "high": "数据平滑度高，可能存在人工修饰",
            "mid": "平滑程度适中",
            "low": "数据自然，允许异常值存在",
        },
    }

    dim_desc = descriptions.get(dim, {})
    if score >= 65:
        level = "high"
    elif score >= 45:
        level = "mid"
    else:
        level = "low"

    return dim_desc.get(level, "")


def _classify_persona_type(scores: Dict[str, float]) -> str:
    """根据评分分类人格类型"""
    c = scores.get("conservatism", 50)
    a = scores.get("aggression", 50)
    s = scores.get("stability", 50)
    v = scores.get("volatility", 50)
    aa = scores.get("anomaly_avoidance", 50)

    # 高稳定 + 高保守 + 低波动 = 稳健型
    if s > 65 and c > 55 and v < 45:
        return "稳健型"
    # 高激进度 + 高波动 = 激进型
    elif a > 65 and v > 55:
        return "激进型"
    # 高异常回避 = 完美主义型
    elif aa > 65:
        return "完美主义型"
    # 低稳定 + 低保守 = 波动型
    elif s < 40 and c < 45:
        return "波动型"
    # 均衡型
    else:
        return "均衡型"


def _analyze_pairwise_differences(
    profiles: Dict[str, Any], dim_labels: Dict[str, str]
) -> Dict[str, Dict[str, tuple]]:
    """分析两两科室之间的显著差异"""
    differences = {}
    departments = list(profiles.keys())

    threshold = 15  # 差异阈值

    for i, dept1 in enumerate(departments):
        for dept2 in departments[i + 1 :]:
            profile1 = profiles[dept1]
            profile2 = profiles[dept2]

            if isinstance(profile1, dict):
                scores1 = profile1.get("scores", {})
            else:
                scores1 = profile1.scores

            if isinstance(profile2, dict):
                scores2 = profile2.get("scores", {})
            else:
                scores2 = profile2.scores

            significant_diffs = {}
            for dim in dim_labels.keys():
                s1 = scores1.get(dim, 50)
                s2 = scores2.get(dim, 50)
                if abs(s1 - s2) >= threshold:
                    dim_label = dim_labels.get(dim, dim)
                    significant_diffs[dim_label] = (s1, s2)

            if significant_diffs:
                differences[f"{dept1} vs {dept2}"] = significant_diffs

    return differences


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from persona_profiler import generate_persona_profile
    from data_loader import load_department_data

    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        df = load_department_data(str(data_path))

        print("=" * 60)
        print("测试报告生成模块")
        print("=" * 60)

        # 生成示例报告
        departments = df["科室"].unique()[:3]

        profiles = {}
        for dept in departments:
            profile = generate_persona_profile(df, dept)
            profiles[dept] = profile

        # 模拟漂移结果
        drift_results = {
            dept: {"has_drift": False, "drift_score": 0.1} for dept in departments
        }
        drift_results[departments[0]] = {"has_drift": True, "drift_score": 0.28}

        # 模拟根因分析结果
        causation_results = {
            departments[0]: {
                "causes": [
                    {
                        "category": "人员变动",
                        "confidence": 0.65,
                        "description": "推测有新人员接手",
                    }
                ],
                "primary_cause": "人员变动",
            }
        }

        persona_results = {
            "profiles": profiles,
            "drift_results": drift_results,
            "causation_results": causation_results,
        }

        # 生成总览
        print("\n--- 总览摘要 ---")
        print(generate_overall_summary(persona_results))

        # 生成单科室报告
        print("\n--- 单科室报告 ---")
        print(generate_department_report(profiles[departments[0]]))

        # 生成预警列表
        print("\n--- 突变预警 ---")
        print(generate_mutation_alerts(drift_results))

        # 生成对比表
        print("\n--- 对比表格 ---")
        print(generate_comparison_table(profiles))

        # 生成建议
        print("\n--- 优化建议 ---")
        print(generate_recommendations(persona_results))

    else:
        print(f"测试数据不存在: {data_path}")
