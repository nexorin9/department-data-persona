"""
科室数据人格突变根因分析模块

当检测到人格突变时，自动推断可能原因：
- 人员变动（稳定性↑+保守度↑）
- 系统更换（波动度↑）
- 考核压力（异常回避↑）
- 季节性因素（周期性模式）
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum


class CauseCategory(Enum):
    """原因类别"""

    PERSONNEL_CHANGE = "人员变动"
    SYSTEM_CHANGE = "系统更换"
    ASSESSMENT_PRESSURE = "考核压力"
    SEASONAL_FACTOR = "季节性因素"
    POLICY_CHANGE = "政策变化"
    DATA_DEFINITION_CHANGE = "数据口径变化"
    EXTERNAL_SHOCK = "外部冲击"
    UNKNOWN = "未知原因"


@dataclass
class Cause:
    """推断原因"""

    category: CauseCategory
    confidence: float  # 0-1
    description: str
    evidence: List[str]
    recommendation: str


@dataclass
class CausationResult:
    """根因分析结果"""

    department: str
    mutation_summary: str
    inferred_causes: List[Cause]
    primary_cause: Optional[Cause]
    context_details: Dict[str, Any]


def analyze_mutation_context(
    department: str,
    mutation_details: Dict[str, Any],
    historical_scores: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """
    分析突变上下文，构建用于推断原因的特征

    Args:
        department: 科室名称
        mutation_details: 突变详情（从 persona_profiler 获取）
        historical_scores: 可选，历史评分时间序列 {维度: [分数列表]}

    Returns:
        突变上下文分析结果
    """
    context = {
        "department": department,
        "mutation_detected": mutation_details.get("detected", False),
        "mutation_type": mutation_details.get("mutation_type", "none"),
        "severity": mutation_details.get("severity", "none"),
        "affected_dimensions": mutation_details.get("affected_dimensions", []),
        "changes": mutation_details.get("changes", {}),
    }

    if not context["mutation_detected"] or not context["changes"]:
        context["analysis_available"] = False
        return context

    context["analysis_available"] = True

    # 提取变化特征
    changes = context["changes"]
    if isinstance(changes, dict):
        # 计算各维度的变化方向和幅度
        change_vectors = {}
        for dim, change_info in changes.items():
            if isinstance(change_info, dict):
                change_vectors[dim] = {
                    "current": change_info.get("current", 50),
                    "baseline": change_info.get("baseline", 50),
                    "change": change_info.get("change", 0),
                    "change_ratio": change_info.get("change_ratio", 0),
                }

        context["change_vectors"] = change_vectors

        # 汇总变化方向
        total_positive = sum(1 for v in change_vectors.values() if v["change"] > 0)
        total_negative = sum(1 for v in change_vectors.values() if v["change"] < 0)
        total_dims = len(change_vectors)

        context["change_direction"] = {
            "positive_count": total_positive,
            "negative_count": total_negative,
            "direction_ratio": total_positive / total_dims if total_dims > 0 else 0.5,
            "avg_change_magnitude": np.mean(
                [abs(v["change"]) for v in change_vectors.values()]
            )
            if change_vectors
            else 0,
        }

        # 判断突变模式
        if total_positive >= total_dims * 0.6:
            context["mutation_pattern"] = "upward_shift"
        elif total_negative >= total_dims * 0.6:
            context["mutation_pattern"] = "downward_shift"
        else:
            context["mutation_pattern"] = "mixed"

    return context


def infer_causes(context: Dict[str, Any]) -> List[Cause]:
    """
    基于突变特征推断可能原因

    Args:
        context: analyze_mutation_context 返回的上下文

    Returns:
        推断的原因列表（按置信度排序）
    """
    if not context.get("analysis_available", False):
        return []

    causes: List[Cause] = []
    change_vectors = context.get("change_vectors", {})
    mutation_pattern = context.get("mutation_pattern", "mixed")

    if not change_vectors:
        return causes

    # ---- 原因1：人员变动 ----
    # 特征：稳定性↑ + 保守度↑（人员变动初期倾向于保守稳定）
    cause = _infer_personnel_change(change_vectors, mutation_pattern)
    if cause:
        causes.append(cause)

    # ---- 原因2：系统更换 ----
    # 特征：波动度↑（新系统上线初期数据波动增大）
    cause = _infer_system_change(change_vectors)
    if cause:
        causes.append(cause)

    # ---- 原因3：考核压力 ----
    # 特征：异常回避↑ + 稳定性↑（为达考核目标而平滑数据）
    cause = _infer_assessment_pressure(change_vectors)
    if cause:
        causes.append(cause)

    # ---- 原因4：季节性因素 ----
    # 特征：激进度变化呈现周期性（年末冲量、季节性业务波动）
    cause = _infer_seasonal_factor(change_vectors, context)
    if cause:
        causes.append(cause)

    # ---- 原因5：政策变化 ----
    # 特征：多维度同时变化（政策导致整体数据模式改变）
    cause = _infer_policy_change(change_vectors, context)
    if cause:
        causes.append(cause)

    # ---- 原因6：数据口径变化 ----
    # 特征：波动度↑ + 异常回避变化（口径调整导致数据分布变化）
    cause = _infer_data_definition_change(change_vectors)
    if cause:
        causes.append(cause)

    # 按置信度排序
    causes.sort(key=lambda c: c.confidence, reverse=True)

    return causes


def _infer_personnel_change(
    change_vectors: Dict[str, Dict[str, float]], mutation_pattern: str
) -> Optional[Cause]:
    """推断人员变动"""
    stability_change = change_vectors.get("stability", {}).get("change", 0)
    conservatism_change = change_vectors.get("conservatism", {}).get("change", 0)
    volatility_change = change_vectors.get("volatility", {}).get("change", 0)

    evidence = []
    confidence = 0.0

    # 稳定性↑ + 保守度↑ → 可能是新人员接手，初期保守
    if stability_change > 5:
        evidence.append(f"稳定性评分上升 {stability_change:.1f} 分（新人员可能更谨慎）")
        confidence += 0.25

    if conservatism_change > 5:
        evidence.append(
            f"保守度评分上升 {conservatism_change:.1f} 分（数据调整趋于保守）"
        )
        confidence += 0.25

    # 波动度↓ 配合上述特征，人员变动可能性更高
    if volatility_change < -5:
        evidence.append(
            f"波动度评分下降 {abs(volatility_change):.1f} 分（数据更加平稳）"
        )
        confidence += 0.15

    # 一致性变化（全部向上或全部向下）支持人员变动假设
    if mutation_pattern in ("upward_shift", "downward_shift"):
        evidence.append(f"各维度呈现{mutation_pattern}模式，符合人员变动特征")
        confidence += 0.15

    if confidence < 0.3:
        return None

    return Cause(
        category=CauseCategory.PERSONNEL_CHANGE,
        confidence=min(0.9, confidence),
        description="推测该科室发生了人员变动（如换岗、新人接手、负责人调整等），新人员尚未建立稳定的数据上报风格。",
        evidence=evidence,
        recommendation="建议与科室数据负责人确认近期是否有人员变动，若确认有新人员入职，可安排数据上报培训以尽快建立规范。",
    )


def _infer_system_change(
    change_vectors: Dict[str, Dict[str, float]],
) -> Optional[Cause]:
    """推断系统更换"""
    volatility_change = change_vectors.get("volatility", {}).get("change", 0)
    stability_change = change_vectors.get("stability", {}).get("change", 0)

    evidence = []
    confidence = 0.0

    # 波动度↑ + 稳定性↓ → 可能是新系统上线
    if volatility_change > 10:
        evidence.append(
            f"波动度评分大幅上升 {volatility_change:.1f} 分（数据波动显著增强）"
        )
        confidence += 0.35

    if stability_change < -10:
        evidence.append(
            f"稳定性评分下降 {abs(stability_change):.1f} 分（数据离散程度增大）"
        )
        confidence += 0.25

    # 波动度上升是最核心的信号
    if volatility_change < 5 and stability_change > -5:
        return None

    if confidence < 0.3:
        return None

    return Cause(
        category=CauseCategory.SYSTEM_CHANGE,
        confidence=min(0.85, confidence),
        description="推测该科室的数据上报系统或统计口径近期发生了变更（如HIS系统升级、报表模板更换等），导致数据波动特征发生改变。",
        evidence=evidence,
        recommendation="建议确认科室近期是否有信息科安排的HIS/报表系统升级，并核对数据口径是否一致。如系统变更影响较大，建议重新建立基线。",
    )


def _infer_assessment_pressure(
    change_vectors: Dict[str, Dict[str, float]],
) -> Optional[Cause]:
    """推断考核压力"""
    anomaly_avoidance_change = change_vectors.get("anomaly_avoidance", {}).get(
        "change", 0
    )
    stability_change = change_vectors.get("stability", {}).get("change", 0)
    conservatism_change = change_vectors.get("conservatism", {}).get("change", 0)

    evidence = []
    confidence = 0.0

    # 异常回避↑ → 可能是为达考核目标而平滑数据
    if anomaly_avoidance_change > 10:
        evidence.append(
            f"异常回避评分上升 {anomaly_avoidance_change:.1f} 分（数据平滑度异常增高）"
        )
        confidence += 0.4

    if stability_change > 5:
        evidence.append(f"稳定性评分上升 {stability_change:.1f} 分（数据过于规律）")
        confidence += 0.15

    if conservatism_change > 5:
        evidence.append(f"保守度评分上升 {conservatism_change:.1f} 分（调整幅度变小）")
        confidence += 0.1

    if confidence < 0.35:
        return None

    return Cause(
        category=CauseCategory.ASSESSMENT_PRESSURE,
        confidence=min(0.8, confidence),
        description="推测该科室近期面临较大的考核压力（如等级评审、绩效指标考核等），数据出现异常平滑或刻意修饰迹象。",
        evidence=evidence,
        recommendation="建议关注该科室考核指标完成情况，必要时进行数据真实性核查。若处于等级评审或大型考核前期，建议提前安排数据质量检查。",
    )


def _infer_seasonal_factor(
    change_vectors: Dict[str, Dict[str, float]], context: Dict[str, Any]
) -> Optional[Cause]:
    """推断季节性因素"""
    aggression_change = change_vectors.get("aggression", {}).get("change", 0)
    volatility_change = change_vectors.get("volatility", {}).get("change", 0)

    evidence = []
    confidence = 0.0

    # 激进度季节性波动（如年末冲量、春节影响）
    if abs(aggression_change) > 10:
        direction = "上升" if aggression_change > 0 else "下降"
        evidence.append(
            f"激进度评分{direction} {abs(aggression_change):.1f} 分（增长模式改变）"
        )
        confidence += 0.25

    # 波动度季节性变化
    if abs(volatility_change) > 8:
        direction = "上升" if volatility_change > 0 else "下降"
        evidence.append(
            f"波动度评分{direction} {abs(volatility_change):.1f} 分（业务量波动加大）"
        )
        confidence += 0.2

    # 突变发生在特定时间点（需要结合日期上下文）
    # 这个信号较弱，主要依赖其他证据
    if context.get("severity") in ("minor", "moderate"):
        confidence += 0.1

    if confidence < 0.25:
        return None

    return Cause(
        category=CauseCategory.SEASONAL_FACTOR,
        confidence=min(0.7, confidence),
        description="推测该科室人格特征变化与季节性业务波动相关（如年初开门红、年中淡季、年末冲量等），属于周期性正常变动。",
        evidence=evidence,
        recommendation="建议结合日历分析突变时间点是否与节假日、学期开学、季度交替等时间吻合。若确认为季节性因素，可作为正常波动处理，无需特别干预。",
    )


def _infer_policy_change(
    change_vectors: Dict[str, Dict[str, float]], context: Dict[str, Any]
) -> Optional[Cause]:
    """推断政策变化"""
    affected_dims = context.get("affected_dimensions", [])
    change_magnitude = context.get("change_direction", {}).get(
        "avg_change_magnitude", 0
    )

    evidence = []
    confidence = 0.0

    # 多维度同时显著变化 → 可能是政策/规定变化
    if len(affected_dims) >= 3 and change_magnitude > 12:
        evidence.append(
            f"涉及 {len(affected_dims)} 个维度，平均变化幅度 {change_magnitude:.1f} 分（变化范围广）"
        )
        confidence += 0.4

    # 突变模式为一致方向变化
    if context.get("mutation_pattern") in ("upward_shift", "downward_shift"):
        evidence.append(
            f"各维度呈现一致{context.get('mutation_pattern')}变化，符合政策驱动的系统性调整特征"
        )
        confidence += 0.2

    if confidence < 0.35:
        return None

    return Cause(
        category=CauseCategory.POLICY_CHANGE,
        confidence=min(0.75, confidence),
        description="推测该科室可能受到院级或更高级别的政策/规定变化影响，导致数据上报整体模式发生系统性改变。",
        evidence=evidence,
        recommendation="建议向医院管理部门确认近期是否有新的数据上报要求或考核政策变化。若有政策变更，需同步更新基线并通知相关科室。",
    )


def _infer_data_definition_change(
    change_vectors: Dict[str, Dict[str, float]],
) -> Optional[Cause]:
    """推断数据口径变化"""
    volatility_change = change_vectors.get("volatility", {}).get("change", 0)
    anomaly_avoidance_change = change_vectors.get("anomaly_avoidance", {}).get(
        "change", 0
    )
    conservatism_change = change_vectors.get("conservatism", {}).get("change", 0)

    evidence = []
    confidence = 0.0

    # 波动度↑ + 异常回避变化 + 保守度变化 → 口径可能调整
    if volatility_change > 5:
        evidence.append(
            f"波动度评分上升 {volatility_change:.1f} 分（数据离散程度改变）"
        )
        confidence += 0.25

    if abs(anomaly_avoidance_change) > 8:
        direction = "上升" if anomaly_avoidance_change > 0 else "下降"
        evidence.append(
            f"异常回避评分{direction} {abs(anomaly_avoidance_change):.1f} 分"
        )
        confidence += 0.2

    if abs(conservatism_change) > 8:
        evidence.append(f"保守度评分变化 {conservatism_change:.1f} 分")
        confidence += 0.1

    if confidence < 0.25:
        return None

    return Cause(
        category=CauseCategory.DATA_DEFINITION_CHANGE,
        confidence=min(0.7, confidence),
        description="推测该科室的指标计算口径或数据定义近期可能发生了调整（如DRG分组规则变更、指标定义修改等），导致数据分布特征发生变化。",
        evidence=evidence,
        recommendation="建议核查该科室近期是否有收到关于指标定义或计算口径变更的通知，并确认新旧口径下数据的可比性。如有口径变化，需要重新校准基线。",
    )


def generate_causation_report(result: CausationResult) -> str:
    """
    生成结构化根因报告

    Args:
        result: 根因分析结果

    Returns:
        Markdown 格式的根因报告
    """
    lines = []

    lines.append(f"# 科室 {result.department} 人格突变根因分析报告")
    lines.append("")
    lines.append(f"**分析时间**：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    # 突变概述
    lines.append("## 突变概述")
    lines.append("")
    lines.append(result.mutation_summary)
    lines.append("")

    # 推断原因
    lines.append("## 根因推断")
    lines.append("")

    if not result.inferred_causes:
        lines.append("未检测到显著的人格突变，无需进行根因分析。")
    else:
        for i, cause in enumerate(result.inferred_causes, 1):
            confidence_pct = cause.confidence * 100
            lines.append(
                f"### 原因 {i}：{cause.category.value}（置信度 {confidence_pct:.0f}%）"
            )
            lines.append("")
            lines.append(f"**推断描述**：{cause.description}")
            lines.append("")

            if cause.evidence:
                lines.append("**推断依据**：")
                for ev in cause.evidence:
                    lines.append(f"- {ev}")
                lines.append("")

            lines.append(f"**建议措施**：{cause.recommendation}")
            lines.append("")

    # 主因标注
    if result.primary_cause:
        lines.append("---")
        lines.append("")
        lines.append(
            f"**主要根因**：{result.primary_cause.category.value}（置信度 {result.primary_cause.confidence * 100:.0f}%）"
        )
        lines.append("")
        lines.append(f"> {result.primary_cause.description}")

    return "\n".join(lines)


def analyze_department_root_cause(
    department: str,
    mutation_details: Dict[str, Any],
    historical_scores: Optional[Dict[str, List[float]]] = None,
) -> CausationResult:
    """
    综合分析科室人格突变的根因

    Args:
        department: 科室名称
        mutation_details: 突变详情（从 persona_profiler 获取）
        historical_scores: 可选，历史评分时间序列

    Returns:
        CausationResult: 根因分析结果
    """
    # 分析突变上下文
    context = analyze_mutation_context(department, mutation_details, historical_scores)

    # 推断原因
    inferred_causes = infer_causes(context)

    # 确定主因（置信度最高的）
    primary_cause = inferred_causes[0] if inferred_causes else None

    # 构建突变摘要
    mutation_summary = _build_mutation_summary(context)

    return CausationResult(
        department=department,
        mutation_summary=mutation_summary,
        inferred_causes=inferred_causes,
        primary_cause=primary_cause,
        context_details=context,
    )


def _build_mutation_summary(context: Dict[str, Any]) -> str:
    """构建突变摘要文字"""
    if not context.get("mutation_detected"):
        return "未检测到人格突变。"

    severity = context.get("severity", "unknown")
    mutation_type = context.get("mutation_type", "unknown")
    affected = context.get("affected_dimensions", [])

    severity_map = {
        "none": "无",
        "minor": "轻度",
        "moderate": "中度",
        "major": "重度",
        "unknown": "未知",
    }
    type_map = {
        "none": "无",
        "sudden": "突发型",
        "gradual": "渐进型",
        "oscillation": "振荡型",
        "unknown": "未知",
    }

    severity_desc = severity_map.get(severity, severity)
    type_desc = type_map.get(mutation_type, mutation_type)
    dims_str = "、".join(affected) if affected else "未知"

    summary = (
        f"该科室当前处于 **{severity_desc}级 {type_desc}突变** 状态，"
        f"涉及维度包括：{dims_str}。"
    )

    change_dir = context.get("change_direction", {})
    if change_dir:
        avg_magnitude = change_dir.get("avg_change_magnitude", 0)
        pattern = context.get("mutation_pattern", "unknown")
        if pattern == "upward_shift":
            summary += f"各维度评分整体向上偏移，平均变化幅度 {avg_magnitude:.1f} 分。"
        elif pattern == "downward_shift":
            summary += f"各维度评分整体向下偏移，平均变化幅度 {avg_magnitude:.1f} 分。"
        else:
            summary += (
                f"各维度评分呈现混合变化模式，平均变化幅度 {avg_magnitude:.1f} 分。"
            )

    return summary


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
        print("测试根因分析模块")
        print("=" * 60)

        # 模拟一个已知有人格突变的科室
        departments = df["科室"].unique()

        # 假设第一个科室有基线（用前半部分数据），后半部分检测突变
        baseline_df = df[df["上报日期"] < "2025-10-01"]
        detect_df = df[df["上报日期"] >= "2025-10-01"]

        if len(baseline_df) > 0 and len(detect_df) > 0:
            for dept in departments[:2]:
                baseline_dept = baseline_df[baseline_df["科室"] == dept]
                detect_dept = detect_df[detect_df["科室"] == dept]

                if len(baseline_dept) > 5 and len(detect_dept) > 5:
                    # 模拟基线和当前数据
                    mock_baseline = {
                        "conservatism": 55.0,
                        "aggression": 60.0,
                        "stability": 65.0,
                        "volatility": 40.0,
                        "anomaly_avoidance": 50.0,
                    }

                    # 用实际数据生成当前画像
                    from persona_profiler import generate_persona_profile

                    profile = generate_persona_profile(detect_dept, dept, mock_baseline)

                    # 进行根因分析
                    result = analyze_department_root_cause(
                        dept, profile.mutation_details
                    )

                    print(f"\n科室: {dept}")
                    print("-" * 40)
                    print(f"突变摘要: {result.mutation_summary}")
                    print(f"推断原因数: {len(result.inferred_causes)}")
                    for cause in result.inferred_causes:
                        print(
                            f"  - {cause.category.value}: {cause.description[:50]}..."
                        )
    else:
        print(f"测试数据不存在: {data_path}")
