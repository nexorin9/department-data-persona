"""
科室数据人格画像生成模块

实现科室数据人格画像的完整生成：
1. 多维人格特征雷达图数据
2. 各维度评分（0-100）
3. 人格突变检测与详情
4. 文字摘要报告
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from persona_extractor import (
    extract_all_persona_features,
    compute_persona_scores,
)


@dataclass
class PersonaProfile:
    """科室人格画像"""

    department: str
    scores: Dict[str, float]  # 各维度评分 0-100
    features: Dict[str, Dict[str, float]]  # 完整特征
    radar_data: Dict[str, float]  # 雷达图数据
    mutation_status: str  # 'stable', 'minor_drift', 'major_drift'
    mutation_details: Dict[str, Any]  # 突变详情
    summary: str  # 文字摘要
    timestamp: Optional[pd.Timestamp] = None


@dataclass
class MutationInfo:
    """突变信息"""

    detected: bool
    mutation_type: str  # 'sudden', 'gradual', 'oscillation', 'none'
    severity: str  # 'none', 'minor', 'moderate', 'major'
    affected_dimensions: List[str]
    details: Dict[str, Any]


def generate_persona_profile(
    df: pd.DataFrame,
    department: str,
    baseline_scores: Optional[Dict[str, float]] = None,
    baseline_features: Optional[Dict[str, Dict[str, float]]] = None,
) -> PersonaProfile:
    """
    生成单科室人格画像

    Args:
        df: 包含科室数据的 DataFrame
        department: 科室名称
        baseline_scores: 可选，基线评分（用于漂移检测）
        baseline_features: 可选，基线特征

    Returns:
        PersonaProfile: 科室人格画像
    """
    # 提取该科室数据
    dept_df = df[df["科室"] == department].copy()

    if len(dept_df) == 0:
        return _empty_profile(department)

    dept_df = dept_df.sort_values("上报日期")

    # 提取人格特征
    features = extract_all_persona_features(dept_df)
    scores = compute_persona_scores(features)

    # 构建雷达图数据
    radar_data = _build_radar_data(scores)

    # 检测人格突变
    mutation_info = detect_mutation(scores, baseline_scores)

    # 生成文字摘要
    summary = generate_summary_report(department, scores, features, mutation_info)

    return PersonaProfile(
        department=department,
        scores=scores,
        features=features,
        radar_data=radar_data,
        mutation_status=mutation_info.severity if mutation_info.detected else "stable",
        mutation_details=_mutation_to_dict(mutation_info),
        summary=summary,
        timestamp=dept_df["上报日期"].max() if "上报日期" in dept_df.columns else None,
    )


def _empty_profile(department: str) -> PersonaProfile:
    """创建空画像（数据不足时）"""
    return PersonaProfile(
        department=department,
        scores={
            dim: 50.0
            for dim in [
                "conservatism",
                "aggression",
                "stability",
                "volatility",
                "anomaly_avoidance",
            ]
        },
        features={},
        radar_data={},
        mutation_status="unknown",
        mutation_details={},
        summary=f"科室 {department} 数据不足，无法生成人格画像。",
    )


def _build_radar_data(scores: Dict[str, float]) -> Dict[str, float]:
    """构建雷达图数据"""
    dimension_labels = {
        "conservatism": "保守度",
        "aggression": "激进度",
        "stability": "稳定性",
        "volatility": "波动度",
        "anomaly_avoidance": "异常回避",
    }

    radar = {}
    for dim, label in dimension_labels.items():
        radar[label] = scores.get(dim, 50.0)

    return radar


def detect_mutation(
    current_scores: Dict[str, float], baseline_scores: Optional[Dict[str, float]] = None
) -> MutationInfo:
    """
    检测人格突变

    Args:
        current_scores: 当前评分
        baseline_scores: 基线评分

    Returns:
        MutationInfo: 突变信息
    """
    if baseline_scores is None:
        # 无基线时，无法检测突变
        return MutationInfo(
            detected=False,
            mutation_type="none",
            severity="none",
            affected_dimensions=[],
            details={},
        )

    # 计算各维度变化
    changes = {}
    for dim in current_scores:
        if dim in baseline_scores:
            change = current_scores[dim] - baseline_scores[dim]
            changes[dim] = {
                "current": current_scores[dim],
                "baseline": baseline_scores[dim],
                "change": change,
                "change_ratio": abs(change) / (baseline_scores[dim] + 1e-10),
            }

    # 检测突变类型
    mutation_type, affected_dims = _classify_mutation(changes)

    # 计算严重程度
    severity = _assess_severity(changes, mutation_type)

    # 构建详情
    details = {
        "changes": changes,
        "baseline_scores": baseline_scores,
        "current_scores": current_scores,
        "detection_method": "score_comparison",
    }

    detected = len(affected_dims) > 0 and severity != "none"

    return MutationInfo(
        detected=detected,
        mutation_type=mutation_type,
        severity=severity,
        affected_dimensions=affected_dims,
        details=details,
    )


def _classify_mutation(changes: Dict[str, Dict[str, float]]) -> Tuple[str, List[str]]:
    """
    分类突变类型

    Returns:
        (mutation_type, affected_dimensions)
    """
    if not changes:
        return "none", []

    affected = []
    change_values = [abs(c["change"]) for c in changes.values()]

    # 检测显著变化的维度（变化 > 15 分 或 变化率 > 30%）
    for dim, c in changes.items():
        if abs(c["change"]) > 15 or c["change_ratio"] > 0.3:
            affected.append(dim)

    if not affected:
        return "none", []

    # 判断突变类型
    avg_change = np.mean(change_values)
    std_change = np.std(change_values)

    # 一致性突变：所有维度朝同一方向变化
    all_positive = all(c["change"] > 0 for c in changes.values())
    all_negative = all(c["change"] < 0 for c in changes.values())

    if (all_positive or all_negative) and std_change < avg_change * 0.3:
        return "sudden", affected

    # 振荡突变：不同维度变化方向不一致
    if std_change > avg_change * 0.5:
        return "oscillation", affected

    # 渐进突变：逐步变化
    return "gradual", affected


def _assess_severity(changes: Dict[str, Dict[str, float]], mutation_type: str) -> str:
    """评估突变严重程度"""
    if mutation_type == "none" or not changes:
        return "none"

    # 计算综合变化指标
    max_change = max(abs(c["change"]) for c in changes.values())
    avg_change = np.mean([abs(c["change"]) for c in changes.values()])
    affected_count = len([c for c in changes.values() if abs(c["change"]) > 10])

    # 严重程度判断
    if max_change > 30 or avg_change > 20:
        return "major"
    elif max_change > 20 or avg_change > 15 or affected_count >= 3:
        return "moderate"
    elif max_change > 10 or avg_change > 8:
        return "minor"
    else:
        return "none"


def _mutation_to_dict(info: MutationInfo) -> Dict[str, Any]:
    """将MutationInfo转换为字典"""
    return {
        "detected": info.detected,
        "mutation_type": info.mutation_type,
        "severity": info.severity,
        "affected_dimensions": info.affected_dimensions,
        "details": info.details,
    }


def generate_summary_report(
    department: str,
    scores: Dict[str, float],
    features: Optional[Dict[str, Dict[str, float]]] = None,
    mutation_info: Optional[MutationInfo] = None,
) -> str:
    """
    生成文字摘要

    Args:
        department: 科室名称
        scores: 各维度评分
        features: 完整特征（可选）
        mutation_info: 突变信息（可选）

    Returns:
        str: 文字摘要
    """
    lines = []

    # 标题
    lines.append(f"## 科室 {department} 人格画像摘要")
    lines.append("")

    # 人格类型判定
    persona_type = _classify_persona_type(scores)
    lines.append(f"**人格类型**：{persona_type}")
    lines.append("")

    # 各维度描述
    lines.append("### 人格特征")
    dimension_desc = _describe_dimensions(scores)
    for dim, desc in dimension_desc.items():
        lines.append(f"- **{dim}**：{desc}")
    lines.append("")

    # 核心特征
    core_traits = _extract_core_traits(scores)
    if core_traits:
        lines.append("### 核心特征")
        for trait in core_traits:
            lines.append(f"- {trait}")
        lines.append("")

    # 突变预警
    if mutation_info and mutation_info.detected:
        lines.append("### ⚠️ 人格突变预警")
        lines.append(
            f"检测到 **{mutation_info.severity}** 级突变（{mutation_info.mutation_type}）"
        )
        if mutation_info.affected_dimensions:
            lines.append(f"受影响维度：{', '.join(mutation_info.affected_dimensions)}")
        lines.append("")

    # 行为解读
    lines.append("### 行为解读")
    behavior = _interpret_behavior(scores)
    lines.append(behavior)

    return "\n".join(lines)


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


def _describe_dimensions(scores: Dict[str, float]) -> Dict[str, str]:
    """描述各维度特征"""
    descriptions = {}

    dim_info = [
        ("conservatism", "保守度", 30, 70),
        ("aggression", "激进度", 30, 70),
        ("stability", "稳定性", 30, 70),
        ("volatility", "波动度", 30, 70),
        ("anomaly_avoidance", "异常回避", 30, 70),
    ]

    for key, label, low_thresh, high_thresh in dim_info:
        score = scores.get(key, 50)
        if score < low_thresh:
            desc = f"偏低（{score:.1f}分）- 较弱"
        elif score > high_thresh:
            desc = f"偏高（{score:.1f}分）- 较强"
        else:
            desc = f"中等（{score:.1f}分）"
        descriptions[label] = desc

    return descriptions


def _extract_core_traits(scores: Dict[str, float]) -> List[str]:
    """提取核心特征标签"""
    traits = []

    if scores.get("conservatism", 50) > 70:
        traits.append("数据调整谨慎，每次变动幅度小")
    elif scores.get("conservatism", 50) < 30:
        traits.append("数据调整大胆，敢于大幅修改")

    if scores.get("aggression", 50) > 70:
        traits.append("数据增长追求者，持续高目标")
    elif scores.get("aggression", 50) < 30:
        traits.append("数据增长保守，倾向于维持现状")

    if scores.get("stability", 50) > 70:
        traits.append("数据表现非常稳定，波动极小")
    elif scores.get("stability", 50) < 30:
        traits.append("数据波动较大，稳定性欠佳")

    if scores.get("volatility", 50) > 70:
        traits.append("数据起伏剧烈，易出现极端值")
    elif scores.get("volatility", 50) < 30:
        traits.append("数据波动平缓，很少出现极端值")

    if scores.get("anomaly_avoidance", 50) > 70:
        traits.append("数据过于平滑，可能存在人为干预")
    elif scores.get("anomaly_avoidance", 50) < 30:
        traits.append("数据自然呈现，允许异常值存在")

    return traits


def _interpret_behavior(scores: Dict[str, float]) -> str:
    """解读数据上报行为特征"""
    interpretations = []

    c = scores.get("conservatism", 50)
    a = scores.get("aggression", 50)
    s = scores.get("stability", 50)
    v = scores.get("volatility", 50)
    aa = scores.get("anomaly_avoidance", 50)

    # 稳定性与波动度综合判断
    if s > 60 and v < 40:
        interpretations.append("该科室数据上报一贯平稳，表现出高度规范的数据管理风格。")
    elif s < 40 and v > 60:
        interpretations.append("该科室数据波动明显，需关注数据质量的一致性。")

    # 异常回避判断
    if aa > 65:
        interpretations.append(
            "数据平滑度异常偏高，可能存在数据修饰行为，建议人工复核。"
        )
    elif aa < 35:
        interpretations.append("数据自然度高，未发现明显的人工平滑痕迹。")

    # 保守度与激进度综合判断
    if c > 65 and a < 40:
        interpretations.append("该科室采取保守策略，数据调整趋于谨慎。")
    elif c < 35 and a > 65:
        interpretations.append("该科室风格激进，数据增长预期较高。")

    if not interpretations:
        interpretations.append("该科室数据上报行为特征不明显，属于均衡型风格。")

    return "\n".join(interpretations)


def generate_multi_department_profiles(
    df: pd.DataFrame,
    departments: List[str],
    baselines: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, PersonaProfile]:
    """
    生成多个科室的人格画像

    Args:
        df: 数据 DataFrame
        departments: 科室列表
        baselines: 基线评分字典 {科室: 评分}

    Returns:
        Dict[str, PersonaProfile]: 各科室画像
    """
    profiles = {}

    for dept in departments:
        baseline = baselines.get(dept) if baselines else None
        profile = generate_persona_profile(df, dept, baseline)
        profiles[dept] = profile

    return profiles


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data
    from persona_extractor import extract_all_persona_features, compute_persona_scores

    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        df = load_department_data(str(data_path))

        print("=" * 60)
        print("测试人格画像生成模块")
        print("=" * 60)

        departments = df["科室"].unique()

        for dept in departments[:3]:
            print(f"\n{'=' * 50}")
            print(f"科室: {dept}")
            print("=" * 50)

            profile = generate_persona_profile(df, dept)

            print(f"人格类型: {profile.mutation_status}")
            print(f"评分: {profile.scores}")
            print(f"雷达图数据: {profile.radar_data}")
            print(f"\n摘要:\n{profile.summary}")

    else:
        print(f"测试数据不存在: {data_path}")
