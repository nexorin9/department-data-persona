"""
科室数据人格画像 JSON API 输出模块

将分析结果输出为结构化 JSON，方便其他系统集成。

输出格式：
- 科室人格画像（单科室或批量）
- 漂移检测结果
- 综合分析报告

JSON Schema 文档见各函数 docstring。
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, cast
from datetime import datetime

from persona_profiler import PersonaProfile, MutationInfo
from drift_detector import DriftResult


def to_json(
    persona_results: Union[PersonaProfile, Dict[str, PersonaProfile], List[Dict]],
    drift_results: Optional[
        Union[DriftResult, Dict[str, DriftResult], List[Dict]]
    ] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    将分析结果转换为 JSON 格式

    Args:
        persona_results: 单个 PersonaProfile、字典，或多科室字典/列表
                         支持格式：
                         - PersonaProfile: 单科室
                         - Dict[str, PersonaProfile]: 多科室 {科室名: 画像}
                         - List[Dict]: 任意字典列表（直接转换）
        drift_results: 漂移检测结果，支持与 persona_results 同构格式
        metadata: 可选元数据（分析时间、数据来源等）

    Returns:
        Dict: JSON 友好的字典结构

    JSON Schema:
    {
        "version": "1.0",
        "generated_at": "ISO8601 时间戳",
        "metadata": { ... },
        "personas": {
            "<科室名>": {
                "department": "科室名称",
                "scores": {
                    "conservatism": 0-100,
                    "aggression": 0-100,
                    "stability": 0-100,
                    "volatility": 0-100,
                    "anomaly_avoidance": 0-100
                },
                "features": {
                    "<维度>": {
                        "<指标>": float
                    }
                },
                "radar_data": {
                    "<标签>": float
                },
                "mutation_status": "stable|minor_drift|major_drift|unknown",
                "mutation_details": {
                    "detected": bool,
                    "mutation_type": "sudden|gradual|oscillation|none",
                    "severity": "none|minor|moderate|major",
                    "affected_dimensions": [...],
                    "details": { ... }
                },
                "summary": "文字摘要",
                "timestamp": "ISO8601 时间戳或 null"
            }
        },
        "drift_results": {
            "<科室名>": {
                "has_drift": bool,
                "drift_score": 0-1,
                "drift_type": "psi|ks|ewma|cusum|combined",
                "details": { ... },
                "timestamp": "ISO8601 时间戳或 null"
            }
        }
    }
    """
    result: Dict[str, Any] = {
        "version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "metadata": metadata or {},
        "personas": {},
        "drift_results": {},
    }

    # 处理 persona_results
    if isinstance(persona_results, PersonaProfile):
        cast(Dict[str, Any], result["personas"])[persona_results.department] = _persona_to_dict(
            persona_results
        )
    elif isinstance(persona_results, dict):
        for dept, profile in persona_results.items():
            if isinstance(profile, PersonaProfile):
                cast(Dict[str, Any], result["personas"])[dept] = _persona_to_dict(profile)
            elif isinstance(profile, dict):
                cast(Dict[str, Any], result["personas"])[dept] = profile
    elif isinstance(persona_results, list):
        for item in persona_results:
            if isinstance(item, dict) and "department" in item:
                cast(Dict[str, Any], result["personas"])[item["department"]] = item

    # 处理 drift_results
    if drift_results is not None:
        if isinstance(drift_results, DriftResult):
            # 单个 DriftResult 但不知科室名，使用 "unknown"
            cast(Dict[str, Any], result["drift_results"])["unknown"] = _drift_to_dict(drift_results)
        elif isinstance(drift_results, dict):
            for dept, drift in drift_results.items():
                if isinstance(drift, DriftResult):
                    cast(Dict[str, Any], result["drift_results"])[dept] = _drift_to_dict(drift)
                elif isinstance(drift, dict):
                    result["drift_results"][dept] = drift
        elif isinstance(drift_results, list):
            for item in drift_results:
                if isinstance(item, dict):
                    dept = item.get("department", "unknown")
                    cast(Dict[str, Any], result["drift_results"])[dept] = item

    return result


def _persona_to_dict(profile: PersonaProfile) -> Dict[str, Any]:
    """将 PersonaProfile 转换为字典"""
    return {
        "department": profile.department,
        "scores": profile.scores,
        "features": profile.features,
        "radar_data": profile.radar_data,
        "mutation_status": profile.mutation_status,
        "mutation_details": profile.mutation_details,
        "summary": profile.summary,
        "timestamp": profile.timestamp.isoformat() if profile.timestamp else None,
    }


def _drift_to_dict(drift: DriftResult) -> Dict[str, Any]:
    """将 DriftResult 转换为字典"""
    return {
        "has_drift": drift.has_drift,
        "drift_score": drift.drift_score,
        "drift_type": drift.drift_type,
        "details": drift.details,
        "timestamp": drift.timestamp.isoformat() if drift.timestamp else None,
    }


def save_json(
    data: Dict[str, Any], output_path: Union[str, Path], indent: int = 2
) -> str:
    """
    将 JSON 数据保存到文件

    Args:
        data: 要保存的字典数据
        output_path: 输出文件路径
        indent: JSON 缩进（默认2）

    Returns:
        str: 保存的文件路径

    Raises:
        IOError: 文件写入失败时
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

    return str(output_path)


def load_json(input_path: Union[str, Path]) -> Dict[str, Any]:
    """
    从 JSON 文件加载数据

    Args:
        input_path: 输入文件路径

    Returns:
        Dict: 解析后的字典

    Raises:
        IOError: 文件读取失败时
        json.JSONDecodeError: JSON 解析失败时
    """
    input_path = Path(input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return cast(Dict[str, Any], data)


class PersonaJSONEncoder(json.JSONEncoder):
    """
    自定义 JSON 编码器，支持 dataclass 和特殊类型

    用法：
        json.dumps(data, cls=PersonaJSONEncoder, ensure_ascii=False, indent=2)
    """

    def default(self, obj: Any) -> Any:
        if isinstance(obj, PersonaProfile):
            return _persona_to_dict(obj)
        if isinstance(obj, DriftResult):
            return _drift_to_dict(obj)
        if isinstance(obj, MutationInfo):
            return {
                "detected": obj.detected,
                "mutation_type": obj.mutation_type,
                "severity": obj.severity,
                "affected_dimensions": obj.affected_dimensions,
                "details": obj.details,
            }
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, (pd.Series, pd.DataFrame)):
            return obj.to_dict()
        return super().default(obj)


def to_json_string(
    persona_results: Union[PersonaProfile, Dict[str, PersonaProfile]],
    drift_results: Optional[Union[DriftResult, Dict[str, DriftResult]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    indent: int = 2,
) -> str:
    """
    将分析结果转换为 JSON 字符串

    Args:
        persona_results: 人格画像结果
        drift_results: 漂移检测结果
        metadata: 元数据
        indent: 缩进

    Returns:
        str: JSON 字符串
    """
    data = to_json(persona_results, drift_results, metadata)
    return json.dumps(data, ensure_ascii=False, indent=indent)


def export_comparison_json(
    personas: Dict[str, PersonaProfile],
    drift_results: Optional[Dict[str, DriftResult]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    导出科室对比 JSON（包含横向对比数据）

    Args:
        personas: 多科室人格画像字典
        drift_results: 漂移检测结果
        output_path: 可选，输出文件路径

    Returns:
        Dict: 包含对比分析数据的字典

    对比格式：
    {
        "comparison": {
            "dimensions": ["conservatism", "aggression", ...],
            "departments": ["科室A", "科室B", ...],
            "scores_matrix": [
                [score_deptA_dim1, score_deptB_dim1, ...],
                ...
            ],
            "rankings": {
                "<维度>": [{"department": "...", "score": ..., "rank": ...}]
            }
        }
    }
    """
    data = to_json(personas, drift_results)

    if not personas:
        data["comparison"] = {}
        return data

    # 提取所有维度
    all_dimensions: set[str] = set()
    for profile in personas.values():
        all_dimensions.update(profile.scores.keys())
    dimensions = sorted(list(all_dimensions))

    # 构建分数矩阵
    departments = sorted(personas.keys())
    scores_matrix = []
    for dim in dimensions:
        row = []
        for dept in departments:
            score = personas[dept].scores.get(dim, None)
            row.append(score)
        scores_matrix.append(row)

    # 排名
    rankings = {}
    for dim in dimensions:
        dim_scores: List[Dict[str, Any]] = []
        for dept in departments:
            score = personas[dept].scores.get(dim)
            if score is not None:
                dim_scores.append({"department": dept, "score": score})
        dim_scores.sort(key=lambda x: cast(float, x["score"]), reverse=True)
        for i, item in enumerate(dim_scores):
            item["rank"] = i + 1
        rankings[dim] = dim_scores

    data["comparison"] = {
        "dimensions": dimensions,
        "departments": departments,
        "scores_matrix": scores_matrix,
        "rankings": rankings,
    }

    if output_path:
        save_json(data, output_path)

    return data


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data
    from persona_profiler import generate_persona_profile

    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        print("=" * 60)
        print("测试 JSON API 输出模块")
        print("=" * 60)

        df = load_department_data(str(data_path))
        departments = df["科室"].unique()[:3]

        # 生成多科室画像
        personas = {}
        for dept in departments:
            profile = generate_persona_profile(df, dept)
            personas[dept] = profile
            print(f"\n科室: {dept}")
            print(f"  人格类型: {profile.mutation_status}")
            print(f"  保守度: {profile.scores.get('conservatism', 0):.1f}")

        # 导出 JSON
        result = to_json(personas)

        print("\n" + "=" * 60)
        print("JSON 输出预览（前500字符）:")
        print("=" * 60)
        json_str = json.dumps(result, ensure_ascii=False, indent=2)
        print(json_str[:500] + "..." if len(json_str) > 500 else json_str)

        # 保存测试
        test_output = Path(__file__).parent.parent / "output" / "test_api.json"
        saved_path = save_json(result, test_output)
        print(f"\n已保存到: {saved_path}")

        # 加载测试
        loaded = load_json(test_output)
        print(f"加载验证: {loaded['personas']}")

        # 对比导出测试
        comparison_output = (
            Path(__file__).parent.parent / "output" / "test_comparison.json"
        )
        comparison = export_comparison_json(personas, output_path=comparison_output)
        print("\n对比排名（保守度）:")
        if "conservatism" in comparison.get("comparison", {}).get("rankings", {}):
            for item in comparison["comparison"]["rankings"]["conservatism"]:
                print(f"  {item['rank']}. {item['department']}: {item['score']:.1f}")

    else:
        print(f"测试数据不存在: {data_path}")
