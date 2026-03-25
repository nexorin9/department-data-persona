"""测试 CLI 模块"""

import pytest
import argparse
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# 确保 src 在路径中
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cli import (
    setup_parser,
    _build_baselines,
    _detect_drifts,
    _generate_summary_markdown,
    _generate_comparison_report,
)


class MockPersonaProfile:
    """Mock PersonaProfile for testing"""

    def __init__(
        self,
        department: str = "测试科室",
        mutation_status: str = "stable",
        scores: dict = None,
    ):
        self.department = department
        self.mutation_status = mutation_status
        self.scores = scores or {
            "conservatism": 70.0,
            "aggression": 60.0,
            "stability": 80.0,
            "volatility": 40.0,
            "anomaly_avoidance": 65.0,
        }
        self.radar_data = self.scores.copy()
        self.summary = f"{department}的测试摘要"


class TestSetupParser:
    def test_parser_creation(self):
        parser = setup_parser()
        assert isinstance(parser, argparse.ArgumentParser)

    def test_analyze_subcommand(self):
        parser = setup_parser()
        args = parser.parse_args(
            ["analyze", "data/test.csv", "--output", "output/", "--baseline-window", "12"]
        )
        assert args.command == "analyze"
        assert args.data_file == "data/test.csv"
        assert args.output == "output/"
        assert args.baseline_window == 12

    def test_analyze_defaults(self):
        parser = setup_parser()
        args = parser.parse_args(["analyze", "data/test.csv"])
        assert args.output == "output"
        assert args.baseline_window == 6
        assert args.departments is None
        assert args.format == "all"
        assert args.no_visualize is False
        assert args.clean is False

    def test_baseline_subcommand(self):
        parser = setup_parser()
        args = parser.parse_args(
            ["baseline", "data/test.csv", "--method", "ema", "--window", "12"]
        )
        assert args.command == "baseline"
        assert args.data_file == "data/test.csv"
        assert args.method == "ema"
        assert args.window == 12

    def test_baseline_defaults(self):
        parser = setup_parser()
        args = parser.parse_args(["baseline", "data/test.csv"])
        assert args.method == "sliding"
        assert args.window == 6

    def test_compare_subcommand(self):
        parser = setup_parser()
        args = parser.parse_args(
            ["compare", "data/test.csv", "--departments", "心内,呼吸,消化"]
        )
        assert args.command == "compare"
        assert args.data_file == "data/test.csv"
        assert args.departments == "心内,呼吸,消化"

    def test_compare_requires_departments(self):
        parser = setup_parser()
        # compare 命令至少需要2个科室
        args = parser.parse_args(["compare", "data/test.csv", "--departments", "心内"])
        # 命令行解析不会检查业务逻辑，这里只验证参数
        assert args.departments == "心内"

    def test_report_subcommand(self):
        parser = setup_parser()
        args = parser.parse_args(
            ["report", "output/", "--format", "json", "--output", "output2/"]
        )
        assert args.command == "report"
        assert args.input_dir == "output/"
        assert args.format == "json"
        assert args.output == "output2/"

    def test_report_defaults(self):
        parser = setup_parser()
        args = parser.parse_args(["report", "output/"])
        assert args.format == "markdown"

    def test_no_command(self):
        parser = setup_parser()
        args = parser.parse_args([])
        assert args.command is None


class TestBuildBaselines:
    def test_empty_departments(self):
        import pandas as pd

        df = pd.DataFrame()
        result = _build_baselines(df, [], 6)
        assert result == {}

    def test_department_not_found(self):
        import pandas as pd

        df = pd.DataFrame({"科室": ["心内"], "上报日期": ["2024-01-01"], "保守度": [0.1]})
        result = _build_baselines(df, ["不存在的科室"], 6)
        # 不存在的科室不会被添加，但函数不会报错
        assert "不存在的科室" not in result


class TestDetectDrifts:
    def test_empty_results(self):
        result = _detect_drifts({}, [], {})
        assert result == {}

    def test_detect_with_baseline(self):
        import pandas as pd

        # 创建测试数据
        df = pd.DataFrame({
            "科室": ["心内", "心内", "心内"],
            "上报日期": ["2024-01-01", "2024-01-08", "2024-01-15"],
            "门诊量": [100, 110, 120],
            "住院量": [50, 55, 60],
            "手术量": [10, 12, 14],
            "床位使用率": [0.85, 0.87, 0.90],
            "院内感染率": [0.02, 0.02, 0.02],
            "平均住院日": [7.0, 6.8, 6.5],
            "药品比例": [0.30, 0.28, 0.26],
        })

        baseline_scores = {
            "心内": {
                "conservatism": 50.0,
                "aggression": 50.0,
                "stability": 50.0,
                "volatility": 50.0,
                "anomaly_avoidance": 50.0,
            }
        }

        result = _detect_drifts(df, ["心内"], baseline_scores)
        assert "心内" in result
        assert "has_drift" in result["心内"]
        assert "drift_score" in result["心内"]
        assert "changes" in result["心内"]

    def test_detect_no_baseline(self):
        import pandas as pd

        df = pd.DataFrame({
            "科室": ["心内", "心内"],
            "上报日期": ["2024-01-01", "2024-01-08"],
            "门诊量": [100, 110],
            "住院量": [50, 55],
            "手术量": [10, 12],
            "床位使用率": [0.85, 0.87],
            "院内感染率": [0.02, 0.02],
            "平均住院日": [7.0, 6.8],
            "药品比例": [0.30, 0.28],
        })

        # 没有基线时，不应该检测到漂移
        result = _detect_drifts(df, ["心内"], {})
        # 结果为空，因为没有基线分数
        assert len(result) == 0

    def test_detect_department_not_in_data(self):
        import pandas as pd

        df = pd.DataFrame({
            "科室": ["心内", "心内"],
            "上报日期": ["2024-01-01", "2024-01-08"],
            "门诊量": [100, 110],
            "住院量": [50, 55],
            "手术量": [10, 12],
            "床位使用率": [0.85, 0.87],
            "院内感染率": [0.02, 0.02],
            "平均住院日": [7.0, 6.8],
            "药品比例": [0.30, 0.28],
        })

        baseline_scores = {"呼吸": {"conservatism": 50.0}}
        result = _detect_drifts(df, ["呼吸"], baseline_scores)
        assert "呼吸" not in result


class TestGenerateSummaryMarkdown:
    def test_empty_profiles(self):
        result = _generate_summary_markdown({}, {}, {})
        assert "汇总" in result or "分析" in result

    def test_with_profiles(self):
        profiles = {
            "心内": MockPersonaProfile("心内", "stable"),
        }
        drift_results = {
            "心内": {"has_drift": False, "drift_score": 0.0},
        }
        result = _generate_summary_markdown(profiles, drift_results, {})
        assert "分析科室数: 1" in result

    def test_with_drifts(self):
        profiles = {
            "心内": MockPersonaProfile("心内", "stable"),
            "呼吸": MockPersonaProfile("呼吸", "major_drift"),
        }
        drift_results = {
            "心内": {"has_drift": False, "drift_score": 0.0},
            "呼吸": {"has_drift": True, "drift_score": 0.35},
        }
        result = _generate_summary_markdown(profiles, drift_results, {})
        assert "漂移" in result or "呼吸" in result


class TestGenerateComparisonReport:
    def test_single_profile(self, tmp_path):
        profiles = {"心内": MockPersonaProfile("心内", "stable")}
        result = _generate_comparison_report(profiles, tmp_path)
        # 函数返回文件路径
        assert result.endswith("comparison_report.md")
        # 文件已创建
        assert (tmp_path / "comparison_report.md").exists()

    def test_multiple_profiles(self, tmp_path):
        profiles = {
            "心内": MockPersonaProfile("心内", "stable", {"conservatism": 70.0}),
            "呼吸": MockPersonaProfile("呼吸", "stable", {"conservatism": 65.0}),
        }
        result = _generate_comparison_report(profiles, tmp_path)
        # 文件已创建
        content = (tmp_path / "comparison_report.md").read_text(encoding="utf-8")
        assert "对比" in content
        assert "心内" in content
        assert "呼吸" in content

    def test_dimension_comparison(self, tmp_path):
        profiles = {
            "心内": MockPersonaProfile(
                "心内", "stable", {"conservatism": 70.0, "aggression": 60.0}
            ),
            "呼吸": MockPersonaProfile(
                "呼吸", "stable", {"conservatism": 30.0, "aggression": 80.0}
            ),
        }
        result = _generate_comparison_report(profiles, tmp_path)
        # 保守度差异超过15，应该在差异分析中体现
        content = (tmp_path / "comparison_report.md").read_text(encoding="utf-8")
        assert "conservatism" in content
