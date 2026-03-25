"""测试 Markdown 报告生成模块"""

import pytest
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import sys

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from report_generator import (
    generate_overall_summary,
    generate_department_report,
    generate_mutation_alerts,
    generate_comparison_table,
    generate_recommendations,
    generate_full_report,
    save_report_to_file,
)


class TestGenerateOverallSummary:
    def test_empty_profiles(self):
        persona_results = {"profiles": {}, "drift_results": {}, "causation_results": {}}
        result = generate_overall_summary(persona_results)
        assert "总览" in result or "0 个" in result

    def test_with_profiles(self):
        profiles = {
            "心内": {
                "department": "心内",
                "mutation_status": "stable",
                "scores": {"conservatism": 70.0, "aggression": 60.0},
            },
            "呼吸": {
                "department": "呼吸",
                "mutation_status": "minor_drift",
                "scores": {"conservatism": 65.0, "aggression": 55.0},
            },
        }
        drift_results = {
            "心内": {"has_drift": False, "drift_score": 0.0},
            "呼吸": {"has_drift": True, "drift_score": 0.2},
        }
        persona_results = {
            "profiles": profiles,
            "drift_results": drift_results,
            "causation_results": {"呼吸": {}},
        }
        result = generate_overall_summary(persona_results)
        assert "2 个" in result
        assert "stable" in result

    def test_with_drift_count(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable"},
            "呼吸": {"department": "呼吸", "mutation_status": "major_drift"},
        }
        drift_results = {
            "心内": {"has_drift": False, "drift_score": 0.0},
            "呼吸": {"has_drift": True, "drift_score": 0.35},
        }
        persona_results = {
            "profiles": profiles,
            "drift_results": drift_results,
            "causation_results": {},
        }
        result = generate_overall_summary(persona_results)
        assert "1 个科室" in result


class TestGenerateDepartmentReport:
    def test_basic_report(self):
        profile = {
            "department": "心内",
            "mutation_status": "stable",
            "scores": {"conservatism": 70.0, "aggression": 60.0},
        }
        result = generate_department_report(profile)
        assert "心内" in result

    def test_report_with_mutation(self):
        profile = {
            "department": "心内",
            "mutation_status": "major_drift",
            "scores": {"conservatism": 70.0},
        }
        result = generate_department_report(profile)
        assert "心内" in result

    def test_report_with_all_scores(self):
        profile = {
            "department": "呼吸",
            "mutation_status": "stable",
            "scores": {
                "conservatism": 70.0,
                "aggression": 60.0,
                "stability": 80.0,
                "volatility": 40.0,
                "anomaly_avoidance": 65.0,
            },
        }
        result = generate_department_report(profile)
        assert "呼吸" in result


class TestGenerateMutationAlerts:
    def test_empty_drift_results(self):
        drift_results = {}
        result = generate_mutation_alerts(drift_results)
        assert "预警" in result or "无" in result

    def test_with_drift_results(self):
        drift_results = {
            "心内": {"has_drift": True, "drift_score": 0.3, "drift_type": "psi"},
            "呼吸": {"has_drift": False, "drift_score": 0.0, "drift_type": "psi"},
        }
        result = generate_mutation_alerts(drift_results)
        assert "心内" in result or "预警" in result

    def test_high_drift_score(self):
        drift_results = {
            "ICU": {"has_drift": True, "drift_score": 0.5, "drift_type": "combined"},
        }
        result = generate_mutation_alerts(drift_results)
        assert "ICU" in result


class TestGenerateComparisonTable:
    def test_single_profile(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable"},
        }
        result = generate_comparison_table(profiles)
        assert "对比" in result or "心内" in result

    def test_multiple_profiles(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable", "scores": {"conservatism": 70.0}},
            "呼吸": {"department": "呼吸", "mutation_status": "stable", "scores": {"conservatism": 65.0}},
        }
        result = generate_comparison_table(profiles)
        assert "心内" in result
        assert "呼吸" in result

    def test_with_different_mutation_status(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable", "scores": {"conservatism": 70.0}},
            "呼吸": {"department": "呼吸", "mutation_status": "major_drift", "scores": {"conservatism": 30.0}},
        }
        result = generate_comparison_table(profiles)
        # 差异超过15应该在显著差异维度中体现
        assert "心内" in result and "呼吸" in result


class TestGenerateRecommendations:
    def test_empty_analysis(self):
        result = generate_recommendations({})
        assert "建议" in result or "优化" in result

    def test_with_analysis_data(self):
        analysis = {
            "profiles": {
                "心内": {"department": "心内", "mutation_status": "stable"},
            },
            "drift_results": {
                "心内": {"has_drift": False, "drift_score": 0.0},
            },
            "causation_results": {},
        }
        result = generate_recommendations(analysis)
        assert len(result) > 0


class TestGenerateFullReport:
    def test_full_report_structure(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable"},
        }
        drift_results = {"心内": {"has_drift": False, "drift_score": 0.0}}
        causation_results = {}

        persona_results = {
            "profiles": profiles,
            "drift_results": drift_results,
            "causation_results": causation_results,
        }

        result = generate_full_report(persona_results)
        assert "总览" in result or "心内" in result
        assert len(result) > 100

    def test_report_with_multiple_departments(self):
        profiles = {
            "心内": {"department": "心内", "mutation_status": "stable"},
            "呼吸": {"department": "呼吸", "mutation_status": "minor_drift"},
            "ICU": {"department": "ICU", "mutation_status": "major_drift"},
        }
        drift_results = {
            "心内": {"has_drift": False, "drift_score": 0.0},
            "呼吸": {"has_drift": True, "drift_score": 0.15},
            "ICU": {"has_drift": True, "drift_score": 0.35},
        }
        causation_results = {"ICU": {"causes": []}}

        persona_results = {
            "profiles": profiles,
            "drift_results": drift_results,
            "causation_results": causation_results,
        }

        result = generate_full_report(persona_results)
        assert len(result) > 500


class TestSaveReportToFile:
    def test_save_report(self, tmp_path):
        content = "# 测试报告\n\n这是一份测试报告。"
        output_dir = tmp_path / "output"
        filename = "test_report.md"

        saved_path = save_report_to_file(content, str(output_dir), filename)
        assert Path(saved_path).exists()

    def test_save_creates_directory(self, tmp_path):
        content = "# 测试报告"
        output_dir = tmp_path / "deep" / "nested" / "dir"
        filename = "report.md"

        saved_path = save_report_to_file(content, str(output_dir), filename)
        assert Path(saved_path).exists()
