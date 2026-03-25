"""测试 JSON API 输出模块"""

import pytest
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import sys
import pandas as pd

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from api_output import (
    to_json,
    save_json,
    load_json,
    PersonaJSONEncoder,
    to_json_string,
    export_comparison_json,
)
from persona_profiler import PersonaProfile


class TestToJson:
    def test_single_persona_dict(self):
        """测试单个人格字典 - 使用key作为科室名"""
        profile = {"心内": {"department": "心内", "scores": {"conservatism": 70.0, "aggression": 60.0}}}
        result = to_json(profile)

        assert result["version"] == "1.0"
        assert "generated_at" in result
        assert "personas" in result
        assert "心内" in result["personas"]

    def test_dict_of_persona_dicts(self):
        """测试多科室字典"""
        profiles = {
            "心内": {"department": "心内", "scores": {"conservatism": 70.0}},
            "呼吸": {"department": "呼吸", "scores": {"conservatism": 65.0}},
        }
        result = to_json(profiles)

        assert "心内" in result["personas"]
        assert "呼吸" in result["personas"]

    def test_list_of_dicts(self):
        """测试字典列表"""
        personas = [
            {"department": "心内", "scores": {"conservatism": 70.0}},
            {"department": "呼吸", "scores": {"conservatism": 65.0}},
        ]
        result = to_json(personas)

        assert "心内" in result["personas"]
        assert "呼吸" in result["personas"]

    def test_with_drift_results_dict(self):
        """测试带漂移结果的JSON输出"""
        profiles = {
            "心内": {"department": "心内", "scores": {"conservatism": 70.0}},
        }
        drifts = {
            "心内": {"has_drift": True, "drift_score": 0.3},
        }
        result = to_json(profiles, drifts)

        assert "drift_results" in result
        assert "心内" in result["drift_results"]
        assert result["drift_results"]["心内"]["has_drift"] is True

    def test_with_metadata(self):
        """测试带元数据"""
        profile = {"心内": {"department": "心内", "scores": {"conservatism": 70.0}}}
        metadata = {"source": "test", "version": "1.0"}
        result = to_json(profile, metadata=metadata)

        assert result["metadata"]["source"] == "test"
        assert result["metadata"]["version"] == "1.0"

    def test_empty_dict(self):
        """测试空字典"""
        result = to_json({})
        assert result["personas"] == {}


class TestSaveLoadJson:
    def test_save_json(self, tmp_path):
        """测试保存JSON"""
        data = {"personas": {"心内": {"scores": {"conservatism": 70.0}}}}
        output_path = tmp_path / "test.json"

        saved_path = save_json(data, output_path)
        assert saved_path == str(output_path)
        assert output_path.exists()

    def test_load_json(self, tmp_path):
        """测试加载JSON"""
        data = {"personas": {"心内": {"scores": {"conservatism": 70.0}}}}
        output_path = tmp_path / "test.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        loaded = load_json(output_path)
        assert loaded["personas"]["心内"]["scores"]["conservatism"] == 70.0

    def test_load_nonexistent_raises(self, tmp_path):
        """测试加载不存在文件"""
        with pytest.raises(FileNotFoundError):
            load_json(tmp_path / "nonexistent.json")


class TestPersonaJSONEncoder:
    def test_encode_pandas_timestamp(self):
        """测试编码pandas时间戳"""
        import pandas as pd

        encoder = PersonaJSONEncoder()
        ts = pd.Timestamp("2024-01-01 12:00:00")
        result = json.dumps({"time": ts}, cls=PersonaJSONEncoder)
        assert "2024-01-01" in result


class TestToJsonString:
    def test_returns_string(self):
        """测试返回字符串"""
        profile = {"心内": {"department": "心内", "scores": {"conservatism": 70.0}}}
        result = to_json_string(profile)
        assert isinstance(result, str)
        assert "心内" in result

    def test_with_indent(self):
        """测试带缩进"""
        profile = {"心内": {"department": "心内", "scores": {"conservatism": 70.0}}}
        result = to_json_string(profile, indent=4)
        assert "\n" in result


class TestExportComparisonJson:
    def test_export_empty_personas(self):
        """测试空画像对比"""
        result = export_comparison_json({})
        assert "comparison" in result

    def test_export_with_real_persona_profiles(self):
        """测试使用真实 PersonaProfile 对象的对比"""
        # 创建真实的 PersonaProfile 对象
        profile1 = PersonaProfile(
            department="心内",
            scores={"conservatism": 70.0, "aggression": 60.0, "stability": 80.0, "volatility": 40.0, "anomaly_avoidance": 65.0},
            features={"conservatism": {"cv": 0.1}, "aggression": {"slope": 0.02}},
            radar_data={"conservatism": 70.0, "aggression": 60.0},
            mutation_status="stable",
            mutation_details={"detected": False},
            summary="心内科室人格稳定",
        )

        profile2 = PersonaProfile(
            department="呼吸",
            scores={"conservatism": 65.0, "aggression": 55.0, "stability": 75.0, "volatility": 45.0, "anomaly_avoidance": 60.0},
            features={"conservatism": {"cv": 0.15}, "aggression": {"slope": 0.01}},
            radar_data={"conservatism": 65.0, "aggression": 55.0},
            mutation_status="minor_drift",
            mutation_details={"detected": True},
            summary="呼吸科室人格略有波动",
        )

        personas = {"心内": profile1, "呼吸": profile2}
        result = export_comparison_json(personas)

        assert "comparison" in result
        assert "dimensions" in result["comparison"]
        assert "departments" in result["comparison"]
        assert "scores_matrix" in result["comparison"]
        assert "rankings" in result["comparison"]
        assert set(result["comparison"]["departments"]) == {"心内", "呼吸"}

    def test_export_comparison_with_single_dimension(self):
        """测试单维度排名"""
        profile1 = PersonaProfile(
            department="心内",
            scores={"conservatism": 80.0},
            features={},
            radar_data={"conservatism": 80.0},
            mutation_status="stable",
            mutation_details={"detected": False},
            summary="",
        )
        profile2 = PersonaProfile(
            department="呼吸",
            scores={"conservatism": 60.0},
            features={},
            radar_data={"conservatism": 60.0},
            mutation_status="stable",
            mutation_details={"detected": False},
            summary="",
        )

        personas = {"心内": profile1, "呼吸": profile2}
        result = export_comparison_json(personas)

        rankings = result["comparison"]["rankings"]["conservatism"]
        assert rankings[0]["department"] == "心内"
        assert rankings[0]["rank"] == 1
        assert rankings[1]["department"] == "呼吸"
        assert rankings[1]["rank"] == 2
