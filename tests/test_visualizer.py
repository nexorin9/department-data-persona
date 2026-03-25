"""
科室数据人格可视化模块单元测试
"""

import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import tempfile
import os

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from visualizer import (
    plot_persona_radar,
    plot_persona_timeline,
    plot_stability_trend,
    plot_conservatism_vs_aggression,
    save_figures,
    create_dashboard,
    DIMENSION_LABELS,
    COLORS
)


class TestPlotPersonaRadar:
    """测试雷达图绘制"""

    def test_basic_radar(self, tmp_path):
        """测试基本雷达图绘制"""
        persona_data = {
            'conservatism': 65.0,
            'aggression': 45.0,
            'stability': 70.0,
            'volatility': 30.0,
            'anomaly_avoidance': 55.0
        }

        output_path = tmp_path / "radar_test.png"

        fig = plot_persona_radar(
            persona_data,
            title="测试雷达图",
            output_path=str(output_path)
        )

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        assert output_path.exists()
        plt.close(fig)

    def test_radar_with_scores_key(self, tmp_path):
        """测试以scores为键的雷达图数据"""
        persona_data = {
            'scores': {
                'conservatism': 60.0,
                'aggression': 40.0,
                'stability': 75.0,
                'volatility': 25.0,
                'anomaly_avoidance': 50.0
            }
        }

        output_path = tmp_path / "radar_scores_test.png"
        fig = plot_persona_radar(persona_data, output_path=str(output_path))

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_radar_with_compare_data(self, tmp_path):
        """测试带对比数据的雷达图"""
        persona_data = {'conservatism': 55, 'aggression': 45, 'stability': 60,
                        'volatility': 35, 'anomaly_avoidance': 50}
        compare_data = {
            '科室A': {'conservatism': 70, 'aggression': 30, 'stability': 65,
                      'volatility': 40, 'anomaly_avoidance': 55},
            '科室B': {'conservatism': 40, 'aggression': 60, 'stability': 50,
                      'volatility': 55, 'anomaly_avoidance': 45}
        }

        output_path = tmp_path / "radar_compare_test.png"
        fig = plot_persona_radar(
            persona_data,
            title="多科室对比",
            compare_data=compare_data,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_invalid_persona_data(self):
        """测试无效的输入数据"""
        with pytest.raises(ValueError):
            plot_persona_radar("invalid_data")

    def test_radar_output_to_file(self, tmp_path):
        """测试图表是否正确保存到文件"""
        persona_data = {dim: 50.0 for dim in DIMENSION_LABELS.keys()}
        output_path = tmp_path / "radar_output.png"

        fig = plot_persona_radar(persona_data, output_path=str(output_path))

        # 验证文件存在且大小合理
        assert output_path.exists()
        assert output_path.stat().st_size > 0
        plt.close(fig)


class TestPlotPersonaTimeline:
    """测试人格突变时间线图"""

    @pytest.fixture
    def sample_df(self):
        """创建测试用DataFrame"""
        dates = pd.date_range('2025-09-01', periods=20, freq='W')
        data = {
            '科室': ['心内'] * 20,
            '上报日期': dates,
            '数据质量评分': np.random.randint(70, 95, 20),
            '修改频率': np.random.randint(3, 15, 20)
        }
        return pd.DataFrame(data)

    def test_basic_timeline(self, sample_df, tmp_path):
        """测试基本时间线绘制"""
        output_path = tmp_path / "timeline_test.png"

        fig = plot_persona_timeline(
            sample_df,
            department='心内',
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_timeline_with_drift_points(self, sample_df, tmp_path):
        """测试带漂移点的时间线"""
        drift_points = [
            {
                'date': pd.Timestamp('2025-11-01'),
                'dimension': 'conservatism',
                'severity': 'major',
                'affected_dimensions': ['conservatism']
            },
            {
                'date': pd.Timestamp('2025-12-15'),
                'dimension': 'stability',
                'severity': 'minor',
                'affected_dimensions': ['stability']
            }
        ]

        output_path = tmp_path / "timeline_drift_test.png"

        fig = plot_persona_timeline(
            sample_df,
            drift_points=drift_points,
            department='心内',
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_timeline_no_department(self, sample_df, tmp_path):
        """测试不指定科室（使用全部数据）"""
        output_path = tmp_path / "timeline_all.png"

        fig = plot_persona_timeline(
            sample_df,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_timeline_invalid_department(self, sample_df):
        """测试不存在的科室"""
        with pytest.raises(ValueError):
            plot_persona_timeline(sample_df, department='不存在的科室')


class TestPlotStabilityTrend:
    """测试稳定性趋势图"""

    def test_basic_stability_trend(self, tmp_path):
        """测试基本稳定性趋势"""
        stability_scores = {
            '心内': [75, 72, 78, 80, 76, 79, 82, 77, 74, 80],
            '呼吸': [68, 70, 65, 72, 69, 71, 68, 70, 73, 69]
        }
        dates = pd.date_range('2025-09-01', periods=10, freq='W')

        output_path = tmp_path / "stability_test.png"

        fig = plot_stability_trend(
            stability_scores,
            dates=dates,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_single_department_trend(self, tmp_path):
        """测试单科室趋势"""
        score_history = [72, 75, 78, 74, 79, 82, 77, 80, 76, 78]
        date_range = [f'2025-{str(month).zfill(2)}-01' for month in range(9, 19)]

        output_path = tmp_path / "stability_single.png"

        fig = plot_stability_trend(
            score_history=score_history,
            date_range=date_range,
            department='心内',
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_stability_trend_no_data(self):
        """测试无数据情况"""
        with pytest.raises(ValueError):
            plot_stability_trend()


class TestPlotConservatismVsAggression:
    """测试保守度vs激进度散点图"""

    def test_basic_scatter(self, tmp_path):
        """测试基本散点图"""
        departments = {
            '心内': {'conservatism': 65, 'aggression': 45, 'stability': 70,
                    'volatility': 30, 'anomaly_avoidance': 55},
            '呼吸': {'conservatism': 50, 'aggression': 60, 'stability': 55,
                    'volatility': 45, 'anomaly_avoidance': 50},
            '消化': {'conservatism': 75, 'aggression': 30, 'stability': 80,
                    'volatility': 20, 'anomaly_avoidance': 65},
            '骨科': {'conservatism': 40, 'aggression': 75, 'stability': 45,
                    'volatility': 60, 'anomaly_avoidance': 40}
        }

        output_path = tmp_path / "scatter_test.png"

        fig = plot_conservatism_vs_aggression(
            departments,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)

    def test_scatter_single_department(self, tmp_path):
        """测试单科室散点图"""
        departments = {
            '心内': {'conservatism': 60, 'aggression': 50, 'stability': 65,
                    'volatility': 35, 'anomaly_avoidance': 55}
        }

        output_path = tmp_path / "scatter_single.png"

        fig = plot_conservatism_vs_aggression(
            departments,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)


class TestSaveFigures:
    """测试批量保存图表功能"""

    def test_save_precreated_figures(self, tmp_path):
        """测试保存预创建的图表"""
        fig1 = plot_persona_radar({'conservatism': 50, 'aggression': 50,
                                   'stability': 50, 'volatility': 50,
                                   'anomaly_avoidance': 50})
        fig2 = plot_conservatism_vs_aggression({
            '科室': {'conservatism': 50, 'aggression': 50, 'stability': 50,
                    'volatility': 50, 'anomaly_avoidance': 50}
        })

        figures = {
            'radar': fig1,
            'scatter': fig2
        }

        saved = save_figures(
            str(tmp_path),
            figures=figures
        )

        assert 'radar' in saved
        assert 'scatter' in saved
        assert Path(saved['radar']).exists()
        assert Path(saved['scatter']).exists()

        plt.close(fig1)
        plt.close(fig2)

    def test_save_figures_creates_directory(self, tmp_path):
        """测试自动创建输出目录"""
        output_dir = tmp_path / "subdir" / "nested"

        fig = plot_persona_radar({'conservatism': 50, 'aggression': 50,
                                   'stability': 50, 'volatility': 50,
                                   'anomaly_avoidance': 50})

        saved = save_figures(
            str(output_dir),
            figures={'test': fig}
        )

        assert output_dir.exists()
        assert Path(saved['test']).exists()

        plt.close(fig)


class TestCreateDashboard:
    """测试综合仪表板"""

    def test_basic_dashboard(self, tmp_path):
        """测试基本仪表板"""
        departments = {
            '心内': {'conservatism': 65, 'aggression': 45, 'stability': 70,
                    'volatility': 30, 'anomaly_avoidance': 55},
            '呼吸': {'conservatism': 50, 'aggression': 60, 'stability': 55,
                    'volatility': 45, 'anomaly_avoidance': 50},
            '消化': {'conservatism': 75, 'aggression': 30, 'stability': 80,
                    'volatility': 20, 'anomaly_avoidance': 65},
            '骨科': {'conservatism': 40, 'aggression': 75, 'stability': 45,
                    'volatility': 60, 'anomaly_avoidance': 40}
        }

        output_path = tmp_path / "dashboard_test.png"

        fig = create_dashboard(
            departments,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        assert output_path.stat().st_size > 0
        plt.close(fig)

    def test_dashboard_single_department(self, tmp_path):
        """测试单科室仪表板"""
        departments = {
            '心内': {'conservatism': 60, 'aggression': 50, 'stability': 65,
                    'volatility': 35, 'anomaly_avoidance': 55}
        }

        output_path = tmp_path / "dashboard_single.png"

        fig = create_dashboard(
            departments,
            output_path=str(output_path)
        )

        assert fig is not None
        assert output_path.exists()
        plt.close(fig)


class TestVisualizerConstants:
    """测试可视化常量"""

    def test_dimension_labels(self):
        """测试维度标签"""
        assert len(DIMENSION_LABELS) == 5
        assert 'conservatism' in DIMENSION_LABELS
        assert 'aggression' in DIMENSION_LABELS
        assert DIMENSION_LABELS['conservatism'] == '保守度'
        assert DIMENSION_LABELS['aggression'] == '激进度'

    def test_colors(self):
        """测试颜色配置"""
        assert len(COLORS) >= 5
        assert all(isinstance(c, str) for c in COLORS)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
