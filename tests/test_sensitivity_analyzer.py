"""
敏感性分析模块单元测试
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from sensitivity_analyzer import (
    SensitivityAnalyzer,
    ThresholdSensitivityResult,
    WindowSensitivityResult,
    SensitivityAnalysisReport,
    generate_sensitivity_report_markdown
)


@pytest.fixture
def sample_data():
    """创建测试用样本数据"""
    np.random.seed(42)
    dates = pd.date_range('2025-01-01', periods=52, freq='W')

    data = []
    departments = ['心内', '呼吸', '神内']

    for dept in departments:
        base_values = np.random.rand(52) * 50 + 50  # 基础值50-100
        for i, date in enumerate(dates):
            # 添加一些随机波动
            value = base_values[i] + np.random.randn() * 5
            data.append({
                '科室': dept,
                '上报日期': date,
                '门诊量': value,
                '住院量': value * 0.3 + np.random.randn() * 2,
                '手术量': value * 0.1 + np.random.randn(),
                '床位使用率': 0.8 + np.random.randn() * 0.1,
                '院内感染率': 0.02 + np.random.randn() * 0.005,
                '平均住院日': 7 + np.random.randn() * 1,
                '药品比例': 0.3 + np.random.randn() * 0.05
            })

    return pd.DataFrame(data)


@pytest.fixture
def analyzer(sample_data):
    """创建敏感性分析器实例"""
    return SensitivityAnalyzer(sample_data)


class TestSensitivityAnalyzer:
    """敏感性分析器测试"""

    def test_init(self, analyzer, sample_data):
        """测试初始化"""
        assert analyzer is not None
        assert analyzer.data is not None
        assert len(analyzer.departments) == 3
        assert '心内' in analyzer.departments

    def test_get_persona_scores(self, analyzer):
        """测试获取人格评分"""
        scores = analyzer._get_persona_scores()
        assert isinstance(scores, dict)
        assert len(scores) == 3
        for dept in ['心内', '呼吸', '神内']:
            assert dept in scores
            assert 'conservatism' in scores[dept]
            assert 'aggression' in scores[dept]
            assert 'stability' in scores[dept]
            assert 'volatility' in scores[dept]
            assert 'anomaly_avoidance' in scores[dept]

    def test_compute_sensitivity_score(self, analyzer):
        """测试敏感度评分计算"""
        # 正常情况
        param_values = [0.1, 0.2, 0.3, 0.4]
        drift_rates = [0.8, 0.6, 0.4, 0.2]
        score = analyzer._compute_sensitivity_score(param_values, drift_rates)
        assert 0.0 <= score <= 1.0
        assert score > 0  # 有明显变化

        # 无变化情况
        same_rates = [0.5, 0.5, 0.5, 0.5]
        score_same = analyzer._compute_sensitivity_score(param_values, same_rates)
        assert score_same < score  # 无变化的敏感度应该更低

    def test_find_stable_range(self, analyzer):
        """测试稳定范围查找"""
        param_values = [0.1, 0.2, 0.3, 0.4, 0.5]
        drift_rates = [0.8, 0.6, 0.6, 0.6, 0.2]  # 中间稳定
        stable_range = analyzer._find_stable_range(param_values, drift_rates, tolerance=0.1)
        assert isinstance(stable_range, tuple)
        assert len(stable_range) == 2

    def test_analyze_psi_threshold(self, analyzer):
        """测试PSI阈值敏感性分析"""
        results = analyzer._analyze_psi_threshold(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [0.1, 0.2, 0.3]
        )
        assert isinstance(results, ThresholdSensitivityResult)
        assert results.parameter_name == 'PSI阈值'
        assert len(results.parameter_values) == 3
        assert len(results.drift_rates) == 3
        assert 0.0 <= results.sensitivity_score <= 1.0

    def test_analyze_ks_alpha(self, analyzer):
        """测试KS显著性水平敏感性分析"""
        results = analyzer._analyze_ks_alpha(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [0.01, 0.05, 0.1]
        )
        assert isinstance(results, ThresholdSensitivityResult)
        assert results.parameter_name == 'KS显著性水平'
        assert len(results.parameter_values) == 3

    def test_analyze_ewma_lambda(self, analyzer):
        """测试EWMA lambda敏感性分析"""
        results = analyzer._analyze_ewma_lambda(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [2.0, 2.5, 3.0]
        )
        assert isinstance(results, ThresholdSensitivityResult)
        assert results.parameter_name == 'EWMA控制限'

    def test_analyze_cusum_h(self, analyzer):
        """测试CUSUM h阈值敏感性分析"""
        results = analyzer._analyze_cusum_h(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [4.0, 5.0, 6.0]
        )
        assert isinstance(results, ThresholdSensitivityResult)
        assert results.parameter_name == 'CUSUM阈值'

    def test_analyze_threshold_sensitivity(self, analyzer):
        """测试阈值敏感性分析（综合）"""
        results = analyzer.analyze_threshold_sensitivity(
            thresholds=[0.1, 0.2, 0.3],
            department='心内'
        )
        assert isinstance(results, dict)
        assert 'psi_threshold' in results
        assert 'ks_alpha' in results
        assert 'ewma_lambda' in results
        assert 'cusum_h' in results

        for name, result in results.items():
            assert isinstance(result, ThresholdSensitivityResult)
            assert result.sensitivity_score >= 0.0

    def test_analyze_sliding_window(self, analyzer):
        """测试滑动窗口敏感性分析"""
        results = analyzer._analyze_sliding_window(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [4, 8, 12]
        )
        assert isinstance(results, WindowSensitivityResult)
        assert results.parameter_name == '滑动窗口大小'
        assert len(results.window_sizes) == 3
        assert len(results.baseline_means) == 3

    def test_analyze_ema_alpha(self, analyzer):
        """测试EMA alpha敏感性分析"""
        results = analyzer._analyze_ema_alpha(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [0.1, 0.3, 0.5]
        )
        assert isinstance(results, WindowSensitivityResult)
        assert results.parameter_name == 'EMA平滑系数'

    def test_analyze_quantile_window(self, analyzer):
        """测试分位数窗口敏感性分析"""
        results = analyzer._analyze_quantile_window(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [10, 20, 30]
        )
        assert isinstance(results, WindowSensitivityResult)
        assert results.parameter_name == '分位数窗口大小'

    def test_analyze_baseline_window_sensitivity(self, analyzer):
        """测试基线窗口敏感性分析（综合）"""
        results = analyzer.analyze_baseline_window_sensitivity(
            window_sizes=[4, 8, 12],
            department='心内'
        )
        assert isinstance(results, dict)
        assert 'sliding_window' in results
        assert 'ema_alpha' in results
        assert 'quantile_window' in results

        for name, result in results.items():
            assert isinstance(result, WindowSensitivityResult)
            assert result.sensitivity_score >= 0.0

    def test_generate_sensitivity_report(self, analyzer):
        """测试敏感性分析报告生成"""
        report = analyzer.generate_sensitivity_report(output_dir=None)
        assert isinstance(report, SensitivityAnalysisReport)
        assert isinstance(report.threshold_analysis, dict)
        assert isinstance(report.window_analysis, dict)
        assert 0.0 <= report.overall_sensitivity <= 1.0
        assert len(report.recommendations) > 0

    def test_generate_sensitivity_report_with_output(self, analyzer, tmp_path):
        """测试敏感性分析报告生成（带输出）"""
        output_dir = str(tmp_path / "sensitivity")
        report = analyzer.generate_sensitivity_report(output_dir=output_dir)

        assert len(report.plot_paths) > 0
        if 'threshold_sensitivity' in report.plot_paths:
            assert Path(report.plot_paths['threshold_sensitivity']).exists()

    def test_generate_recommendations(self, analyzer):
        """测试建议生成"""
        threshold_results = analyzer.analyze_threshold_sensitivity(
            thresholds=[0.1, 0.2, 0.3],
            department='心内'
        )
        window_results = analyzer.analyze_baseline_window_sensitivity(
            window_sizes=[4, 8, 12],
            department='心内'
        )

        recommendations = analyzer._generate_recommendations(
            threshold_results, window_results
        )
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        for rec in recommendations:
            assert isinstance(rec, str)
            assert len(rec) > 0


class TestGenerateMarkdownReport:
    """Markdown报告生成测试"""

    def test_generate_sensitivity_report_markdown(self, analyzer):
        """测试Markdown报告生成"""
        report = analyzer.generate_sensitivity_report(output_dir=None)
        content = generate_sensitivity_report_markdown(report)

        assert isinstance(content, str)
        assert len(content) > 0
        assert "# 敏感性分析报告" in content
        assert "## 一、阈值敏感性分析" in content
        assert "## 二、窗口敏感性分析" in content
        assert "## 三、优化建议" in content

    def test_generate_sensitivity_report_markdown_with_file(self, analyzer, tmp_path):
        """测试Markdown报告生成并保存"""
        report = analyzer.generate_sensitivity_report(output_dir=None)
        output_path = tmp_path / "sensitivity_report.md"

        content = generate_sensitivity_report_markdown(report, str(output_path))

        assert output_path.exists()
        with open(output_path, 'r', encoding='utf-8') as f:
            saved_content = f.read()
        assert saved_content == content


class TestEdgeCases:
    """边界情况测试"""

    def test_single_department(self, sample_data):
        """测试单科室分析"""
        single_dept_data = sample_data[sample_data['科室'] == '心内']
        analyzer = SensitivityAnalyzer(single_dept_data)

        assert len(analyzer.departments) == 1
        scores = analyzer._get_persona_scores()
        assert '心内' in scores

        report = analyzer.generate_sensitivity_report()
        assert report.overall_sensitivity >= 0.0

    def test_empty_data(self):
        """测试空数据"""
        empty_df = pd.DataFrame(columns=['科室', '上报日期'])
        analyzer = SensitivityAnalyzer(empty_df)

        scores = analyzer._get_persona_scores()
        assert len(scores) == 0

    def test_very_small_window_sizes(self, analyzer):
        """测试极小窗口大小"""
        results = analyzer._analyze_sliding_window(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [2, 3, 4]  # 很小的窗口
        )
        assert isinstance(results, WindowSensitivityResult)
        # 应该有有效结果（即使窗口很小）
        assert len(results.baseline_means) == 3

    def test_large_window_sizes(self, analyzer):
        """测试大窗口大小"""
        results = analyzer._analyze_sliding_window(
            analyzer._get_persona_scores(),
            analyzer.departments,
            [20, 30, 40]  # 较大的窗口
        )
        assert isinstance(results, WindowSensitivityResult)
        assert len(results.baseline_means) == 3


if __name__ == '__main__':
    pytest.main([__file__, '-v'])