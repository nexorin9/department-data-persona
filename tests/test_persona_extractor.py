"""
人格特征提取器单元测试

测试保守度、激进度、稳定性、波动度、异常回避倾向等特征的提取
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from persona_extractor import (
    extract_conservatism,
    extract_aggression,
    extract_stability,
    extract_volatility,
    extract_anomaly_avoidance,
    extract_all_persona_features,
    compute_persona_scores
)


@pytest.fixture
def sample_data():
    """创建测试用样本数据"""
    np.random.seed(42)
    dates = pd.date_range('2025-01-01', periods=20, freq='W')

    data = {
        '科室': ['心内'] * 20,
        '上报日期': dates,
        '门诊量': [800 + i * 2 + np.random.normal(0, 10) for i in range(20)],
        '住院量': [60 + i * 0.5 + np.random.normal(0, 2) for i in range(20)],
        '床位使用率': [0.85 + i * 0.002 + np.random.normal(0, 0.01) for i in range(20)],
        '修改频率': [5 + np.random.normal(0, 1) for i in range(20)],
    }

    return pd.DataFrame(data)


@pytest.fixture
def unstable_data():
    """创建波动较大的测试数据"""
    np.random.seed(123)
    dates = pd.date_range('2025-01-01', periods=20, freq='W')

    data = {
        '科室': ['急诊'] * 20,
        '上报日期': dates,
        '门诊量': [800 + np.random.choice([-50, 50]) for _ in range(20)],  # 大幅波动
        '住院量': [60 + np.random.choice([-10, 10]) for _ in range(20)],
        '床位使用率': [0.85 + np.random.choice([-0.1, 0.1]) for _ in range(20)],
        '修改频率': [15 + np.random.normal(0, 3) for _ in range(20)],  # 高修改频率
    }

    return pd.DataFrame(data)


@pytest.fixture
def smoothed_data():
    """创建过于平滑（可能被人为干预）的测试数据"""
    dates = pd.date_range('2025-01-01', periods=20, freq='W')

    # 创建一个完美线性增长的数据（无任何波动）
    data = {
        '科室': ['ICU'] * 20,
        '上报日期': dates,
        '门诊量': [800 + i * 2 for i in range(20)],  # 完美线性
        '住院量': [60 + i * 0.5 for i in range(20)],  # 完美线性
        '床位使用率': [0.85 + i * 0.002 for i in range(20)],  # 完美线性
        '修改频率': [2] * 20,  # 低且稳定
    }

    return pd.DataFrame(data)


@pytest.fixture
def growth_data():
    """创建持续增长的数据（激进型）"""
    np.random.seed(456)
    dates = pd.date_range('2025-01-01', periods=20, freq='W')

    data = {
        '科室': ['骨科'] * 20,
        '上报日期': dates,
        '门诊量': [700 + i * 15 + np.random.normal(0, 5) for i in range(20)],  # 快速增长
        '住院量': [50 + i * 1.5 + np.random.normal(0, 1) for i in range(20)],
        '床位使用率': [0.80 + i * 0.005 + np.random.normal(0, 0.005) for i in range(20)],
        '修改频率': [8] * 20,
    }

    return pd.DataFrame(data)


@pytest.fixture
def declining_data():
    """创建持续下降的数据（保守型）"""
    np.random.seed(789)
    dates = pd.date_range('2025-01-01', periods=20, freq='W')

    data = {
        '科室': ['儿科'] * 20,
        '上报日期': dates,
        '门诊量': [900 - i * 3 + np.random.normal(0, 5) for i in range(20)],  # 缓慢下降
        '住院量': [70 - i * 0.3 + np.random.normal(0, 1) for i in range(20)],
        '床位使用率': [0.90 - i * 0.001 + np.random.normal(0, 0.005) for i in range(20)],
        '修改频率': [3] * 20,
    }

    return pd.DataFrame(data)


class TestExtractConservatism:
    """测试保守度提取"""

    def test_conservatism_with_normal_data(self, sample_data):
        """正常数据的保守度测试"""
        result = extract_conservatism(sample_data, '心内')

        assert 'conservatism_score' in result
        assert 'change_rate_cv' in result
        assert 'max_drawdown' in result
        assert 'avg_change_magnitude' in result

        assert 0 <= result['conservatism_score'] <= 100
        assert result['change_rate_cv'] >= 0
        assert result['max_drawdown'] >= 0

    def test_conservatism_with_unstable_data(self, unstable_data):
        """波动较大数据的保守度应该较低"""
        result = extract_conservatism(unstable_data, '急诊')

        # 波动大的数据保守度评分应该较低
        assert result['conservatism_score'] < 70

    def test_conservatism_nonexistent_department(self, sample_data):
        """不存在的科室应返回默认值"""
        result = extract_conservatism(sample_data, '不存在的科室')

        assert result['conservatism_score'] == 50.0

    def test_conservatism_insufficient_data(self):
        """数据不足应返回默认值"""
        df = pd.DataFrame({
            '科室': ['心内'],
            '上报日期': [pd.Timestamp('2025-01-01')],
            '门诊量': [800]
        })

        result = extract_conservatism(df, '心内')
        assert result['conservatism_score'] == 50.0


class TestExtractAggression:
    """测试激进度提取"""

    def test_aggression_with_growing_data(self, growth_data):
        """增长数据的激进度应该较高"""
        result = extract_aggression(growth_data, '骨科')

        assert 'aggression_score' in result
        assert 'avg_growth_rate' in result
        assert 'trend_slope_avg' in result
        assert 'trend_significance' in result

        # 增长数据激进度应该较高
        assert result['aggression_score'] > 50

    def test_aggression_with_declining_data(self, declining_data):
        """下降数据的激进度应该较低"""
        result = extract_aggression(declining_data, '儿科')

        # 下降数据激进度应该较低
        assert result['aggression_score'] < 50

    def test_aggression_with_stable_data(self, sample_data):
        """稳定数据的激进度应该中等"""
        result = extract_aggression(sample_data, '心内')

        assert 0 <= result['aggression_score'] <= 100


class TestExtractStability:
    """测试稳定性提取"""

    def test_stability_with_normal_data(self, sample_data):
        """正常数据的稳定性测试"""
        result = extract_stability(sample_data, '心内')

        assert 'stability_score' in result
        assert 'modification_freq' in result
        assert 'cv_avg' in result

        assert 0 <= result['stability_score'] <= 100
        assert result['modification_freq'] >= 0

    def test_stability_with_unstable_data(self, unstable_data):
        """不稳定数据的稳定性应该较低"""
        result = extract_stability(unstable_data, '急诊')

        # 修改频率高的数据稳定性应该较低
        assert result['stability_score'] < 70
        assert result['modification_freq'] > 10

    def test_stability_with_smoothed_data(self, smoothed_data):
        """平滑数据的稳定性应该较高"""
        result = extract_stability(smoothed_data, 'ICU')

        assert result['stability_score'] > 60


class TestExtractVolatility:
    """测试波动度提取"""

    def test_volatility_with_normal_data(self, sample_data):
        """正常数据的波动度测试"""
        result = extract_volatility(sample_data, '心内')

        assert 'volatility_score' in result
        assert 'cv_weighted' in result
        assert 'annualized_std' in result
        assert 'extreme_value_ratio' in result

        assert 0 <= result['volatility_score'] <= 100

    def test_volatility_with_unstable_data(self, unstable_data):
        """高波动数据的波动度应该较高"""
        result = extract_volatility(unstable_data, '急诊')

        # 高波动数据应该有较高的变异系数
        assert result['cv_weighted'] > 0.02

    def test_volatility_with_stable_data(self, smoothed_data):
        """稳定数据的波动度应该较低"""
        result = extract_volatility(smoothed_data, 'ICU')

        assert result['volatility_score'] < 50


class TestExtractAnomalyAvoidance:
    """测试异常回避倾向提取"""

    def test_anomaly_avoidance_with_normal_data(self, sample_data):
        """正常数据的异常回避测试"""
        result = extract_anomaly_avoidance(sample_data, '心内')

        assert 'anomaly_avoidance_score' in result
        assert 'peak_valley_ratio' in result
        assert 'kurtosis' in result
        assert 'smoothness_index' in result

        assert 0 <= result['anomaly_avoidance_score'] <= 100

    def test_anomaly_avoidance_with_smoothed_data(self, smoothed_data):
        """平滑数据的异常回避倾向应该较高"""
        result = extract_anomaly_avoidance(smoothed_data, 'ICU')

        # 过于平滑的数据异常回避倾向应该较高
        assert result['anomaly_avoidance_score'] > 50
        # 平滑数据的峰谷比应该较低
        assert result['peak_valley_ratio'] < 0.5


class TestExtractAllPersonaFeatures:
    """测试综合特征提取"""

    def test_extract_all_features(self, sample_data):
        """测试提取所有人格特征"""
        result = extract_all_persona_features(sample_data, '心内')

        assert 'conservatism' in result
        assert 'aggression' in result
        assert 'stability' in result
        assert 'volatility' in result
        assert 'anomaly_avoidance' in result

        # 每个维度都应该有 score
        for dimension in result.values():
            assert 'conservatism_score' in dimension or \
                   'aggression_score' in dimension or \
                   'stability_score' in dimension or \
                   'volatility_score' in dimension or \
                   'anomaly_avoidance_score' in dimension

    def test_extract_all_features_without_department(self, sample_data):
        """测试不指定科室时提取所有科室的汇总特征"""
        result = extract_all_persona_features(sample_data)

        assert 'conservatism' in result
        assert 'aggression' in result


class TestComputePersonaScores:
    """测试人格评分计算"""

    def test_compute_scores(self, sample_data):
        """测试评分计算"""
        features = extract_all_persona_features(sample_data, '心内')
        scores = compute_persona_scores(features)

        assert 'conservatism' in scores
        assert 'aggression' in scores
        assert 'stability' in scores
        assert 'volatility' in scores
        assert 'anomaly_avoidance' in scores

        # 所有评分都应该在0-100之间
        for score in scores.values():
            assert 0 <= score <= 100

    def test_compute_scores_with_missing_features(self):
        """测试特征缺失时的默认值"""
        scores = compute_persona_scores({})

        # 缺失特征时应该返回默认值50
        for score in scores.values():
            assert score == 50.0


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_dataframe(self):
        """空DataFrame测试"""
        df = pd.DataFrame()
        result = extract_all_persona_features(df)
        # 空DataFrame时返回默认值的结构
        assert 'conservatism' in result
        assert result['conservatism']['conservatism_score'] == 50.0

    def test_single_row(self):
        """单行数据测试"""
        df = pd.DataFrame({
            '科室': ['心内'],
            '上报日期': [pd.Timestamp('2025-01-01')],
            '门诊量': [800]
        })

        result = extract_conservatism(df, '心内')
        assert result['conservatism_score'] == 50.0

    def test_all_nan_values(self):
        """全为NaN的指标列测试"""
        dates = pd.date_range('2025-01-01', periods=5, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 5,
            '上报日期': dates,
            '门诊量': [np.nan] * 5,
        })

        # 应该能够处理而不崩溃
        result = extract_conservatism(df, '心内')
        assert 'conservatism_score' in result

    def test_constant_values(self):
        """恒定值数据测试"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '门诊量': [800] * 10,  # 恒定值
        })

        result = extract_conservatism(df, '心内')
        # 恒定值保守度应该较高
        assert result['conservatism_score'] > 50

    def test_extreme_values(self):
        """极端值测试"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '门诊量': [800, 1000, 600, 1200, 400, 1100, 700, 1300, 500, 900],
        })

        # 极端波动数据保守度应该较低
        result = extract_conservatism(df, '心内')
        assert result['conservatism_score'] < 70


class TestConservativeEdgeCases:
    """保守度边界情况测试"""

    def test_two_row_data(self):
        """两行数据测试（最小有效数据）"""
        dates = pd.date_range('2025-01-01', periods=2, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 2,
            '上报日期': dates,
            '门诊量': [800, 810],
        })
        result = extract_conservatism(df, '心内')
        assert 'conservatism_score' in result
        assert 0 <= result['conservatism_score'] <= 100

    def test_missing_indicator_columns(self):
        """只有科室和日期列，无指标列"""
        dates = pd.date_range('2025-01-01', periods=5, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 5,
            '上报日期': dates,
        })
        result = extract_conservatism(df, '心内')
        # 无指标列时应返回默认值
        assert result['conservatism_score'] == 50.0

    def test_identical_consecutive_values(self):
        """连续相同值后突然变化"""
        dates = pd.date_range('2025-01-01', periods=6, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 6,
            '上报日期': dates,
            '门诊量': [800, 800, 800, 800, 800, 900],
        })
        result = extract_conservatism(df, '心内')
        assert 'conservatism_score' in result


class TestAggressionEdgeCases:
    """激进度边界情况测试"""

    def test_two_row_data(self):
        """两行数据测试（不足3行返回默认值）"""
        dates = pd.date_range('2025-01-01', periods=2, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 2,
            '上报日期': dates,
            '门诊量': [800, 810],
        })
        result = extract_aggression(df, '心内')
        assert result['aggression_score'] == 50.0

    def test_steep_decline(self):
        """急剧下降趋势"""
        dates = pd.date_range('2025-01-01', periods=20, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 20,
            '上报日期': dates,
            '门诊量': [1000 - i * 30 for i in range(20)],
        })
        result = extract_aggression(df, '心内')
        assert result['aggression_score'] < 50

    def test_zero_slope(self):
        """零斜率（完全水平）"""
        dates = pd.date_range('2025-01-01', periods=20, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 20,
            '上报日期': dates,
            '门诊量': [800] * 20,
        })
        result = extract_aggression(df, '心内')
        assert result['trend_slope_avg'] == 0.0


class TestStabilityEdgeCases:
    """稳定性边界情况测试"""

    def test_high_modification_frequency(self):
        """高修改频率"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '门诊量': [800 + np.random.normal(0, 50) for _ in range(10)],
            '修改频率': [20] * 10,
        })
        result = extract_stability(df, '心内')
        # 修改频率高会对稳定性有负面影响，但基本CV也可能带来一定分数
        assert result['stability_score'] < 80  # 应该不太高

    def test_zero_modification_frequency(self):
        """零修改频率"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '门诊量': [800] * 10,
            '修改频率': [0] * 10,
        })
        result = extract_stability(df, '心内')
        assert result['stability_score'] >= 50


class TestVolatilityEdgeCases:
    """波动度边界情况测试"""

    def test_zero_mean(self):
        """零均值数据（避免除零错误）"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '门诊量': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        })
        result = extract_volatility(df, '心内')
        assert 'volatility_score' in result
        # 零均值且零方差时，CV为0，波动度评分为0
        assert result['volatility_score'] == 0.0

    def test_negative_values(self):
        """负值数据"""
        dates = pd.date_range('2025-01-01', periods=10, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 10,
            '上报日期': dates,
            '指标': [-100 + i * 10 + np.random.normal(0, 5) for i in range(10)],
        })
        result = extract_volatility(df, '心内')
        assert 'volatility_score' in result


class TestAnomalyAvoidanceEdgeCases:
    """异常回避边界情况测试"""

    def test_three_row_data(self):
        """三行数据（不足4行返回默认值）"""
        dates = pd.date_range('2025-01-01', periods=3, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 3,
            '上报日期': dates,
            '门诊量': [800, 810, 820],
        })
        result = extract_anomaly_avoidance(df, '心内')
        assert result['anomaly_avoidance_score'] == 50.0

    def test_perfect_smooth_data(self):
        """完美平滑的数据（过于规律）"""
        dates = pd.date_range('2025-01-01', periods=20, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 20,
            '上报日期': dates,
            '门诊量': [800 + i for i in range(20)],
        })
        result = extract_anomaly_avoidance(df, '心内')
        assert 'anomaly_avoidance_score' in result

    def test_random_bursty_data(self):
        """随机突发数据（高异常回避）"""
        np.random.seed(42)
        dates = pd.date_range('2025-01-01', periods=20, freq='W')
        values = []
        for i in range(20):
            if i % 5 == 0:
                values.append(800 + np.random.choice([50, -50]))
            else:
                values.append(800 + np.random.normal(0, 10))
        df = pd.DataFrame({
            '科室': ['心内'] * 20,
            '上报日期': dates,
            '门诊量': values,
        })
        result = extract_anomaly_avoidance(df, '心内')
        assert 'anomaly_avoidance_score' in result


class TestMultiDepartment:
    """多科室测试"""

    def test_no_department_filter(self):
        """不指定科室时提取所有科室数据"""
        dates = pd.date_range('2025-01-01', periods=5, freq='W')
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', '消化'] * 5,
            '上报日期': dates.tolist() * 3,
            '门诊量': [800, 600, 700] * 5,
        })
        result = extract_all_persona_features(df)
        assert 'conservatism' in result
        assert 'aggression' in result

    def test_department_not_in_data(self):
        """指定不存在的科室"""
        dates = pd.date_range('2025-01-01', periods=5, freq='W')
        df = pd.DataFrame({
            '科室': ['心内'] * 5,
            '上报日期': dates,
            '门诊量': [800] * 5,
        })
        result = extract_conservatism(df, '不存在的科室')
        assert result['conservatism_score'] == 50.0


class TestComputeScoresEdgeCases:
    """评分计算边界情况测试"""

    def test_partial_features(self):
        """部分特征缺失"""
        partial_features = {
            'conservatism': {'conservatism_score': 70.0}
        }
        scores = compute_persona_scores(partial_features)
        assert scores['conservatism'] == 70.0
        assert scores['aggression'] == 50.0  # 默认值
        assert scores['stability'] == 50.0   # 默认值
        assert scores['volatility'] == 50.0   # 默认值
        assert scores['anomaly_avoidance'] == 50.0  # 默认值

    def test_all_zeros(self):
        """所有特征为零的场景"""
        zero_features = {
            'conservatism': {'conservatism_score': 0.0},
            'aggression': {'aggression_score': 0.0},
            'stability': {'stability_score': 0.0},
            'volatility': {'volatility_score': 0.0},
            'anomaly_avoidance': {'anomaly_avoidance_score': 0.0}
        }
        scores = compute_persona_scores(zero_features)
        for score in scores.values():
            assert score == 0.0

    def test_all_hundreds(self):
        """所有特征为满分的场景"""
        hundred_features = {
            'conservatism': {'conservatism_score': 100.0},
            'aggression': {'aggression_score': 100.0},
            'stability': {'stability_score': 100.0},
            'volatility': {'volatility_score': 100.0},
            'anomaly_avoidance': {'anomaly_avoidance_score': 100.0}
        }
        scores = compute_persona_scores(hundred_features)
        for score in scores.values():
            assert score == 100.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])