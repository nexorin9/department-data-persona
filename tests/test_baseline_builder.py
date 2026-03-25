"""
基线建立模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from baseline_builder import (
    BaselineResult,
    SlidingWindowBaseline,
    EMABaseline,
    QuantileBaseline,
    MultiIndicatorBaseline,
    create_baseline_builder
)


class TestSlidingWindowBaseline:
    """测试滑动窗口基线"""

    def test_init(self):
        """测试初始化"""
        baseline = SlidingWindowBaseline(window_size=10, num_std=2.0)
        assert baseline.window_size == 10
        assert baseline.num_std == 2.0
        assert len(baseline.history) == 0

    def test_add_observation_single(self):
        """测试添加单个观测值"""
        baseline = SlidingWindowBaseline(window_size=5)
        result = baseline.add_observation(100.0)

        assert result.baseline_value == 100.0
        assert result.is_valid is False  # 数据不足
        assert baseline.history == [100.0]

    def test_add_observation_multiple(self):
        """测试添加多个观测值"""
        baseline = SlidingWindowBaseline(window_size=5)

        values = [100.0, 105.0, 95.0, 102.0, 98.0]
        for v in values:
            baseline.add_observation(v)

        result = baseline.compute_baseline()

        assert result.is_valid is True
        assert len(baseline.history) == 5
        assert 95.0 <= result.baseline_value <= 105.0

    def test_window_overflow(self):
        """测试窗口溢出"""
        baseline = SlidingWindowBaseline(window_size=3)

        for v in [10, 20, 30, 40, 50]:
            baseline.add_observation(float(v))

        assert len(baseline.history) == 3
        assert baseline.history == [30.0, 40.0, 50.0]

    def test_compute_baseline_with_std(self):
        """测试标准差计算"""
        baseline = SlidingWindowBaseline(window_size=10, num_std=2.0)

        # 稳定的数据
        for _ in range(10):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()

        assert result.is_valid is True
        assert result.baseline_value == 100.0
        assert result.upper_bound == 100.0  # 标准差为0
        assert result.lower_bound == 100.0

    def test_empty_baseline(self):
        """测试空基线"""
        baseline = SlidingWindowBaseline(window_size=5)
        result = baseline.compute_baseline()

        assert result.baseline_value == 0.0
        assert result.is_valid is False


class TestEMABaseline:
    """测试EMA基线"""

    def test_init(self):
        """测试初始化"""
        baseline = EMABaseline(alpha=0.3, num_std=2.0)
        assert baseline.alpha == 0.3
        assert baseline.num_std == 2.0
        assert baseline.ema is None

    def test_add_observation_single(self):
        """测试添加单个观测值"""
        baseline = EMABaseline(alpha=0.3)
        result = baseline.add_observation(100.0)

        assert result.baseline_value == 100.0
        assert result.is_valid is False
        assert baseline.ema == 100.0

    def test_ema_convergence(self):
        """测试EMA收敛到稳定值"""
        baseline = EMABaseline(alpha=0.2)

        # 添加相同的值，应该收敛到该值
        for _ in range(100):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()
        assert abs(result.baseline_value - 100.0) < 0.01

    def test_ema_recent_weight(self):
        """测试EMA对近期数据的重视"""
        baseline = EMABaseline(alpha=0.8)  # 高alpha，重视近期

        baseline.add_observation(0.0)  # 旧值
        baseline.add_observation(0.0)
        baseline.add_observation(100.0)  # 新值

        result = baseline.compute_baseline()
        # 高alpha下，新值应该有更大权重
        assert result.baseline_value > 50.0

    def test_variance_tracking(self):
        """测试方差追踪"""
        baseline = EMABaseline(alpha=0.3)

        for v in [100.0, 100.0, 100.0, 100.0]:
            baseline.add_observation(v)

        result = baseline.compute_baseline()
        assert result.is_valid is True


class TestQuantileBaseline:
    """测试分位数基线"""

    def test_init(self):
        """测试初始化"""
        baseline = QuantileBaseline(
            window_size=50,
            lower_quantile=0.1,
            upper_quantile=0.9
        )
        assert baseline.window_size == 50
        assert baseline.lower_quantile == 0.1
        assert baseline.upper_quantile == 0.9

    def test_add_observation(self):
        """测试添加观测值"""
        baseline = QuantileBaseline(window_size=20)
        result = baseline.add_observation(100.0)

        assert result.baseline_value == 100.0
        assert result.is_valid is False  # 数据不足

    def test_quantile_bounds(self):
        """测试分位数边界"""
        baseline = QuantileBaseline(
            window_size=100,
            lower_quantile=0.1,
            upper_quantile=0.9
        )

        # 添加均匀分布的数据
        np.random.seed(42)
        values = np.random.uniform(0, 100, 100)
        for v in values:
            baseline.add_observation(v)

        result = baseline.compute_baseline()

        assert result.is_valid is True
        assert result.lower_bound <= result.baseline_value <= result.upper_bound
        # 分位数边界应该合理
        assert result.lower_bound >= 0
        assert result.upper_bound <= 100

    def test_is_anomaly(self):
        """测试异常检测"""
        baseline = QuantileBaseline(
            window_size=50,
            lower_quantile=0.1,
            upper_quantile=0.9
        )

        # 添加集中在50附近的数据
        for _ in range(50):
            baseline.add_observation(50.0 + np.random.normal(0, 1))

        # 值在范围内，应该不是异常
        assert baseline.is_anomaly(50.0) is False

        # 极端值应该是异常
        assert baseline.is_anomaly(100.0) is True
        assert baseline.is_anomaly(0.0) is True

    def test_window_overflow(self):
        """测试窗口溢出"""
        baseline = QuantileBaseline(window_size=3)

        for v in [10, 20, 30, 40, 50]:
            baseline.add_observation(float(v))

        assert len(baseline.history) == 3


class TestMultiIndicatorBaseline:
    """测试多指标基线管理器"""

    def test_init(self):
        """测试初始化"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        assert manager.method == 'sliding'
        assert len(manager.baselines) == 0

    def test_init_department_indicator(self):
        """测试初始化科室-指标组合"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        manager.init_department_indicator('心内科', '保守度', [80.0, 85.0, 90.0])

        assert '心内科' in manager.baselines
        assert '保守度' in manager.baselines['心内科']

    def test_add_observation_new(self):
        """测试添加新观测值（自动初始化）"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        result = manager.add_observation('心内科', '保守度', 85.0)

        assert result.is_valid is False  # 数据不足
        assert '心内科' in manager.baselines

    def test_add_observation_existing(self):
        """测试添加到已存在的组合"""
        manager = MultiIndicatorBaseline(method='ema', alpha=0.3)
        manager.add_observation('心内科', '保守度', 80.0)
        manager.add_observation('心内科', '保守度', 85.0)

        result = manager.get_baseline('心内科', '保守度')
        assert result is not None
        assert result.is_valid is True

    def test_get_baseline_missing(self):
        """测试获取不存在的基线"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        result = manager.get_baseline('不存在科室', '不存在指标')

        assert result is None

    def test_compute_all_baselines(self):
        """测试批量计算基线"""
        # 创建测试数据
        data = {
            '科室': ['心内科', '心内科', '呼吸科', '呼吸科'],
            '上报日期': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-01', '2024-01-02']),
            '保守度_score': [80.0, 82.0, 75.0, 77.0],
            '激进度_score': [60.0, 62.0, 65.0, 67.0]
        }
        df = pd.DataFrame(data)

        manager = MultiIndicatorBaseline(method='sliding', window_size=2)
        results = manager.compute_all_baselines(df)

        assert '心内科' in results
        assert '呼吸科' in results
        assert '保守度_score' in results['心内科']


class TestCreateBaselineBuilder:
    """测试工厂函数"""

    def test_create_sliding(self):
        """测试创建滑动窗口基线"""
        builder = create_baseline_builder('sliding', window_size=10)
        assert isinstance(builder, SlidingWindowBaseline)
        assert builder.window_size == 10

    def test_create_ema(self):
        """测试创建EMA基线"""
        builder = create_baseline_builder('ema', alpha=0.5)
        assert isinstance(builder, EMABaseline)
        assert builder.alpha == 0.5

    def test_create_quantile(self):
        """测试创建分位数基线"""
        builder = create_baseline_builder('quantile', window_size=50)
        assert isinstance(builder, QuantileBaseline)
        assert builder.window_size == 50

    def test_invalid_method(self):
        """测试无效方法"""
        with pytest.raises(ValueError):
            create_baseline_builder('invalid_method')


class TestBaselineResult:
    """测试基线结果数据类"""

    def test_baseline_result_creation(self):
        """测试创建基线结果"""
        result = BaselineResult(
            baseline_value=100.0,
            upper_bound=110.0,
            lower_bound=90.0,
            is_valid=True,
            data_count=10
        )

        assert result.baseline_value == 100.0
        assert result.upper_bound == 110.0
        assert result.lower_bound == 90.0
        assert result.is_valid is True
        assert result.data_count == 10

    def test_baseline_result_defaults(self):
        """测试默认值"""
        result = BaselineResult(
            baseline_value=100.0,
            upper_bound=110.0,
            lower_bound=90.0
        )

        assert result.is_valid is True  # 默认值
        assert result.data_count == 0   # 默认值


class TestEdgeCases:
    """边界情况测试"""

    def test_constant_values(self):
        """测试恒定值"""
        baseline = SlidingWindowBaseline(window_size=10)

        for _ in range(20):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()
        assert result.upper_bound == result.lower_bound == 100.0

    def test_extreme_values(self):
        """测试极端值"""
        baseline = SlidingWindowBaseline(window_size=10, num_std=3.0)

        baseline.add_observation(0.0)
        for _ in range(9):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()
        # 均值为 (0 + 9*100) / 10 = 90.0
        # std ≈ 30, 所以 lower_bound = 90 - 3*30 = 0.0
        assert result.baseline_value == 90.0
        assert result.upper_bound > 100.0  # 受到极端值影响
        assert result.lower_bound >= 0.0   # 受到极端值影响

    def test_mixed_nan(self):
        """测试混合NaN"""
        baseline = SlidingWindowBaseline(window_size=5)

        baseline.add_observation(np.nan)
        baseline.add_observation(100.0)
        baseline.add_observation(np.nan)
        baseline.add_observation(95.0)

        # NaN应该被加入历史（实际实现中pandas会处理）
        assert len(baseline.history) == 4

    def test_timestamp_handling(self):
        """测试时间戳处理"""
        baseline = SlidingWindowBaseline(window_size=5)
        ts = pd.Timestamp('2024-01-01')

        result = baseline.add_observation(100.0, timestamp=ts)

        assert result.timestamp == ts


class TestSlidingWindowEdgeCases:
    """滑动窗口基线边界情况测试"""

    def test_window_size_one(self):
        """窗口大小为1"""
        baseline = SlidingWindowBaseline(window_size=1)
        result = baseline.add_observation(100.0)

        assert result.is_valid is False  # 单个数据不足以计算标准差

    def test_negative_values(self):
        """负值数据"""
        baseline = SlidingWindowBaseline(window_size=5)
        for val in [-100, -50, -75, -60, -80]:
            baseline.add_observation(float(val))

        result = baseline.compute_baseline()
        assert result.is_valid is True
        assert result.baseline_value < 0

    def test_very_large_values(self):
        """非常大数值"""
        baseline = SlidingWindowBaseline(window_size=5)
        for val in [1e10, 1e10, 1e10, 1e10, 1e10]:
            baseline.add_observation(float(val))

        result = baseline.compute_baseline()
        assert result.is_valid is True
        assert result.baseline_value == 1e10

    def test_decimal_precision(self):
        """小数精度"""
        baseline = SlidingWindowBaseline(window_size=5)
        for val in [0.1, 0.2, 0.3, 0.4, 0.5]:
            baseline.add_observation(val)

        result = baseline.compute_baseline()
        # 结果应该保留4位小数
        assert '.' not in str(result.baseline_value) or len(str(result.baseline_value).split('.')[1]) <= 4


class TestEMAEdgeCases:
    """EMA基线边界情况测试"""

    def test_zero_alpha(self):
        """零平滑系数"""
        baseline = EMABaseline(alpha=0.0)
        baseline.add_observation(100.0)
        baseline.add_observation(200.0)

        result = baseline.compute_baseline()
        # alpha=0时，EMA等于初始值
        assert result.baseline_value == 100.0

    def test_one_alpha(self):
        """单位平滑系数"""
        baseline = EMABaseline(alpha=1.0)
        baseline.add_observation(100.0)
        baseline.add_observation(200.0)

        result = baseline.compute_baseline()
        # alpha=1时，EMA等于最新值
        assert result.baseline_value == 200.0

    def test_alpha_convergence(self):
        """EMA收敛性"""
        baseline = EMABaseline(alpha=0.01)  # 非常小的alpha

        for _ in range(1000):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()
        # 应该收敛到100
        assert abs(result.baseline_value - 100.0) < 1.0

    def test_variance_tracking_zero_history(self):
        """方差追踪空历史"""
        baseline = EMABaseline(alpha=0.3)
        result = baseline.compute_baseline()

        assert result.is_valid is False
        assert result.data_count == 0


class TestQuantileEdgeCases:
    """分位数基线边界情况测试"""

    def test_quantile_bounds_equal(self):
        """分位数边界相等"""
        baseline = QuantileBaseline(
            window_size=100,
            lower_quantile=0.5,
            upper_quantile=0.5
        )

        for _ in range(100):
            baseline.add_observation(100.0)

        result = baseline.compute_baseline()
        assert result.upper_bound == result.lower_bound == 100.0

    def test_extreme_quantiles(self):
        """极端分位数"""
        baseline = QuantileBaseline(
            window_size=100,
            lower_quantile=0.01,
            upper_quantile=0.99
        )

        np.random.seed(42)
        values = np.random.uniform(0, 100, 100)
        for v in values:
            baseline.add_observation(v)

        result = baseline.compute_baseline()
        assert result.lower_bound <= result.upper_bound

    def test_single_quantile_value(self):
        """单一分位数"""
        baseline = QuantileBaseline(window_size=3)

        baseline.add_observation(50.0)
        baseline.add_observation(50.0)
        baseline.add_observation(50.0)

        result = baseline.compute_baseline()
        # 3个相同值，is_valid为True（达到最小窗口要求）
        assert result.is_valid is True


class TestMultiIndicatorEdgeCases:
    """多指标基线边界情况测试"""

    def test_nonexistent_department(self):
        """不存在的科室"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)

        result = manager.get_baseline('不存在', '指标')
        assert result is None

    def test_nonexistent_indicator(self):
        """不存在的指标"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        manager.init_department_indicator('心内科', '保守度', [80.0, 85.0])

        result = manager.get_baseline('心内科', '不存在指标')
        assert result is None

    def test_different_methods_same_data(self):
        """同一数据不同方法比较"""
        data = [80.0, 85.0, 90.0, 88.0, 92.0]

        sliding = MultiIndicatorBaseline(method='sliding', window_size=5)
        ema = MultiIndicatorBaseline(method='ema', alpha=0.3)
        quantile = MultiIndicatorBaseline(method='quantile', window_size=10)

        for d in data:
            sliding.add_observation('科室', '保守度', d)
            ema.add_observation('科室', '保守度', d)
            quantile.add_observation('科室', '保守度', d)

        sliding_result = sliding.get_baseline('科室', '保守度')
        ema_result = ema.get_baseline('科室', '保守度')
        quantile_result = quantile.get_baseline('科室', '保守度')

        assert sliding_result is not None
        assert ema_result is not None
        assert quantile_result is not None

    def test_compute_all_with_empty_df(self):
        """空DataFrame"""
        manager = MultiIndicatorBaseline(method='sliding', window_size=5)
        df = pd.DataFrame(columns=['科室', '上报日期', '保守度_score'])

        results = manager.compute_all_baselines(df)
        # 空DataFrame不应该崩溃
        assert isinstance(results, dict)


class TestBaselineResult:
    """基线结果边界情况测试"""

    def test_baseline_result_with_timestamp(self):
        """带时间戳的结果"""
        ts = pd.Timestamp('2024-01-01')
        result = BaselineResult(
            baseline_value=100.0,
            upper_bound=110.0,
            lower_bound=90.0,
            is_valid=True,
            data_count=10,
            timestamp=ts
        )

        assert result.timestamp == ts

    def test_baseline_result_negative_bounds(self):
        """负值边界"""
        result = BaselineResult(
            baseline_value=-100.0,
            upper_bound=-90.0,
            lower_bound=-110.0,
            is_valid=True
        )

        assert result.baseline_value == -100.0
        assert result.upper_bound > result.lower_bound


class TestFactoryEdgeCases:
    """工厂函数边界情况测试"""

    def test_create_with_all_kwargs(self):
        """创建时传入所有参数"""
        builder = create_baseline_builder(
            'sliding',
            window_size=10,
            num_std=3.0
        )
        assert isinstance(builder, SlidingWindowBaseline)
        assert builder.window_size == 10
        assert builder.num_std == 3.0

    def test_create_invalid_method_raises(self):
        """无效方法抛出异常"""
        with pytest.raises(ValueError) as excinfo:
            create_baseline_builder('invalid_method')
        assert '未知的基线方法' in str(excinfo.value)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
