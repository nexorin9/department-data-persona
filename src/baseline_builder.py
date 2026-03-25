"""
科室数据人格基线建立模块

使用三种方法建立科室历史人格特征的基线：
1. 滑动窗口基线（SlidingWindowBaseline）：使用历史N个月数据建立滚动基线
2. EMA基线（EMABaseline）：使用指数加权移动平均建立动态基线
3. 分位数基线（QuantileBaseline）：使用历史分位数建立正常范围
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
from pathlib import Path


@dataclass
class BaselineResult:
    """基线计算结果"""

    baseline_value: float
    upper_bound: float
    lower_bound: float
    is_valid: bool = True
    data_count: int = 0
    timestamp: Optional[pd.Timestamp] = None


class SlidingWindowBaseline:
    """
    滑动窗口基线

    使用历史N个月数据建立滚动基线，适合检测长期趋势变化。
    """

    def __init__(self, window_size: int = 12, num_std: float = 2.0):
        """
        初始化滑动窗口基线

        Args:
            window_size: 窗口大小（数据点数量）
            num_std: 标准差倍数，用于计算上下界
        """
        self.window_size = window_size
        self.num_std = num_std
        self.history: List[float] = []
        self.timestamps: List[pd.Timestamp] = []

    def add_observation(
        self, value: float, timestamp: Optional[pd.Timestamp] = None
    ) -> BaselineResult:
        """
        添加新的观测值并更新基线

        Args:
            value: 观测值
            timestamp: 观测时间戳

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        self.history.append(value)
        self.timestamps.append(timestamp)

        # 保持窗口大小
        if len(self.history) > self.window_size:
            self.history.pop(0)
            self.timestamps.pop(0)

        return self.compute_baseline()

    def compute_baseline(self) -> BaselineResult:
        """
        计算当前基线

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        if len(self.history) < 2:
            return BaselineResult(
                baseline_value=np.mean(self.history) if self.history else 0.0,
                upper_bound=np.mean(self.history) if self.history else 0.0,
                lower_bound=np.mean(self.history) if self.history else 0.0,
                is_valid=False,
                data_count=len(self.history),
                timestamp=self.timestamps[-1] if self.timestamps else None,
            )

        mean_val = np.mean(self.history)
        std_val = np.std(self.history)

        return BaselineResult(
            baseline_value=round(mean_val, 4),
            upper_bound=round(mean_val + self.num_std * std_val, 4),
            lower_bound=round(mean_val - self.num_std * std_val, 4),
            is_valid=True,
            data_count=len(self.history),
            timestamp=self.timestamps[-1] if self.timestamps else None,
        )

    def plot_baseline(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化基线

        Args:
            save_path: 可选，保存图片的路径

        Returns:
            matplotlib Figure 对象
        """
        if len(self.history) < 2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(
                0.5,
                0.5,
                "数据不足，无法绘制基线图",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return fig

        result = self.compute_baseline()

        fig, ax = plt.subplots(figsize=(12, 6))

        # 绘制历史数据
        ax.plot(
            range(len(self.history)),
            self.history,
            "b-",
            label="历史数据",
            linewidth=1.5,
            marker="o",
            markersize=4,
        )

        # 绘制基线
        ax.axhline(
            y=result.baseline_value,
            color="g",
            linestyle="--",
            label=f"基线 ({result.baseline_value:.2f})",
        )

        # 绘制上下界
        ax.fill_between(
            range(len(self.history)),
            result.lower_bound,
            result.upper_bound,
            alpha=0.2,
            color="green",
            label="正常范围",
        )

        ax.set_xlabel("时间序列")
        ax.set_ylabel("指标值")
        ax.set_title(f"滑动窗口基线 (窗口={self.window_size})")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig


class EMABaseline:
    """
    指数加权移动平均基线

    使用指数加权移动平均建立动态基线，对近期数据赋予更高权重。
    """

    def __init__(self, alpha: float = 0.3, num_std: float = 2.0):
        """
        初始化EMA基线

        Args:
            alpha: EMA平滑系数（0-1），越大越重视近期数据
            num_std: 标准差倍数，用于计算上下界
        """
        self.alpha = alpha
        self.num_std = num_std
        self.ema: Optional[float] = None
        self.ema_sq: Optional[float] = None  # 用于计算EMA方差
        self.history: List[float] = []
        self.variance_history: List[float] = []
        self.timestamps: List[Optional[pd.Timestamp]] = []

    def add_observation(
        self, value: float, timestamp: Optional[pd.Timestamp] = None
    ) -> BaselineResult:
        """
        添加新的观测值并更新基线

        Args:
            value: 观测值
            timestamp: 观测时间戳

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        self.history.append(value)
        self.timestamps.append(timestamp)

        if self.ema is None:
            self.ema = value
            self.ema_sq = value**2
        else:
            self.ema = self.alpha * value + (1 - self.alpha) * self.ema
            self.ema_sq = self.alpha * (value**2) + (1 - self.alpha) * self.ema_sq

        # 计算EMA方差
        if len(self.history) >= 2:
            # 使用递推公式计算方差
            variance = self.ema_sq - self.ema**2
            # 偏差校正（有限样本）
            variance *= (
                len(self.history) / (len(self.history) - 1)
                if len(self.history) > 1
                else 1
            )
            variance = max(0, variance)  # 确保非负
            self.variance_history.append(variance)

        return self.compute_baseline()

    def compute_baseline(self) -> BaselineResult:
        """
        计算当前基线

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        if self.ema is None:
            return BaselineResult(
                baseline_value=0.0,
                upper_bound=0.0,
                lower_bound=0.0,
                is_valid=False,
                data_count=0,
            )

        # 计算标准差
        if len(self.variance_history) >= 3:
            # 使用最近几个方差值的平均
            recent_variances = self.variance_history[
                -min(5, len(self.variance_history)) :
            ]
            avg_variance = np.mean(recent_variances)
            is_valid = True
        elif len(self.history) >= 2:
            avg_variance = np.var(self.history)
            is_valid = True
        else:
            avg_variance = 0.0
            is_valid = False  # 数据不足以计算可靠的方差

        std_val = np.sqrt(avg_variance)

        return BaselineResult(
            baseline_value=round(self.ema, 4),
            upper_bound=round(self.ema + self.num_std * std_val, 4),
            lower_bound=round(self.ema - self.num_std * std_val, 4),
            is_valid=is_valid,
            data_count=len(self.history),
            timestamp=self.timestamps[-1] if self.timestamps else None,
        )

    def plot_baseline(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化基线

        Args:
            save_path: 可选，保存图片的路径

        Returns:
            matplotlib Figure 对象
        """
        if len(self.history) < 2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(
                0.5,
                0.5,
                "数据不足，无法绘制基线图",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return fig

        result = self.compute_baseline()

        # 计算EMA序列用于绘图
        ema_series = []
        ema_val = None
        for v in self.history:
            if ema_val is None:
                ema_val = v
            else:
                ema_val = self.alpha * v + (1 - self.alpha) * ema_val
            ema_series.append(ema_val)

        fig, ax = plt.subplots(figsize=(12, 6))

        # 绘制历史数据
        ax.plot(
            range(len(self.history)),
            self.history,
            "b-",
            label="历史数据",
            linewidth=1.5,
            marker="o",
            markersize=4,
            alpha=0.6,
        )

        # 绘制EMA
        ax.plot(
            range(len(ema_series)),
            ema_series,
            "r-",
            label=f"EMA (α={self.alpha})",
            linewidth=2,
        )

        # 绘制基线
        ax.axhline(
            y=result.baseline_value,
            color="g",
            linestyle="--",
            label=f"基线 ({result.baseline_value:.2f})",
        )

        # 绘制上下界
        ax.fill_between(
            range(len(self.history)),
            result.lower_bound,
            result.upper_bound,
            alpha=0.2,
            color="green",
            label="正常范围",
        )

        ax.set_xlabel("时间序列")
        ax.set_ylabel("指标值")
        ax.set_title(f"EMA基线 (α={self.alpha})")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig


class QuantileBaseline:
    """
    分位数基线

    使用历史分位数建立正常范围，适合非正态分布数据。
    """

    def __init__(
        self,
        window_size: int = 50,
        lower_quantile: float = 0.1,
        upper_quantile: float = 0.9,
    ):
        """
        初始化分位数基线

        Args:
            window_size: 窗口大小
            lower_quantile: 下分位数（0-1）
            upper_quantile: 上分位数（0-1）
        """
        self.window_size = window_size
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.history: List[float] = []

    def add_observation(
        self, value: float, timestamp: Optional[pd.Timestamp] = None
    ) -> BaselineResult:
        """
        添加新的观测值并更新基线

        Args:
            value: 观测值
            timestamp: 观测时间戳（未使用，兼容接口）

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        self.history.append(value)

        # 保持窗口大小
        if len(self.history) > self.window_size:
            self.history.pop(0)

        return self.compute_baseline()

    def compute_baseline(self) -> BaselineResult:
        """
        计算当前基线

        Returns:
            BaselineResult: 包含基线值和上下界的结果
        """
        if len(self.history) < 3:
            median_val = np.median(self.history) if self.history else 0.0
            return BaselineResult(
                baseline_value=round(median_val, 4),
                upper_bound=round(median_val, 4),
                lower_bound=round(median_val, 4),
                is_valid=False,
                data_count=len(self.history),
            )

        median_val = np.median(self.history)
        lower_bound = np.percentile(self.history, self.lower_quantile * 100)
        upper_bound = np.percentile(self.history, self.upper_quantile * 100)

        return BaselineResult(
            baseline_value=round(median_val, 4),
            upper_bound=round(upper_bound, 4),
            lower_bound=round(lower_bound, 4),
            is_valid=True,
            data_count=len(self.history),
        )

    def is_anomaly(self, value: float) -> bool:
        """
        判断值是否异常（超出正常范围）

        Args:
            value: 待检测的值

        Returns:
            bool: True 表示异常
        """
        result = self.compute_baseline()
        return bool(value < result.lower_bound or value > result.upper_bound)

    def plot_baseline(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化基线

        Args:
            save_path: 可选，保存图片的路径

        Returns:
            matplotlib Figure 对象
        """
        if len(self.history) < 2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(
                0.5,
                0.5,
                "数据不足，无法绘制基线图",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return fig

        result = self.compute_baseline()

        fig, ax = plt.subplots(figsize=(12, 6))

        # 绘制历史数据
        ax.plot(
            range(len(self.history)),
            self.history,
            "b-",
            label="历史数据",
            linewidth=1.5,
            marker="o",
            markersize=4,
        )

        # 绘制中位数
        ax.axhline(
            y=result.baseline_value,
            color="g",
            linestyle="--",
            label=f"中位数 ({result.baseline_value:.2f})",
        )

        # 绘制上下界
        ax.axhline(
            y=result.upper_bound,
            color="orange",
            linestyle=":",
            label=f"上分位数 ({result.upper_bound:.2f})",
        )
        ax.axhline(
            y=result.lower_bound,
            color="orange",
            linestyle=":",
            label=f"下分位数 ({result.lower_bound:.2f})",
        )

        ax.fill_between(
            range(len(self.history)),
            result.lower_bound,
            result.upper_bound,
            alpha=0.2,
            color="green",
            label="正常范围",
        )

        ax.set_xlabel("时间序列")
        ax.set_ylabel("指标值")
        ax.set_title(
            f"分位数基线 ({self.lower_quantile * 100:.0f}%-{self.upper_quantile * 100:.0f}%)"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig


class MultiIndicatorBaseline:
    """
    多指标基线管理器

    同时管理多个指标的基线，支持按科室分别建立基线。
    """

    def __init__(self, method: str = "sliding", **kwargs):
        """
        初始化多指标基线管理器

        Args:
            method: 基线方法 ('sliding', 'ema', 'quantile')
            **kwargs: 传递给各基线类的参数
        """
        self.method = method
        self.kwargs = kwargs
        self.baselines: Dict[str, Dict[str, Any]] = {}

    def _create_baseline(self) -> Any:
        """根据配置创建基线实例"""
        if self.method == "sliding":
            return SlidingWindowBaseline(**self.kwargs)
        elif self.method == "ema":
            return EMABaseline(**self.kwargs)
        elif self.method == "quantile":
            return QuantileBaseline(**self.kwargs)
        else:
            raise ValueError(f"未知的基线方法: {self.method}")

    def init_department_indicator(
        self,
        department: str,
        indicator: str,
        initial_data: Optional[List[float]] = None,
    ) -> None:
        """
        初始化科室-指标组合的基线

        Args:
            department: 科室名称
            indicator: 指标名称
            initial_data: 初始历史数据
        """
        baseline = self._create_baseline()

        if initial_data:
            for value in initial_data:
                baseline.add_observation(value)

        if department not in self.baselines:
            self.baselines[department] = {}

        self.baselines[department][indicator] = baseline

    def add_observation(
        self,
        department: str,
        indicator: str,
        value: float,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> BaselineResult:
        """
        添加观测值

        Args:
            department: 科室名称
            indicator: 指标名称
            value: 观测值
            timestamp: 时间戳

        Returns:
            BaselineResult: 基线结果
        """
        if (
            department not in self.baselines
            or indicator not in self.baselines[department]
        ):
            self.init_department_indicator(department, indicator)

        baseline = self.baselines[department][indicator]
        return baseline.add_observation(value, timestamp)

    def get_baseline(self, department: str, indicator: str) -> Optional[BaselineResult]:
        """
        获取当前基线

        Args:
            department: 科室名称
            indicator: 指标名称

        Returns:
            BaselineResult 或 None
        """
        if (
            department not in self.baselines
            or indicator not in self.baselines[department]
        ):
            return None

        return self.baselines[department][indicator].compute_baseline()

    def compute_all_baselines(
        self,
        df: pd.DataFrame,
        departments: Optional[List[str]] = None,
        indicators: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, BaselineResult]]:
        """
        计算所有科室-指标组合的基线

        Args:
            df: 包含数据的 DataFrame
            departments: 可选，要处理的科室列表
            indicators: 可选，要处理的指标列表

        Returns:
            科室-指标 到 BaselineResult 的字典
        """
        if departments is None:
            departments = df["科室"].unique().tolist()

        if indicators is None:
            # 排除非指标列
            exclude_cols = ["科室", "科室分类", "上报日期", "周次", "修改频率"]
            indicators = [col for col in df.columns if col not in exclude_cols]

        results = {}

        for dept in departments:
            dept_data = df[df["科室"] == dept].sort_values("上报日期")
            results[dept] = {}

            for ind in indicators:
                if ind not in dept_data.columns:
                    continue

                # 初始化基线
                self.init_department_indicator(dept, ind)

                # 逐条添加数据
                for _, row in dept_data.iterrows():
                    value = row[ind]
                    if pd.notna(value):
                        timestamp = row.get("上报日期")
                        self.add_observation(dept, ind, float(value), timestamp)

                # 计算并保存基线结果
                results[dept][ind] = self.get_baseline(dept, ind)

        return results


def create_baseline_builder(method: str = "sliding", **kwargs) -> Any:
    """
    工厂函数：创建基线构建器

    Args:
        method: 基线方法 ('sliding', 'ema', 'quantile')
        **kwargs: 传递给基线类的参数

    Returns:
        基线构建器实例
    """
    if method == "sliding":
        return SlidingWindowBaseline(**kwargs)
    elif method == "ema":
        return EMABaseline(**kwargs)
    elif method == "quantile":
        return QuantileBaseline(**kwargs)
    else:
        raise ValueError(f"未知的基线方法: {method}")


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data
    from persona_extractor import extract_all_persona_features, compute_persona_scores

    # 测试数据路径
    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        df = load_department_data(str(data_path))

        print("=" * 60)
        print("测试基线建立模块")
        print("=" * 60)

        # 测试不同基线方法
        methods = ["sliding", "ema", "quantile"]
        test_indicator = "保守度_score"

        # 提取保守度分数
        departments = df["科室"].unique()[:2]  # 只测试前2个科室

        for method in methods:
            print(f"\n--- {method.upper()} 基线 ---")

            if method == "sliding":
                builder = SlidingWindowBaseline(window_size=6, num_std=2.0)
            elif method == "ema":
                builder = EMABaseline(alpha=0.3, num_std=2.0)
            else:
                builder = QuantileBaseline(
                    window_size=20, lower_quantile=0.1, upper_quantile=0.9
                )

            for dept in departments:
                dept_data = df[df["科室"] == dept].copy()
                features = extract_all_persona_features(dept_data)
                scores = compute_persona_scores(features)
                conserv_score = scores["conservatism"]

                result = builder.add_observation(conserv_score)
                print(
                    f"科室: {dept}, 保守度: {conserv_score:.2f}, "
                    f"基线: {result.baseline_value:.2f}, "
                    f"范围: [{result.lower_bound:.2f}, {result.upper_bound:.2f}]"
                )

        # 测试多指标基线
        print("\n--- 多指标基线测试 ---")
        multi_baseline = MultiIndicatorBaseline(
            method="sliding", window_size=6, num_std=2.0
        )
        results = multi_baseline.compute_all_baselines(df, departments=["心内"])

        for dept, indicators in results.items():
            print(f"\n科室: {dept}")
            for ind, result in indicators.items():
                if result:
                    print(
                        f"  {ind}: 基线={result.baseline_value:.2f}, "
                        f"范围=[{result.lower_bound:.2f}, {result.upper_bound:.2f}]"
                    )
    else:
        print(f"测试数据不存在: {data_path}")
