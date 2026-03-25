"""
科室数据人格漂移检测模块

实现多维人格特征的漂移检测：
1. PSI（Population Stability Index）：比较实际分布 vs 基线分布的漂移程度
2. KS test（Kolmogorov-Smirnov）：非参数检验检测分布变化
3. EWMA控制图：检测持续小幅度漂移
4. CUSUM控制图：检测累积偏移
5. 综合漂移评分
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from scipy.stats import ks_2samp


@dataclass
class DriftResult:
    """漂移检测结果"""

    has_drift: bool
    drift_score: float  # 0-1，越大表示漂移越严重
    drift_type: str  # 'psi', 'ks', 'ewma', 'cusum', 'combined'
    details: Dict[str, Any]
    timestamp: Optional[pd.Timestamp] = None


class PSIDriftDetector:
    """
    PSI（Population Stability Index）漂移检测器

    PSI用于比较两个分布的差异，常用于评分卡模型监控。
    PSI < 0.1: 无明显漂移
    0.1 <= PSI < 0.2: 轻度漂移
    PSI >= 0.2: 明显漂移
    """

    def __init__(self, bins: int = 10, threshold: float = 0.2):
        """
        初始化PSI检测器

        Args:
            bins: 分箱数量
            threshold: 漂移阈值（默认0.2）
        """
        self.bins = bins
        self.threshold = threshold
        self.baseline: Optional[np.ndarray] = None
        self.bin_edges: Optional[np.ndarray] = None
        self.baseline_proportions: Optional[np.ndarray] = None

    def fit(self, baseline_data: np.ndarray) -> "PSIDriftDetector":
        """
        学习基线分布

        Args:
            baseline_data: 基线数据

        Returns:
            self
        """
        self.baseline = baseline_data.copy()

        # 计算分箱边界
        self.bin_edges = np.percentile(
            self.baseline, np.linspace(0, 100, self.bins + 1)
        )

        # 确保边界唯一
        self.bin_edges = np.unique(self.bin_edges)

        # 计算基线各箱的比例
        self.baseline_proportions = self._compute_proportions(self.baseline)

        return self

    def _compute_proportions(self, data: np.ndarray) -> np.ndarray:
        """计算数据在各箱中的比例"""
        if self.bin_edges is None or len(self.bin_edges) < 2:
            return np.ones(self.bins) / self.bins

        proportions = np.zeros(len(self.bin_edges) - 1)

        for i in range(len(proportions)):
            if i < len(proportions) - 1:
                mask = (data >= self.bin_edges[i]) & (data < self.bin_edges[i + 1])
            else:
                mask = (data >= self.bin_edges[i]) & (data <= self.bin_edges[i + 1])
            proportions[i] = mask.sum()

        # 避免除零
        proportions = np.where(proportions == 0, 0.0001, proportions)
        proportions = proportions / proportions.sum()

        return proportions

    def compute_psi(self, new_data: np.ndarray) -> float:
        """
        计算PSI值

        Args:
            new_data: 新数据

        Returns:
            PSI值
        """
        if self.baseline_proportions is None:
            raise ValueError("必须先调用fit()方法")

        new_proportions = self._compute_proportions(new_data)

        # 计算PSI
        # PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                (new_proportions > 0) & (self.baseline_proportions > 0),
                new_proportions / self.baseline_proportions,
                1,
            )
            psi = np.sum((new_proportions - self.baseline_proportions) * np.log(ratio))

        return float(psi)

    def detect(self, new_data: np.ndarray) -> DriftResult:
        """
        检测漂移

        Args:
            new_data: 新数据

        Returns:
            DriftResult: 漂移检测结果
        """
        psi = self.compute_psi(new_data)

        has_drift = psi >= self.threshold
        drift_score = min(1.0, psi / 0.4)  # 归一化到0-1

        return DriftResult(
            has_drift=has_drift,
            drift_score=round(drift_score, 4),
            drift_type="psi",
            details={
                "psi": round(psi, 4),
                "threshold": self.threshold,
                "interpretation": self._interpret_psi(psi),
            },
        )

    def _interpret_psi(self, psi: float) -> str:
        """解释PSI值"""
        if psi < 0.1:
            return "无明显漂移"
        elif psi < 0.2:
            return "轻度漂移，建议关注"
        else:
            return "明显漂移，需要处理"


class KSTestDriftDetector:
    """
    KS检验（Kolmogorov-Smirnov）漂移检测器

    非参数检验，不需要数据服从特定分布。
    p-value < 0.05: 拒绝原假设，认为存在漂移
    """

    def __init__(self, significance_level: float = 0.05):
        """
        初始化KS检测器

        Args:
            significance_level: 显著性水平（默认0.05）
        """
        self.significance_level = significance_level
        self.baseline: Optional[np.ndarray] = None

    def fit(self, baseline_data: np.ndarray) -> "KSTestDriftDetector":
        """
        学习基线分布

        Args:
            baseline_data: 基线数据

        Returns:
            self
        """
        self.baseline = baseline_data.copy()
        return self

    def detect(self, new_data: np.ndarray) -> DriftResult:
        """
        检测漂移

        Args:
            new_data: 新数据

        Returns:
            DriftResult: 漂移检测结果
        """
        if self.baseline is None:
            raise ValueError("必须先调用fit()方法")

        # KS检验
        statistic, p_value = ks_2samp(self.baseline, new_data)

        has_drift = p_value < self.significance_level

        # 漂移分数：基于统计量和p值
        # 统计量越大，p值越小，漂移越严重
        drift_score = min(1.0, statistic + (1 - p_value) * 0.3)

        return DriftResult(
            has_drift=has_drift,
            drift_score=round(drift_score, 4),
            drift_type="ks",
            details={
                "ks_statistic": round(statistic, 4),
                "p_value": round(p_value, 6),
                "significance_level": self.significance_level,
                "interpretation": self._interpret_ks(statistic, p_value),
            },
        )

    def _interpret_ks(self, statistic: float, p_value: float) -> str:
        """解释KS检验结果"""
        if p_value >= self.significance_level:
            return "无明显漂移"
        elif statistic < 0.15:
            return "轻度漂移，分布形状略有变化"
        elif statistic < 0.3:
            return "中度漂移，分布存在明显差异"
        else:
            return "严重漂移，分布完全不同"


class EWMADriftDetector:
    """
    EWMA（指数加权移动平均）控制图漂移检测器

    用于检测持续小幅度漂移，对近期数据赋予更高权重。
    """

    def __init__(self, alpha: float = 0.1, lambda_: float = 2.5, target: float = 0.0):
        """
        初始化EWMA检测器

        Args:
            alpha: 平滑系数（0-1），越大越重视近期数据
            lambda_: 控制图参数（通常2.5-3）
            target: 目标值（漂移检测中通常为0）
        """
        self.alpha = alpha
        self.lambda_ = lambda_
        self.target = target
        self.ewma_history: List[float] = []
        self.variance_history: List[float] = []
        self.z_score_history: List[float] = []

    def add_observation(self, value: float) -> DriftResult:
        """
        添加观测值并检测漂移

        Args:
            value: 观测值

        Returns:
            DriftResult: 漂移检测结果
        """
        # 计算EWMA
        if len(self.ewma_history) == 0:
            ewma = value
        else:
            ewma = self.alpha * value + (1 - self.alpha) * self.ewma_history[-1]

        self.ewma_history.append(ewma)

        # 计算控制限
        if len(self.ewma_history) >= 2:
            variance = np.var(self.ewma_history)
        else:
            variance = 0.0

        self.variance_history.append(variance)

        # 计算Z分数
        std_val = np.sqrt(variance) if variance > 0 else 1.0
        z_score = abs(ewma - self.target) / std_val if std_val > 0 else 0.0
        self.z_score_history.append(z_score)

        # 判断是否漂移
        # EWMA控制图：超出 lambda_ * sigma 则认为异常
        has_drift = z_score > self.lambda_

        # 漂移分数：基于累积的z_score
        avg_z = np.mean(self.z_score_history) if self.z_score_history else 0.0
        max_z = np.max(self.z_score_history) if self.z_score_history else 0.0
        drift_score = min(1.0, avg_z / self.lambda_ * 0.5 + max_z / self.lambda_ * 0.5)

        return DriftResult(
            has_drift=has_drift,
            drift_score=round(drift_score, 4),
            drift_type="ewma",
            details={
                "ewma": round(ewma, 4),
                "z_score": round(z_score, 4),
                "control_limit": round(self.lambda_ * std_val, 4),
                "avg_z_score": round(avg_z, 4),
                "max_z_score": round(max_z, 4),
            },
        )

    def detect(self, data: np.ndarray) -> DriftResult:
        """
        对整个数据序列检测漂移

        Args:
            data: 数据序列

        Returns:
            DriftResult: 漂移检测结果
        """
        for value in data:
            result = self.add_observation(value)

        return result


class CUSUMDriftDetector:
    """
    CUSUM（累积和）控制图漂移检测器

    用于检测累积偏移，对持续的小偏移敏感。
    """

    def __init__(self, k: float = 0.5, h: float = 5.0, target: float = 0.0):
        """
        初始化CUSUM检测器

        Args:
            k: 参考值（允许的正常波动，通常为目标标准差的0.5）
            h: 检测阈值（通常4-5）
            target: 目标值
        """
        self.k = k
        self.h = h
        self.target = target
        self.cusum_pos: float = 0.0  # 正向累积和
        self.cusum_neg: float = 0.0  # 负向累积和
        self.cusum_history: List[Tuple[float, float]] = []

    def add_observation(self, value: float) -> DriftResult:
        """
        添加观测值并检测漂移

        Args:
            value: 观测值

        Returns:
            DriftResult: 漂移检测结果
        """
        # 计算偏离
        deviation = value - self.target

        # 更新CUSUM
        self.cusum_pos = max(0, self.cusum_pos + deviation - self.k)
        self.cusum_neg = max(0, self.cusum_neg - deviation - self.k)

        self.cusum_history.append((self.cusum_pos, self.cusum_neg))

        # 判断是否漂移
        has_drift = self.cusum_pos > self.h or self.cusum_neg > self.h

        # 漂移分数
        total_cusum = self.cusum_pos + self.cusum_neg
        drift_score = min(1.0, total_cusum / (self.h * 2))

        return DriftResult(
            has_drift=has_drift,
            drift_score=round(drift_score, 4),
            drift_type="cusum",
            details={
                "cusum_pos": round(self.cusum_pos, 4),
                "cusum_neg": round(self.cusum_neg, 4),
                "threshold_h": self.h,
                "reference_k": self.k,
                "total_cusum": round(total_cusum, 4),
            },
        )

    def detect(self, data: np.ndarray) -> DriftResult:
        """
        对整个数据序列检测漂移

        Args:
            data: 数据序列

        Returns:
            DriftResult: 漂移检测结果
        """
        for value in data:
            result = self.add_observation(value)

        return result


class CombinedDriftDetector:
    """
    综合漂移检测器

    综合使用多种检测方法，提供更全面的漂移评估。
    """

    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_alpha: float = 0.05,
        ewma_alpha: float = 0.1,
        ewma_lambda: float = 2.5,
        cusum_k: float = 0.5,
        cusum_h: float = 5.0,
    ):
        """
        初始化综合检测器

        Args:
            psi_threshold: PSI阈值
            ks_alpha: KS检验显著性水平
            ewma_alpha: EWMA平滑系数
            ewma_lambda: EWMA控制图参数
            cusum_k: CUSUM参考值
            cusum_h: CUSUM阈值
        """
        self.psi_detector = PSIDriftDetector(threshold=psi_threshold)
        self.ks_detector = KSTestDriftDetector(significance_level=ks_alpha)
        self.ewma_detector = EWMADriftDetector(alpha=ewma_alpha, lambda_=ewma_lambda)
        self.cusum_detector = CUSUMDriftDetector(k=cusum_k, h=cusum_h)

        self.baseline_fitted = False

    def fit(self, baseline_data: np.ndarray) -> "CombinedDriftDetector":
        """
        学习基线分布

        Args:
            baseline_data: 基线数据

        Returns:
            self
        """
        self.psi_detector.fit(baseline_data)
        self.ks_detector.fit(baseline_data)
        self.baseline_fitted = True
        return self

    def detect(self, new_data: np.ndarray) -> DriftResult:
        """
        综合检测漂移

        Args:
            new_data: 新数据

        Returns:
            DriftResult: 综合漂移检测结果
        """
        if not self.baseline_fitted:
            raise ValueError("必须先调用fit()方法")

        # 各方法检测结果
        psi_result = self.psi_detector.detect(new_data)
        ks_result = self.ks_detector.detect(new_data)
        ewma_result = self.ewma_detector.detect(new_data)
        cusum_result = self.cusum_detector.detect(new_data)

        # 计算综合漂移分数（加权平均）
        weights = {"psi": 0.3, "ks": 0.25, "ewma": 0.25, "cusum": 0.2}

        scores = {
            "psi": psi_result.drift_score,
            "ks": ks_result.drift_score,
            "ewma": ewma_result.drift_score,
            "cusum": cusum_result.drift_score,
        }

        combined_score = sum(weights[k] * scores[k] for k in weights)

        # 判断是否有漂移（多数方法认为有漂移）
        drift_votes = sum(
            [
                psi_result.has_drift,
                ks_result.has_drift,
                ewma_result.has_drift,
                cusum_result.has_drift,
            ]
        )
        has_drift = drift_votes >= 2  # 至少2种方法认为有漂移

        return DriftResult(
            has_drift=has_drift,
            drift_score=round(combined_score, 4),
            drift_type="combined",
            details={
                "combined_score": round(combined_score, 4),
                "psi": psi_result.details,
                "ks": ks_result.details,
                "ewma": ewma_result.details,
                "cusum": cusum_result.details,
                "drift_votes": drift_votes,
                "methods": ["psi", "ks", "ewma", "cusum"],
            },
        )

    def detect_timeseries(
        self, data: np.ndarray, window_size: int = 10
    ) -> List[DriftResult]:
        """
        对时间序列数据滑动窗口检测

        Args:
            data: 时间序列数据
            window_size: 滑动窗口大小

        Returns:
            List[DriftResult]: 每个时间点的检测结果
        """
        if not self.baseline_fitted:
            raise ValueError("必须先调用fit()方法")

        results = []

        for i in range(window_size, len(data) + 1):
            window_data = data[i - window_size : i]
            result = self.detect(window_data)
            results.append(result)

        return results


class MultiDimensionalDriftDetector:
    """
    多维度漂移检测器

    对科室的多个指标分别检测漂移，然后综合评估。
    """

    def __init__(self, **kwargs):
        """
        初始化多维度检测器

        Args:
            **kwargs: 传递给CombinedDriftDetector的参数
        """
        self.detectors: Dict[str, CombinedDriftDetector] = {}
        self.baselines: Dict[str, np.ndarray] = {}
        self.kwargs = kwargs

    def fit(self, data: Dict[str, np.ndarray]) -> "MultiDimensionalDriftDetector":
        """
        学习各维度的基线

        Args:
            data: 各维度数据字典 {指标名: 数据}

        Returns:
            self
        """
        for dimension, values in data.items():
            detector = CombinedDriftDetector(**self.kwargs)
            detector.fit(values)
            self.detectors[dimension] = detector
            self.baselines[dimension] = values

        return self

    def detect(self, new_data: Dict[str, np.ndarray]) -> Dict[str, DriftResult]:
        """
        检测各维度的漂移

        Args:
            new_data: 新数据字典 {指标名: 数据}

        Returns:
            各维度的检测结果
        """
        results = {}

        for dimension, values in new_data.items():
            if dimension in self.detectors:
                results[dimension] = self.detectors[dimension].detect(values)
            else:
                # 未见过的维度，只检测不比较
                detector = CombinedDriftDetector(**self.kwargs)
                detector.ks_detector.fit(values)
                results[dimension] = detector.ks_detector.detect(values)

        return results

    def compute_overall_drift(
        self, drift_results: Dict[str, DriftResult]
    ) -> Tuple[bool, float]:
        """
        计算整体漂移程度

        Args:
            drift_results: 各维度的检测结果

        Returns:
            (是否有整体漂移, 整体漂移分数)
        """
        if not drift_results:
            return False, 0.0

        scores = [r.drift_score for r in drift_results.values()]
        combined_score = np.mean(scores)

        # 整体漂移：多数维度有漂移或平均分数较高
        drift_count = sum(1 for r in drift_results.values() if r.has_drift)
        has_drift = bool(combined_score > 0.3 or drift_count >= len(drift_results) / 2)

        return has_drift, round(combined_score, 4)


def create_drift_detector(method: str = "combined", **kwargs) -> Any:
    """
    工厂函数：创建漂移检测器

    Args:
        method: 检测方法 ('psi', 'ks', 'ewma', 'cusum', 'combined')
        **kwargs: 传递给检测器的参数

    Returns:
        漂移检测器实例
    """
    if method == "psi":
        return PSIDriftDetector(**kwargs)
    elif method == "ks":
        return KSTestDriftDetector(**kwargs)
    elif method == "ewma":
        return EWMADriftDetector(**kwargs)
    elif method == "cusum":
        return CUSUMDriftDetector(**kwargs)
    elif method == "combined":
        return CombinedDriftDetector(**kwargs)
    else:
        raise ValueError(f"未知的检测方法: {method}")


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
        print("测试漂移检测模块")
        print("=" * 60)

        # 提取保守度分数作为示例
        departments = df["科室"].unique()[:3]

        for dept in departments:
            dept_data = df[df["科室"] == dept].copy()
            features = extract_all_persona_features(dept_data)
            scores = compute_persona_scores(features)
            conserv_score = scores["conservatism"]

            print(f"\n科室: {dept}, 保守度: {conserv_score:.2f}")

        # 分割基线期和检测期
        baseline_df = df[df["上报日期"] < "2025-10-01"]
        detect_df = df[df["上报日期"] >= "2025-10-01"]

        print("\n--- PSI检测 ---")
        for dept in departments:
            baseline_data = (
                baseline_df[baseline_df["科室"] == dept]["保守度_score"].dropna().values
            )
            detect_data = (
                detect_df[detect_df["科室"] == dept]["保守度_score"].dropna().values
            )

            if len(baseline_data) > 5 and len(detect_data) > 5:
                detector = PSIDriftDetector(bins=10, threshold=0.2)
                detector.fit(baseline_data)
                result = detector.detect(detect_data)

                print(
                    f"科室 {dept}: PSI={result.details['psi']:.4f}, "
                    f"漂移={result.has_drift}, "
                    f"解释={result.details['interpretation']}"
                )

        print("\n--- KS检验 ---")
        for dept in departments:
            baseline_data = (
                baseline_df[baseline_df["科室"] == dept]["保守度_score"].dropna().values
            )
            detect_data = (
                detect_df[detect_df["科室"] == dept]["保守度_score"].dropna().values
            )

            if len(baseline_data) > 5 and len(detect_data) > 5:
                detector = KSTestDriftDetector(significance_level=0.05)
                detector.fit(baseline_data)
                result = detector.detect(detect_data)

                print(
                    f"科室 {dept}: KS={result.details['ks_statistic']:.4f}, "
                    f"p-value={result.details['p_value']:.6f}, "
                    f"漂移={result.has_drift}"
                )

        print("\n--- EWMA控制图 ---")
        for dept in departments[:1]:  # 只测试一个科室
            dept_data = dept_df = df[df["科室"] == dept]["保守度_score"].dropna().values

            if len(dept_data) > 10:
                detector = EWMADriftDetector(alpha=0.1, lambda_=2.5)
                result = detector.detect(dept_data)

                print(
                    f"科室 {dept}: EWMA漂移检测完成, "
                    f"漂移={result.has_drift}, "
                    f"分数={result.drift_score:.4f}"
                )

        print("\n--- CUSUM控制图 ---")
        for dept in departments[:1]:  # 只测试一个科室
            dept_data = df[df["科室"] == dept]["保守度_score"].dropna().values

            if len(dept_data) > 10:
                detector = CUSUMDriftDetector(k=0.5, h=5.0)
                result = detector.detect(dept_data)

                print(
                    f"科室 {dept}: CUSUM漂移检测完成, "
                    f"漂移={result.has_drift}, "
                    f"CUSUM+={result.details['cusum_pos']:.4f}, "
                    f"CUSUM-={result.details['cusum_neg']:.4f}"
                )

        print("\n--- 综合检测 ---")
        for dept in departments:
            baseline_data = (
                baseline_df[baseline_df["科室"] == dept]["保守度_score"].dropna().values
            )
            detect_data = (
                detect_df[detect_df["科室"] == dept]["保守度_score"].dropna().values
            )

            if len(baseline_data) > 5 and len(detect_data) > 5:
                detector = CombinedDriftDetector()
                detector.fit(baseline_data)
                result = detector.detect(detect_data)

                print(
                    f"科室 {dept}: 综合漂移分数={result.drift_score:.4f}, "
                    f"漂移={result.has_drift}, "
                    f"投票数={result.details['drift_votes']}"
                )

    else:
        print(f"测试数据不存在: {data_path}")
