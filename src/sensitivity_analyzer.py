"""
科室数据人格敏感性分析模块

分析人格特征评分对参数变化的敏感程度，提高工具的可解释性：
1. 漂移阈值敏感性分析：分析不同漂移阈值对漂移检测结果的影响
2. 基线窗口敏感性分析：分析不同基线窗口长度对基线计算结果的影响
3. 生成敏感性分析报告
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
from pathlib import Path


@dataclass
class ThresholdSensitivityResult:
    """阈值敏感性分析结果"""

    parameter_name: str
    parameter_values: List[float]
    drift_counts: List[int]  # 各阈值下的漂移检测数量
    drift_rates: List[float]  # 各阈值下的漂移率
    sensitivity_score: float  # 敏感度评分（阈值变化导致结果差异的程度）
    stable_threshold_range: Tuple[float, float]  # 稳定阈值范围
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WindowSensitivityResult:
    """窗口敏感性分析结果"""

    parameter_name: str
    window_sizes: List[int]
    baseline_means: List[float]  # 各窗口大小下的基线均值
    baseline_stds: List[float]  # 各窗口大小下的基线标准差
    sensitivity_score: float  # 敏感度评分
    stable_window_range: Tuple[int, int]  # 稳定窗口范围
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SensitivityAnalysisReport:
    """敏感性分析综合报告"""

    threshold_analysis: Dict[str, ThresholdSensitivityResult]
    window_analysis: Dict[str, WindowSensitivityResult]
    overall_sensitivity: float  # 整体敏感度评分
    recommendations: List[str]  # 建议
    plot_paths: Dict[str, str] = field(default_factory=dict)


class SensitivityAnalyzer:
    """
    敏感性分析器

    分析人格特征评分对参数变化的敏感程度。
    """

    def __init__(self, data: pd.DataFrame):
        """
        初始化敏感性分析器

        Args:
            data: 科室数据 DataFrame
        """
        self.data = data
        self.departments = data["科室"].unique().tolist()
        self._persona_scores_cache: Optional[Dict[str, Dict[str, float]]] = None

    def _get_persona_scores(self) -> Dict[str, Dict[str, float]]:
        """
        获取所有科室的人格评分（带缓存）

        Returns:
            {科室: {维度: 评分}}
        """
        if self._persona_scores_cache is not None:
            return self._persona_scores_cache

        from persona_extractor import (
            extract_all_persona_features,
            compute_persona_scores,
        )

        scores = {}
        for dept in self.departments:
            dept_data = self.data[self.data["科室"] == dept].copy()
            if len(dept_data) > 0:
                features = extract_all_persona_features(dept_data)
                scores[dept] = compute_persona_scores(features)

        self._persona_scores_cache = scores
        return scores

    def analyze_threshold_sensitivity(
        self, thresholds: Optional[List[float]] = None, department: Optional[str] = None
    ) -> Dict[str, ThresholdSensitivityResult]:
        """
        分析漂移阈值敏感性

        Args:
            thresholds: 要测试的阈值列表，默认为 [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
            department: 要分析的科室，默认分析所有科室

        Returns:
            各参数名的敏感性分析结果
        """
        if thresholds is None:
            thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]

        scores = self._get_persona_scores()

        # 分析的科室
        target_departments = [department] if department else self.departments

        results = {}

        # 1. PSI阈值敏感性
        psi_results = self._analyze_psi_threshold(
            scores, target_departments, thresholds
        )
        results["psi_threshold"] = psi_results

        # 2. KS显著性水平敏感性
        ks_results = self._analyze_ks_alpha(scores, target_departments, thresholds)
        results["ks_alpha"] = ks_results

        # 3. EWMA lambda敏感性
        lambda_values = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        ewma_results = self._analyze_ewma_lambda(
            scores, target_departments, lambda_values
        )
        results["ewma_lambda"] = ewma_results

        # 4. CUSUM h阈值敏感性
        h_values = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        cusum_results = self._analyze_cusum_h(scores, target_departments, h_values)
        results["cusum_h"] = cusum_results

        return results

    def _analyze_psi_threshold(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        thresholds: List[float],
    ) -> ThresholdSensitivityResult:
        """分析PSI阈值敏感性"""
        from drift_detector import PSIDriftDetector

        drift_counts = []
        drift_rates = []

        for thresh in thresholds:
            drift_count = 0
            total_comparisons = 0

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < 10:
                    continue

                # 模拟基线和检测期分割
                mid = len(dept_scores) // 2
                baseline = np.array(dept_scores[:mid])
                detect = np.array(dept_scores[mid:])

                if len(baseline) >= 5 and len(detect) >= 5:
                    detector = PSIDriftDetector(bins=10, threshold=thresh)
                    detector.fit(baseline)
                    result = detector.detect(detect)
                    if result.has_drift:
                        drift_count += 1
                    total_comparisons += 1

            drift_counts.append(drift_count)
            rate = drift_count / total_comparisons if total_comparisons > 0 else 0
            drift_rates.append(rate)

        # 计算敏感度评分
        sensitivity = self._compute_sensitivity_score(thresholds, drift_rates)

        # 找出稳定阈值范围（漂移率变化较小的区间）
        stable_range = self._find_stable_range(thresholds, drift_rates)

        return ThresholdSensitivityResult(
            parameter_name="PSI阈值",
            parameter_values=thresholds,
            drift_counts=drift_counts,
            drift_rates=drift_rates,
            sensitivity_score=sensitivity,
            stable_threshold_range=stable_range,
            details={
                "description": "PSI (Population Stability Index) 阈值，影响分布漂移检测的敏感度",
                "unit": "",
                "lower_better": True,  # 阈值越低越容易检测到漂移
                "total_comparisons": sum(drift_counts) // len(thresholds)
                if thresholds
                else 0,
            },
        )

    def _analyze_ks_alpha(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        alphas: List[float],
    ) -> ThresholdSensitivityResult:
        """分析KS检验显著性水平敏感性"""
        from drift_detector import KSTestDriftDetector

        drift_counts = []
        drift_rates = []

        for alpha in alphas:
            drift_count = 0
            total_comparisons = 0

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < 10:
                    continue

                mid = len(dept_scores) // 2
                baseline = np.array(dept_scores[:mid])
                detect = np.array(dept_scores[mid:])

                if len(baseline) >= 5 and len(detect) >= 5:
                    detector = KSTestDriftDetector(significance_level=alpha)
                    detector.fit(baseline)
                    result = detector.detect(detect)
                    if result.has_drift:
                        drift_count += 1
                    total_comparisons += 1

            drift_counts.append(drift_count)
            rate = drift_count / total_comparisons if total_comparisons > 0 else 0
            drift_rates.append(rate)

        sensitivity = self._compute_sensitivity_score(alphas, drift_rates)
        stable_range = self._find_stable_range(alphas, drift_rates)

        return ThresholdSensitivityResult(
            parameter_name="KS显著性水平",
            parameter_values=alphas,
            drift_counts=drift_counts,
            drift_rates=drift_rates,
            sensitivity_score=sensitivity,
            stable_threshold_range=stable_range,
            details={
                "description": "KS检验的显著性水平(alpha)，值越小要求越高才认为有漂移",
                "unit": "",
                "lower_better": False,  # alpha越小越严格
                "interpretation": "alpha越小，越容易检测到漂移",
            },
        )

    def _analyze_ewma_lambda(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        lambdas: List[float],
    ) -> ThresholdSensitivityResult:
        """分析EWMA lambda敏感性"""
        from drift_detector import EWMADriftDetector

        drift_counts = []
        drift_rates = []

        for lam in lambdas:
            drift_count = 0
            total_comparisons = 0

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < 10:
                    continue

                mid = len(dept_scores) // 2
                baseline = np.array(dept_scores[:mid])
                detect = np.array(dept_scores[mid:])

                if len(baseline) >= 5 and len(detect) >= 5:
                    detector = EWMADriftDetector(alpha=0.1, lambda_=lam)
                    # EWMADriftDetector uses add_observation API, not fit/detect
                    for val in baseline:
                        detector.add_observation(float(val))
                    has_drift = False
                    for val in detect:
                        result = detector.add_observation(float(val))
                        if result.has_drift:
                            has_drift = True
                            break
                    if has_drift:
                        drift_count += 1
                    total_comparisons += 1

            drift_counts.append(drift_count)
            rate = drift_count / total_comparisons if total_comparisons > 0 else 0
            drift_rates.append(rate)

        sensitivity = self._compute_sensitivity_score(lambdas, drift_rates)
        stable_range = self._find_stable_range(lambdas, drift_rates)

        return ThresholdSensitivityResult(
            parameter_name="EWMA控制限",
            parameter_values=lambdas,
            drift_counts=drift_counts,
            drift_rates=drift_rates,
            sensitivity_score=sensitivity,
            stable_threshold_range=stable_range,
            details={
                "description": "EWMA控制图的lambda参数，控制限 = lambda * sigma",
                "unit": "",
                "lower_better": False,  # lambda越大越宽松
                "interpretation": "lambda越大，越难检测到漂移",
            },
        )

    def _analyze_cusum_h(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        h_values: List[float],
    ) -> ThresholdSensitivityResult:
        """分析CUSUM h阈值敏感性"""
        from drift_detector import CUSUMDriftDetector

        drift_counts = []
        drift_rates = []

        for h in h_values:
            drift_count = 0
            total_comparisons = 0

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < 10:
                    continue

                mid = len(dept_scores) // 2
                baseline = np.array(dept_scores[:mid])
                detect = np.array(dept_scores[mid:])

                if len(baseline) >= 5 and len(detect) >= 5:
                    target = np.mean(baseline)
                    detector = CUSUMDriftDetector(k=0.5, h=h, target=target)
                    result = detector.detect(detect)
                    if result.has_drift:
                        drift_count += 1
                    total_comparisons += 1

            drift_counts.append(drift_count)
            rate = drift_count / total_comparisons if total_comparisons > 0 else 0
            drift_rates.append(rate)

        sensitivity = self._compute_sensitivity_score(h_values, drift_rates)
        stable_range = self._find_stable_range(h_values, drift_rates)

        return ThresholdSensitivityResult(
            parameter_name="CUSUM阈值",
            parameter_values=h_values,
            drift_counts=drift_counts,
            drift_rates=drift_rates,
            sensitivity_score=sensitivity,
            stable_threshold_range=stable_range,
            details={
                "description": "CUSUM控制图的h阈值，超过此值则认为发生漂移",
                "unit": "",
                "lower_better": False,  # h越大越宽松
                "interpretation": "h越大，越难检测到漂移",
            },
        )

    def _compute_sensitivity_score(
        self, param_values: List[float], drift_rates: List[float]
    ) -> float:
        """
        计算敏感度评分

        基于参数变化范围和漂移率变化幅度计算敏感度。
        敏感度 = (max_rate - min_rate) / (max_param - min_param) * 归一化系数

        Args:
            param_values: 参数值列表
            drift_rates: 对应的漂移率列表

        Returns:
            敏感度评分 (0-1)
        """
        if len(param_values) < 2 or len(drift_rates) < 2:
            return 0.0

        max_rate = max(drift_rates)
        min_rate = min(drift_rates)
        rate_range = max_rate - min_rate

        if len(param_values) > 1:
            param_range = max(param_values) - min(param_values)
            if param_range > 0:
                normalized_sensitivity = rate_range / param_range
                # 归一化到0-1，假设最大敏感度为2.0
                sensitivity = min(1.0, normalized_sensitivity / 2.0)
            else:
                sensitivity = 0.0
        else:
            sensitivity = 0.0

        return round(sensitivity, 4)

    def _find_stable_range(
        self,
        param_values: List[float],
        drift_rates: List[float],
        tolerance: float = 0.1,
    ) -> Tuple[float, float]:
        """
        找出稳定参数范围

        在该范围内，漂移率变化较小（不超过tolerance）。

        Args:
            param_values: 参数值列表
            drift_rates: 对应的漂移率列表
            tolerance: 允许的漂移率变化范围

        Returns:
            (最小值, 最大值) 元组
        """
        if len(param_values) < 2:
            return (param_values[0], param_values[0]) if param_values else (0.0, 0.0)

        # 计算漂移率的变化梯度
        rates = np.array(drift_rates)
        if len(rates) > 1:
            diff = np.abs(np.diff(rates))
            # 找出变化最小的连续区间
            stable_indices = np.where(diff <= tolerance)[0]
            if len(stable_indices) > 0:
                min_idx = stable_indices[0]
                max_idx = stable_indices[-1] + 1
                return (param_values[min_idx], param_values[max_idx])

        # 如果没有稳定区间，返回中间范围
        return (param_values[0], param_values[-1])

    def analyze_baseline_window_sensitivity(
        self, window_sizes: Optional[List[int]] = None, department: Optional[str] = None
    ) -> Dict[str, WindowSensitivityResult]:
        """
        分析基线窗口敏感性

        Args:
            window_sizes: 要测试的窗口大小列表
            department: 要分析的科室

        Returns:
            各参数名的敏感性分析结果
        """
        if window_sizes is None:
            window_sizes = [4, 6, 8, 10, 12, 16, 20, 24, 30]

        scores = self._get_persona_scores()

        # 分析的科室
        target_departments = [department] if department else self.departments

        results = {}

        # 1. 滑动窗口大小敏感性
        sliding_results = self._analyze_sliding_window(
            scores, target_departments, window_sizes
        )
        results["sliding_window"] = sliding_results

        # 2. EMA alpha敏感性
        alpha_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        ema_results = self._analyze_ema_alpha(scores, target_departments, alpha_values)
        results["ema_alpha"] = ema_results

        # 3. 分位数窗口敏感性
        quantile_window_sizes = [10, 20, 30, 40, 50, 60]
        quantile_results = self._analyze_quantile_window(
            scores, target_departments, quantile_window_sizes
        )
        results["quantile_window"] = quantile_results

        return results

    def _analyze_sliding_window(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        window_sizes: List[int],
    ) -> WindowSensitivityResult:
        """分析滑动窗口大小敏感性"""
        from baseline_builder import SlidingWindowBaseline

        baseline_means = []
        baseline_stds = []

        for window_size in window_sizes:
            all_baseline_values = []

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < window_size:
                    continue

                # 使用滑动窗口计算基线
                builder = SlidingWindowBaseline(window_size=window_size, num_std=2.0)
                for score in dept_scores[:window_size]:
                    builder.add_observation(score)

                result = builder.compute_baseline()
                if result.is_valid:
                    all_baseline_values.append(result.baseline_value)

            if all_baseline_values:
                baseline_means.append(np.mean(all_baseline_values))
                baseline_stds.append(np.std(all_baseline_values))
            else:
                baseline_means.append(0.0)
                baseline_stds.append(0.0)

        # 计算敏感度评分
        sensitivity = self._compute_window_sensitivity(baseline_means, baseline_stds)
        stable_range = self._find_stable_window_range(window_sizes, baseline_means)

        return WindowSensitivityResult(
            parameter_name="滑动窗口大小",
            window_sizes=window_sizes,
            baseline_means=baseline_means,
            baseline_stds=baseline_stds,
            sensitivity_score=sensitivity,
            stable_window_range=stable_range,
            details={
                "description": "滑动窗口基线的窗口大小，影响基线计算的稳定性和响应速度",
                "unit": "数据点",
                "interpretation": "窗口越大，基线越稳定但响应越慢；窗口越小，响应越快但可能不稳定",
            },
        )

    def _analyze_ema_alpha(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        alpha_values: List[float],
    ) -> WindowSensitivityResult:
        """分析EMA alpha敏感性"""
        from baseline_builder import EMABaseline

        baseline_means = []
        baseline_stds = []

        for alpha in alpha_values:
            all_baseline_values = []

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < 5:
                    continue

                builder = EMABaseline(alpha=alpha, num_std=2.0)
                for score in dept_scores:
                    builder.add_observation(score)

                result = builder.compute_baseline()
                if result.is_valid:
                    all_baseline_values.append(result.baseline_value)

            if all_baseline_values:
                baseline_means.append(np.mean(all_baseline_values))
                baseline_stds.append(np.std(all_baseline_values))
            else:
                baseline_means.append(0.0)
                baseline_stds.append(0.0)

        sensitivity = self._compute_window_sensitivity(baseline_means, baseline_stds)

        return WindowSensitivityResult(
            parameter_name="EMA平滑系数",
            window_sizes=[int(a * 100) for a in alpha_values],  # 转换为整数便于展示
            baseline_means=baseline_means,
            baseline_stds=baseline_stds,
            sensitivity_score=sensitivity,
            stable_window_range=(
                int(min(alpha_values) * 100),
                int(max(alpha_values) * 100),
            ),
            details={
                "description": "EMA平滑系数(alpha)，越大越重视近期数据",
                "unit": "",
                "interpretation": "alpha越大，基线对近期数据越敏感；alpha越小，基线越平滑",
            },
        )

    def _analyze_quantile_window(
        self,
        scores: Dict[str, Dict[str, float]],
        departments: List[str],
        window_sizes: List[int],
    ) -> WindowSensitivityResult:
        """分析分位数窗口敏感性"""
        from baseline_builder import QuantileBaseline

        baseline_means = []
        baseline_stds = []

        for window_size in window_sizes:
            all_baseline_values = []

            for dept in departments:
                dept_scores = list(scores.get(dept, {}).values())
                if len(dept_scores) < window_size:
                    continue

                builder = QuantileBaseline(
                    window_size=window_size, lower_quantile=0.1, upper_quantile=0.9
                )
                for score in dept_scores[:window_size]:
                    builder.add_observation(score)

                result = builder.compute_baseline()
                if result.is_valid:
                    all_baseline_values.append(result.baseline_value)

            if all_baseline_values:
                baseline_means.append(np.mean(all_baseline_values))
                baseline_stds.append(np.std(all_baseline_values))
            else:
                baseline_means.append(0.0)
                baseline_stds.append(0.0)

        sensitivity = self._compute_window_sensitivity(baseline_means, baseline_stds)
        stable_range = self._find_stable_window_range(window_sizes, baseline_means)

        return WindowSensitivityResult(
            parameter_name="分位数窗口大小",
            window_sizes=window_sizes,
            baseline_means=baseline_means,
            baseline_stds=baseline_stds,
            sensitivity_score=sensitivity,
            stable_window_range=stable_range,
            details={
                "description": "分位数基线的窗口大小，影响分位数估计的稳定性",
                "unit": "数据点",
                "interpretation": "窗口越大，分位数估计越稳定；窗口越小，分位数估计越敏感但可能不稳定",
            },
        )

    def _compute_window_sensitivity(
        self, baseline_means: List[float], baseline_stds: List[float]
    ) -> float:
        """
        计算窗口参数的敏感度评分

        Args:
            baseline_means: 各窗口大小下的基线均值
            baseline_stds: 各窗口大小下的基线标准差

        Returns:
            敏感度评分 (0-1)
        """
        if len(baseline_means) < 2:
            return 0.0

        # 基于基线均值的变化幅度计算敏感度
        mean_range = max(baseline_means) - min(baseline_means)
        mean_val = np.mean(baseline_means)

        if mean_val > 0:
            # 变异系数方式
            cv = mean_range / mean_val
            sensitivity = min(1.0, cv)
        else:
            sensitivity = 0.0

        return round(sensitivity, 4)

    def _find_stable_window_range(
        self, window_sizes: List[int], baseline_means: List[float]
    ) -> Tuple[int, int]:
        """
        找出稳定的窗口范围

        Args:
            window_sizes: 窗口大小列表
            baseline_means: 对应的基线均值

        Returns:
            (最小窗口, 最大窗口) 元组
        """
        if len(window_sizes) < 2 or len(baseline_means) < 2:
            return (window_sizes[0], window_sizes[-1]) if window_sizes else (0, 0)

        # 计算变化率
        means = np.array(baseline_means)
        if len(means) > 1:
            diff = np.abs(np.diff(means))
            mean_diff = np.mean(diff)
            std_diff = np.std(diff)

            # 找出变化较小的连续区间
            threshold = mean_diff + std_diff if std_diff > 0 else mean_diff
            stable_indices = np.where(diff <= max(threshold, 0.01))[0]

            if len(stable_indices) > 0:
                min_idx = stable_indices[0]
                max_idx = stable_indices[-1] + 1
                return (window_sizes[min_idx], window_sizes[max_idx])

        # 返回中间范围
        return (window_sizes[0], window_sizes[-1])

    def generate_sensitivity_report(
        self, output_dir: Optional[str] = None
    ) -> SensitivityAnalysisReport:
        """
        生成敏感性分析综合报告

        Args:
            output_dir: 可选，图表输出目录

        Returns:
            SensitivityAnalysisReport 综合报告
        """
        # 执行阈值敏感性分析
        threshold_results = self.analyze_threshold_sensitivity()

        # 执行窗口敏感性分析
        window_results = self.analyze_baseline_window_sensitivity()

        # 计算整体敏感度
        all_sensitivities = [
            r.sensitivity_score for r in threshold_results.values()
        ] + [r.sensitivity_score for r in window_results.values()]
        overall_sensitivity = np.mean(all_sensitivities) if all_sensitivities else 0.0

        # 生成建议
        recommendations = self._generate_recommendations(
            threshold_results, window_results
        )

        # 生成图表
        plot_paths = {}
        if output_dir:
            plot_paths = self._save_sensitivity_plots(
                threshold_results, window_results, output_dir
            )

        return SensitivityAnalysisReport(
            threshold_analysis=threshold_results,
            window_analysis=window_results,
            overall_sensitivity=round(overall_sensitivity, 4),
            recommendations=recommendations,
            plot_paths=plot_paths,
        )

    def _generate_recommendations(
        self,
        threshold_results: Dict[str, ThresholdSensitivityResult],
        window_results: Dict[str, WindowSensitivityResult],
    ) -> List[str]:
        """生成敏感性分析建议"""
        recommendations = []

        # 分析阈值敏感性
        high_threshold_sensitivity = [
            (name, r)
            for name, r in threshold_results.items()
            if r.sensitivity_score > 0.3
        ]

        if high_threshold_sensitivity:
            recommendations.append(
                f"注意：以下阈值参数对结果影响较大，建议仔细选择："
                f"{', '.join([r.parameter_name for _, r in high_threshold_sensitivity])}"
            )

        # 分析窗口敏感性
        high_window_sensitivity = [
            (name, r) for name, r in window_results.items() if r.sensitivity_score > 0.3
        ]

        if high_window_sensitivity:
            recommendations.append(
                f"注意：以下窗口参数对基线计算影响较大："
                f"{', '.join([r.parameter_name for _, r in high_window_sensitivity])}"
            )

        # 给出稳定参数建议
        if "psi_threshold" in threshold_results:
            psi = threshold_results["psi_threshold"]
            if psi.stable_threshold_range:
                recommendations.append(
                    f"PSI阈值建议使用 {psi.stable_threshold_range[0]:.2f}-{psi.stable_threshold_range[1]:.2f} "
                    f"范围，可获得较稳定的漂移检测结果"
                )

        if "sliding_window" in window_results:
            sw = window_results["sliding_window"]
            if sw.stable_window_range:
                recommendations.append(
                    f"滑动窗口大小建议使用 {sw.stable_window_range[0]}-{sw.stable_window_range[1]} "
                    f"范围，平衡稳定性和响应速度"
                )

        if "ema_alpha" in window_results:
            ema = window_results["ema_alpha"]
            if ema.stable_window_range:
                recommendations.append(
                    f"EMA平滑系数建议使用 {ema.stable_window_range[0] / 100:.2f}-{ema.stable_window_range[1] / 100:.2f} "
                    f"范围，平衡平滑度和敏感性"
                )

        if not recommendations:
            recommendations.append("当前参数配置较为稳健，对结果影响较小")

        return recommendations

    def _save_sensitivity_plots(
        self,
        threshold_results: Dict[str, ThresholdSensitivityResult],
        window_results: Dict[str, WindowSensitivityResult],
        output_dir: str,
    ) -> Dict[str, str]:
        """保存敏感性分析图表"""
        import os

        os.makedirs(output_dir, exist_ok=True)

        plot_paths = {}

        # 阈值敏感性图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("漂移阈值敏感性分析", fontsize=14, fontweight="bold")

        for idx, (name, result) in enumerate(list(threshold_results.items())[:4]):
            ax = axes[idx // 2, idx % 2]
            ax.plot(
                result.parameter_values,
                result.drift_rates,
                "o-",
                linewidth=2,
                markersize=6,
            )
            ax.set_xlabel(result.parameter_name)
            ax.set_ylabel("漂移率")
            ax.set_title(
                f"{result.parameter_name} vs 漂移率\n(敏感度: {result.sensitivity_score:.4f})"
            )
            ax.grid(True, alpha=0.3)

            # 标注稳定范围
            if hasattr(result, "stable_threshold_range"):
                stable_range = result.stable_threshold_range
                if isinstance(stable_range[0], float):
                    ax.axvspan(
                        stable_range[0],
                        stable_range[1],
                        alpha=0.2,
                        color="green",
                        label="稳定范围",
                    )
                ax.legend()

        plt.tight_layout()
        threshold_plot_path = os.path.join(output_dir, "threshold_sensitivity.png")
        plt.savefig(threshold_plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        plot_paths["threshold_sensitivity"] = threshold_plot_path

        # 窗口敏感性图
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("基线窗口敏感性分析", fontsize=14, fontweight="bold")

        for idx, (name, result) in enumerate(list(window_results.items())[:3]):
            ax = axes[idx]
            ax.plot(
                result.window_sizes,
                result.baseline_means,
                "o-",
                linewidth=2,
                markersize=6,
            )
            ax.fill_between(
                result.window_sizes,
                np.array(result.baseline_means) - np.array(result.baseline_stds),
                np.array(result.baseline_means) + np.array(result.baseline_stds),
                alpha=0.2,
            )
            ax.set_xlabel(result.parameter_name)
            ax.set_ylabel("基线均值")
            ax.set_title(
                f"{result.parameter_name}\n(敏感度: {result.sensitivity_score:.4f})"
            )
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        window_plot_path = os.path.join(output_dir, "window_sensitivity.png")
        plt.savefig(window_plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        plot_paths["window_sensitivity"] = window_plot_path

        return plot_paths


def generate_sensitivity_report_markdown(
    report: SensitivityAnalysisReport, output_path: Optional[str] = None
) -> str:
    """
    生成敏感性分析Markdown报告

    Args:
        report: 敏感性分析报告
        output_path: 可选，输出文件路径

    Returns:
        Markdown格式的报告内容
    """
    lines = [
        "# 敏感性分析报告",
        "",
        f"**整体敏感度评分**: {report.overall_sensitivity:.4f}",
        "",
        "---",
        "",
        "## 一、阈值敏感性分析",
        "",
    ]

    # 阈值敏感性详情
    for name, result in report.threshold_analysis.items():
        lines.extend(
            [
                f"### 1.{result.parameter_name}敏感性",
                "",
                f"**参数描述**: {result.details.get('description', '')}",
                "",
                "| 参数值 | 漂移数量 | 漂移率 |",
                "|--------|----------|--------|",
            ]
        )

        for val, count, rate in zip(
            result.parameter_values, result.drift_counts, result.drift_rates
        ):
            lines.append(f"| {val} | {count} | {rate:.2%} |")

        lines.extend(
            [
                "",
                f"**敏感度评分**: {result.sensitivity_score:.4f}",
                "",
                f"**稳定范围**: {result.stable_threshold_range[0]:.2f} - {result.stable_threshold_range[1]:.2f}",
                "",
                f"**解读**: {result.details.get('interpretation', '')}",
                "",
            ]
        )

    # 窗口敏感性详情
    lines.extend(
        [
            "---",
            "",
            "## 二、窗口敏感性分析",
            "",
        ]
    )

    for name, result in report.window_analysis.items():
        lines.extend(
            [
                f"### 2.{result.parameter_name}敏感性",
                "",
                f"**参数描述**: {result.details.get('description', '')}",
                "",
                "| 窗口大小 | 基线均值 | 基线标准差 |",
                "|----------|----------|------------|",
            ]
        )

        for ws, mean, std in zip(
            result.window_sizes, result.baseline_means, result.baseline_stds
        ):
            lines.append(f"| {ws} | {mean:.4f} | {std:.4f} |")

        lines.extend(
            [
                "",
                f"**敏感度评分**: {result.sensitivity_score:.4f}",
                "",
                f"**稳定范围**: {result.stable_window_range[0]} - {result.stable_window_range[1]}",
                "",
                f"**解读**: {result.details.get('interpretation', '')}",
                "",
            ]
        )

    # 建议
    lines.extend(
        [
            "---",
            "",
            "## 三、优化建议",
            "",
        ]
    )

    for i, rec in enumerate(report.recommendations, 1):
        lines.append(f"{i}. {rec}")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*本报告由科室数据人格敏感性分析模块自动生成*")

    content = "\n".join(lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

    return content


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data

    # 测试数据路径
    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )

    if data_path.exists():
        df = load_department_data(str(data_path))

        print("=" * 60)
        print("测试敏感性分析模块")
        print("=" * 60)

        # 创建敏感性分析器
        analyzer = SensitivityAnalyzer(df)

        # 生成敏感性分析报告
        report = analyzer.generate_sensitivity_report(
            output_dir="output/sensitivity_test"
        )

        print(f"\n整体敏感度评分: {report.overall_sensitivity:.4f}")

        print("\n--- 阈值敏感性分析 ---")
        for name, result in report.threshold_analysis.items():
            print(
                f"{result.parameter_name}: 敏感度={result.sensitivity_score:.4f}, "
                f"稳定范围={result.stable_threshold_range}"
            )

        print("\n--- 窗口敏感性分析 ---")
        for name, result in report.window_analysis.items():
            print(
                f"{result.parameter_name}: 敏感度={result.sensitivity_score:.4f}, "
                f"稳定范围={result.stable_window_range}"
            )

        print("\n--- 优化建议 ---")
        for rec in report.recommendations:
            print(f"- {rec}")

        # 生成Markdown报告
        report_content = generate_sensitivity_report_markdown(
            report, "output/sensitivity_test/sensitivity_report.md"
        )
        print("\n报告已保存到: output/sensitivity_test/sensitivity_report.md")

    else:
        print(f"测试数据不存在: {data_path}")
