"""
科室数据人格特征提取模块

从科室数据时间序列中提取多维人格特征：
- 保守度：衡量数据变化的保守程度
- 激进度：衡量数据增长的激进程度
- 稳定性：衡量数据修改频率和离散程度
- 波动度：衡量指标的标准差/变异系数
- 异常回避倾向：衡量数据是否刻意平滑异常值
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from scipy import stats


def _get_indicator_columns(df: pd.DataFrame) -> List[str]:
    """获取指标列（排除科室、日期等非指标列）"""
    exclude_cols = ["科室", "科室分类", "上报日期", "周次"]
    return [col for col in df.columns if col not in exclude_cols]


def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """安全除法，避免除零"""
    if denominator == 0 or np.isnan(denominator):
        return default
    return numerator / denominator


def extract_conservatism(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, float]:
    """
    提取保守度特征

    保守度衡量数据变化的保守程度：
    - 低保守度：数据波动剧烈，经常大幅调整
    - 高保守度：数据变化平缓，小幅微调

    计算方法：
    1. 计算各指标的变化幅度（环比变化率）
    2. 计算变化率的变异系数（CV），CV越小越保守
    3. 计算最大回撤幅度，越大越不保守
    4. 综合评分为 100 - normalize(各项指标)

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        保守度相关指标字典
    """
    if department:
        df = df[df["科室"] == department].copy()

    if len(df) < 2:
        return {
            "conservatism_score": 50.0,
            "change_rate_cv": 0.5,
            "max_drawdown": 0.0,
            "avg_change_magnitude": 0.0,
        }

    df = df.sort_values("上报日期")
    indicators = _get_indicator_columns(df)

    conservatism_scores = []
    change_rate_cvs = []
    max_drawdowns = []
    avg_change_magnitudes = []

    for col in indicators:
        series = df[col].dropna()
        if len(series) < 2:
            continue

        # 计算环比变化率
        changes = series.pct_change().dropna()

        if len(changes) == 0 or changes.std() == 0:
            change_rate_cv = 0.0
        else:
            # 变化率的变异系数：CV越小说明变化越稳定/保守
            change_rate_cv = changes.std() / (abs(changes.mean()) + 1e-10)

        # 最大回撤：衡量从峰值到谷底的最大跌幅
        cumulative_max = series.expanding().max()
        drawdown = (series - cumulative_max) / (cumulative_max + 1e-10)
        max_drawdown = abs(drawdown.min())

        # 平均变化幅度
        avg_change_magnitude = abs(changes).mean()

        change_rate_cvs.append(change_rate_cv)
        max_drawdowns.append(max_drawdown)
        avg_change_magnitudes.append(avg_change_magnitude)

        # 单指标保守度评分：变化率CV越小越保守，最大回撤越小越保守
        single_score = 100 - min(100, change_rate_cv * 50 + max_drawdown * 30)
        conservatism_scores.append(single_score)

    # 综合保守度评分
    overall_score = np.mean(conservatism_scores) if conservatism_scores else 50.0

    return {
        "conservatism_score": round(overall_score, 2),
        "change_rate_cv": round(np.mean(change_rate_cvs), 4)
        if change_rate_cvs
        else 0.0,
        "max_drawdown": round(np.mean(max_drawdowns), 4) if max_drawdowns else 0.0,
        "avg_change_magnitude": round(np.mean(avg_change_magnitudes), 4)
        if avg_change_magnitudes
        else 0.0,
    }


def extract_aggression(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, float]:
    """
    提取激进度特征

    激进度衡量数据增长的激进程度：
    - 低激进度：数据持平或缓慢下降
    - 高激进度：持续高增长或快速攀升

    计算方法：
    1. 计算各指标的线性趋势斜率（线性回归）
    2. 计算平均增长速率
    3. 计算趋势显著性（t统计量）
    4. 综合评分为 normalize(斜率 + 趋势显著性)

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        激进度相关指标字典
    """
    if department:
        df = df[df["科室"] == department].copy()

    if len(df) < 3:
        return {
            "aggression_score": 50.0,
            "avg_growth_rate": 0.0,
            "trend_slope_avg": 0.0,
            "trend_significance": 0.0,
        }

    df = df.sort_values("上报日期")
    indicators = _get_indicator_columns(df)

    aggression_scores = []
    avg_growth_rates = []
    trend_slopes = []
    trend_significances = []

    for col in indicators:
        series = df[col].dropna()
        if len(series) < 3:
            continue

        x = np.arange(len(series))
        y = series.values

        # 线性回归计算趋势
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # 平均增长率（相对于均值）
        mean_val = series.mean()
        avg_growth_rate = _safe_divide(slope, mean_val) * 100

        # 趋势显著性（p值越小越显著）
        trend_significance = -np.log10(p_value + 1e-10)

        # 单指标激进度评分
        # 斜率为正且显著 = 激进，斜率为负 = 保守
        if slope > 0:
            single_score = min(100, avg_growth_rate * 20 + trend_significance * 10)
        else:
            single_score = max(0, 50 + avg_growth_rate * 20 - trend_significance * 10)

        aggression_scores.append(single_score)
        avg_growth_rates.append(avg_growth_rate)
        trend_slopes.append(slope)
        trend_significances.append(trend_significance)

    overall_score = np.mean(aggression_scores) if aggression_scores else 50.0

    return {
        "aggression_score": round(overall_score, 2),
        "avg_growth_rate": round(np.mean(avg_growth_rates), 4)
        if avg_growth_rates
        else 0.0,
        "trend_slope_avg": round(np.mean(trend_slopes), 4) if trend_slopes else 0.0,
        "trend_significance": round(np.mean(trend_significances), 4)
        if trend_significances
        else 0.0,
    }


def extract_stability(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, float]:
    """
    提取稳定性特征

    稳定性衡量数据修改频率和离散程度：
    - 高稳定性：数据波动小，修改频率低
    - 低稳定性：数据波动大，修改频繁

    计算方法：
    1. 数据修改频率（如果有修改频率列）
    2. 变异系数（CV = std/mean），CV越小越稳定
    3. 数据离散度（IQR/median）
    4. 连续差异的标准差

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        稳定性相关指标字典
    """
    if department:
        df = df[df["科室"] == department].copy()

    if len(df) < 2:
        return {
            "stability_score": 50.0,
            "modification_freq": 0.0,
            "cv_avg": 0.0,
            "discrete_score": 0.0,
        }

    df = df.sort_values("上报日期")
    indicators = _get_indicator_columns(df)

    stability_scores = []
    modification_freqs = []
    cv_avgs = []
    discrete_scores = []

    # 单独处理修改频率列（如果存在）
    if "修改频率" in df.columns:
        mod_freq = df["修改频率"].mean()
        modification_freqs.append(mod_freq)

    for col in indicators:
        series = df[col].dropna()
        if len(series) < 2:
            continue

        mean_val = series.mean()
        std_val = series.std()

        # 变异系数
        cv = _safe_divide(std_val, mean_val)

        # 离散度（IQR/median）
        q75, q25 = series.quantile(0.75), series.quantile(0.25)
        iqr = q75 - q25
        discrete = _safe_divide(iqr, series.median())

        cv_avgs.append(cv)
        discrete_scores.append(discrete)

        # 单指标稳定性评分：CV越小越稳定
        single_score = max(0, min(100, 100 - cv * 100 - discrete * 50))
        stability_scores.append(single_score)

    # 综合稳定性评分
    overall_score = np.mean(stability_scores) if stability_scores else 50.0

    # 修改频率对稳定性的影响（修改频率高 = 低稳定性）
    if modification_freqs:
        avg_mod_freq = np.mean(modification_freqs)
        # 将修改频率转换为负面影响
        freq_penalty = min(30, avg_mod_freq * 3)
        overall_score = max(0, overall_score - freq_penalty)

    return {
        "stability_score": round(overall_score, 2),
        "modification_freq": round(np.mean(modification_freqs), 2)
        if modification_freqs
        else 0.0,
        "cv_avg": round(np.mean(cv_avgs), 4) if cv_avgs else 0.0,
        "discrete_score": round(np.mean(discrete_scores), 4)
        if discrete_scores
        else 0.0,
    }


def extract_volatility(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, float]:
    """
    提取波动度特征

    波动度衡量指标的标准差/变异系数：
    - 低波动度：数据平稳，波动小
    - 高波动度：数据起伏大，不稳定

    计算方法：
    1. 各指标的变异系数（CV）
    2. 波动率（年度化标准差）
    3. 极端值比例（超过2σ的比例）
    4. 波动集中度（波动发生在局部还是分散）

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        波动度相关指标字典
    """
    if department:
        df = df[df["科室"] == department].copy()

    if len(df) < 2:
        return {
            "volatility_score": 50.0,
            "cv_weighted": 0.0,
            "annualized_std": 0.0,
            "extreme_value_ratio": 0.0,
        }

    df = df.sort_values("上报日期")
    indicators = _get_indicator_columns(df)

    volatility_scores = []
    cv_weighted_list = []
    annualized_stds = []
    extreme_ratios = []

    for col in indicators:
        series = df[col].dropna()
        if len(series) < 2:
            continue

        mean_val = series.mean()
        std_val = series.std()

        # 变异系数
        cv = _safe_divide(std_val, mean_val)

        # 年化标准差（假设周数据，*sqrt(52)）
        annualized_std = std_val * np.sqrt(52)

        # 极端值比例（超过2个标准差的样本比例）
        z_scores = (series - mean_val) / (std_val + 1e-10)
        extreme_ratio = (abs(z_scores) > 2).mean()

        cv_weighted_list.append(cv)
        annualized_stds.append(annualized_std)
        extreme_ratios.append(extreme_ratio)

        # 单指标波动度评分
        single_score = min(100, cv * 100 + extreme_ratio * 50)
        volatility_scores.append(single_score)

    overall_score = np.mean(volatility_scores) if volatility_scores else 50.0

    return {
        "volatility_score": round(overall_score, 2),
        "cv_weighted": round(np.mean(cv_weighted_list), 4) if cv_weighted_list else 0.0,
        "annualized_std": round(np.mean(annualized_stds), 4)
        if annualized_stds
        else 0.0,
        "extreme_value_ratio": round(np.mean(extreme_ratios), 4)
        if extreme_ratios
        else 0.0,
    }


def extract_anomaly_avoidance(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, float]:
    """
    提取异常回避倾向

    异常回避倾向衡量数据是否刻意平滑异常值：
    - 高回避倾向：数据过于完美，异常值被平滑处理
    - 低回避倾向：数据自然，允许异常存在

    计算方法：
    1. 数据的峰值/谷值频率（过低说明被平滑）
    2. 局部极值点数量与理论数量的比例
    3. 数据分布的峰值度（kurtosis）
    4. 奇异性检测：是否有人为干预的痕迹

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        异常回避倾向相关指标字典
    """
    if department:
        df = df[df["科室"] == department].copy()

    if len(df) < 4:
        return {
            "anomaly_avoidance_score": 50.0,
            "peak_valley_ratio": 0.0,
            "kurtosis": 0.0,
            "smoothness_index": 0.0,
        }

    df = df.sort_values("上报日期")
    indicators = _get_indicator_columns(df)

    avoidance_scores = []
    peak_valley_ratios = []
    kurtosis_list = []
    smoothness_indices = []

    for col in indicators:
        series = df[col].dropna()
        if len(series) < 4:
            continue

        values = series.values

        # 峰值/谷值检测
        peak_count = 0
        valley_count = 0
        for i in range(1, len(values) - 1):
            if values[i] > values[i - 1] and values[i] > values[i + 1]:
                peak_count += 1
            elif values[i] < values[i - 1] and values[i] < values[i + 1]:
                valley_count += 1

        # 理论峰值/谷值数量（随机数据期望值较低）
        n = len(values)
        expected_extrema = n * 0.25  # 粗略估计

        if expected_extrema > 0:
            peak_valley_ratio = (peak_count + valley_count) / expected_extrema
        else:
            peak_valley_ratio = 1.0

        # 峰度（kurtosis）：过低说明数据过于平滑
        kurtosis = stats.kurtosis(values)

        # 平滑度指数：二阶差分的标准差，越小越平滑（可能被人工干预）
        second_diff_std = np.diff(values, n=2).std()

        peak_valley_ratios.append(peak_valley_ratio)
        kurtosis_list.append(kurtosis)
        smoothness_indices.append(second_diff_std)

        # 单指标回避评分
        # 峰值谷值比低 = 可能被平滑；峰度低 = 数据过于平滑
        if peak_valley_ratio < 0.5:
            peak_penalty = (0.5 - peak_valley_ratio) * 50
        else:
            peak_penalty = 0

        if kurtosis < 0:
            kurtosis_penalty = -kurtosis * 10
        else:
            kurtosis_penalty = 0

        single_score = min(100, 50 + peak_penalty + kurtosis_penalty)
        avoidance_scores.append(single_score)

    overall_score = np.mean(avoidance_scores) if avoidance_scores else 50.0

    return {
        "anomaly_avoidance_score": round(overall_score, 2),
        "peak_valley_ratio": round(np.mean(peak_valley_ratios), 4)
        if peak_valley_ratios
        else 0.0,
        "kurtosis": round(np.mean(kurtosis_list), 4) if kurtosis_list else 0.0,
        "smoothness_index": round(np.mean(smoothness_indices), 4)
        if smoothness_indices
        else 0.0,
    }


def extract_all_persona_features(
    df: pd.DataFrame, department: Optional[str] = None
) -> Dict[str, Dict[str, float]]:
    """
    提取所有人格特征

    Args:
        df: 包含科室数据的 DataFrame
        department: 可选，指定科室名称进行过滤

    Returns:
        包含所有人格特征的字典
    """
    return {
        "conservatism": extract_conservatism(df, department),
        "aggression": extract_aggression(df, department),
        "stability": extract_stability(df, department),
        "volatility": extract_volatility(df, department),
        "anomaly_avoidance": extract_anomaly_avoidance(df, department),
    }


def compute_persona_scores(
    persona_features: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """
    计算各维度评分（0-100）

    Args:
        persona_features: extract_all_persona_features 返回的特征字典

    Returns:
        各维度评分（0-100）
    """
    scores = {}

    # 直接使用各特征的 score 字段
    dimension_map = {
        "conservatism": "conservatism_score",
        "aggression": "aggression_score",
        "stability": "stability_score",
        "volatility": "volatility_score",
        "anomaly_avoidance": "anomaly_avoidance_score",
    }

    for dimension, score_key in dimension_map.items():
        if dimension in persona_features and score_key in persona_features[dimension]:
            scores[dimension] = persona_features[dimension][score_key]
        else:
            scores[dimension] = 50.0

    return scores


if __name__ == "__main__":
    # 测试代码
    from pathlib import Path
    import sys

    # 添加父目录到路径以便导入 data_loader
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data_loader import load_department_data

    # 测试加载数据
    data_path = (
        Path(__file__).parent.parent / "data" / "sample_department_reporting.csv"
    )
    if data_path.exists():
        df = load_department_data(str(data_path))

        print("=" * 60)
        print("测试人格特征提取模块")
        print("=" * 60)

        # 提取所有科室的特征
        departments = df["科室"].unique()
        for dept in departments[:2]:  # 只测试前2个科室
            print(f"\n科室: {dept}")
            print("-" * 40)

            features = extract_all_persona_features(df, dept)
            scores = compute_persona_scores(features)

            print("保守度:", features["conservatism"])
            print("激进度:", features["aggression"])
            print("稳定性:", features["stability"])
            print("波动度:", features["volatility"])
            print("异常回避:", features["anomaly_avoidance"])
            print("\n综合评分:", scores)
    else:
        print(f"测试数据不存在: {data_path}")
