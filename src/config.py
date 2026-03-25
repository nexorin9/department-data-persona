"""
科室数据人格画像 - 配置管理模块

提供项目配置的统一管理：
- 默认配置参数定义
- YAML 配置文件加载与保存
- 配置合法性验证
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class BaselineConfig:
    """基线配置"""

    # 基线窗口配置
    window_size: int = 6  # 基线窗口大小（月数）
    num_std: float = 2.0  # 标准差倍数，用于计算上下界

    # EMA 基线配置
    ema_alpha: float = 0.3  # EMA 平滑系数

    # 分位数基线配置
    quantile_window_size: int = 50  # 分位数窗口大小
    lower_quantile: float = 0.1  # 下分位数
    upper_quantile: float = 0.9  # 上分位数

    # 默认基线方法
    default_method: str = "sliding"  # 'sliding', 'ema', 'quantile'


@dataclass
class DriftConfig:
    """漂移检测配置"""

    # PSI 配置
    psi_bins: int = 10  # PSI 分箱数量
    psi_threshold: float = 0.2  # PSI 漂移阈值

    # KS 检验配置
    ks_significance_level: float = 0.05  # KS 检验显著性水平

    # EWMA 控制图配置
    ewma_alpha: float = 0.1  # EWMA 平滑系数
    ewma_lambda: float = 2.5  # EWMA 控制图参数

    # CUSUM 控制图配置
    cusum_k: float = 0.5  # CUSUM 参考值
    cusum_h: float = 5.0  # CUSUM 阈值

    # 综合漂移检测权重
    psi_weight: float = 0.3
    ks_weight: float = 0.25
    ewma_weight: float = 0.25
    cusum_weight: float = 0.2

    # 综合漂移判断阈值
    drift_vote_threshold: int = 2  # 至少几种方法认为有漂移
    overall_drift_threshold: float = 0.3  # 整体漂移分数阈值


@dataclass
class PersonaConfig:
    """人格特征配置"""

    # 指标权重（用于综合评分）
    conservatism_weight: float = 0.2
    aggression_weight: float = 0.2
    stability_weight: float = 0.25
    volatility_weight: float = 0.15
    anomaly_avoidance_weight: float = 0.2

    # 评分范围
    score_min: float = 0.0
    score_max: float = 100.0


@dataclass
class VisualizationConfig:
    """可视化配置"""

    # 图表样式
    style: str = "seaborn"  # matplotlib 样式
    figsize: tuple = field(default_factory=lambda: (10, 8))
    dpi: int = 150
    colormap: str = "Set2"

    # 雷达图配置
    radar_angles: Optional[List[float]] = None  # 默认自动生成
    radar_alpha: float = 0.3

    # 颜色配置
    colors: List[str] = field(
        default_factory=lambda: [
            "#2ecc71",
            "#3498db",
            "#e74c3c",
            "#f39c12",
            "#9b59b6",
            "#1abc9c",
            "#34495e",
            "#e67e22",
        ]
    )


@dataclass
class OutputConfig:
    """输出配置"""

    # 输出目录
    output_dir: str = "output"

    # 输出格式
    default_format: str = "all"  # 'json', 'markdown', 'all'

    # 文件命名
    include_timestamp: bool = True

    # Markdown 报告配置
    markdown_template: str = "default"

    # JSON 报告配置
    json_indent: int = 2
    json_ensure_ascii: bool = False


@dataclass
class DataConfig:
    """数据处理配置"""

    # 数据列名映射
    department_col: str = "科室"
    date_col: str = "上报日期"

    # 数据清洗配置
    drop_duplicates: bool = True
    fill_missing: bool = False  # 是否填充缺失值
    missing_strategy: str = "forward"  # 'forward', 'backward', 'mean', 'median'

    # 数据验证
    min_records_per_department: int = 5  # 每个科室最少记录数
    date_format: str = "%Y-%m-%d"


@dataclass
class Config:
    """项目配置主类"""

    # 版本信息
    version: str = "1.0.0"

    # 基础配置
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """从字典创建配置"""
        config = cls()

        # 更新各子配置
        if "baseline" in data:
            for key, value in data["baseline"].items():
                if hasattr(config.baseline, key):
                    setattr(config.baseline, key, value)

        if "drift" in data:
            for key, value in data["drift"].items():
                if hasattr(config.drift, key):
                    setattr(config.drift, key, value)

        if "persona" in data:
            for key, value in data["persona"].items():
                if hasattr(config.persona, key):
                    setattr(config.persona, key, value)

        if "visualization" in data:
            for key, value in data["visualization"].items():
                if hasattr(config.visualization, key):
                    setattr(config.visualization, key, value)

        if "output" in data:
            for key, value in data["output"].items():
                if hasattr(config.output, key):
                    setattr(config.output, key, value)

        if "data" in data:
            for key, value in data["data"].items():
                if hasattr(config.data, key):
                    setattr(config.data, key, value)

        if "version" in data:
            config.version = data["version"]

        return config


def get_default_config() -> Config:
    """获取默认配置"""
    return Config()


def load_config(config_path: str) -> Config:
    """
    从 YAML 文件加载配置

    Args:
        config_path: 配置文件路径

    Returns:
        Config: 配置对象

    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML 解析错误
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        data = {}

    config = Config.from_dict(data)

    # 验证配置
    validate_config(config)

    return config


def _tuple_representer(dumper, data):
    """自定义 YAML tuple 表示器"""
    return dumper.represent_sequence(
        "tag:yaml.org,2002:python/tuple", data, flow_style=True
    )


def _convert_tuples_to_lists(obj):
    """递归将 tuple 转换为 list"""
    if isinstance(obj, tuple):
        return list(obj)
    elif isinstance(obj, dict):
        return {k: _convert_tuples_to_lists(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_tuples_to_lists(item) for item in obj]
    return obj


def save_config(config: Config, config_path: str) -> None:
    """
    保存配置到 YAML 文件

    Args:
        config: 配置对象
        config_path: 保存路径
    """
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 转换为字典并保存
    data = config.to_dict()

    # 将 tuple 转换为 list（YAML 原生支持 list）
    data = _convert_tuples_to_lists(data)

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            data, f, allow_unicode=True, sort_keys=False, default_flow_style=False
        )


def validate_config(config: Config) -> List[str]:
    """
    验证配置合法性

    Args:
        config: 配置对象

    Returns:
        List[str]: 验证错误列表，空列表表示验证通过

    Raises:
        ValueError: 配置不合法
    """
    errors: List[str] = []

    # 验证基线配置
    if config.baseline.window_size < 1:
        errors.append("基线窗口大小必须 >= 1")
    if config.baseline.window_size > 365:
        errors.append("基线窗口大小不能超过 365")
    if not 0 < config.baseline.num_std <= 10:
        errors.append("标准差倍数必须在 (0, 10] 范围内")
    if not 0 < config.baseline.ema_alpha < 1:
        errors.append("EMA 平滑系数必须在 (0, 1) 范围内")
    if not 0 < config.baseline.lower_quantile < config.baseline.upper_quantile < 1:
        errors.append("分位数配置不合法: 0 < lower_quantile < upper_quantile < 1")
    if config.baseline.default_method not in ["sliding", "ema", "quantile"]:
        errors.append("默认基线方法必须是 'sliding', 'ema' 或 'quantile'")

    # 验证漂移检测配置
    if config.drift.psi_bins < 2:
        errors.append("PSI 分箱数量必须 >= 2")
    if not 0 < config.drift.psi_threshold <= 1:
        errors.append("PSI 阈值必须在 (0, 1] 范围内")
    if not 0 < config.drift.ks_significance_level < 1:
        errors.append("KS 显著性水平必须在 (0, 1) 范围内")
    if not 0 < config.drift.ewma_alpha < 1:
        errors.append("EWMA 平滑系数必须在 (0, 1) 范围内")
    if not 0 < config.drift.ewma_lambda <= 5:
        errors.append("EWMA Lambda 必须在 (0, 5] 范围内")
    if not 0 < config.drift.cusum_k < 10:
        errors.append("CUSUM 参考值必须在 (0, 10) 范围内")
    if not 0 < config.drift.cusum_h <= 20:
        errors.append("CUSUM 阈值必须在 (0, 20] 范围内")

    # 验证权重
    weights = [
        config.drift.psi_weight,
        config.drift.ks_weight,
        config.drift.ewma_weight,
        config.drift.cusum_weight,
    ]
    if not np.isclose(sum(weights), 1.0, atol=1e-6):
        errors.append(f"漂移检测权重之和必须为 1.0，当前为 {sum(weights)}")
    if not all(0 <= w <= 1 for w in weights):
        errors.append("所有漂移检测权重必须在 [0, 1] 范围内")

    # 验证人格特征配置
    persona_weights = [
        config.persona.conservatism_weight,
        config.persona.aggression_weight,
        config.persona.stability_weight,
        config.persona.volatility_weight,
        config.persona.anomaly_avoidance_weight,
    ]
    if not np.isclose(sum(persona_weights), 1.0, atol=1e-6):
        errors.append(f"人格特征权重之和必须为 1.0，当前为 {sum(persona_weights)}")
    if not all(0 <= w <= 1 for w in persona_weights):
        errors.append("所有人格特征权重必须在 [0, 1] 范围内")

    if config.persona.score_min >= config.persona.score_max:
        errors.append("评分最小值必须小于最大值")

    # 验证可视化配置
    if config.visualization.dpi < 72:
        errors.append("DPI 不能小于 72")
    if len(config.visualization.colors) < 1:
        errors.append("至少需要一种颜色")

    # 验证输出配置
    if config.output.default_format not in ["json", "markdown", "all"]:
        errors.append("默认输出格式必须是 'json', 'markdown' 或 'all'")

    # 验证数据配置
    if config.data.min_records_per_department < 1:
        errors.append("每个科室最少记录数必须 >= 1")
    if config.data.missing_strategy not in ["forward", "backward", "mean", "median"]:
        errors.append("缺失值填充策略必须是 'forward', 'backward', 'mean' 或 'median'")

    if errors:
        error_msg = "配置验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)

    return errors


def merge_config(base_config: Config, override_config: Config) -> Config:
    """
    合并两个配置，以 override_config 优先

    Args:
        base_config: 基础配置
        override_config: 覆盖配置

    Returns:
        Config: 合并后的配置
    """
    # 简单实现：直接用 override 的值替换
    merged = get_default_config()

    # 使用 override 的所有属性
    for section in ["baseline", "drift", "persona", "visualization", "output", "data"]:
        override_section = getattr(override_config, section)

        for key in dir(override_section):
            if not key.startswith("_") and hasattr(override_section, key):
                value = getattr(override_section, key)
                if not callable(value):
                    setattr(getattr(merged, section), key, value)

    merged.version = override_config.version

    return merged


def config_from_cli_args(args) -> Config:
    """
    从 CLI 参数创建配置

    Args:
        args: argparse.Namespace 对象

    Returns:
        Config: 配置对象
    """
    config = get_default_config()

    # 从 CLI 参数更新配置
    if hasattr(args, "baseline_window"):
        config.baseline.window_size = args.baseline_window

    if hasattr(args, "format"):
        config.output.default_format = args.format

    return config


# 默认配置文件路径
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


if __name__ == "__main__":
    # 测试配置模块
    print("=" * 60)
    print("测试配置管理模块")
    print("=" * 60)

    # 测试默认配置
    print("\n--- 默认配置 ---")
    config = get_default_config()
    print(f"版本: {config.version}")
    print(f"基线窗口: {config.baseline.window_size} 个月")
    print(f"PSI 阈值: {config.drift.psi_threshold}")
    print(f"漂移检测权重: PSI={config.drift.psi_weight}, KS={config.drift.ks_weight}")

    # 测试配置验证
    print("\n--- 配置验证 ---")
    try:
        validate_config(config)
        print("✓ 默认配置验证通过")
    except ValueError as e:
        print(f"✗ 验证失败: {e}")

    # 测试配置保存和加载
    print("\n--- 配置保存/加载测试 ---")
    test_config_path = Path(__file__).parent.parent / "config" / "test_config.yaml"

    try:
        # 保存配置
        save_config(config, str(test_config_path))
        print(f"✓ 配置已保存到: {test_config_path}")

        # 加载配置
        loaded_config = load_config(str(test_config_path))
        print("✓ 配置已加载")
        print(f"  版本: {loaded_config.version}")
        print(f"  基线窗口: {loaded_config.baseline.window_size} 个月")

        # 验证加载的配置
        validate_config(loaded_config)
        print("✓ 加载的配置验证通过")

        # 清理测试文件
        test_config_path.unlink()
        print("✓ 测试文件已清理")

    except Exception as e:
        print(f"✗ 测试失败: {e}")

    print("\n配置模块测试完成")
