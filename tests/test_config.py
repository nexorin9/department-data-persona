"""测试配置管理模块"""

import pytest
from pathlib import Path
import tempfile
import yaml
import sys

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import (
    Config,
    BaselineConfig,
    DriftConfig,
    PersonaConfig,
    VisualizationConfig,
    OutputConfig,
    DataConfig,
    get_default_config,
    load_config,
    save_config,
    validate_config,
    merge_config,
    config_from_cli_args,
)


class TestBaselineConfig:
    def test_default_values(self):
        config = BaselineConfig()
        assert config.window_size == 6
        assert config.num_std == 2.0
        assert config.ema_alpha == 0.3
        assert config.quantile_window_size == 50
        assert config.lower_quantile == 0.1
        assert config.upper_quantile == 0.9
        assert config.default_method == "sliding"

    def test_custom_values(self):
        config = BaselineConfig(window_size=12, ema_alpha=0.5)
        assert config.window_size == 12
        assert config.ema_alpha == 0.5


class TestDriftConfig:
    def test_default_values(self):
        config = DriftConfig()
        assert config.psi_bins == 10
        assert config.psi_threshold == 0.2
        assert config.ks_significance_level == 0.05
        assert config.ewma_alpha == 0.1
        assert config.ewma_lambda == 2.5
        assert config.cusum_k == 0.5
        assert config.cusum_h == 5.0

    def test_weights_sum_to_one(self):
        config = DriftConfig()
        weights_sum = (
            config.psi_weight
            + config.ks_weight
            + config.ewma_weight
            + config.cusum_weight
        )
        assert abs(weights_sum - 1.0) < 1e-6


class TestPersonaConfig:
    def test_default_values(self):
        config = PersonaConfig()
        assert config.conservatism_weight == 0.2
        assert config.aggression_weight == 0.2
        assert config.stability_weight == 0.25
        assert config.volatility_weight == 0.15
        assert config.anomaly_avoidance_weight == 0.2
        assert config.score_min == 0.0
        assert config.score_max == 100.0

    def test_weights_sum_to_one(self):
        config = PersonaConfig()
        weights_sum = (
            config.conservatism_weight
            + config.aggression_weight
            + config.stability_weight
            + config.volatility_weight
            + config.anomaly_avoidance_weight
        )
        assert abs(weights_sum - 1.0) < 1e-6


class TestVisualizationConfig:
    def test_default_values(self):
        config = VisualizationConfig()
        assert config.style == "seaborn"
        assert config.dpi == 150
        assert len(config.colors) == 8


class TestOutputConfig:
    def test_default_values(self):
        config = OutputConfig()
        assert config.output_dir == "output"
        assert config.default_format == "all"
        assert config.include_timestamp is True
        assert config.json_indent == 2


class TestDataConfig:
    def test_default_values(self):
        config = DataConfig()
        assert config.department_col == "科室"
        assert config.date_col == "上报日期"
        assert config.drop_duplicates is True
        assert config.min_records_per_department == 5


class TestConfig:
    def test_to_dict(self):
        config = get_default_config()
        data = config.to_dict()
        assert "baseline" in data
        assert "drift" in data
        assert "persona" in data
        assert "visualization" in data
        assert "output" in data
        assert "data" in data
        assert data["version"] == "1.0.0"

    def test_from_dict(self):
        data = {
            "baseline": {"window_size": 12},
            "drift": {"psi_threshold": 0.3},
            "version": "2.0.0",
        }
        config = Config.from_dict(data)
        assert config.baseline.window_size == 12
        assert config.drift.psi_threshold == 0.3
        assert config.version == "2.0.0"

    def test_from_dict_empty(self):
        config = Config.from_dict({})
        assert config.version == "1.0.0"
        assert config.baseline.window_size == 6


class TestGetDefaultConfig:
    def test_returns_config(self):
        config = get_default_config()
        assert isinstance(config, Config)
        assert config.version == "1.0.0"

    def test_multiple_calls_returns_independent(self):
        config1 = get_default_config()
        config2 = get_default_config()
        config1.baseline.window_size = 99
        assert config2.baseline.window_size == 6


class TestSaveLoadConfig:
    def test_save_and_load(self, tmp_path):
        config = get_default_config()
        config.baseline.window_size = 15
        config.drift.psi_threshold = 0.25

        config_path = tmp_path / "test_config.yaml"
        save_config(config, str(config_path))

        assert config_path.exists()

        loaded = load_config(str(config_path))
        assert loaded.baseline.window_size == 15
        assert loaded.drift.psi_threshold == 0.25

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "nonexistent.yaml"))

    def test_load_empty_yaml(self, tmp_path):
        config_path = tmp_path / "empty.yaml"
        config_path.write_text("", encoding="utf-8")
        loaded = load_config(str(config_path))
        assert loaded.version == "1.0.0"


class TestValidateConfig:
    def test_valid_config(self):
        config = get_default_config()
        errors = validate_config(config)
        assert errors == []

    def test_invalid_window_size(self):
        config = get_default_config()
        config.baseline.window_size = 0
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_ema_alpha(self):
        config = get_default_config()
        config.baseline.ema_alpha = 1.5
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_quantile_range(self):
        config = get_default_config()
        config.baseline.lower_quantile = 0.8
        config.baseline.upper_quantile = 0.3
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_baseline_method(self):
        config = get_default_config()
        config.baseline.default_method = "invalid"
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_psi_threshold(self):
        config = get_default_config()
        config.drift.psi_threshold = 2.0
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_drift_weights_sum(self):
        config = get_default_config()
        config.drift.psi_weight = 0.5
        config.drift.ks_weight = 0.5
        config.drift.ewma_weight = 0.5
        config.drift.cusum_weight = 0.5
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_persona_weights_sum(self):
        config = get_default_config()
        config.persona.conservatism_weight = 0.5
        config.persona.aggression_weight = 0.5
        config.persona.stability_weight = 0.1
        config.persona.volatility_weight = 0.1
        config.persona.anomaly_avoidance_weight = 0.1
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_score_range(self):
        config = get_default_config()
        config.persona.score_min = 100
        config.persona.score_max = 50
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_visualization_dpi(self):
        config = get_default_config()
        config.visualization.dpi = 50
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_output_format(self):
        config = get_default_config()
        config.output.default_format = "invalid"
        with pytest.raises(ValueError):
            validate_config(config)

    def test_invalid_missing_strategy(self):
        config = get_default_config()
        config.data.missing_strategy = "invalid"
        with pytest.raises(ValueError):
            validate_config(config)


class TestMergeConfig:
    def test_merge_overrides_base(self):
        base = get_default_config()
        override = get_default_config()
        override.baseline.window_size = 99
        override.drift.psi_threshold = 0.99

        merged = merge_config(base, override)
        assert merged.baseline.window_size == 99
        assert merged.drift.psi_threshold == 0.99

    def test_merge_preserves_base_values(self):
        base = get_default_config()
        override = get_default_config()
        override.baseline.window_size = 99

        merged = merge_config(base, override)
        assert merged.baseline.num_std == base.baseline.num_std


class TestConfigFromCliArgs:
    def test_with_baseline_window(self):
        class Args:
            baseline_window = 12

        args = Args()
        config = config_from_cli_args(args)
        assert config.baseline.window_size == 12

    def test_with_format(self):
        class Args:
            format = "json"

        args = Args()
        config = config_from_cli_args(args)
        assert config.output.default_format == "json"

    def test_with_both(self):
        class Args:
            baseline_window = 8
            format = "markdown"

        args = Args()
        config = config_from_cli_args(args)
        assert config.baseline.window_size == 8
        assert config.output.default_format == "markdown"

    def test_with_empty_args(self):
        class Args:
            pass

        args = Args()
        config = config_from_cli_args(args)
        assert config.baseline.window_size == 6
        assert config.output.default_format == "all"
