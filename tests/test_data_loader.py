"""
数据加载模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import (
    load_department_data,
    detect_missing_values,
    clean_data,
    get_data_summary,
    DataLoadError,
    Column识别Error,
    _detect_department_column,
    _detect_date_column,
    _detect_indicator_columns,
    _parse_date
)


class TestColumnDetection:
    """列识别测试"""

    def test_detect_department_column(self):
        columns = ['科室', '上报日期', '门诊量']
        result = _detect_department_column(columns)
        assert result == '科室'

    def test_detect_department_column_fuzzy(self):
        columns = ['科室名称', '上报日期', '门诊量']
        result = _detect_department_column(columns)
        assert result == '科室名称'

    def test_detect_department_column_not_found(self):
        # 使用真正不匹配的列名
        columns = ['单位', '时间', '数值']
        result = _detect_department_column(columns)
        assert result is None

    def test_detect_date_column(self):
        columns = ['科室', '上报日期', '门诊量']
        result = _detect_date_column(columns)
        assert result == '上报日期'

    def test_detect_date_column_fuzzy(self):
        columns = ['科室', '日期', '门诊量']
        result = _detect_date_column(columns)
        assert result == '日期'

    def test_detect_indicator_columns(self):
        columns = ['科室', '上报日期', '门诊量', '住院量', '床位使用率']
        exclude = ['科室', '上报日期']
        result = _detect_indicator_columns(columns, exclude)
        assert '门诊量' in result
        assert '住院量' in result
        assert '床位使用率' in result


class TestDateParsing:
    """日期解析测试"""

    def test_parse_date_string(self):
        result = _parse_date('2025-09-01')
        assert result == pd.Timestamp('2025-09-01')

    def test_parse_date_string_slash(self):
        result = _parse_date('2025/09/01')
        assert result == pd.Timestamp('2025-09-01')

    def test_parse_date_datetime(self):
        result = _parse_date(pd.Timestamp('2025-09-01'))
        assert result == pd.Timestamp('2025-09-01')

    def test_parse_date_python_datetime(self):
        from datetime import datetime
        result = _parse_date(datetime(2025, 9, 1))
        assert result == pd.Timestamp('2025-09-01')

    def test_parse_date_invalid(self):
        result = _parse_date('invalid date')
        assert result is None

    def test_parse_date_none(self):
        result = _parse_date(None)
        assert result is None


class TestLoadDepartmentData:
    """数据加载测试"""

    def test_load_csv_success(self, tmp_path):
        # 创建临时 CSV 文件
        csv_content = """科室,科室分类,上报日期,周次,门诊量,住院量,手术量
心内,内科,2025-09-01,1,833,65,22
心内,内科,2025-09-08,2,819,68,21
呼吸,内科,2025-09-01,1,910,69,16
"""
        csv_file = tmp_path / "test_data.csv"
        csv_file.write_text(csv_content, encoding='utf-8')

        df = load_department_data(str(csv_file))

        assert len(df) == 3
        assert '科室' in df.columns
        assert '上报日期' in df.columns
        assert df['科室'].iloc[0] == '心内'

    def test_load_csv_auto_detect_columns(self, tmp_path):
        """测试自动列识别"""
        csv_content = """科室名称,记录日期,门诊量,住院量
心内,2025-09-01,833,65
呼吸,2025-09-01,910,69
"""
        csv_file = tmp_path / "test_data.csv"
        csv_file.write_text(csv_content, encoding='utf-8')

        df = load_department_data(str(csv_file))

        # 应该自动将 科室名称 -> 科室, 记录日期 -> 上报日期
        assert '科室' in df.columns
        assert '上报日期' in df.columns

    def test_load_file_not_found(self):
        with pytest.raises(DataLoadError):
            load_department_data('non_existent_file.csv')

    def test_load_unsupported_format(self, tmp_path):
        csv_file = tmp_path / "test_data.txt"
        csv_file.write_text("dummy", encoding='utf-8')

        with pytest.raises(DataLoadError):
            load_department_data(str(csv_file))

    def test_numeric_conversion(self, tmp_path):
        """测试数值列自动转换"""
        csv_content = """科室,上报日期,门诊量,住院量
心内,2025-09-01,833,65
心内,2025-09-08,819,68
"""
        csv_file = tmp_path / "test_data.csv"
        csv_file.write_text(csv_content, encoding='utf-8')

        df = load_department_data(str(csv_file))

        # 指标列应该是数值类型
        assert pd.api.types.is_numeric_dtype(df['门诊量'])
        assert pd.api.types.is_numeric_dtype(df['住院量'])


class TestMissingValueDetection:
    """缺失值检测测试"""

    def test_detect_missing_values(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', None],
            '门诊量': [833, None, 910],
            '住院量': [65, 69, 71]
        })

        result = detect_missing_values(df)

        assert result['total_rows'] == 3
        assert '科室' in result['columns']
        assert result['columns']['科室']['missing_count'] == 1
        assert result['columns']['门诊量']['missing_count'] == 1

    def test_detect_missing_values_no_missing(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸'],
            '门诊量': [833, 910]
        })

        result = detect_missing_values(df)

        assert len(result['columns']) == 0


class TestDataCleaning:
    """数据清洗测试"""

    def test_clean_data_forward_fill(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', '心内'],
            '门诊量': [833, np.nan, 819],
            '住院量': [65, 69, 71]
        })

        result = clean_data(df, fill_method='forward')

        assert result['门诊量'].iloc[1] == 833  # 使用前向填充

    def test_clean_data_mean_fill(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', '心内'],
            '门诊量': [833, np.nan, 819],
            '住院量': [65, 69, 71]
        })

        result = clean_data(df, fill_method='mean')

        # 缺失值应该被均值填充 (833+819)/2 = 826
        assert result['门诊量'].iloc[1] == 826

    def test_clean_data_drop_threshold(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', '心内'],
            '高缺失列': [np.nan, np.nan, np.nan],  # 100% 缺失
            '门诊量': [833, 910, 819]
        })

        result = clean_data(df, drop_threshold=0.5)

        assert '高缺失列' not in result.columns
        assert '门诊量' in result.columns


class TestDataSummary:
    """数据摘要测试"""

    def test_get_data_summary(self):
        df = pd.DataFrame({
            '科室': ['心内', '呼吸', '心内'],
            '上报日期': pd.to_datetime(['2025-09-01', '2025-09-08', '2025-09-15']),
            '门诊量': [833, 910, 819],
            '住院量': [65, 69, 71]
        })

        summary = get_data_summary(df)

        assert summary['total_rows'] == 3
        assert summary['total_columns'] == 4
        assert summary['departments'] == 2
        assert summary['date_range']['start'] is not None
        assert summary['date_range']['end'] is not None
        assert 'numeric_summary' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])