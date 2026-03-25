"""
科室数据上报记录加载与初步清洗模块

支持 CSV 和 Excel 格式，自动识别科室名称、日期列、指标列，
实现数据类型转换、缺失值检测和基本清洗。
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime


# 科室名称列的候选列名
DEPARTMENT_COLUMNS = ["科室", "科室名称", "部门", "department"]

# 日期列的候选列名
DATE_COLUMNS = ["上报日期", "日期", "date", "report_date", "记录日期"]

# 科室分类列的候选列名
CATEGORY_COLUMNS = ["科室分类", "分类", "category", "部门分类"]

# 指标列的候选列名（数值型）
INDICATOR_COLUMNS = [
    "门诊量",
    "住院量",
    "手术量",
    "床位使用率",
    "院内感染率",
    "平均住院日",
    "药品比例",
    "数据质量评分",
    "修改频率",
    "outpatient",
    "inpatient",
    "surgery",
    "bed_occupancy",
    "infection_rate",
    "avg_stay",
    "drug_ratio",
    "quality_score",
    "mod_freq",
]

# 周次列的候选列名
WEEK_COLUMNS = ["周次", "week", "week_number", "WEEK"]


class DataLoadError(Exception):
    """数据加载异常"""

    pass


class Column识别Error(Exception):
    """列识别异常"""

    pass


def _detect_department_column(columns: List[str]) -> Optional[str]:
    """检测科室名称列"""
    # 精确匹配优先
    for col in columns:
        if col in DEPARTMENT_COLUMNS:
            return col
    # 模糊匹配（只对英文字段名进行，包含关系）
    for col in columns:
        for target in DEPARTMENT_COLUMNS:
            # 只对已知的英文字段名进行模糊匹配
            if target in ["department"] and (
                target in col.lower() or col.lower() in target
            ):
                return col
    return None


def _detect_date_column(columns: List[str]) -> Optional[str]:
    """检测日期列"""
    # 精确匹配优先
    for col in columns:
        if col in DATE_COLUMNS:
            return col
    # 模糊匹配：只对英文字段名进行，包含关系
    for col in columns:
        for target in DATE_COLUMNS:
            if target in ["date", "report_date"] and (
                target in col.lower() or col.lower() in target
            ):
                return col
    return None


def _detect_category_column(columns: List[str]) -> Optional[str]:
    """检测科室分类列"""
    # 精确匹配优先
    for col in columns:
        if col in CATEGORY_COLUMNS:
            return col
    # 模糊匹配：只对英文字段名进行，包含关系
    for col in columns:
        for target in CATEGORY_COLUMNS:
            if target in ["category"] and (
                target in col.lower() or col.lower() in target
            ):
                return col
    return None


def _detect_week_column(columns: List[str]) -> Optional[str]:
    """检测周次列"""
    # 精确匹配优先
    for col in columns:
        if col in WEEK_COLUMNS:
            return col
    # 模糊匹配：只对英文字段名进行，包含关系
    for col in columns:
        for target in WEEK_COLUMNS:
            if target in ["week", "week_number", "WEEK"] and (
                target in col.lower() or col.lower() in target
            ):
                return col
    return None


def _detect_indicator_columns(columns: List[str], exclude_cols: List[str]) -> List[str]:
    """检测指标列（数值型）"""
    indicators = []
    for col in columns:
        if col in exclude_cols:
            continue
        if col in INDICATOR_COLUMNS:
            indicators.append(col)
            continue
        # 模糊匹配：检查是否与已知指标名有交集
        for target in INDICATOR_COLUMNS:
            # 对于英文字段名，检查包含关系
            if target in [
                "outpatient",
                "inpatient",
                "surgery",
                "bed_occupancy",
                "infection_rate",
                "avg_stay",
                "drug_ratio",
                "quality_score",
                "mod_freq",
            ]:
                if target in col.lower() or col.lower() in target:
                    indicators.append(col)
                    break
            # 对于中文字段名，只做包含检查
            elif col in target or target in col:
                indicators.append(col)
                break
    return indicators


def _parse_date(date_val) -> Optional[pd.Timestamp]:
    """解析日期值"""
    if pd.isna(date_val):
        return None

    if isinstance(date_val, (datetime, pd.Timestamp)):
        return pd.Timestamp(date_val)

    if isinstance(date_val, str):
        # 尝试多种日期格式
        date_formats = [
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%Y%m%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%Y年%m月%d日",
        ]
        for fmt in date_formats:
            try:
                return pd.Timestamp(datetime.strptime(date_val, fmt))
            except ValueError:
                continue

        # 尝试 pandas 自动解析
        try:
            return pd.Timestamp(date_val)
        except Exception:
            pass

    return None


def _convert_to_numeric(series: pd.Series, col_name: str) -> pd.Series:
    """将序列转换为数值型，处理异常值"""
    # 尝试转换为数值
    numeric_series = pd.to_numeric(series, errors="coerce")

    # 记录转换失败的数量
    failed_count = numeric_series.isna().sum() - series.isna().sum()
    if failed_count > 0:
        print(
            f"警告: 列 '{col_name}' 中有 {failed_count} 个值无法转换为数值，已设为 NaN"
        )

    return numeric_series


def load_department_data(
    filepath: str,
    date_column: Optional[str] = None,
    department_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    加载科室数据上报记录

    Args:
        filepath: 数据文件路径（CSV 或 Excel）
        date_column: 日期列名（可选，自动检测）
        department_column: 科室列名（可选，自动检测）

    Returns:
        清洗后的 DataFrame

    Raises:
        DataLoadError: 文件加载失败
        Column识别Error: 必要列未找到
    """
    path_obj = Path(filepath)

    if not path_obj.exists():
        raise DataLoadError(f"文件不存在: {filepath}")

    # 根据扩展名加载数据
    suffix = path_obj.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path_obj)
        elif suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path_obj)
        else:
            raise DataLoadError(f"不支持的文件格式: {suffix}，仅支持 CSV 和 Excel")
    except Exception as e:
        raise DataLoadError(f"加载文件失败: {e}")

    # 确保列名没有前后空格
    df.columns = df.columns.str.strip()

    # 自动识别列
    if department_column is None:
        department_column = _detect_department_column(list(df.columns))
    if date_column is None:
        date_column = _detect_date_column(list(df.columns))

    # 验证必要列
    if department_column is None:
        raise Column识别Error(
            f"未找到科室名称列，请检查列名是否为: {DEPARTMENT_COLUMNS}"
        )
    if date_column is None:
        raise Column识别Error(f"未找到日期列，请检查列名是否为: {DATE_COLUMNS}")

    # 重命名标准列名
    rename_map = {}
    if department_column != "科室":
        rename_map[department_column] = "科室"
    if date_column != "上报日期":
        rename_map[date_column] = "上报日期"

    # 检测其他列
    category_col = _detect_category_column(list(df.columns))
    if category_col and category_col != "科室分类":
        rename_map[category_col] = "科室分类"

    week_col = _detect_week_column(list(df.columns))
    if week_col and week_col != "周次":
        rename_map[week_col] = "周次"

    # 检测指标列
    exclude_cols = ["科室", "科室分类", "上报日期", "周次"]
    detected_indicators = _detect_indicator_columns(list(df.columns), exclude_cols)
    indicator_rename_map = {}
    for ind in detected_indicators:
        # 转换为标准名称
        if ind == "outpatient" or ind == "门诊量":
            indicator_rename_map[ind] = "门诊量"
        elif ind == "inpatient" or ind == "住院量":
            indicator_rename_map[ind] = "住院量"
        elif ind == "surgery" or ind == "手术量":
            indicator_rename_map[ind] = "手术量"
        elif ind == "bed_occupancy" or ind == "床位使用率":
            indicator_rename_map[ind] = "床位使用率"
        elif ind == "infection_rate" or ind == "院内感染率":
            indicator_rename_map[ind] = "院内感染率"
        elif ind == "avg_stay" or ind == "平均住院日":
            indicator_rename_map[ind] = "平均住院日"
        elif ind == "drug_ratio" or ind == "药品比例":
            indicator_rename_map[ind] = "药品比例"
        elif ind == "quality_score" or ind == "数据质量评分":
            indicator_rename_map[ind] = "数据质量评分"
        elif ind == "mod_freq" or ind == "修改频率":
            indicator_rename_map[ind] = "修改频率"

    rename_map.update(indicator_rename_map)

    if rename_map:
        df = df.rename(columns=rename_map)

    # 确保标准列存在
    required_cols = ["科室", "上报日期"]
    for col in required_cols:
        if col not in df.columns:
            raise Column识别Error(f"缺少必要列: {col}")

    # 日期格式化
    df["上报日期"] = df["上报日期"].apply(_parse_date)

    # 找出指标列（数值型）
    indicator_cols = [
        col for col in df.columns if col not in ["科室", "科室分类", "上报日期", "周次"]
    ]

    # 指标列数值化
    for col in indicator_cols:
        if df[col].dtype == "object":
            df[col] = _convert_to_numeric(df[col], col)
        else:
            # 确保是数值类型
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def detect_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """
    检测缺失值

    Args:
        df: 清洗后的 DataFrame

    Returns:
        缺失值统计字典
    """
    result: Dict[str, Any] = {"total_rows": len(df), "columns": {}}

    for col in df.columns:
        missing_count = df[col].isna().sum()
        missing_pct = missing_count / len(df) * 100 if len(df) > 0 else 0

        if missing_count > 0:
            result["columns"][col] = {
                "missing_count": int(missing_count),
                "missing_percentage": round(missing_pct, 2),
            }

    return result


def clean_data(
    df: pd.DataFrame, fill_method: str = "forward", drop_threshold: float = 0.5
) -> pd.DataFrame:
    """
    基本数据清洗

    Args:
        df: 输入 DataFrame
        fill_method: 缺失值填充方式 ('forward', 'backward', 'mean', 'median', 'drop')
        drop_threshold: 列缺失比例阈值，超过则删除该列

    Returns:
        清洗后的 DataFrame
    """
    df_clean = df.copy()

    # 删除缺失比例过高的列
    cols_to_drop = []
    for col in df_clean.columns:
        missing_ratio = df_clean[col].isna().sum() / len(df_clean)
        if missing_ratio >= drop_threshold:
            cols_to_drop.append(col)

    if cols_to_drop:
        print(f"删除缺失比例过高的列: {cols_to_drop}")
        df_clean = df_clean.drop(columns=cols_to_drop)

    # 对数值列填充缺失值
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df_clean[col].isna().any():
            if fill_method == "forward":
                df_clean[col] = df_clean[col].ffill()
            elif fill_method == "backward":
                df_clean[col] = df_clean[col].bfill()
            elif fill_method == "mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            elif fill_method == "median":
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            elif fill_method == "drop":
                df_clean = df_clean.dropna(subset=[col])

    return df_clean


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    获取数据摘要

    Args:
        df: 清洗后的 DataFrame

    Returns:
        数据摘要字典
    """
    summary = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "departments": df["科室"].nunique() if "科室" in df.columns else 0,
        "date_range": {
            "start": str(df["上报日期"].min())
            if "上报日期" in df.columns and df["上报日期"].notna().any()
            else None,
            "end": str(df["上报日期"].max())
            if "上报日期" in df.columns and df["上报日期"].notna().any()
            else None,
        },
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    # 添加数值列统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        summary["numeric_summary"] = df[numeric_cols].describe().to_dict()

    return summary


if __name__ == "__main__":
    # 测试加载
    import sys

    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"加载数据: {filepath}")

        df = load_department_data(filepath)
        print(f"\n数据形状: {df.shape}")
        print(f"\n列名: {list(df.columns)}")
        print(f"\n前5行:\n{df.head()}")

        missing = detect_missing_values(df)
        print(f"\n缺失值检测: {missing}")

        summary = get_data_summary(df)
        print(f"\n数据摘要: {summary}")
    else:
        print("用法: python data_loader.py <数据文件路径>")
