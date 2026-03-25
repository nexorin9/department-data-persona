#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
科室数据人格画像 - 主入口脚本

提供快捷入口，用户可直接运行 python main.py 进行分析。

使用方法:
    python main.py analyze <数据文件> [选项]
    python main.py compare <数据文件> --departments <科室1>,<科室2> [选项]
    python main.py baseline <数据文件> [选项]

示例:
    # 完整分析
    python main.py analyze data/sample_department_reporting.csv --output output/

    # 指定科室分析
    python main.py analyze data/sample_department_reporting.csv -d 心内,呼吸 --output output/

    # 科室对比
    python main.py compare data/sample_department_reporting.csv -d 心内,呼吸 -o output/compare/

    # 建立基线
    python main.py baseline data/sample_department_reporting.csv -w 12 -o output/baseline/
"""

import sys
from pathlib import Path

# 将 src 目录添加到 Python 路径
src_dir = Path(__file__).parent / 'src'
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from cli import main


if __name__ == '__main__':
    # 显示欢迎信息
    print("=" * 60)
    print("  科室数据人格画像分析工具")
    print("  将科室数据上报行为拟人化为「数据人格」")
    print("=" * 60)
    print()

    exit(main())
