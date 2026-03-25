#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
科室数据人格画像 - 演示脚本

一键运行完整演示流程：
1. 自动生成示例数据（如不存在）
2. 运行分析流程
3. 展示输出结果路径

使用方法:
    python scripts/demo.py
"""

import os
import sys
import subprocess
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
SCRIPT_DIR = PROJECT_ROOT / "scripts"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output" / "demo"

# 示例数据文件
SAMPLE_DATA_FILE = DATA_DIR / "sample_department_reporting.csv"


def print_section(title: str):
    """打印分节标题"""
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def check_sample_data() -> bool:
    """检查示例数据是否存在"""
    return SAMPLE_DATA_FILE.exists()


def generate_sample_data(force_regenerate: bool = False):
    """生成示例数据

    Args:
        force_regenerate: 是否强制重新生成
    """
    print_section("步骤 1: 生成示例数据")

    if check_sample_data():
        print(f"示例数据已存在: {SAMPLE_DATA_FILE}")
        if not force_regenerate:
            print("跳过数据生成（使用现有数据）")
            return True
        print("强制重新生成数据...")

    print("正在生成示例数据...")
    generate_script = SCRIPT_DIR / "generate_sample_data.py"

    try:
        result = subprocess.run(
            [sys.executable, str(generate_script)],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT)
        )

        if result.returncode == 0:
            print(result.stdout)
            print("示例数据生成成功!")
            return True
        else:
            print("示例数据生成失败!")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"生成示例数据时出错: {e}")
        return False


def run_analysis():
    """运行分析流程"""
    print_section("步骤 2: 运行分析流程")

    if not check_sample_data():
        print("示例数据不存在，请先生成数据")
        return False

    print(f"输入数据: {SAMPLE_DATA_FILE}")
    print(f"输出目录: {OUTPUT_DIR}")

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 运行分析命令
    print("\n正在运行分析...")

    try:
        result = subprocess.run(
            [
                sys.executable, str(PROJECT_ROOT / "main.py"),
                "analyze", str(SAMPLE_DATA_FILE),
                "--output", str(OUTPUT_DIR),
                "--baseline-window", "8"
            ],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT)
        )

        if result.returncode == 0:
            print(result.stdout)
            print("分析完成!")
            return True
        else:
            print("分析失败!")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"运行分析时出错: {e}")
        return False


def run_comparison():
    """运行科室对比"""
    print_section("步骤 3: 科室对比分析")

    if not check_sample_data():
        print("示例数据不存在，跳过对比分析")
        return True

    compare_output = OUTPUT_DIR / "compare"
    compare_output.mkdir(parents=True, exist_ok=True)

    print(f"对比科室: 心内, 呼吸, 骨科, 急诊")

    try:
        result = subprocess.run(
            [
                sys.executable, str(PROJECT_ROOT / "main.py"),
                "compare", str(SAMPLE_DATA_FILE),
                "--departments", "心内,呼吸,骨科,急诊",
                "--output", str(compare_output)
            ],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT)
        )

        if result.returncode == 0:
            print(result.stdout)
            print("对比分析完成!")
            return True
        else:
            print("对比分析失败!")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"运行对比分析时出错: {e}")
        return False


def show_output_summary():
    """展示输出结果摘要"""
    print_section("步骤 4: 输出结果")

    if not OUTPUT_DIR.exists():
        print("输出目录不存在")
        return

    print(f"\n输出目录: {OUTPUT_DIR}\n")

    # 遍历输出目录
    output_files = []
    for root, dirs, files in os.walk(OUTPUT_DIR):
        for f in files:
            filepath = Path(root) / f
            relpath = filepath.relative_to(PROJECT_ROOT)
            size = filepath.stat().st_size
            output_files.append((relpath, size))

    if output_files:
        print("生成的文件:")
        print("-" * 40)
        for relpath, size in sorted(output_files):
            size_str = f"{size:,}" if size < 1024 else f"{size/1024:.1f} KB"
            print(f"  {relpath} ({size_str})")
        print("-" * 40)
        print(f"共 {len(output_files)} 个文件")
    else:
        print("没有生成任何文件")

    # 显示报告文件
    report_files = list(OUTPUT_DIR.glob("*.md")) + list((OUTPUT_DIR / "reports").glob("*.md") if (OUTPUT_DIR / "reports").exists() else [])
    if report_files:
        print("\n报告文件:")
        for f in report_files[:5]:  # 最多显示5个
            print(f"  - {f.relative_to(PROJECT_ROOT)}")
        if len(report_files) > 5:
            print(f"  ... 还有 {len(report_files) - 5} 个报告")

    # 显示图表文件
    chart_files = list(OUTPUT_DIR.glob("*.png"))
    if chart_files:
        print("\n可视化图表:")
        for f in chart_files[:5]:  # 最多显示5个
            print(f"  - {f.relative_to(PROJECT_ROOT)}")
        if len(chart_files) > 5:
            print(f"  ... 还有 {len(chart_files) - 5} 个图表")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description="科室数据人格画像 - 演示脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python scripts/demo.py              # 运行完整演示
    python scripts/demo.py --force     # 强制重新生成数据
    python scripts/demo.py --skip-data # 跳过数据生成
        """
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="强制重新生成示例数据"
    )
    parser.add_argument(
        "--skip-data", "-s",
        action="store_true",
        help="跳过数据生成步骤（使用现有数据）"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("  科室数据人格画像 - 演示流程")
    print("=" * 60)
    print(f"\n项目目录: {PROJECT_ROOT}")
    print(f"Python: {sys.version.split()[0]}")

    # 步骤1: 生成示例数据
    if args.skip_data and check_sample_data():
        print_section("步骤 1: 跳过数据生成")
        print("跳过数据生成（使用现有数据）")
    elif not generate_sample_data(force_regenerate=args.force):
        print("\n演示流程中断：数据生成失败")
        return 1

    # 步骤2: 运行分析
    if not run_analysis():
        print("\n演示流程中断：分析失败")
        return 1

    # 步骤3: 运行对比
    if not run_comparison():
        print("\n演示流程中断：对比分析失败")
        return 1

    # 步骤4: 展示结果
    show_output_summary()

    # 完成信息
    print_section("演示完成")
    print(f"""
使用以下命令查看详细结果:

    # 查看分析报告
    cat {OUTPUT_DIR}/*.md 2>/dev/null || echo "查看 reports/ 目录"

    # 查看雷达图
    # (使用图片查看器打开)
    find {OUTPUT_DIR} -name "*.png" -type f

    # 手动运行分析
    python main.py analyze data/sample_department_reporting.csv --output output/my_analysis/

    # 指定科室分析
    python main.py analyze data/sample_department_reporting.csv -d 心内,呼吸 --output output/cardiac/

    # 科室对比
    python main.py compare data/sample_department_reporting.csv -d 心内,呼吸,骨科 --output output/compare/
""")

    return 0


if __name__ == "__main__":
    sys.exit(main())