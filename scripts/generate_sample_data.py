#!/usr/bin/env python3
"""
科室数据人格画像 - 示例数据生成器

生成模拟的科室数据上报记录（6个月历史数据），包含：
- 科室名称、上报日期
- 各类指标（门诊量/住院量/手术量/床位使用率/院内感染率/平均住院日/药品比例等）
- 数据质量评分、修改频率

确保数据包含正常基线 + 2-3个人格突变场景。
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sample_department_reporting.csv")

# 科室列表
DEPARTMENTS = {
    "内科": ["心内", "呼吸", "神内", "消化"],
    "外科": ["骨科", "普外", "泌尿", "神经外科"],
    "急诊": ["急诊"],
    "ICU": ["ICU"],
    "妇产": ["妇产"],
    "儿科": ["儿科"],
}

# 科室基线人格参数
# conservatism: 保守度 (0-1, 越高表示数据变化越小)
# aggression: 激进度 (0-1, 越高表示增长预期越高)
# stability: 稳定性 (0-1, 越高表示修改频率越低)
# anomaly_avoidance: 异常回避倾向 (0-1, 越高表示越倾向平滑异常值)
DEPARTMENT_PERSONA_PARAMS = {
    "心内": {"conservatism": 0.7, "aggression": 0.5, "stability": 0.6, "anomaly_avoidance": 0.7},
    "呼吸": {"conservatism": 0.6, "aggression": 0.4, "stability": 0.5, "anomaly_avoidance": 0.6},
    "神内": {"conservatism": 0.8, "aggression": 0.3, "stability": 0.7, "anomaly_avoidance": 0.8},
    "消化": {"conservatism": 0.5, "aggression": 0.6, "stability": 0.5, "anomaly_avoidance": 0.5},
    "骨科": {"conservatism": 0.4, "aggression": 0.7, "stability": 0.4, "anomaly_avoidance": 0.4},
    "普外": {"conservatism": 0.5, "aggression": 0.6, "stability": 0.5, "anomaly_avoidance": 0.5},
    "泌尿": {"conservatism": 0.6, "aggression": 0.5, "stability": 0.6, "anomaly_avoidance": 0.6},
    "神经外科": {"conservatism": 0.7, "aggression": 0.4, "stability": 0.7, "anomaly_avoidance": 0.7},
    "急诊": {"conservatism": 0.3, "aggression": 0.8, "stability": 0.3, "anomaly_avoidance": 0.3},
    "ICU": {"conservatism": 0.8, "aggression": 0.3, "stability": 0.8, "anomaly_avoidance": 0.9},
    "妇产": {"conservatism": 0.5, "aggression": 0.6, "stability": 0.5, "anomaly_avoidance": 0.5},
    "儿科": {"conservatism": 0.4, "aggression": 0.7, "stability": 0.4, "anomaly_avoidance": 0.4},
}

# 基线指标范围（周数据）
BASELINE_METRICS = {
    "心内": {"outpatient_base": 850, "inpatient_base": 65, "surgery_base": 22, "bed_occupancy_base": 0.88, "infection_base": 0.012, "avg_stay_base": 7.2, "drug_ratio_base": 0.38},
    "呼吸": {"outpatient_base": 920, "inpatient_base": 72, "surgery_base": 18, "bed_occupancy_base": 0.85, "infection_base": 0.015, "avg_stay_base": 8.1, "drug_ratio_base": 0.42},
    "神内": {"outpatient_base": 780, "inpatient_base": 58, "surgery_base": 15, "bed_occupancy_base": 0.82, "infection_base": 0.010, "avg_stay_base": 9.3, "drug_ratio_base": 0.45},
    "消化": {"outpatient_base": 860, "inpatient_base": 55, "surgery_base": 28, "bed_occupancy_base": 0.80, "infection_base": 0.011, "avg_stay_base": 6.8, "drug_ratio_base": 0.40},
    "骨科": {"outpatient_base": 720, "inpatient_base": 48, "surgery_base": 45, "bed_occupancy_base": 0.78, "infection_base": 0.008, "avg_stay_base": 10.2, "drug_ratio_base": 0.35},
    "普外": {"outpatient_base": 680, "inpatient_base": 52, "surgery_base": 38, "bed_occupancy_base": 0.81, "infection_base": 0.009, "avg_stay_base": 8.5, "drug_ratio_base": 0.37},
    "泌尿": {"outpatient_base": 650, "inpatient_base": 42, "surgery_base": 32, "bed_occupancy_base": 0.75, "infection_base": 0.007, "avg_stay_base": 7.0, "drug_ratio_base": 0.36},
    "神经外科": {"outpatient_base": 520, "inpatient_base": 35, "surgery_base": 25, "bed_occupancy_base": 0.83, "infection_base": 0.014, "avg_stay_base": 12.5, "drug_ratio_base": 0.48},
    "急诊": {"outpatient_base": 2200, "inpatient_base": 120, "surgery_base": 55, "bed_occupancy_base": 0.92, "infection_base": 0.018, "avg_stay_base": 4.5, "drug_ratio_base": 0.32},
    "ICU": {"outpatient_base": 0, "inpatient_base": 25, "surgery_base": 8, "bed_occupancy_base": 0.95, "infection_base": 0.025, "avg_stay_base": 14.0, "drug_ratio_base": 0.52},
    "妇产": {"outpatient_base": 1100, "inpatient_base": 85, "surgery_base": 65, "bed_occupancy_base": 0.78, "infection_base": 0.006, "avg_stay_base": 5.2, "drug_ratio_base": 0.30},
    "儿科": {"outpatient_base": 1350, "inpatient_base": 95, "surgery_base": 12, "bed_occupancy_base": 0.85, "infection_base": 0.020, "avg_stay_base": 5.8, "drug_ratio_base": 0.38},
}


def generate_mutation_events():
    """定义人格突变事件"""
    return [
        {
            "department": "心内",
            "start_week": 10,  # 第10周开始突变
            "end_week": 14,     # 第14周结束
            "mutation_type": "stability_drop",  # 稳定性骤降
            "description": "新院长上任，科室数据管理混乱，修改频率骤增"
        },
        {
            "department": "急诊",
            "start_week": 16,  # 第16周开始
            "end_week": 22,    # 第22周结束
            "mutation_type": "aggression_spike",  # 激进度骤增
            "description": "急诊大厅改造完成，业务量激增"
        },
        {
            "department": "ICU",
            "start_week": 8,   # 第8周开始
            "end_week": 12,    # 第12周结束
            "mutation_type": "conservatism_increase",  # 保守度骤增
            "description": "院感事件后，科室刻意平滑数据，异常回避倾向明显"
        },
    ]


def is_in_mutation(dept, week, mutations):
    """检查当前科室和周是否处于突变期"""
    for m in mutations:
        if m["department"] == dept and m["start_week"] <= week <= m["end_week"]:
            return m
    return None


def calculate_metrics_for_week(dept, week, base_metrics, persona, mutation=None):
    """计算单周各项指标"""
    np.random.seed(hash(f"{dept}_{week}") % 2**32)

    # 基础波动范围（基于保守度）
    volatility = 1 - persona["conservatism"]

    # 正常波动
    outpatient_fluctuation = np.random.normal(0, volatility * 0.08)
    inpatient_fluctuation = np.random.normal(0, volatility * 0.10)
    surgery_fluctuation = np.random.normal(0, volatility * 0.12)
    bed_fluctuation = np.random.normal(0, volatility * 0.03)
    infection_fluctuation = np.random.normal(0, volatility * 0.002)
    stay_fluctuation = np.random.normal(0, volatility * 0.15)
    drug_fluctuation = np.random.normal(0, volatility * 0.02)

    # 激进度影响（周增长）
    aggression_growth = persona["aggression"] * 0.005 * week

    # 计算指标值
    outpatient = int(base_metrics["outpatient_base"] * (1 + outpatient_fluctuation + aggression_growth))
    inpatient = int(base_metrics["inpatient_base"] * (1 + inpatient_fluctuation))
    surgery = int(base_metrics["surgery_base"] * (1 + surgery_fluctuation))
    bed_occupancy = base_metrics["bed_occupancy_base"] * (1 + bed_fluctuation)
    infection = base_metrics["infection_base"] * (1 + infection_fluctuation)
    avg_stay = base_metrics["avg_stay_base"] * (1 + stay_fluctuation)
    drug_ratio = base_metrics["drug_ratio_base"] * (1 + drug_fluctuation)

    # 突变影响
    if mutation:
        if mutation["mutation_type"] == "stability_drop":
            # 稳定性骤降：修改频率增加，数据质量下降
            pass  # 通过后面修改频率和数据质量体现
        elif mutation["mutation_type"] == "aggression_spike":
            # 激进度骤增：业务量突然大幅增长
            outpatient = int(outpatient * 1.25)
            inpatient = int(inpatient * 1.20)
            surgery = int(surgery * 1.15)
        elif mutation["mutation_type"] == "conservatism_increase":
            # 保守度骤增：数据异常平滑，波动度降低
            outpatient = int(outpatient * 0.98 + base_metrics["outpatient_base"] * 0.02)
            inpatient = int(inpatient * 0.98 + base_metrics["inpatient_base"] * 0.02)
            bed_occupancy = bed_occupancy * 0.95 + base_metrics["bed_occupancy_base"] * 0.05

    # 计算数据质量评分 (0-100)
    base_quality = 85 + (persona["anomaly_avoidance"] - 0.5) * 10
    quality_fluctuation = np.random.normal(0, 5)

    # 突变时数据质量下降
    if mutation and mutation["mutation_type"] == "stability_drop":
        quality_fluctuation -= 15

    data_quality = max(40, min(100, base_quality + quality_fluctuation))

    # 计算修改频率 (0-20次/周)
    base_mod_freq = (1 - persona["stability"]) * 15 + 2
    mod_freq_fluctuation = np.random.normal(0, 2)

    # 突变时修改频率增加
    if mutation and mutation["mutation_type"] == "stability_drop":
        mod_freq_fluctuation += 10

    modification_freq = max(0, min(30, base_mod_freq + mod_freq_fluctuation))

    # 确保数值合理
    outpatient = max(0, outpatient)
    inpatient = max(0, inpatient)
    surgery = max(0, surgery)
    bed_occupancy = max(0.1, min(1.0, bed_occupancy))
    infection = max(0, min(0.1, infection))
    avg_stay = max(1, avg_stay)
    drug_ratio = max(0.1, min(0.8, drug_ratio))

    return {
        "outpatient": outpatient,
        "inpatient": inpatient,
        "surgery": surgery,
        "bed_occupancy": round(bed_occupancy, 4),
        "infection": round(infection, 5),
        "avg_stay": round(avg_stay, 2),
        "drug_ratio": round(drug_ratio, 4),
        "data_quality": round(data_quality, 1),
        "modification_freq": round(modification_freq, 1),
    }


def generate_sample_data():
    """生成示例数据"""
    print("开始生成示例数据...")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 生成日期范围：6个月，每周一条记录
    start_date = datetime(2025, 9, 1)  # 从2025年9月开始
    num_weeks = 26  # 约6个月

    mutations = generate_mutation_events()

    all_records = []

    for category, depts in DEPARTMENTS.items():
        for dept in depts:
            base_metrics = BASELINE_METRICS[dept]
            persona = DEPARTMENT_PERSONA_PARAMS[dept]

            for week in range(num_weeks):
                # 计算日期
                report_date = start_date + timedelta(weeks=week)

                # 检查是否处于突变期
                mutation = is_in_mutation(dept, week, mutations)

                # 计算指标
                metrics = calculate_metrics_for_week(dept, week, base_metrics, persona, mutation)

                record = {
                    "科室": dept,
                    "科室分类": category,
                    "上报日期": report_date.strftime("%Y-%m-%d"),
                    "周次": week + 1,
                    "门诊量": metrics["outpatient"],
                    "住院量": metrics["inpatient"],
                    "手术量": metrics["surgery"],
                    "床位使用率": metrics["bed_occupancy"],
                    "院内感染率": metrics["infection"],
                    "平均住院日": metrics["avg_stay"],
                    "药品比例": metrics["drug_ratio"],
                    "数据质量评分": metrics["data_quality"],
                    "修改频率": metrics["modification_freq"],
                }

                all_records.append(record)

    # 创建DataFrame
    df = pd.DataFrame(all_records)

    # 保存CSV
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"示例数据已生成: {OUTPUT_FILE}")
    print(f"总记录数: {len(df)}")
    print(f"科室数: {df['科室'].nunique()}")
    print(f"日期范围: {df['上报日期'].min()} 至 {df['上报日期'].max()}")

    # 打印突变事件摘要
    print("\n=== 人格突变事件 ===")
    for m in mutations:
        print(f"- {m['department']}: 第{m['start_week']}-{m['end_week']}周 - {m['description']}")

    return df


if __name__ == "__main__":
    df = generate_sample_data()
    print("\n数据预览:")
    print(df.head(10))