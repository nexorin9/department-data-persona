"""
科室数据人格事件标注模块

在可视化中标注关键事件（如人员调动、系统升级、等级评审等），
帮助理解人格突变的上下文。

支持：
1. 事件数据结构定义
2. 事件加载（YAML/JSON/CSV）
3. 事件与时间线图的集成
4. 事件与雷达图的集成
"""

import pandas as pd
from typing import Dict, List, Optional, Any, Union, cast, Sequence
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import yaml


# 事件类型枚举
EVENT_TYPES = {
    "personnel_change": "人员变动",
    "system_upgrade": "系统更换",
    "assessment_pressure": "考核压力",
    "seasonal_factor": "季节性因素",
    "policy_change": "政策变化",
    "data_definition_change": "数据口径变化",
    "external_shock": "外部冲击",
    "inspection": "检查/评审",
    "equipment_change": "设备变更",
    "restructuring": "组织调整",
    "other": "其他",
}

# 事件严重程度
EVENT_SEVERITY = {"info": "信息", "minor": "轻微", "moderate": "中等", "major": "重大"}


@dataclass
class Event:
    """事件数据类"""

    id: str
    date: Union[str, pd.Timestamp]
    department: str  # 科室名称，'*' 表示全院
    event_type: str  # 事件类型
    description: str  # 事件描述
    severity: str = "info"  # 严重程度
    related_dimensions: Sequence[str] = field(default_factory=list)  # 可能影响的人格维度
    notes: str = ""  # 额外备注

    def __post_init__(self):
        """数据类型转换"""
        if isinstance(self.date, str):
            self.date = pd.to_datetime(self.date)
        if isinstance(self.related_dimensions, str):
            self.related_dimensions = [self.related_dimensions]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        d = asdict(self)
        d["date"] = (
            self.date.strftime("%Y-%m-%d")
            if isinstance(self.date, pd.Timestamp)
            else str(self.date)
        )
        return d


@dataclass
class EventCollection:
    """事件集合"""

    events: List[Event] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_event(self, event: Event):
        """添加事件"""
        self.events.append(event)

    def get_events_by_department(self, department: str) -> List[Event]:
        """获取指定科室的事件"""
        return [
            e for e in self.events if e.department == department or e.department == "*"
        ]

    def get_events_by_date_range(
        self, start_date: Union[str, pd.Timestamp], end_date: Union[str, pd.Timestamp]
    ) -> List[Event]:
        """获取指定日期范围内的事件"""
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)

        return [e for e in self.events if start_date <= cast(pd.Timestamp, e.date) <= end_date]

    def get_events_by_type(self, event_type: str) -> List[Event]:
        """获取指定类型的事件"""
        return [e for e in self.events if e.event_type == event_type]

    def sort_by_date(self):
        """按日期排序"""
        self.events.sort(key=lambda e: e.date)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {"events": [e.to_dict() for e in self.events], "metadata": self.metadata}


def load_events_from_yaml(file_path: str) -> EventCollection:
    """
    从 YAML 文件加载事件

    Args:
        file_path: YAML 文件路径

    Returns:
        EventCollection 对象
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    events = []
    for item in data.get("events", []):
        event = Event(
            id=item.get("id", ""),
            date=item.get("date", ""),
            department=item.get("department", "*"),
            event_type=item.get("event_type", "other"),
            description=item.get("description", ""),
            severity=item.get("severity", "info"),
            related_dimensions=item.get("related_dimensions", []),
            notes=item.get("notes", ""),
        )
        events.append(event)

    collection = EventCollection(events=events)
    collection.metadata = data.get("metadata", {})
    collection.metadata["source_file"] = file_path

    return collection


def load_events_from_json(file_path: str) -> EventCollection:
    """
    从 JSON 文件加载事件

    Args:
        file_path: JSON 文件路径

    Returns:
        EventCollection 对象
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    events = []
    for item in data.get("events", []):
        event = Event(
            id=item.get("id", ""),
            date=item.get("date", ""),
            department=item.get("department", "*"),
            event_type=item.get("event_type", "other"),
            description=item.get("description", ""),
            severity=item.get("severity", "info"),
            related_dimensions=item.get("related_dimensions", []),
            notes=item.get("notes", ""),
        )
        events.append(event)

    collection = EventCollection(events=events)
    collection.metadata = data.get("metadata", {})
    collection.metadata["source_file"] = file_path

    return collection


def load_events_from_csv(file_path: str) -> EventCollection:
    """
    从 CSV 文件加载事件

    Args:
        file_path: CSV 文件路径

    Returns:
        EventCollection 对象
    """
    df = pd.read_csv(file_path)

    events = []
    for _, row in df.iterrows():
        event = Event(
            id=str(row.get("id", "")),
            date=row.get("date", ""),
            department=str(row.get("department", "*")),
            event_type=str(row.get("event_type", "other")),
            description=str(row.get("description", "")),
            severity=str(row.get("severity", "info")),
            related_dimensions=str(row.get("related_dimensions", "")).split(";")
            if pd.notna(row.get("related_dimensions"))
            else [],
            notes=str(row.get("notes", "")) if pd.notna(row.get("notes")) else "",
        )
        events.append(event)

    collection = EventCollection(events=events)
    collection.metadata = {"source_file": file_path}

    return collection


def load_events(file_path: str) -> EventCollection:
    """
    自动识别文件格式加载事件

    Args:
        file_path: 事件文件路径（支持 .yaml, .yml, .json, .csv）

    Returns:
        EventCollection 对象
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in [".yaml", ".yml"]:
        return load_events_from_yaml(file_path)
    elif suffix == ".json":
        return load_events_from_json(file_path)
    elif suffix == ".csv":
        return load_events_from_csv(file_path)
    else:
        raise ValueError(
            f"不支持的文件格式: {suffix}，支持的格式：.yaml, .yml, .json, .csv"
        )


def create_sample_events() -> EventCollection:
    """
    创建示例事件集合（用于演示）

    基于 sample_department_reporting.csv 中注入的人格突变场景创建对应事件：
    - 心内（第10-14周）：新院长上任，稳定性骤降
    - 急诊（第16-22周）：急诊大厅改造，激进度骤增
    - ICU（第8-12周）：院感事件后，保守度骤增
    """
    # 2025-09-01 为第1周，每周7天
    events_data: List[Dict[str, Any]] = [
        # 心内：第10-14周（2025-11-03 到 2025-12-01）
        {
            "id": "evt_xinnei_001",
            "date": "2025-11-03",  # 第10周
            "department": "心内",
            "event_type": "personnel_change",
            "description": "新院长上任，科室数据上报管理方式调整",
            "severity": "major",
            "related_dimensions": ["stability", "conservatism"],
            "notes": "稳定性骤降，修改频率增加",
        },
        # 急诊：第16-22周（2025-11-17 到 2026-01-05）
        {
            "id": "evt_jizhen_001",
            "date": "2025-11-17",  # 第12周
            "department": "急诊",
            "event_type": "equipment_change",
            "description": "急诊大厅改造，系统升级切换",
            "severity": "major",
            "related_dimensions": ["aggression", "volatility"],
            "notes": "数据波动增大，激进度上升",
        },
        # ICU：第8-12周（2025-10-20 到 2025-11-17）
        {
            "id": "evt_icu_001",
            "date": "2025-10-27",  # 第9周
            "department": "ICU",
            "event_type": "external_shock",
            "description": "院感事件后，数据上报更加谨慎保守",
            "severity": "major",
            "related_dimensions": ["conservatism", "anomaly_avoidance"],
            "notes": "刻意平滑数据，异常回避倾向增强",
        },
        # 全院事件
        {
            "id": "evt_hospital_001",
            "date": "2025-12-15",
            "department": "*",
            "event_type": "inspection",
            "description": "年度医疗质量检查",
            "severity": "moderate",
            "related_dimensions": ["stability", "anomaly_avoidance"],
            "notes": "各科室数据上报趋于保守",
        },
        {
            "id": "evt_hospital_002",
            "date": "2026-01-01",
            "department": "*",
            "event_type": "policy_change",
            "description": "医保DRG/DIP付费改革正式实施",
            "severity": "major",
            "related_dimensions": ["aggression", "conservatism"],
            "notes": "可能影响各科室数据上报行为",
        },
    ]

    events = [Event(**e) for e in events_data]
    collection = EventCollection(events=events)
    collection.metadata = {
        "description": "示例事件集合",
        "created_for": "department-data-persona demo",
    }

    return collection


def annotate_events_on_timeline(
    ax,
    events: List[Event],
    date_range: Union[List[pd.Timestamp], pd.DatetimeIndex],
    department: Optional[str] = None,
    y_offset: float = 0.95,
    color_map: Optional[Dict[str, str]] = None,
) -> List:
    """
    在时间线图上标注事件

    Args:
        ax: matplotlib Axes 对象
        events: 事件列表
        date_range: 图表日期范围
        department: 科室名称（用于过滤事件）
        y_offset: 标注在 y 轴的位置（0-1之间）
        color_map: 事件类型到颜色的映射

    Returns:
        添加的注释列表
    """
    if color_map is None:
        color_map = {
            "personnel_change": "#E74C3C",  # 红色
            "system_upgrade": "#3498DB",  # 蓝色
            "assessment_pressure": "#F39C12",  # 橙色
            "seasonal_factor": "#9B59B6",  # 紫色
            "policy_change": "#1ABC9C",  # 青色
            "data_definition_change": "#E67E22",  # 深橙
            "external_shock": "#C0392B",  # 深红
            "inspection": "#27AE60",  # 绿色
            "equipment_change": "#2980B9",  # 蓝紫
            "restructuring": "#8E44AD",  # 紫色
            "other": "#95A5A6",  # 灰色
        }

    annotations = []
    ylim = ax.get_ylim()

    # 过滤事件
    filtered_events = events
    if department:
        filtered_events = [
            e for e in events if e.department == department or e.department == "*"
        ]

    for event in filtered_events:
        # 检查事件日期是否在日期范围内
        if event.date not in date_range:
            continue

        # 获取颜色
        color = color_map.get(event.event_type, "#95A5A6")

        # 绘制垂直标注线
        ax.axvline(x=event.date, color=color, linestyle="--", alpha=0.6, linewidth=1.5)

        # 添加事件标注
        y_pos = ylim[1] * y_offset

        # 严重程度影响透明度
        alpha = 0.9 if event.severity in ["major", "moderate"] else 0.7

        # 创建标注框
        annotation = ax.annotate(
            f"{event.description[:10]}..."
            if len(event.description) > 10
            else event.description,
            xy=(event.date, y_pos),
            xytext=(10, 0),
            textcoords="offset points",
            fontsize=7,
            color=color,
            alpha=alpha,
            ha="left",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, alpha=0.8
            ),
            arrowprops=dict(arrowstyle="->", color=color, alpha=0.5),
        )

        annotations.append(
            {"event": event, "annotation": annotation, "date": event.date}
        )

    return annotations


def annotate_events_on_radar(
    ax,
    events: List[Event],
    department: str,
    radar_data: Dict[str, float],
    color: str = "#E74C3C",
) -> List:
    """
    在雷达图上添加事件标注

    Args:
        ax: matplotlib Axes 对象（极坐标）
        events: 事件列表
        department: 科室名称
        radar_data: 雷达图数据
        color: 标注颜色

    Returns:
        添加的注释列表
    """
    annotations: List[Any] = []

    # 过滤该科室的事件
    dept_events = [
        e for e in events if e.department == department or e.department == "*"
    ]

    if not dept_events:
        return annotations

    # 在雷达图中心下方添加事件图例
    event_labels = [
        f"{EVENT_TYPES.get(et, et)}: {e.description[:8]}..."
        for e in dept_events
        for et in [e.event_type]
        if e.department == department or e.department == "*"
    ]

    if event_labels:
        # 在雷达图下方添加事件信息文本框
        textstr = "\n".join(
            [
                f"• {EVENT_TYPES.get(e.event_type, e.event_type)}: {e.description}"
                for e in dept_events[:3]
            ]
        )  # 最多显示3个

        # 在图表底部添加文本框
        props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
        ax.text(
            0.5,
            -0.15,
            textstr,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            horizontalalignment="center",
            bbox=props,
        )

    return annotations


def save_events_to_yaml(collection: EventCollection, file_path: str):
    """
    保存事件集合到 YAML 文件

    Args:
        collection: EventCollection 对象
        file_path: 输出文件路径
    """
    data = collection.to_dict()
    with open(file_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


def save_events_to_json(collection: EventCollection, file_path: str, indent: int = 2):
    """
    保存事件集合到 JSON 文件

    Args:
        collection: EventCollection 对象
        file_path: 输出文件路径
        indent: JSON 缩进
    """
    data = collection.to_dict()
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def generate_events_report(
    collection: EventCollection, department: Optional[str] = None
) -> str:
    """
    生成事件报告

    Args:
        collection: EventCollection 对象
        department: 可选的科室名称

    Returns:
        Markdown 格式的事件报告
    """
    events = collection.events
    if department:
        events = [
            e for e in events if e.department == department or e.department == "*"
        ]

    # 按日期排序
    events = sorted(events, key=lambda e: e.date)

    lines = ["# 科室事件报告", "", f"**总计事件数**: {len(events)}", ""]

    if department:
        lines.insert(1, f"**科室**: {department}")
        lines.insert(2, "")

    # 按类型分组
    events_by_type: Dict[str, List[Event]] = {}
    for e in events:
        if e.event_type not in events_by_type:
            events_by_type[e.event_type] = []
        events_by_type[e.event_type].append(e)

    for event_type, type_events in events_by_type.items():
        lines.append(f"## {EVENT_TYPES.get(event_type, event_type)}")
        lines.append("")

        for e in type_events:
            severity_icon = {
                "info": "ℹ️",
                "minor": "🔵",
                "moderate": "🟡",
                "major": "🔴",
            }.get(e.severity, "⚪")

            lines.append(
                f"- **{severity_icon} {cast(pd.Timestamp, e.date).strftime('%Y-%m-%d')}** - {e.description}"
            )
            if e.related_dimensions:
                lines.append(f"  - 影响维度: {', '.join(e.related_dimensions)}")
            if e.notes:
                lines.append(f"  - 备注: {e.notes}")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("测试事件标注模块")
    print("=" * 60)

    # 创建示例事件
    print("\n--- 创建示例事件 ---")
    events = create_sample_events()
    print(f"创建了 {len(events.events)} 个事件")
    for e in events.events:
        print(f"  - [{cast(pd.Timestamp, e.date).strftime('%Y-%m-%d')}] {e.department}: {e.description}")

    # 测试过滤
    print("\n--- 测试心内事件 ---")
    xinnei_events = events.get_events_by_department("心内")
    for e in xinnei_events:
        print(f"  - {e.description}")

    # 测试日期范围
    print("\n--- 测试日期范围过滤 (2025-11-01 ~ 2025-12-31) ---")
    ranged_events = events.get_events_by_date_range("2025-11-01", "2025-12-31")
    for e in ranged_events:
        print(f"  - [{cast(pd.Timestamp, e.date).strftime('%Y-%m-%d')}] {e.department}: {e.description}")

    # 生成报告
    print("\n--- 生成事件报告 ---")
    report = generate_events_report(events)
    print(report)

    print("\n事件标注模块测试完成")
