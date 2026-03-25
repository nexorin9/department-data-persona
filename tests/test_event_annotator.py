"""
事件标注模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import json
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from event_annotator import (
    Event,
    EventCollection,
    load_events,
    load_events_from_yaml,
    load_events_from_json,
    load_events_from_csv,
    create_sample_events,
    annotate_events_on_timeline,
    annotate_events_on_radar,
    save_events_to_yaml,
    save_events_to_json,
    generate_events_report,
    EVENT_TYPES,
    EVENT_SEVERITY
)


class TestEvent:
    """Event 数据类测试"""

    def test_event_creation(self):
        """测试 Event 对象创建"""
        event = Event(
            id='evt_001',
            date='2025-09-01',
            department='心内',
            event_type='personnel_change',
            description='测试事件',
            severity='major',
            related_dimensions=['stability', 'conservatism']
        )

        assert event.id == 'evt_001'
        assert event.department == '心内'
        assert event.event_type == 'personnel_change'
        assert isinstance(event.date, pd.Timestamp)

    def test_event_date_conversion(self):
        """测试日期自动转换"""
        event = Event(
            id='evt_001',
            date='2025-09-01',
            department='*',
            event_type='other',
            description='测试'
        )

        assert isinstance(event.date, pd.Timestamp)
        assert event.date.year == 2025
        assert event.date.month == 9
        assert event.date.day == 1

    def test_event_to_dict(self):
        """测试转换为字典"""
        event = Event(
            id='evt_001',
            date='2025-09-01',
            department='心内',
            event_type='personnel_change',
            description='测试事件',
            severity='major',
            related_dimensions=['stability']
        )

        d = event.to_dict()
        assert d['id'] == 'evt_001'
        assert d['date'] == '2025-09-01'
        assert d['related_dimensions'] == ['stability']


class TestEventCollection:
    """EventCollection 测试"""

    def test_collection_creation(self):
        """测试事件集合创建"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '事件1'),
            Event('evt_002', '2025-09-15', '呼吸', 'system_upgrade', '事件2'),
        ]
        collection = EventCollection(events=events)

        assert len(collection.events) == 2

    def test_add_event(self):
        """测试添加事件"""
        collection = EventCollection()
        event = Event('evt_001', '2025-09-01', '心内', 'other', '测试')
        collection.add_event(event)

        assert len(collection.events) == 1

    def test_get_events_by_department(self):
        """测试按科室过滤"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '事件1'),
            Event('evt_002', '2025-09-15', '呼吸', 'system_upgrade', '事件2'),
            Event('evt_003', '2025-09-20', '*', 'policy_change', '全院事件'),
        ]
        collection = EventCollection(events=events)

        xinnei_events = collection.get_events_by_department('心内')
        assert len(xinnei_events) == 2  # 心内事件 + 全院事件

        all_events = collection.get_events_by_department('急诊')
        assert len(all_events) == 1  # 只有全院事件

    def test_get_events_by_date_range(self):
        """测试按日期范围过滤"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '事件1'),
            Event('evt_002', '2025-10-15', '呼吸', 'system_upgrade', '事件2'),
            Event('evt_003', '2025-12-01', '急诊', 'inspection', '事件3'),
        ]
        collection = EventCollection(events=events)

        ranged = collection.get_events_by_date_range('2025-09-01', '2025-10-31')
        assert len(ranged) == 2

    def test_get_events_by_type(self):
        """测试按类型过滤"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '事件1'),
            Event('evt_002', '2025-10-15', '呼吸', 'personnel_change', '事件2'),
            Event('evt_003', '2025-12-01', '急诊', 'inspection', '事件3'),
        ]
        collection = EventCollection(events=events)

        personnel_events = collection.get_events_by_type('personnel_change')
        assert len(personnel_events) == 2

    def test_sort_by_date(self):
        """测试按日期排序"""
        events = [
            Event('evt_003', '2025-12-01', '急诊', 'inspection', '事件3'),
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '事件1'),
            Event('evt_002', '2025-10-15', '呼吸', 'system_upgrade', '事件2'),
        ]
        collection = EventCollection(events=events)
        collection.sort_by_date()

        assert collection.events[0].id == 'evt_001'
        assert collection.events[1].id == 'evt_002'
        assert collection.events[2].id == 'evt_003'


class TestCreateSampleEvents:
    """示例事件创建测试"""

    def test_create_sample_events(self):
        """测试创建示例事件"""
        collection = create_sample_events()

        assert len(collection.events) > 0
        assert collection.metadata.get('created_for') == 'department-data-persona demo'

        # 检查包含预期的事件类型
        event_types = set(e.event_type for e in collection.events)
        assert 'personnel_change' in event_types
        assert 'equipment_change' in event_types
        assert 'external_shock' in event_types

    def test_sample_events_related_dimensions(self):
        """测试示例事件关联维度"""
        collection = create_sample_events()

        # 找到心内人员变动事件
        xinnei_personnel = None
        for e in collection.events:
            if e.department == '心内' and e.event_type == 'personnel_change':
                xinnei_personnel = e
                break

        assert xinnei_personnel is not None
        assert 'stability' in xinnei_personnel.related_dimensions


class TestLoadEventsFromYAML:
    """YAML 文件加载测试"""

    def test_load_from_yaml(self, tmp_path):
        """测试从 YAML 加载事件"""
        yaml_content = """
events:
  - id: evt_001
    date: 2025-09-01
    department: 心内
    event_type: personnel_change
    description: 测试事件
    severity: major
    related_dimensions:
      - stability
      - conservatism
    notes: 测试备注
metadata:
  description: 测试文件
"""
        yaml_file = tmp_path / "test_events.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        collection = load_events_from_yaml(str(yaml_file))

        assert len(collection.events) == 1
        assert collection.events[0].id == 'evt_001'
        assert collection.events[0].department == '心内'
        assert collection.metadata['description'] == '测试文件'


class TestLoadEventsFromJSON:
    """JSON 文件加载测试"""

    def test_load_from_json(self, tmp_path):
        """测试从 JSON 加载事件"""
        json_data = {
            "events": [
                {
                    "id": "evt_001",
                    "date": "2025-09-01",
                    "department": "心内",
                    "event_type": "personnel_change",
                    "description": "测试事件",
                    "severity": "major",
                    "related_dimensions": ["stability", "conservatism"],
                    "notes": "测试备注"
                }
            ],
            "metadata": {
                "description": "测试文件"
            }
        }

        json_file = tmp_path / "test_events.json"
        json_file.write_text(json.dumps(json_data, ensure_ascii=False), encoding='utf-8')

        collection = load_events_from_json(str(json_file))

        assert len(collection.events) == 1
        assert collection.events[0].id == 'evt_001'
        assert collection.metadata['description'] == '测试文件'


class TestLoadEventsFromCSV:
    """CSV 文件加载测试"""

    def test_load_from_csv(self, tmp_path):
        """测试从 CSV 加载事件"""
        csv_content = """id,date,department,event_type,description,severity,related_dimensions,notes
evt_001,2025-09-01,心内,personnel_change,测试事件,major,stability;conservatism,测试备注
evt_002,2025-10-15,呼吸,system_upgrade,系统升级,moderate,,
"""
        csv_file = tmp_path / "test_events.csv"
        csv_file.write_text(csv_content, encoding='utf-8')

        collection = load_events_from_csv(str(csv_file))

        assert len(collection.events) == 2
        assert collection.events[0].id == 'evt_001'
        assert collection.events[0].related_dimensions == ['stability', 'conservatism']


class TestLoadEventsAutoDetect:
    """自动识别文件格式测试"""

    def test_load_yaml(self, tmp_path):
        """测试加载 YAML"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text("events: []", encoding='utf-8')

        collection = load_events(str(yaml_file))
        assert isinstance(collection, EventCollection)

    def test_load_json(self, tmp_path):
        """测试加载 JSON"""
        json_file = tmp_path / "test.json"
        json_file.write_text('{"events": []}', encoding='utf-8')

        collection = load_events(str(json_file))
        assert isinstance(collection, EventCollection)

    def test_load_csv(self, tmp_path):
        """测试加载 CSV"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("id,date,department,event_type,description\n", encoding='utf-8')

        collection = load_events(str(csv_file))
        assert isinstance(collection, EventCollection)


class TestSaveEvents:
    """事件保存测试"""

    def test_save_to_yaml(self, tmp_path):
        """测试保存到 YAML"""
        events = [Event('evt_001', '2025-09-01', '心内', 'personnel_change', '测试')]
        collection = EventCollection(events=events)

        yaml_file = tmp_path / "output.yaml"
        save_events_to_yaml(collection, str(yaml_file))

        assert yaml_file.exists()

        # 验证内容
        with open(yaml_file, 'r', encoding='utf-8') as f:
            loaded = yaml.safe_load(f)
        assert len(loaded['events']) == 1

    def test_save_to_json(self, tmp_path):
        """测试保存到 JSON"""
        events = [Event('evt_001', '2025-09-01', '心内', 'personnel_change', '测试')]
        collection = EventCollection(events=events)

        json_file = tmp_path / "output.json"
        save_events_to_json(collection, str(json_file))

        assert json_file.exists()

        # 验证内容
        with open(json_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert len(loaded['events']) == 1


class TestGenerateEventsReport:
    """事件报告生成测试"""

    def test_generate_report(self):
        """测试生成事件报告"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '人员变动事件'),
            Event('evt_002', '2025-10-15', '心内', 'system_upgrade', '系统升级'),
        ]
        collection = EventCollection(events=events)

        report = generate_events_report(collection)

        assert '# 科室事件报告' in report
        assert '人员变动事件' in report
        assert '系统升级' in report
        assert '**总计事件数**' in report

    def test_generate_report_filtered_by_department(self):
        """测试按科室过滤生成报告"""
        events = [
            Event('evt_001', '2025-09-01', '心内', 'personnel_change', '心内事件'),
            Event('evt_002', '2025-10-15', '呼吸', 'system_upgrade', '呼吸事件'),
        ]
        collection = EventCollection(events=events)

        report = generate_events_report(collection, department='心内')

        assert '**科室**' in report
        assert '心内事件' in report
        assert '呼吸事件' not in report


class TestAnnotateEventsOnTimeline:
    """时间线标注测试"""

    def test_annotate_with_matplotlib(self):
        """测试在 matplotlib 图表上标注"""
        import matplotlib.pyplot as plt

        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 6))
        # Use daily frequency to ensure event dates are in range
        dates = pd.date_range('2025-09-01', periods=10, freq='D')
        values = np.random.randn(10) * 10 + 50
        ax.plot(dates, values)

        # 创建事件 - 使用在日期范围内的事件
        events = [
            Event('evt_001', '2025-09-05', '心内', 'personnel_change', '人员变动'),
            Event('evt_002', '2025-10-15', '呼吸', 'system_upgrade', '系统升级'),
        ]

        # 标注事件
        annotations = annotate_events_on_timeline(
            ax, events, dates, department='心内'
        )

        assert len(annotations) == 1  # 只有心内的事件

        plt.close(fig)


class TestEVENTTypesConstants:
    """事件类型常量测试"""

    def test_event_types_defined(self):
        """测试事件类型定义"""
        assert 'personnel_change' in EVENT_TYPES
        assert 'system_upgrade' in EVENT_TYPES
        assert 'inspection' in EVENT_TYPES
        assert EVENT_TYPES['personnel_change'] == '人员变动'

    def test_event_severity_defined(self):
        """测试严重程度定义"""
        assert 'info' in EVENT_SEVERITY
        assert 'major' in EVENT_SEVERITY
        assert EVENT_SEVERITY['major'] == '重大'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])