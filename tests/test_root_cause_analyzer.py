"""
根因分析模块单元测试
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from root_cause_analyzer import (
    analyze_mutation_context,
    infer_causes,
    generate_causation_report,
    analyze_department_root_cause,
    CauseCategory,
    Cause,
    CausationResult,
    _infer_personnel_change,
    _infer_system_change,
    _infer_assessment_pressure,
    _infer_seasonal_factor,
    _infer_policy_change,
    _infer_data_definition_change,
)


class TestAnalyzeMutationContext:
    """测试 analyze_mutation_context 函数"""

    def test_no_mutation(self):
        """无突变情况"""
        mutation_details = {
            'detected': False,
            'mutation_type': 'none',
            'severity': 'none',
            'affected_dimensions': [],
            'changes': {},
        }

        result = analyze_mutation_context('心内科', mutation_details)

        assert result['department'] == '心内科'
        assert result['analysis_available'] is False

    def test_with_mutation(self):
        """有突变情况"""
        mutation_details = {
            'detected': True,
            'mutation_type': 'sudden',
            'severity': 'moderate',
            'affected_dimensions': ['conservatism', 'stability'],
            'changes': {
                'conservatism': {'current': 75, 'baseline': 55, 'change': 20, 'change_ratio': 0.36},
                'stability': {'current': 80, 'baseline': 65, 'change': 15, 'change_ratio': 0.23},
            },
        }

        result = analyze_mutation_context('心内科', mutation_details)

        assert result['analysis_available'] is True
        assert result['mutation_pattern'] == 'upward_shift'
        assert 'change_vectors' in result
        assert result['change_direction']['positive_count'] == 2


class TestInferCauses:
    """测试 infer_causes 函数"""

    def test_personnel_change_inference(self):
        """推断人员变动"""
        change_vectors = {
            'stability': {'current': 75, 'baseline': 60, 'change': 15},
            'conservatism': {'current': 70, 'baseline': 55, 'change': 15},
            'volatility': {'current': 35, 'baseline': 45, 'change': -10},
        }

        cause = _infer_personnel_change(change_vectors, 'upward_shift')

        assert cause is not None
        assert cause.category == CauseCategory.PERSONNEL_CHANGE
        assert cause.confidence > 0.3
        assert len(cause.evidence) >= 2

    def test_system_change_inference(self):
        """推断系统更换"""
        change_vectors = {
            'volatility': {'current': 65, 'baseline': 45, 'change': 20},
            'stability': {'current': 50, 'baseline': 65, 'change': -15},
        }

        cause = _infer_system_change(change_vectors)

        assert cause is not None
        assert cause.category == CauseCategory.SYSTEM_CHANGE
        assert cause.confidence > 0.3
        assert '波动度' in cause.evidence[0]

    def test_assessment_pressure_inference(self):
        """推断考核压力"""
        change_vectors = {
            'anomaly_avoidance': {'current': 80, 'baseline': 60, 'change': 20},
            'stability': {'current': 75, 'baseline': 65, 'change': 10},
            'conservatism': {'current': 68, 'baseline': 58, 'change': 10},
        }

        cause = _infer_assessment_pressure(change_vectors)

        assert cause is not None
        assert cause.category == CauseCategory.ASSESSMENT_PRESSURE
        assert cause.confidence > 0.3

    def test_seasonal_factor_inference(self):
        """推断季节性因素"""
        change_vectors = {
            'aggression': {'current': 75, 'baseline': 55, 'change': 20},
            'volatility': {'current': 55, 'baseline': 45, 'change': 10},
        }
        context = {'severity': 'minor'}

        cause = _infer_seasonal_factor(change_vectors, context)

        assert cause is not None
        assert cause.category == CauseCategory.SEASONAL_FACTOR

    def test_policy_change_inference(self):
        """推断政策变化"""
        change_vectors = {
            'conservatism': {'current': 75, 'baseline': 55, 'change': 20},
            'aggression': {'current': 72, 'baseline': 52, 'change': 20},
            'stability': {'current': 78, 'baseline': 58, 'change': 20},
            'volatility': {'current': 45, 'baseline': 55, 'change': -10},
        }
        context = {
            'affected_dimensions': ['conservatism', 'aggression', 'stability'],
            'mutation_pattern': 'upward_shift',
            'change_direction': {'avg_change_magnitude': 17.5},
        }

        cause = _infer_policy_change(change_vectors, context)

        assert cause is not None
        assert cause.category == CauseCategory.POLICY_CHANGE

    def test_data_definition_change_inference(self):
        """推断数据口径变化"""
        change_vectors = {
            'volatility': {'current': 58, 'baseline': 48, 'change': 10},
            'anomaly_avoidance': {'current': 70, 'baseline': 58, 'change': 12},
            'conservatism': {'current': 68, 'baseline': 58, 'change': 10},
        }

        cause = _infer_data_definition_change(change_vectors)

        assert cause is not None
        assert cause.category == CauseCategory.DATA_DEFINITION_CHANGE

    def test_no_significant_changes(self):
        """无显著变化时不应推断原因"""
        change_vectors = {
            'conservatism': {'current': 52, 'baseline': 50, 'change': 2},
            'aggression': {'current': 48, 'baseline': 50, 'change': -2},
        }

        causes = infer_causes({
            'analysis_available': True,
            'change_vectors': change_vectors,
            'mutation_pattern': 'mixed',
            'affected_dimensions': [],
        })

        # 小幅变化不应触发高置信度推断
        high_confidence_causes = [c for c in causes if c.confidence >= 0.3]
        assert len(high_confidence_causes) == 0


class TestGenerateCausationReport:
    """测试 generate_causation_report 函数"""

    def test_report_no_mutation(self):
        """无突变时报告"""
        result = CausationResult(
            department='心内科',
            mutation_summary='未检测到人格突变。',
            inferred_causes=[],
            primary_cause=None,
            context_details={},
        )

        report = generate_causation_report(result)

        assert '心内科' in report
        assert '突变概述' in report
        assert '无需进行根因分析' in report

    def test_report_with_causes(self):
        """有原因时报告"""
        cause = Cause(
            category=CauseCategory.PERSONNEL_CHANGE,
            confidence=0.65,
            description='推测发生了人员变动。',
            evidence=['稳定性↑', '保守度↑'],
            recommendation='建议确认人员变动情况。',
        )

        result = CausationResult(
            department='呼吸科',
            mutation_summary='该科室处于中度级突发型突变状态。',
            inferred_causes=[cause],
            primary_cause=cause,
            context_details={'detected': True},
        )

        report = generate_causation_report(result)

        assert '呼吸科' in report
        assert '根因推断' in report
        assert '人员变动' in report
        assert '置信度' in report
        assert '建议措施' in report


class TestAnalyzeDepartmentRootCause:
    """测试 analyze_department_root_cause 函数"""

    def test_full_analysis(self):
        """完整根因分析流程"""
        mutation_details = {
            'detected': True,
            'mutation_type': 'sudden',
            'severity': 'moderate',
            'affected_dimensions': ['conservatism', 'stability', 'volatility'],
            'changes': {
                'conservatism': {'current': 75, 'baseline': 55, 'change': 20, 'change_ratio': 0.36},
                'stability': {'current': 80, 'baseline': 60, 'change': 20, 'change_ratio': 0.33},
                'volatility': {'current': 35, 'baseline': 50, 'change': -15, 'change_ratio': 0.30},
            },
        }

        result = analyze_department_root_cause('心内科', mutation_details)

        assert result.department == '心内科'
        assert len(result.inferred_causes) > 0
        assert result.primary_cause is not None
        assert '突变摘要' in result.mutation_summary or '突变' in result.mutation_summary

    def test_no_mutation_returns_empty_causes(self):
        """无突变时返回空原因列表"""
        mutation_details = {
            'detected': False,
            'mutation_type': 'none',
            'severity': 'none',
            'affected_dimensions': [],
            'changes': {},
        }

        result = analyze_department_root_cause('急诊科', mutation_details)

        assert result.primary_cause is None


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_changes(self):
        """空变化字典"""
        result = analyze_mutation_context('测试科', {
            'detected': True,
            'changes': {},
        })
        assert result['analysis_available'] is False

    def test_none_change_vectors(self):
        """变化向量为None"""
        causes = infer_causes({
            'analysis_available': True,
            'change_vectors': None,
        })
        assert len(causes) == 0

    def test_invalid_mutation_type(self):
        """无效突变类型"""
        cause = _infer_personnel_change(
            {'stability': {'change': 20}},
            'unknown_pattern'
        )
        # 应该不返回None（因为有足够的证据）
        # 或返回None（置信度不足）
        assert cause is None or isinstance(cause, Cause)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
