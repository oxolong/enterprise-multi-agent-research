"""
企业级多Agent智能深度调研系统 - Agent 单元测试
Enterprise Multi-Agent Intelligent Deep Research System - Agent Tests
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import pytest
import asyncio
import uuid


# ==================== Planner Agent Tests ====================

class TestPlannerAgent:
    """Planner Agent 测试"""

    def test_plan_basic_topic(self):
        """测试基本主题规划"""
        from agent.planner import PlannerAgent

        planner = PlannerAgent()
        result = asyncio.run(planner.plan(
            topic="2026年中国新能源汽车市场竞争格局分析",
            depth=3
        ))

        assert "subtasks" in result
        assert len(result["subtasks"]) >= 2
        assert "execution_plan" in result
        assert all("title" in st for st in result["subtasks"])
        assert all("keywords" in st for st in result["subtasks"])

    def test_plan_different_depths(self):
        """测试不同深度的规划"""
        from agent.planner import PlannerAgent

        planner = PlannerAgent()

        # 深度1: 快速概览
        r1 = asyncio.run(planner.plan("测试主题", depth=1))
        assert len(r1["subtasks"]) <= 2

        # 深度5: 深度研究
        r5 = asyncio.run(planner.plan("测试主题", depth=5))
        assert len(r5["subtasks"]) >= 5

    def test_plan_custom_directions(self):
        """测试自定义调研方向"""
        from agent.planner import PlannerAgent

        planner = PlannerAgent()
        result = asyncio.run(planner.plan(
            topic="AI芯片市场",
            directions=["market", "technology"]
        ))

        assert len(result["subtasks"]) == 2
        assert result["dimensions_covered"] == ["market", "technology"]


# ==================== Researcher Agent Tests ====================

class TestResearcherAgent:
    """Researcher Agent 测试"""

    def test_researcher_initialization(self):
        """测试 Researcher 初始化"""
        from agent.researcher import ResearcherAgent

        agent = ResearcherAgent()
        assert agent.model_name == "deepseek-chat"

    def test_domain_rating(self):
        """测试域名权威评分"""
        from agent.researcher import ResearcherAgent

        agent = ResearcherAgent()

        # 官方域名
        assert agent._rate_domain("https://www.gov.cn/xxx") >= 80
        # 权威媒体
        assert agent._rate_domain("https://www.reuters.com/xxx") >= 70
        # 普通网站
        assert agent._rate_domain("https://www.example.com/xxx") >= 40

    def test_extract_domain(self):
        """测试域名提取"""
        from agent.researcher import ResearcherAgent

        agent = ResearcherAgent()
        assert agent._extract_domain("https://www.example.com/page") == "www.example.com"
        assert agent._extract_domain("https://github.com/repo") == "github.com"

    def test_deduplication(self):
        """测试搜索结果去重"""
        from agent.researcher import ResearcherAgent

        agent = ResearcherAgent()
        items = [
            {"id": "1", "content": "相同内容A"},
            {"id": "2", "content": "相同内容A"},  # 重复
            {"id": "3", "content": "不同内容B"},
        ]
        deduped = agent._deduplicate_items(items)
        assert len(deduped) == 2

    def test_pre_scoring(self):
        """测试来源预评分"""
        from agent.researcher import ResearcherAgent

        agent = ResearcherAgent()
        items = [{
            "id": "1",
            "content": "test",
            "sources": [{"authority_score": 90}]
        }]
        scored = agent._pre_score_items(items)
        assert scored[0]["credibility_pre_score"] == 90


# ==================== Analyst Agent Tests ====================

class TestAnalystAgent:
    """Analyst Agent 测试"""

    def test_empty_results(self):
        """测试空结果处理"""
        from agent.analyst import AnalystAgent

        analyst = AnalystAgent()
        result = asyncio.run(analyst.analyze("测试主题", {}))

        assert result["credibility_score"] == 0.0
        assert len(result["verified_facts"]) == 0
        assert result["needs_more_research"] is True

    def test_cross_validation_basic(self):
        """测试基本交叉验证"""
        from agent.analyst import AnalystAgent

        analyst = AnalystAgent()
        results = {
            "subtask_1": [
                {
                    "id": "1",
                    "subtask_id": "subtask_1",
                    "content": "市场增长率约为15%，这是很重要的发现。",
                    "sources": [
                        {"url": "https://source1.com", "authority_score": 90, "title": "Source 1"},
                        {"url": "https://source2.com", "authority_score": 85, "title": "Source 2"},
                    ],
                    "key_facts": ["市场增长率约为15%"],
                    "relevance_score": 0.9,
                }
            ]
        }

        result = asyncio.run(analyst.analyze("市场分析", results))

        assert "verified_facts" in result
        assert "credibility_score" in result
        assert "analysis_summary" in result

    def test_confidence_levels(self):
        """测试置信度等级判定"""
        from agent.analyst import AnalystAgent

        analyst = AnalystAgent()
        assert analyst._confidence_level(85) == "high"
        assert analyst._confidence_level(65) == "medium"
        assert analyst._confidence_level(45) == "low"

    def test_global_score_calculation(self):
        """测试全局可信度计算"""
        from agent.analyst import AnalystAgent

        analyst = AnalystAgent()
        facts = [
            {"credibility_score": 90},
            {"credibility_score": 80},
            {"credibility_score": 70},
        ]
        score = analyst._calculate_global_score(facts)
        assert 70 <= score <= 90

    def test_needs_more_research(self):
        """测试低可信度触发补充检索"""
        from agent.analyst import AnalystAgent

        analyst = AnalystAgent()
        results = {
            "subtask_1": [
                {
                    "id": "1",
                    "subtask_id": "subtask_1",
                    "content": "不确定的信息",
                    "sources": [
                        {"url": "https://unknown.com", "authority_score": 20, "title": "Unknown"},
                    ],
                    "key_facts": [],
                    "relevance_score": 0.3,
                }
            ]
        }

        result = asyncio.run(analyst.analyze("测试", results))
        # 只有单一低权威来源，可信度应该偏低
        assert result["needs_more_research"] is True or result["credibility_score"] < 60


# ==================== Writer Agent Tests ====================

class TestWriterAgent:
    """Writer Agent 测试"""

    def test_write_basic_report(self):
        """测试基本报告生成"""
        from agent.writer import WriterAgent

        writer = WriterAgent()
        result = asyncio.run(writer.write(
            topic="测试主题",
            verified_facts=[
                {
                    "claim": "市场规模约为100亿元",
                    "credibility_score": 85,
                    "confidence_level": "high",
                    "supporting_sources": ["https://source1.com"],
                }
            ],
            conflicts=[],
            credibility_score=85,
            sources=[
                {"url": "https://source1.com", "title": "权威来源", "source_type": "web"}
            ],
            subtask_count=1,
        ))

        assert "report_markdown" in result
        assert len(result["report_markdown"]) > 100
        assert "测试主题" in result["report_markdown"]
        assert "85" in result["report_markdown"]  # 可信度分数

    def test_report_with_revisions(self):
        """测试基于修订建议的改写"""
        from agent.writer import WriterAgent

        writer = WriterAgent()
        result = asyncio.run(writer.write(
            topic="测试",
            verified_facts=[],
            conflicts=[],
            credibility_score=50,
            sources=[],
            review_round=1,
            revision_suggestions=["补充调研背景说明", "添加数据来源引用"],
        ))

        assert "修订补充说明" in result["report_markdown"] or "修订说明" in result["report_markdown"]

    def test_citation_building(self):
        """测试引用构建"""
        from agent.writer import WriterAgent

        writer = WriterAgent()
        sources = [
            {"url": "https://a.com", "title": "来源A", "source_type": "web"},
            {"url": "https://b.com", "title": "来源B", "source_type": "web"},
        ]
        facts = [
            {
                "claim": "事实A",
                "credibility_score": 80,
                "supporting_sources": ["https://a.com"],
            }
        ]

        citations = writer._build_citations(sources, facts)
        assert len(citations) >= 1
        assert citations[0]["index"] == 1


# ==================== Reviewer Agent Tests ====================

class TestReviewerAgent:
    """Reviewer Agent 测试"""

    def test_review_basic(self):
        """测试基本审核"""
        from agent.reviewer import ReviewerAgent

        reviewer = ReviewerAgent()
        report = """# 测试报告

## 执行摘要
这是一份测试报告。

## 调研背景与方法
使用多Agent系统完成。

## 核心发现
市场规模约为100亿元 [1](https://source1.com)

## 来源清单
1. [来源1](https://source1.com)
"""
        facts = [
            {
                "claim": "市场规模约为100亿元",
                "credibility_score": 85,
                "supporting_sources": ["https://source1.com"],
            }
        ]

        result = asyncio.run(reviewer.review(report, facts))

        assert "overall_score" in result
        assert "completeness_score" in result
        assert "requires_revision" in result
        assert 0 <= result["overall_score"] <= 100

    def test_poor_report_detection(self):
        """测试审核能识别低质量报告"""
        from agent.reviewer import ReviewerAgent

        reviewer = ReviewerAgent()
        poor_report = "短报告，没有详细内容。"
        facts = []

        result = asyncio.run(reviewer.review(poor_report, facts))
        assert result["requires_revision"] is True

    def test_max_rounds_force_pass(self):
        """测试达到最大轮次强制通过"""
        from agent.reviewer import ReviewerAgent

        reviewer = ReviewerAgent()
        result = asyncio.run(reviewer.review(
            "不够好的报告", [], review_round=3, max_rounds=3
        ))
        assert result["requires_revision"] is False

    def test_review_dimensions(self):
        """测试5维度评分"""
        from agent.reviewer import ReviewerAgent

        reviewer = ReviewerAgent()
        report = "# Title\n\n## 执行摘要\nContent\n\n## 调研背景\nBg\n\n## 核心发现\nFindings [1](url)\n\n## 来源清单\nSources"

        result = asyncio.run(reviewer.review(report, []))

        scores = [
            result["completeness_score"],
            result["accuracy_score"],
            result["coherence_score"],
            result["citation_score"],
            result["depth_score"],
        ]
        for score in scores:
            assert 0 <= score <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
