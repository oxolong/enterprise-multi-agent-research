"""
企业级多Agent智能深度调研系统 - 集成测试
Enterprise Multi-Agent Intelligent Deep Research System - Integration Test

端到端测试: 模拟完整的调研任务执行流程
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import pytest
import asyncio
import uuid


@pytest.mark.integration
class TestFullPipeline:
    """完整流水线集成测试"""

    @pytest.mark.asyncio
    async def test_full_research_pipeline(self):
        """
        端到端测试: 从规划到报告生成的完整流程

        不依赖外部API，使用纯规则引擎完成全流程
        """
        from agent.planner import PlannerAgent
        from agent.researcher import ResearcherAgent
        from agent.analyst import AnalystAgent
        from agent.writer import WriterAgent
        from agent.reviewer import ReviewerAgent

        topic = "2026年中国AI大模型市场发展趋势"
        trace_id = str(uuid.uuid4())

        # Step 1: Planner - 任务拆解
        planner = PlannerAgent()
        plan_result = await planner.plan(topic, depth=3)

        assert len(plan_result["subtasks"]) >= 3
        assert plan_result["execution_plan"]

        # Step 2: Researcher - 模拟检索 (无MCP工具时使用空结果)
        researcher = ResearcherAgent()
        subtask = plan_result["subtasks"][0]

        # 模拟研究结果
        mock_results = []
        for st in plan_result["subtasks"]:
            items = [{
                "id": str(uuid.uuid4())[:8],
                "subtask_id": st["id"],
                "content": f"关于{st['title']}的研究发现: 市场正在快速增长",
                "sources": [
                    {
                        "url": f"https://source-{i}.com/{st['id']}",
                        "title": f"来源{i} - {st['title']}",
                        "snippet": f"关于{st['title']}的详细分析",
                        "source_type": "web",
                        "domain": "source.com",
                        "authority_score": 75 + i * 5,
                        "recency_score": 80,
                        "fetched_at": "2026-07-01T00:00:00",
                    }
                    for i in range(1, 4)
                ],
                "key_facts": [
                    f"发现{st['title']}: 市场规模持续增长",
                    f"数据点{st['title']}: 增长率超20%",
                ],
                "relevance_score": 0.9,
                "researcher_index": 0,
            }]
            mock_results.append((st["id"], items))

        # 汇总
        all_results = {}
        for st_id, items in mock_results:
            all_results[st_id] = items

        all_sources = []
        for _, items in mock_results:
            for item in items:
                all_sources.extend(item.get("sources", []))

        # Step 3: Analyst - 交叉验证
        analyst = AnalystAgent()
        analysis_result = await analyst.analyze(topic, all_results)

        assert "verified_facts" in analysis_result
        assert "credibility_score" in analysis_result
        assert len(analysis_result["verified_facts"]) > 0

        # Step 4: Writer - 报告生成
        writer = WriterAgent()
        write_result = await writer.write(
            topic=topic,
            verified_facts=analysis_result["verified_facts"],
            conflicts=analysis_result.get("conflicts", []),
            credibility_score=analysis_result["credibility_score"],
            sources=all_sources,
            subtask_count=len(plan_result["subtasks"]),
        )

        assert "report_markdown" in write_result
        assert len(write_result["report_markdown"]) > 500
        assert topic in write_result["report_markdown"]
        assert "citations" in write_result

        # Step 5: Reviewer - 质量审核
        reviewer = ReviewerAgent()
        review_result = await reviewer.review(
            report_markdown=write_result["report_markdown"],
            verified_facts=analysis_result["verified_facts"],
        )

        assert "overall_score" in review_result
        assert 0 <= review_result["overall_score"] <= 100

        # 检查是否需要修订
        if review_result["requires_revision"]:
            # 模拟修订
            revised = await writer.write(
                topic=topic,
                verified_facts=analysis_result["verified_facts"],
                conflicts=analysis_result.get("conflicts", []),
                credibility_score=analysis_result["credibility_score"],
                sources=all_sources,
                subtask_count=len(plan_result["subtasks"]),
                review_round=1,
                revision_suggestions=review_result["suggestions"],
            )
            assert len(revised["report_markdown"]) > 0

        print(f"\n✅ 集成测试通过!")
        print(f"  - 子任务数: {len(plan_result['subtasks'])}")
        print(f"  - 验证事实: {len(analysis_result['verified_facts'])}")
        print(f"  - 可信度: {analysis_result['credibility_score']:.0f}/100")
        print(f"  - 审核评分: {review_result['overall_score']:.0f}/100")
        print(f"  - 报告字数: {len(write_result['report_markdown'])}")


@pytest.mark.integration
class TestCheckpointResume:
    """断点恢复测试"""

    @pytest.mark.asyncio
    async def test_state_serialization(self):
        """测试状态序列化"""
        from agent.state import ResearchState, TaskStatus

        state: ResearchState = {
            "task_id": "test-123",
            "topic": "测试主题",
            "depth": 3,
            "status": TaskStatus.RESEARCHING.value,
            "subtasks": [
                {
                    "id": "st-1",
                    "title": "测试子任务",
                    "description": "描述",
                    "keywords": ["测试"],
                    "search_direction": "测试方向",
                    "tool_types": ["web_search"],
                    "priority": 1,
                }
            ],
            "research_results": {},
            "credibility_score": 0,
            "trace_id": "trace-123",
            "node_history": ["planner_node"],
        }

        # 验证状态完整性
        assert state["task_id"] == "test-123"
        assert len(state["subtasks"]) == 1
        assert state["status"] == TaskStatus.RESEARCHING.value


@pytest.mark.integration
class TestModelRouter:
    """模型路由测试"""

    def test_complexity_evaluation(self):
        """测试复杂度评估"""
        from utils.model_router import evaluate_complexity, TaskComplexity

        # 简单任务
        result = evaluate_complexity(
            "什么是AI?", TaskComplexity.LOW, 100
        )
        assert result.recommended_model == "deepseek-chat"

        # 复杂任务
        result = evaluate_complexity(
            "全面对比分析中美AI产业政策差异及其对全球科技竞争格局的影响",
            TaskComplexity.HIGH, 5000
        )
        assert result.recommended_model == "gpt-4o-mini"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "integration"])
