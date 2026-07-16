"""
企业级多Agent智能深度调研系统 - 全链路追踪 API 路由
Enterprise Multi-Agent Intelligent Deep Research System - Trace API Routes

本模块提供 Agent 调用链的全链路追踪查询 API：

- GET /api/tasks/{task_id}/trace         获取完整 TraceTree
- GET /api/tasks/{task_id}/trace/summary 获取 Trace 聚合摘要统计
- GET /api/trace/{trace_id}              获取单条 Trace 事件详情

设计亮点：
- 数据来源：TraceRecorder 内存缓存（快速路径）+ SQLite 数据库（持久化回退）
- TraceTree 聚合视图：展示所有步骤按时间线排列，含聚合统计
- 摘要统计：总事件数、总耗时、Token 消耗、费用、节点分布
- 单条事件：可查询任意 trace_id 对应的 TraceEntry 详情

前端使用场景：
- 调用链可视化（Gantt 图 / 时间线）
- 成本归因分析（按 Agent 统计费用分布）
- 调试审计（回溯 Agent 决策链路）
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import get_db
from backend.db.models import Task

logger = logging.getLogger(__name__)

# ============================================================================
# 路由初始化
# ============================================================================

router = APIRouter(tags=["全链路追踪"])


# ============================================================================
# Pydantic 响应模型
# ============================================================================


class TraceEntryInfo(BaseModel):
    """
    单条 Trace 条目的响应模型（精简版，用于 API 返回）。

    与 trace.models.TraceEntry 相比，此模型：
    - 隐藏了大型字段（如完整 prompt、完整 response）
    - 添加了人类可读的时间格式
    - 适用于前端列表展示
    """

    id: str = Field(..., description="事件唯一 ID")
    trace_id: str = Field(..., description="所属 Trace ID")
    task_id: str = Field(..., description="关联任务 ID")
    agent_name: str = Field(..., description="执行 Agent 名称")
    step_type: str = Field(..., description="步骤类型: llm_call/tool_call/agent_decision/agent_output/error")
    model_name: Optional[str] = Field(None, description="使用的模型名称")
    input_tokens: int = Field(default=0, description="输入 Token 数")
    output_tokens: int = Field(default=0, description="输出 Token 数")
    cost: float = Field(default=0.0, description="费用（美元）")
    duration_ms: int = Field(default=0, description="耗时（毫秒）")
    error_info: Optional[str] = Field(None, description="错误信息")
    created_at: str = Field(..., description="创建时间 (ISO 8601)")

    # 精简的输入/输出摘要（只展示前 200 字符）
    input_summary: Optional[str] = Field(None, description="输入数据摘要")
    output_summary: Optional[str] = Field(None, description="输出数据摘要")


class TraceTreeResponse(BaseModel):
    """
    TraceTree 的 API 响应模型。

    包含完整的事件列表和聚合统计。
    """

    trace_id: str = Field(..., description="Trace 唯一标识")
    task_id: int = Field(..., description="任务 ID")
    entries: List[TraceEntryInfo] = Field(default_factory=list, description="按时间排序的所有事件")

    # 聚合统计
    total_events: int = Field(default=0, description="总事件数")
    total_duration_ms: int = Field(default=0, description="总耗时（毫秒）")
    total_input_tokens: int = Field(default=0, description="总输入 Token")
    total_output_tokens: int = Field(default=0, description="总输出 Token")
    total_cost: float = Field(default=0.0, description="总费用（美元）")

    # 分类统计
    llm_calls_count: int = Field(default=0, description="LLM 调用次数")
    tool_calls_count: int = Field(default=0, description="工具调用次数")
    decisions_count: int = Field(default=0, description="Agent 决策次数")
    errors_count: int = Field(default=0, description="错误次数")

    # 节点分布统计
    node_breakdown: Dict[str, Any] = Field(default_factory=dict, description="按 Agent 节点统计 {agent_name: {cost, duration, events}}")


class TraceSummaryResponse(BaseModel):
    """
    Trace 摘要统计响应。

    相比 TraceTreeResponse，摘要只包含统计数据，不包含完整事件列表。
    适用于仪表盘概览和性能监控。
    """

    task_id: int = Field(..., description="任务 ID")
    trace_id: Optional[str] = Field(None, description="Trace ID")

    total_events: int = Field(default=0, description="总事件数")
    total_duration_ms: int = Field(default=0, description="总耗时（毫秒）")
    total_duration_seconds: float = Field(default=0.0, description="总耗时（秒）")
    total_input_tokens: int = Field(default=0, description="总输入 Token")
    total_output_tokens: int = Field(default=0, description="总输出 Token")
    total_cost: float = Field(default=0.0, description="总费用（美元）")

    # 分类计数
    llm_calls_count: int = Field(default=0, description="LLM 调用次数")
    tool_calls_count: int = Field(default=0, description="工具调用次数")
    decisions_count: int = Field(default=0, description="Agent 决策次数")
    errors_count: int = Field(default=0, description="错误次数")

    # 节点分布
    node_breakdown: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="按 Agent 节点统计: [{agent_name, events, cost, duration_ms}]",
    )

    # 模型使用分布
    model_usage: Dict[str, int] = Field(
        default_factory=dict,
        description="模型使用次数统计: {model_name: count}",
    )


class TraceEntryDetailResponse(BaseModel):
    """
    单条 Trace 事件详情响应。

    包含完整的输入/输出数据（用于调试和审计）。
    """

    id: str = Field(..., description="事件 ID")
    trace_id: str = Field(..., description="所属 Trace ID")
    task_id: str = Field(..., description="关联任务 ID")
    agent_name: str = Field(..., description="Agent 名称")
    step_type: str = Field(..., description="步骤类型")
    model_name: Optional[str] = Field(None, description="模型名称")
    input_data: Optional[Dict[str, Any]] = Field(None, description="完整输入数据")
    output_data: Optional[Dict[str, Any]] = Field(None, description="完整输出数据")
    input_tokens: int = Field(default=0, description="输入 Token")
    output_tokens: int = Field(default=0, description="输出 Token")
    cost: float = Field(default=0.0, description="费用（美元）")
    duration_ms: int = Field(default=0, description="耗时（毫秒）")
    error_info: Optional[str] = Field(None, description="错误信息")
    created_at: str = Field(..., description="创建时间 (ISO 8601)")


# ============================================================================
# GET /api/tasks/{task_id}/trace - 获取完整 TraceTree
# ============================================================================


@router.get(
    "/api/tasks/{task_id}/trace",
    response_model=TraceTreeResponse,
    summary="获取完整 TraceTree",
    description="获取指定任务的完整 Agent 调用链追踪树，包含所有事件和聚合统计。",
)
async def get_trace_tree(
    task_id: int,
    db: AsyncSession = Depends(get_db),
) -> TraceTreeResponse:
    """
    获取指定任务的完整 TraceTree。

    响应包含：
    - entries: 按时间排序的所有追踪事件列表
    - 聚合统计：总耗时、Token、费用
    - 分类统计：LLM 调用 / 工具调用 / 决策 / 错误
    - 节点分布：按 Agent 统计费用和耗时

    前端可基于此数据渲染：
    - 调用链时间线
    - Agent 费用饼图
    - Token 消耗趋势图
    """
    # ── 验证任务存在 ──
    from sqlalchemy import select as sa_select
    task_result = await db.execute(sa_select(Task).where(Task.id == task_id))
    task = task_result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 尝试通过 TraceRecorder 获取 ──
    try:
        from backend.trace.tracer import GlobalTracer
        if GlobalTracer.is_initialized():
            tracer = GlobalTracer.get_tracer()
            tree = await tracer.get_trace_tree(str(task_id))
            if tree is not None:
                return _build_trace_tree_response(task_id, tree)
    except Exception as e:
        logger.warning("TraceRecorder 查询失败，回退到数据库查询: %s", e)

    # ── 回退：直接从数据库查询 TraceLog 表 ──
    return await _query_trace_from_db(task_id, db)


@router.get(
    "/api/tasks/{task_id}/trace/summary",
    response_model=TraceSummaryResponse,
    summary="获取 Trace 摘要统计",
    description="获取指定任务的追踪摘要统计，包含 Token、费用、Agent 分布等聚合数据。",
)
async def get_trace_summary(
    task_id: int,
    db: AsyncSession = Depends(get_db),
) -> TraceSummaryResponse:
    """
    获取 Trace 摘要统计（不包含完整事件列表）。

    适用场景：
    - 仪表盘概览：显示任务的 Token 消耗和费用
    - 性能监控：识别耗时最长的 Agent
    - 成本分析：按 Agent 和模型查看费用分布
    """
    # ── 验证任务存在 ──
    from sqlalchemy import select as sa_select
    task_result = await db.execute(sa_select(Task).where(Task.id == task_id))
    task = task_result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 尝试通过 TraceRecorder 获取 ──
    try:
        from backend.trace.tracer import GlobalTracer
        if GlobalTracer.is_initialized():
            tracer = GlobalTracer.get_tracer()
            tree = await tracer.get_trace_tree(str(task_id))
            if tree is not None:
                return _build_trace_summary_response(task_id, tree)
    except Exception as e:
        logger.warning("TraceRecorder 查询失败，回退到数据库查询: %s", e)

    # ── 回退：直接从数据库查询 ──
    return await _query_trace_summary_from_db(task_id, db, task.trace_id)


@router.get(
    "/api/trace/{trace_id}",
    response_model=TraceEntryDetailResponse,
    summary="获取单条 Trace 事件详情",
    description="根据 trace_id 获取单条追踪事件的完整详情（含输入/输出数据）。",
)
async def get_trace_entry(
    trace_id: str,
) -> TraceEntryDetailResponse:
    """
    获取单条 Trace 事件详情。

    与 TraceTree 中的条目不同，此接口返回完整的 input_data 和 output_data，
    用于调试和审计场景。

    请求示例:
        GET /api/trace/a1b2c3d4-e5f6-7890-abcd-ef1234567890
    """
    # ── 尝试通过 TraceRecorder 获取 ──
    try:
        from backend.trace.tracer import GlobalTracer
        if GlobalTracer.is_initialized():
            tracer = GlobalTracer.get_tracer()
            entry = await tracer.get_trace_entry(trace_id)
            if entry is not None:
                return TraceEntryDetailResponse(
                    id=entry.id,
                    trace_id=entry.trace_id,
                    task_id=entry.task_id,
                    agent_name=entry.agent_name,
                    step_type=entry.step_type.value if hasattr(entry.step_type, 'value') else str(entry.step_type),
                    model_name=entry.model_name,
                    input_data=entry.input_data,
                    output_data=entry.output_data,
                    input_tokens=entry.input_tokens,
                    output_tokens=entry.output_tokens,
                    cost=entry.cost,
                    duration_ms=entry.duration_ms,
                    error_info=entry.error_info,
                    created_at=entry.created_at.isoformat() if entry.created_at else "",
                )
    except Exception as e:
        logger.warning("TraceRecorder 查询失败: %s", e)

    # ── 回退：直接从数据库查询 ──
    try:
        from sqlalchemy import text as sa_text
        from backend.db.database import get_session_factory
        import json as _json

        session_factory = get_session_factory()
        async with session_factory() as session:
            sql = """
                SELECT * FROM trace_logs
                WHERE trace_id = :trace_id
                LIMIT 1
            """
            result = await session.execute(sa_text(sql), {"trace_id": trace_id})
            row = result.fetchone()

            if row is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Trace 事件不存在: trace_id={trace_id}",
                )

            row_dict = dict(row._mapping) if hasattr(row, '_mapping') else dict(row)

            # 解析 JSON 字段
            input_data = row_dict.get("input_data")
            if isinstance(input_data, str):
                try:
                    input_data = _json.loads(input_data)
                except _json.JSONDecodeError:
                    pass

            output_data = row_dict.get("output_data")
            if isinstance(output_data, str):
                try:
                    output_data = _json.loads(output_data)
                except _json.JSONDecodeError:
                    pass

            return TraceEntryDetailResponse(
                id=str(row_dict.get("id", "")),
                trace_id=row_dict.get("trace_id", trace_id),
                task_id=str(row_dict.get("task_id", "")),
                agent_name=row_dict.get("agent_name", ""),
                step_type=row_dict.get("step_type", "unknown"),
                model_name=row_dict.get("model_name"),
                input_data=input_data,
                output_data=output_data,
                input_tokens=int(row_dict.get("input_tokens", 0)),
                output_tokens=int(row_dict.get("output_tokens", 0)),
                cost=float(row_dict.get("cost", 0.0)),
                duration_ms=int(row_dict.get("duration_ms", 0)),
                error_info=row_dict.get("error_info"),
                created_at=str(row_dict.get("created_at", "")),
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("数据库查询 Trace 事件失败: trace_id=%s, error=%s", trace_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"查询 Trace 事件失败: {str(e)}",
        )


# ============================================================================
# 辅助函数：构建响应模型
# ============================================================================


def _build_trace_tree_response(
    task_id: int,
    tree: Any,  # TraceTree from backend.trace.models
) -> TraceTreeResponse:
    """
    从 TraceTree 对象构建 API 响应模型。

    参数：
    - task_id: 任务 ID（int）
    - tree: backend.trace.models.TraceTree 实例

    Returns:
        TraceTreeResponse
    """
    entries_info: List[TraceEntryInfo] = []
    llm_count = tool_count = decision_count = error_count = 0
    node_stats: Dict[str, Dict[str, Any]] = {}

    for entry in tree.entries:
        step_type_str = entry.step_type.value if hasattr(entry.step_type, 'value') else str(entry.step_type)

        # 统计分类计数
        if step_type_str == "llm_call":
            llm_count += 1
        elif step_type_str == "tool_call":
            tool_count += 1
        elif step_type_str == "agent_decision":
            decision_count += 1
        elif step_type_str == "error":
            error_count += 1

        # 节点统计
        agent = entry.agent_name
        if agent not in node_stats:
            node_stats[agent] = {"cost": 0.0, "duration_ms": 0, "events": 0}
        node_stats[agent]["cost"] += entry.cost
        node_stats[agent]["duration_ms"] += entry.duration_ms
        node_stats[agent]["events"] += 1

        # 构建输入/输出摘要（截取前 200 字符）
        input_summary = _summarize_data(entry.input_data)
        output_summary = _summarize_data(entry.output_data)

        entries_info.append(TraceEntryInfo(
            id=entry.id,
            trace_id=entry.trace_id,
            task_id=entry.task_id,
            agent_name=entry.agent_name,
            step_type=step_type_str,
            model_name=entry.model_name,
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            cost=entry.cost,
            duration_ms=entry.duration_ms,
            error_info=entry.error_info,
            created_at=entry.created_at.isoformat() if entry.created_at else "",
            input_summary=input_summary,
            output_summary=output_summary,
        ))

    # 计算节点分布的格式化输出
    formatted_nodes: Dict[str, Any] = {}
    for agent, stats in sorted(node_stats.items()):
        formatted_nodes[agent] = {
            "events": stats["events"],
            "cost": round(stats["cost"], 8),
            "duration_ms": stats["duration_ms"],
            "duration_seconds": round(stats["duration_ms"] / 1000, 2),
        }

    return TraceTreeResponse(
        trace_id=tree.trace_id,
        task_id=task_id,
        entries=entries_info,
        total_events=len(tree.entries),
        total_duration_ms=tree.total_duration_ms,
        total_input_tokens=sum(e.input_tokens for e in tree.entries),
        total_output_tokens=sum(e.output_tokens for e in tree.entries),
        total_cost=tree.total_cost,
        llm_calls_count=llm_count,
        tool_calls_count=tool_count,
        decisions_count=decision_count,
        errors_count=error_count,
        node_breakdown=formatted_nodes,
    )


def _build_trace_summary_response(
    task_id: int,
    tree: Any,  # TraceTree from backend.trace.models
) -> TraceSummaryResponse:
    """
    从 TraceTree 对象构建摘要响应模型。

    参数：
    - task_id: 任务 ID（int）
    - tree: backend.trace.models.TraceTree 实例

    Returns:
        TraceSummaryResponse
    """
    llm_count = tool_count = decision_count = error_count = 0
    node_stats: Dict[str, Dict[str, Any]] = {}
    model_usage: Dict[str, int] = {}

    for entry in tree.entries:
        step_type_str = entry.step_type.value if hasattr(entry.step_type, 'value') else str(entry.step_type)

        # 分类计数
        if step_type_str == "llm_call":
            llm_count += 1
        elif step_type_str == "tool_call":
            tool_count += 1
        elif step_type_str == "agent_decision":
            decision_count += 1
        elif step_type_str == "error":
            error_count += 1

        # 节点统计
        agent = entry.agent_name
        if agent not in node_stats:
            node_stats[agent] = {"cost": 0.0, "duration_ms": 0, "events": 0}
        node_stats[agent]["cost"] += entry.cost
        node_stats[agent]["duration_ms"] += entry.duration_ms
        node_stats[agent]["events"] += 1

        # 模型使用统计
        if entry.model_name:
            model_usage[entry.model_name] = model_usage.get(entry.model_name, 0) + 1

    # 格式化节点分布
    node_breakdown = [
        {
            "agent_name": agent,
            "events": stats["events"],
            "cost": round(stats["cost"], 8),
            "duration_ms": stats["duration_ms"],
            "duration_seconds": round(stats["duration_ms"] / 1000, 2),
        }
        for agent, stats in sorted(node_stats.items(), key=lambda x: x[1]["cost"], reverse=True)
    ]

    total_input = sum(e.input_tokens for e in tree.entries)
    total_output = sum(e.output_tokens for e in tree.entries)

    return TraceSummaryResponse(
        task_id=task_id,
        trace_id=tree.trace_id,
        total_events=len(tree.entries),
        total_duration_ms=tree.total_duration_ms,
        total_duration_seconds=round(tree.total_duration_ms / 1000, 2),
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_cost=tree.total_cost,
        llm_calls_count=llm_count,
        tool_calls_count=tool_count,
        decisions_count=decision_count,
        errors_count=error_count,
        node_breakdown=node_breakdown,
        model_usage=model_usage,
    )


def _summarize_data(data: Any, max_length: int = 200) -> Optional[str]:
    """
    将 Trace 输入/输出数据转为摘要字符串。

    参数：
    - data: 输入/输出数据（dict、str 等）
    - max_length: 最大字符数

    Returns:
        Optional[str]: 摘要字符串
    """
    if data is None:
        return None

    import json as _json

    try:
        if isinstance(data, str):
            text = data
        elif isinstance(data, dict):
            # 尝试提取有意义的字段
            if "prompt" in data:
                text = str(data["prompt"])
            elif "response" in data:
                text = str(data["response"])
            elif "reasoning" in data:
                text = str(data["reasoning"])
            elif "error_message" in data:
                text = str(data["error_message"])
            elif "decision" in data:
                text = _json.dumps(data["decision"], ensure_ascii=False)
            else:
                text = _json.dumps(data, ensure_ascii=False)
        else:
            text = str(data)

        if len(text) > max_length:
            return text[:max_length] + "..."

        return text
    except Exception:
        return str(data)[:max_length] + "..." if len(str(data)) > max_length else str(data)


# ============================================================================
# 数据库回退查询函数
# ============================================================================


async def _query_trace_from_db(
    task_id: int,
    db: AsyncSession,
) -> TraceTreeResponse:
    """
    直接从数据库查询 TraceLog 表构建 TraceTree 响应。

    当 TraceRecorder 不可用或数据不在内存缓存中时使用此回退方案。
    """
    from sqlalchemy import text as sa_text
    import json as _json

    try:
        sql = """
            SELECT * FROM trace_logs
            WHERE task_id = :task_id
            ORDER BY created_at ASC
        """
        result = await db.execute(sa_text(sql), {"task_id": task_id})
        rows = result.fetchall()

        if not rows:
            return TraceTreeResponse(
                trace_id="unknown",
                task_id=task_id,
                entries=[],
                total_events=0,
            )

        entries_info: List[TraceEntryInfo] = []
        llm_count = tool_count = decision_count = error_count = 0
        node_stats: Dict[str, Dict[str, Any]] = {}
        total_cost = 0.0
        total_duration = 0
        total_input = 0
        total_output = 0
        trace_id = "unknown"

        for row in rows:
            row_dict = dict(row._mapping) if hasattr(row, '_mapping') else dict(row)

            trace_id = row_dict.get("trace_id", trace_id)
            step_type = row_dict.get("step_type", "unknown")
            agent_name = row_dict.get("agent_name", "unknown")
            cost = float(row_dict.get("cost", 0.0))
            duration = int(row_dict.get("duration_ms", 0))
            input_tok = int(row_dict.get("input_tokens", 0))
            output_tok = int(row_dict.get("output_tokens", 0))

            # 分类计数
            if step_type == "llm_call":
                llm_count += 1
            elif step_type == "tool_call":
                tool_count += 1
            elif step_type == "agent_decision":
                decision_count += 1
            elif step_type == "error":
                error_count += 1

            # 聚合统计
            total_cost += cost
            total_duration += duration
            total_input += input_tok
            total_output += output_tok

            # 节点统计
            if agent_name not in node_stats:
                node_stats[agent_name] = {"cost": 0.0, "duration_ms": 0, "events": 0}
            node_stats[agent_name]["cost"] += cost
            node_stats[agent_name]["duration_ms"] += duration
            node_stats[agent_name]["events"] += 1

            # 输入/输出摘要
            input_data = row_dict.get("input_data")
            if isinstance(input_data, str):
                try:
                    input_data = _json.loads(input_data)
                except _json.JSONDecodeError:
                    pass
            output_data = row_dict.get("output_data")
            if isinstance(output_data, str):
                try:
                    output_data = _json.loads(output_data)
                except _json.JSONDecodeError:
                    pass

            created_at = row_dict.get("created_at", "")
            if hasattr(created_at, "isoformat"):
                created_at = created_at.isoformat()
            created_at = str(created_at) if created_at else ""

            entries_info.append(TraceEntryInfo(
                id=str(row_dict.get("id", "")),
                trace_id=trace_id,
                task_id=str(task_id),
                agent_name=agent_name,
                step_type=step_type,
                model_name=row_dict.get("model_name"),
                input_tokens=input_tok,
                output_tokens=output_tok,
                cost=cost,
                duration_ms=duration,
                error_info=row_dict.get("error_info"),
                created_at=created_at,
                input_summary=_summarize_data(input_data),
                output_summary=_summarize_data(output_data),
            ))

        # 格式化节点分布
        formatted_nodes: Dict[str, Any] = {}
        for agent, stats in sorted(node_stats.items()):
            formatted_nodes[agent] = {
                "events": stats["events"],
                "cost": round(stats["cost"], 8),
                "duration_ms": stats["duration_ms"],
                "duration_seconds": round(stats["duration_ms"] / 1000, 2),
            }

        return TraceTreeResponse(
            trace_id=trace_id,
            task_id=task_id,
            entries=entries_info,
            total_events=len(rows),
            total_duration_ms=total_duration,
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            total_cost=round(total_cost, 8),
            llm_calls_count=llm_count,
            tool_calls_count=tool_count,
            decisions_count=decision_count,
            errors_count=error_count,
            node_breakdown=formatted_nodes,
        )

    except Exception as e:
        logger.error("数据库查询 Trace 失败: task_id=%d, error=%s", task_id, e)
        return TraceTreeResponse(
            trace_id="error",
            task_id=task_id,
            entries=[],
            total_events=0,
        )


async def _query_trace_summary_from_db(
    task_id: int,
    db: AsyncSession,
    trace_id: Optional[str] = None,
) -> TraceSummaryResponse:
    """
    直接从数据库查询构建 Trace 摘要响应。
    """
    from sqlalchemy import text as sa_text

    try:
        sql = """
            SELECT
                COUNT(*) as total_events,
                COALESCE(SUM(duration_ms), 0) as total_duration_ms,
                COALESCE(SUM(input_tokens), 0) as total_input_tokens,
                COALESCE(SUM(output_tokens), 0) as total_output_tokens,
                COALESCE(SUM(cost), 0) as total_cost
            FROM trace_logs
            WHERE task_id = :task_id
        """
        result = await db.execute(sa_text(sql), {"task_id": task_id})
        row = result.fetchone()

        if row is None:
            return TraceSummaryResponse(task_id=task_id, trace_id=trace_id)

        row_dict = dict(row._mapping) if hasattr(row, '_mapping') else dict(row)

        # 按步骤类型分组计数
        type_sql = """
            SELECT step_type, COUNT(*) as cnt
            FROM trace_logs
            WHERE task_id = :task_id
            GROUP BY step_type
        """
        type_result = await db.execute(sa_text(type_sql), {"task_id": task_id})
        type_counts = {row.step_type: row.cnt for row in type_result.fetchall()}

        # 按 Agent 节点统计
        node_sql = """
            SELECT
                agent_name,
                COUNT(*) as events,
                COALESCE(SUM(cost), 0) as cost,
                COALESCE(SUM(duration_ms), 0) as duration_ms
            FROM trace_logs
            WHERE task_id = :task_id
            GROUP BY agent_name
            ORDER BY cost DESC
        """
        node_result = await db.execute(sa_text(node_sql), {"task_id": task_id})
        node_breakdown = [
            {
                "agent_name": row.agent_name,
                "events": row.events,
                "cost": round(float(row.cost), 8),
                "duration_ms": int(row.duration_ms),
                "duration_seconds": round(int(row.duration_ms) / 1000, 2),
            }
            for row in node_result.fetchall()
        ]

        # 按模型统计
        model_sql = """
            SELECT model_name, COUNT(*) as cnt
            FROM trace_logs
            WHERE task_id = :task_id AND model_name IS NOT NULL AND model_name != ''
            GROUP BY model_name
        """
        model_result = await db.execute(sa_text(model_sql), {"task_id": task_id})
        model_usage = {row.model_name: row.cnt for row in model_result.fetchall()}

        total_events = int(row_dict.get("total_events", 0))
        total_duration_ms = int(row_dict.get("total_duration_ms", 0))

        return TraceSummaryResponse(
            task_id=task_id,
            trace_id=trace_id,
            total_events=total_events,
            total_duration_ms=total_duration_ms,
            total_duration_seconds=round(total_duration_ms / 1000, 2),
            total_input_tokens=int(row_dict.get("total_input_tokens", 0)),
            total_output_tokens=int(row_dict.get("total_output_tokens", 0)),
            total_cost=round(float(row_dict.get("total_cost", 0.0)), 8),
            llm_calls_count=type_counts.get("llm_call", 0),
            tool_calls_count=type_counts.get("tool_call", 0),
            decisions_count=type_counts.get("agent_decision", 0),
            errors_count=type_counts.get("error", 0),
            node_breakdown=node_breakdown,
            model_usage=model_usage,
        )

    except Exception as e:
        logger.error("数据库查询 Trace 摘要失败: task_id=%d, error=%s", task_id, e)
        return TraceSummaryResponse(task_id=task_id, trace_id=trace_id)
