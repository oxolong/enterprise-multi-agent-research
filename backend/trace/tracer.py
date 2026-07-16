"""
backend/trace/tracer.py

全链路决策级 Trace 记录器（TraceRecorder）。

架构设计说明：
================

1. 双存储策略（Write-Through Cache Pattern）：
   - SQLite 持久化存储：所有 Trace 记录异步写入 TraceLog 表，支持历史查询和审计。
   - 内存双端队列：为每个 task 维护最近 1000 条记录的环形缓冲区，支持高频写入场景
     下的快速聚合查询（如构建 TraceTree），避免每次查询都扫描数据库。

2. 费用自动计算策略：
   - 内置主流 LLM 定价表（美元/百万 Token），按模型名称自动匹配。
   - 如果调用方显式传入了 cost 参数，则使用显式值（覆盖自动计算）。
   - 定价表支持通配符前缀匹配（如 "gpt-4o" 匹配所有 gpt-4o 变体）。
   - 未匹配到的模型默认使用 $1.00/$4.00 的保守估计。

3. 异步写入与线程安全：
   - 所有公开方法均为 async，使用 aiosqlite 兼容的异步数据库会话。
   - 内存队列使用 asyncio.Lock 保护，防止并发写入竞争。
   - 数据库会话由调用方通过 session_factory 管理生命周期，TraceRecorder
     只负责创建 session 和执行写入，不管理 commit/rollback（由调用方控制）。

4. 耗时自动计算：
   - 每个 record_* 方法接受可选的 start_time: datetime 参数。
   - 如果提供 start_time，duration_ms 会被自动计算为 (now - start_time) 的毫秒差。
   - 如果同时提供 duration_ms 参数，则优先使用显式值。

5. 全局单例模式：
   - GlobalTracer 提供模块级单例访问，确保整个应用中只有一个 TraceRecorder 实例。
   - 首次调用 GlobalTracer.get_tracer(session_factory) 时初始化，后续调用返回同一实例。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from uuid import uuid4

try:
    from sqlalchemy import text as sa_text
except ImportError:
    # SQLAlchemy 未安装时提供占位符，允许模块在开发环境中被导入
    # 实际运行时（生产环境）SQLAlchemy 必须已安装
    sa_text = None  # type: ignore[assignment]

from backend.trace.models import (
    TraceEntry,
    TraceStepType,
    TraceTree,
)

# ---------------------------------------------------------------------------
# LLM 定价表（美元 / 百万 Token）
# ---------------------------------------------------------------------------
# 数据来源：各厂商官方定价页面（截至 2026-07）。
# 价格格式：(input_price_per_1M_tokens, output_price_per_1M_tokens)
# 匹配策略：按模型名称前缀匹配（从长到短），未匹配使用默认值。
# ---------------------------------------------------------------------------

_LLM_PRICING: Dict[str, Tuple[float, float]] = {
    # === OpenAI 系列 ===
    # GPT-4o 系列：$2.50 输入 / $10.00 输出
    "gpt-4o": (2.50, 10.00),
    # GPT-4o-mini 系列：$0.15 输入 / $0.60 输出
    "gpt-4o-mini": (0.15, 0.60),
    # GPT-4.1 系列：$2.00 输入 / $8.00 输出
    "gpt-4.1": (2.00, 8.00),
    # GPT-4.1-mini 系列：$0.40 输入 / $1.60 输出
    "gpt-4.1-mini": (0.40, 1.60),
    # GPT-4.1-nano 系列：$0.10 输入 / $0.40 输出
    "gpt-4.1-nano": (0.10, 0.40),
    # o3 系列：$10.00 输入 / $40.00 输出
    "o3": (10.00, 40.00),
    # o4-mini 系列：$1.10 输入 / $4.40 输出
    "o4-mini": (1.10, 4.40),
    # GPT-4-Turbo 系列：$10.00 输入 / $30.00 输出
    "gpt-4-turbo": (10.00, 30.00),
    # GPT-4 系列：$30.00 输入 / $60.00 输出
    "gpt-4": (30.00, 60.00),
    # GPT-3.5-Turbo 系列：$0.50 输入 / $1.50 输出
    "gpt-3.5-turbo": (0.50, 1.50),

    # === Anthropic 系列 ===
    # Claude 3.5 Sonnet：$3.00 输入 / $15.00 输出
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3.5-sonnet": (3.00, 15.00),
    # Claude 3.5 Haiku：$0.80 输入 / $4.00 输出
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3.5-haiku": (0.80, 4.00),
    # Claude 3 Opus：$15.00 输入 / $75.00 输出
    "claude-3-opus": (15.00, 75.00),
    "claude-3.0-opus": (15.00, 75.00),
    # Claude 3 Sonnet：$3.00 输入 / $15.00 输出
    "claude-3-sonnet": (3.00, 15.00),
    "claude-3.0-sonnet": (3.00, 15.00),
    # Claude 3 Haiku：$0.25 输入 / $1.25 输出
    "claude-3-haiku": (0.25, 1.25),
    "claude-3.0-haiku": (0.25, 1.25),
    # Claude Opus 4：$15.00 输入 / $75.00 输出
    "claude-opus-4": (15.00, 75.00),
    # Claude Sonnet 4：$3.00 输入 / $15.00 输出
    "claude-sonnet-4": (3.00, 15.00),
    # Claude 系列通用回退
    "claude": (3.00, 15.00),

    # === DeepSeek 系列 ===
    # DeepSeek-V3：$0.27 输入 / $1.10 输出
    "deepseek-v3": (0.27, 1.10),
    # DeepSeek-R1：$0.55 输入 / $2.19 输出
    "deepseek-r1": (0.55, 2.19),
    # DeepSeek-Chat：$0.14 输入 / $0.28 输出
    "deepseek-chat": (0.14, 0.28),
    # DeepSeek 系列通用回退
    "deepseek": (0.27, 1.10),

    # === Google 系列 ===
    # Gemini 2.5 Pro：$1.25 输入 / $10.00 输出（≤200K tokens）
    "gemini-2.5-pro": (1.25, 10.00),
    # Gemini 2.5 Flash：$0.15 输入 / $0.60 输出
    "gemini-2.5-flash": (0.15, 0.60),
    # Gemini 2.0 Flash：$0.10 输入 / $0.40 输出
    "gemini-2.0-flash": (0.10, 0.40),
    # Gemini 系列通用回退
    "gemini": (0.50, 2.00),
}

# 默认定价（未匹配模型时使用）：输入 $1.00/1M, 输出 $4.00/1M
_DEFAULT_PRICING: Tuple[float, float] = (1.00, 4.00)

# 每个 task 在内存中最多缓存的 TraceEntry 数量
_MAX_IN_MEMORY_ENTRIES_PER_TASK: int = 1000


def _calculate_llm_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """
    根据模型名称和 Token 数量自动计算 LLM 调用费用。

    匹配策略：
    1. 精确匹配：model_name 完全等于字典中的 key。
    2. 前缀匹配：model_name 以字典中的 key 开头（如 "gpt-4o-2024-08-06"
       会匹配到 "gpt-4o" 的定价）。
       优先匹配更长的 key（从长到短排序）。
    3. 未匹配：使用默认定价 _DEFAULT_PRICING。

    参数：
    - model_name: LLM 模型名称（如 "gpt-4o-mini", "claude-3-5-sonnet-20241022"）
    - input_tokens: 输入 Token 数
    - output_tokens: 输出 Token 数

    返回：
    - 费用（美元），精确到小数点后 8 位
    """
    if not model_name:
        return 0.0

    model_lower = model_name.lower().strip()

    # 按 key 长度降序排列，确保更精确的前缀先匹配
    sorted_keys = sorted(_LLM_PRICING.keys(), key=len, reverse=True)

    for key in sorted_keys:
        if model_lower == key or model_lower.startswith(key):
            input_price, output_price = _LLM_PRICING[key]
            input_cost = (input_tokens / 1_000_000.0) * input_price
            output_cost = (output_tokens / 1_000_000.0) * output_price
            return round(input_cost + output_cost, 8)

    # 未匹配的模型使用默认定价
    input_price, output_price = _DEFAULT_PRICING
    input_cost = (input_tokens / 1_000_000.0) * input_price
    output_cost = (output_tokens / 1_000_000.0) * output_price
    return round(input_cost + output_cost, 8)


# ============================================================================
# TraceRecorder - 核心 Trace 记录器
# ============================================================================

class TraceRecorder:
    """
    全链路决策级 Trace 记录器。

    职责：
    - 生成和管理 Trace ID
    - 记录各类 Agent 步骤（LLM 调用、工具调用、决策、输出、错误）
    - 双写策略：写入数据库 + 内存缓存
    - 提供聚合查询（TraceTree 构建）

    使用示例：
    ```
    # 初始化（需要传入异步数据库会话工厂）
    tracer = TraceRecorder(db_session_factory=async_session)

    # 开始一次 Trace
    trace_id = await tracer.start_trace(task_id="task-123")

    # 记录 LLM 调用
    await tracer.record_llm_call(
        trace_id=trace_id,
        task_id="task-123",
        agent_name="ResearchAgent",
        model_name="gpt-4o-mini",
        input_prompt="请调研量子计算的最新进展",
        output_text="量子计算在2026年取得了以下进展...",
        input_tokens=150,
        output_tokens=400,
    )

    # 获取完整调用树
    tree = await tracer.get_trace_tree(task_id="task-123")
    print(f"总费用: ${tree.total_cost:.6f}")
    ```
    """

    def __init__(self, db_session_factory: Callable):
        """
        初始化 TraceRecorder。

        参数：
        - db_session_factory: 异步数据库会话工厂（async callable），
          如 async_sessionmaker 实例或等价的可调用对象。
          调用 `db_session_factory()` 应返回一个异步上下文管理器（AsyncSession）。

        说明：
        - db_session_factory 通常来自 SQLAlchemy 的 async_sessionmaker。
        - TraceRecorder 不负责管理数据库连接池，由调用方确保工厂可用。
        """
        self._db_session_factory = db_session_factory

        # 内存缓存：task_id -> deque of TraceEntry（环形缓冲区）
        self._in_memory_cache: Dict[str, Deque[TraceEntry]] = defaultdict(
            lambda: deque(maxlen=_MAX_IN_MEMORY_ENTRIES_PER_TASK)
        )
        # 异步锁，保护内存缓存的并发写入
        self._cache_lock: asyncio.Lock = asyncio.Lock()

        # 记录已创建的 trace_id -> task_id 映射（用于验证）
        self._trace_map: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    async def _write_to_db(self, entry: TraceEntry) -> None:
        """
        将 TraceEntry 写入数据库 TraceLog 表。

        使用注入的 db_session_factory 创建新的异步会话，
        执行 INSERT 操作后立即 commit，然后关闭会话。

        注意：
        - 每次写入创建一个独立的短生命周期 session，
          避免长事务锁表，提高并发性能。
        - 如果数据库写入失败，错误会被记录到日志但不阻塞主流程。
          Trace 系统设计为"尽力记录"（Best-Effort），
          不允许 Trace 记录失败影响 Agent 推理主流程。
        """
        if sa_text is None:
            # SQLAlchemy 未安装，跳过数据库写入（仅保留内存缓存）
            import logging as _logging
            _logger = _logging.getLogger(__name__)
            _logger.debug(
                f"[TraceRecorder] SQLAlchemy 未安装，跳过数据库写入 "
                f"(entry_id={entry.id})"
            )
            return

        try:
            async with self._db_session_factory() as session:
                # 将 TraceEntry 转为字典格式写入数据库
                # 注意：此处假设 TraceLog 表已在 db/models.py 中定义，
                # 并且有对应的 ORM 模型 TraceLogModel
                # 实际使用时需要根据项目 ORM 模型调整
                entry_dict = entry.to_dict()

                # 执行原始 SQL INSERT（避免 ORM 模型导入的循环依赖）
                # 使用参数化查询防止 SQL 注入
                sql = """
                    INSERT INTO trace_log (
                        id, trace_id, task_id, agent_name, step_type,
                        input_data, output_data, model_name,
                        input_tokens, output_tokens, cost,
                        duration_ms, error_info, created_at
                    ) VALUES (
                        :id, :trace_id, :task_id, :agent_name, :step_type,
                        :input_data, :output_data, :model_name,
                        :input_tokens, :output_tokens, :cost,
                        :duration_ms, :error_info, :created_at
                    )
                """
                await session.execute(
                    sa_text(sql),
                    {
                        "id": entry.id,
                        "trace_id": entry.trace_id,
                        "task_id": entry.task_id,
                        "agent_name": entry.agent_name,
                        "step_type": entry.step_type.value if isinstance(entry.step_type, TraceStepType) else entry.step_type,
                        "input_data": json.dumps(entry.input_data, ensure_ascii=False),
                        "output_data": json.dumps(entry.output_data, ensure_ascii=False),
                        "model_name": entry.model_name,
                        "input_tokens": entry.input_tokens,
                        "output_tokens": entry.output_tokens,
                        "cost": entry.cost,
                        "duration_ms": entry.duration_ms,
                        "error_info": entry.error_info,
                        "created_at": entry.created_at.isoformat(),
                    },
                )
                await session.commit()
        except Exception as e:
            # 数据库写入失败不阻塞主流程，仅记录日志
            import logging
            logger = logging.getLogger(__name__)
            logger.error(
                f"[TraceRecorder] 数据库写入失败 (entry_id={entry.id}, "
                f"trace_id={entry.trace_id}): {e}",
                exc_info=True,
            )

    async def _write_to_memory(self, entry: TraceEntry) -> None:
        """
        将 TraceEntry 写入内存缓存。

        使用 asyncio.Lock 保护，确保并发安全。
        """
        async with self._cache_lock:
            self._in_memory_cache[entry.task_id].append(entry)

    async def _persist_entry(self, entry: TraceEntry) -> None:
        """
        双写策略：同时写入数据库和内存缓存。

        两个写入操作独立执行，一个失败不影响另一个。
        这是"尽力记录"策略的具体体现。
        """
        # 内存写入（低延迟，先执行）
        await self._write_to_memory(entry)

        # 数据库写入（可能较慢，作为后台任务执行）
        # 使用 asyncio.create_task 避免阻塞调用方
        asyncio.create_task(self._write_to_db(entry))

    def _calc_duration_ms(
        self,
        start_time: Optional[datetime],
        explicit_duration_ms: Optional[int],
    ) -> int:
        """
        计算步骤耗时。

        优先级：
        1. 如果提供了 explicit_duration_ms（非 None 且 >= 0），使用显式值。
        2. 如果提供了 start_time，计算 (now_utc - start_time) 的毫秒差。
        3. 两者都未提供，返回 0。

        参数：
        - start_time: 步骤开始的 UTC 时间
        - explicit_duration_ms: 调用方显式传入的耗时（毫秒）

        返回：
        - 耗时（毫秒）
        """
        if explicit_duration_ms is not None and explicit_duration_ms >= 0:
            return explicit_duration_ms

        if start_time is not None:
            now = datetime.now(timezone.utc)
            delta = now - start_time
            return max(0, int(delta.total_seconds() * 1000))

        return 0

    # ------------------------------------------------------------------
    # 公开 API：Trace 生命周期管理
    # ------------------------------------------------------------------

    async def start_trace(self, task_id: str) -> str:
        """
        开始一次新的 Trace，生成唯一的 trace_id。

        会创建一条初始 TraceEntry（step_type=AGENT_DECISION, decision_type="trace_start"），
        作为 Trace 的起始锚点。

        参数：
        - task_id: 业务任务 ID（通常是用户请求的唯一标识）

        返回：
        - trace_id: 新生成的 Trace 全局唯一标识（UUID 格式）

        使用说明：
        - 在用户请求进入系统时调用，为整个处理流程创建一个 Trace。
        - 返回的 trace_id 需要传递给后续所有 record_* 方法。
        - 一个 task_id 可以对应多个 trace_id（如任务重试），
          但推荐一个 task_id 只有一个活跃的 trace_id。
        """
        trace_id = str(uuid4())

        # 记录 trace_id -> task_id 映射
        self._trace_map[trace_id] = task_id

        # 创建起始锚点 Entry
        start_entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name="System",
            step_type=TraceStepType.AGENT_DECISION,
            input_data={"action": "trace_start", "task_id": task_id},
            output_data={"trace_id": trace_id, "status": "started"},
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(start_entry)

        return trace_id

    # ------------------------------------------------------------------
    # 公开 API：记录各类步骤
    # ------------------------------------------------------------------

    async def record_llm_call(
        self,
        trace_id: str,
        task_id: str,
        agent_name: str,
        model_name: str,
        input_prompt: str,
        output_text: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: Optional[float] = None,
        duration_ms: Optional[int] = None,
        start_time: Optional[datetime] = None,
    ) -> TraceEntry:
        """
        记录一次 LLM 调用步骤。

        LLM 调用是 Agent 系统中最关键的操作，记录了完整的 prompt 和 response，
        用于后续的调试、审计和成本分析。

        费用计算：
        - 如果 cost 显式传入（非 None），使用传入值。
        - 否则根据 model_name 和 token 数自动计算。

        参数：
        - trace_id: Trace 标识
        - task_id: 任务 ID
        - agent_name: 调用 LLM 的 Agent 名称
        - model_name: 使用的 LLM 模型名称（如 "gpt-4o-mini"）
        - input_prompt: 完整的输入 Prompt（含 system + user + context）
        - output_text: LLM 返回的完整输出文本
        - input_tokens: 输入 Token 数
        - output_tokens: 输出 Token 数
        - cost: 费用（美元），None 则自动计算
        - duration_ms: 耗时（毫秒），None 则根据 start_time 计算
        - start_time: 调用开始的 UTC 时间

        返回：
        - 创建的 TraceEntry 实例
        """
        # 计算耗时
        actual_duration_ms = self._calc_duration_ms(start_time, duration_ms)

        # 计算费用
        actual_cost: float
        if cost is not None:
            actual_cost = round(cost, 8)
        else:
            actual_cost = _calculate_llm_cost(
                model_name=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name=agent_name,
            step_type=TraceStepType.LLM_CALL,
            input_data={
                "prompt": input_prompt,
                "model": model_name,
            },
            output_data={
                "response": output_text,
                "finish_reason": "stop",  # 可由调用方在 output_data 中覆盖
            },
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=actual_cost,
            duration_ms=actual_duration_ms,
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(entry)

        return entry

    async def record_tool_call(
        self,
        trace_id: str,
        task_id: str,
        agent_name: str,
        tool_name: str,
        input_params: Dict[str, Any],
        output_result: Any,
        duration_ms: Optional[int] = None,
        start_time: Optional[datetime] = None,
        error: Optional[str] = None,
    ) -> TraceEntry:
        """
        记录一次 MCP 工具调用步骤。

        工具调用是 Agent 与外部世界交互的桥梁，记录了完整的工具调用参数和返回结果，
        对于调试工具链问题和评估工具选择策略至关重要。

        参数：
        - trace_id: Trace 标识
        - task_id: 任务 ID
        - agent_name: 调用工具的 Agent 名称
        - tool_name: MCP 工具名称（如 "web_search", "web_scraper"）
        - input_params: 工具调用参数（dict 格式）
        - output_result: 工具返回结果（可以是 dict、list、str 等任意可序列化类型）
        - duration_ms: 耗时（毫秒），None 则根据 start_time 计算
        - start_time: 调用开始的 UTC 时间
        - error: 错误信息（工具调用失败时提供）

        返回：
        - 创建的 TraceEntry 实例
        """
        actual_duration_ms = self._calc_duration_ms(start_time, duration_ms)

        # 特殊处理：如果 output_result 是 Pydantic BaseModel，转为 dict
        try:
            from pydantic import BaseModel as _BaseModel
            if isinstance(output_result, _BaseModel):
                output_result = output_result.model_dump(mode="json")
        except ImportError:
            pass

        entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name=agent_name,
            step_type=TraceStepType.TOOL_CALL,
            input_data={
                "tool_name": tool_name,
                "params": input_params,
            },
            output_data={
                "result": output_result,
                "success": error is None,
            },
            duration_ms=actual_duration_ms,
            error_info=error,
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(entry)

        return entry

    async def record_agent_decision(
        self,
        trace_id: str,
        task_id: str,
        agent_name: str,
        decision_type: str,
        reasoning: str,
        decision_result: Dict[str, Any],
        duration_ms: Optional[int] = None,
        start_time: Optional[datetime] = None,
    ) -> TraceEntry:
        """
        记录一次 Agent 决策步骤。

        Agent 决策是多 Agent 系统中最核心的追踪数据。它解释了 Agent 在推理过程中
        "为什么这样做"——为什么路由给某个 Agent、为什么拆分任务、为什么触发重试等。

        典型决策类型示例：
        - "route_to_agent": 将子任务路由给特定 Agent
        - "task_decomposition": 将用户问题拆分为多个子任务
        - "retry_decision": 检测到信息不足，触发补充搜索
        - "quality_gate": 检查输出质量是否达标
        - "model_selection": 根据任务复杂度选择合适的 LLM 模型
        - "research_plan": 制定研究计划和搜索策略

        参数：
        - trace_id: Trace 标识
        - task_id: 任务 ID
        - agent_name: 做出决策的 Agent 名称
        - decision_type: 决策类型标识（如 "route_to_agent", "task_decomposition"）
        - reasoning: 决策推理过程（自然语言解释，用于调试和可解释性）
        - decision_result: 决策结果（结构化数据，如 {"target_agent": "CriticAgent", "reason": "需要评审"}）
        - duration_ms: 耗时（毫秒）
        - start_time: 决策开始的 UTC 时间

        返回：
        - 创建的 TraceEntry 实例
        """
        actual_duration_ms = self._calc_duration_ms(start_time, duration_ms)

        entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name=agent_name,
            step_type=TraceStepType.AGENT_DECISION,
            input_data={
                "decision_type": decision_type,
                "context": {"agent": agent_name, "task_id": task_id},
            },
            output_data={
                "reasoning": reasoning,
                "decision": decision_result,
            },
            duration_ms=actual_duration_ms,
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(entry)

        return entry

    async def record_agent_output(
        self,
        trace_id: str,
        task_id: str,
        agent_name: str,
        output_type: str,
        output_data: Dict[str, Any],
        duration_ms: Optional[int] = None,
        start_time: Optional[datetime] = None,
    ) -> TraceEntry:
        """
        记录一次 Agent 输出步骤。

        Agent 输出是阶段性或最终的产出物，例如：
        - "research_complete": 调研阶段完成，产出研究报告
        - "report_generated": 最终报告生成完毕
        - "subtask_complete": 子任务执行完毕
        - "summary_complete": 摘要提取完成
        - "verification_complete": 事实核查完成

        参数：
        - trace_id: Trace 标识
        - task_id: 任务 ID
        - agent_name: 输出该结果的 Agent 名称
        - output_type: 输出类型标识（如 "research_complete", "report_generated"）
        - output_data: 输出数据（结构化内容）
        - duration_ms: 耗时（毫秒）
        - start_time: 开始时间

        返回：
        - 创建的 TraceEntry 实例
        """
        actual_duration_ms = self._calc_duration_ms(start_time, duration_ms)

        entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name=agent_name,
            step_type=TraceStepType.AGENT_OUTPUT,
            input_data={
                "output_type": output_type,
            },
            output_data=output_data,
            duration_ms=actual_duration_ms,
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(entry)

        return entry

    async def record_error(
        self,
        trace_id: str,
        task_id: str,
        agent_name: str,
        error_type: str,
        error_message: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> TraceEntry:
        """
        记录一次错误步骤。

        错误追踪是 Trace 系统的重要组成部分，用于：
        - 故障排查：快速定位问题发生的 Agent 和步骤
        - 自动重试决策：根据错误类型判断是否应该重试
        - 系统监控：统计错误类型分布，识别系统性风险

        常见错误类型：
        - "llm_timeout": LLM 调用超时
        - "llm_rate_limit": LLM API 频率限制
        - "tool_timeout": 工具调用超时（如搜索引擎响应慢）
        - "tool_error": 工具执行异常（如爬虫被屏蔽）
        - "parse_error": 输出解析失败（如 JSON 格式错误）
        - "validation_error": 输出校验失败（如内容不完整）
        - "resource_exhausted": 上下文窗口超限
        - "unknown": 未知错误

        参数：
        - trace_id: Trace 标识
        - task_id: 任务 ID
        - agent_name: 发生错误的 Agent 名称
        - error_type: 错误类型标识
        - error_message: 错误详细描述
        - context: 错误发生时的上下文快照（用于复现和调试）

        返回：
        - 创建的 TraceEntry 实例
        """
        entry = TraceEntry(
            id=str(uuid4()),
            trace_id=trace_id,
            task_id=task_id,
            agent_name=agent_name,
            step_type=TraceStepType.ERROR,
            input_data={
                "error_type": error_type,
                "context": context or {},
            },
            output_data={
                "error_message": error_message,
                "handled": False,
            },
            error_info=error_message,
            created_at=datetime.now(timezone.utc),
        )

        await self._persist_entry(entry)

        return entry

    # ------------------------------------------------------------------
    # 公开 API：查询
    # ------------------------------------------------------------------

    async def get_trace_tree(self, task_id: str) -> Optional[TraceTree]:
        """
        获取指定 task 的完整 TraceTree。

        查询策略：
        1. 优先从内存缓存读取（快速路径）。
        2. 如果内存缓存中的数据不完整（如服务重启后），回退到数据库查询。
        3. 如果数据库中存在更多记录（超出内存缓存容量），合并两边的数据。

        参数：
        - task_id: 业务任务 ID

        返回：
        - TraceTree 实例，如果 task 没有任何 Trace 记录则返回 None
        """
        # 快速路径：从内存缓存获取
        async with self._cache_lock:
            memory_entries = list(self._in_memory_cache.get(task_id, []))

        # 从数据库补充数据（内存缓存可能因容量限制或重启丢失部分数据）
        db_entries: List[TraceEntry] = []
        if sa_text is not None:
            try:
                async with self._db_session_factory() as session:
                    sql = """
                        SELECT * FROM trace_log
                        WHERE task_id = :task_id
                        ORDER BY created_at ASC
                    """
                    result = await session.execute(
                        sa_text(sql),
                        {"task_id": task_id},
                    )
                    rows = result.fetchall()

                    if rows:
                        # 将数据库行转为 TraceEntry 列表
                        for row in rows:
                            # 处理可能的 Row 对象或 dict
                            row_dict = dict(row._mapping) if hasattr(row, '_mapping') else dict(row)
                            # 解析 JSON 字段
                            if isinstance(row_dict.get("input_data"), str):
                                row_dict["input_data"] = json.loads(row_dict["input_data"])
                            if isinstance(row_dict.get("output_data"), str):
                                row_dict["output_data"] = json.loads(row_dict["output_data"])
                            db_entries.append(TraceEntry.from_dict(row_dict))
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"[TraceRecorder] 数据库查询失败 (task_id={task_id}): {e}",
                )

        # 合并内存和数据库数据（按 id 去重，数据库为准）
        merged: Dict[str, TraceEntry] = {}
        for entry in memory_entries:
            merged[entry.id] = entry
        for entry in db_entries:
            merged[entry.id] = entry  # 数据库记录覆盖内存记录

        if not merged:
            return None

        # 确定 trace_id（使用第一个 entry 的 trace_id）
        all_entries = sorted(merged.values(), key=lambda e: e.created_at)
        trace_id = all_entries[0].trace_id

        return TraceTree.from_entries(
            trace_id=trace_id,
            task_id=task_id,
            entries=all_entries,
        )

    async def get_trace_entry(self, trace_id: str) -> Optional[TraceEntry]:
        """
        获取单条 Trace 记录（按 trace_id 查找）。

        先从内存缓存查找，未找到再查询数据库。

        参数：
        - trace_id: Trace 条目的全局唯一 ID

        返回：
        - TraceEntry 实例，未找到返回 None
        """
        # 先从内存缓存中查找
        async with self._cache_lock:
            for entries in self._in_memory_cache.values():
                for entry in entries:
                    if entry.trace_id == trace_id:
                        return entry

        # 未找到则查询数据库
        if sa_text is not None:
            try:
                async with self._db_session_factory() as session:
                    sql = """
                        SELECT * FROM trace_log
                        WHERE trace_id = :trace_id
                        LIMIT 1
                    """
                    result = await session.execute(
                        sa_text(sql),
                        {"trace_id": trace_id},
                    )
                    row = result.fetchone()
                    if row:
                        row_dict = dict(row._mapping) if hasattr(row, '_mapping') else dict(row)
                        if isinstance(row_dict.get("input_data"), str):
                            row_dict["input_data"] = json.loads(row_dict["input_data"])
                        if isinstance(row_dict.get("output_data"), str):
                            row_dict["output_data"] = json.loads(row_dict["output_data"])
                        return TraceEntry.from_dict(row_dict)
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"[TraceRecorder] 查询 TraceEntry 失败 (trace_id={trace_id}): {e}",
                )

        return None

    async def get_trace_trees_by_task(
        self,
        task_ids: List[str],
    ) -> Dict[str, TraceTree]:
        """
        批量获取多个 task 的 TraceTree。

        参数：
        - task_ids: 业务任务 ID 列表

        返回：
        - {task_id: TraceTree} 映射字典
        """
        results: Dict[str, TraceTree] = {}
        for task_id in task_ids:
            tree = await self.get_trace_tree(task_id)
            if tree is not None:
                results[task_id] = tree
        return results

    async def get_all_trace_ids(self) -> List[str]:
        """
        获取所有已记录的 trace_id 列表。

        合并内存缓存中的 ID 和数据库中的 ID。

        返回：
        - trace_id 列表（去重）
        """
        trace_ids: set = set()

        # 从内存缓存收集
        async with self._cache_lock:
            for entries in self._in_memory_cache.values():
                for entry in entries:
                    trace_ids.add(entry.trace_id)

        # 从数据库收集
        if sa_text is not None:
            try:
                async with self._db_session_factory() as session:
                    result = await session.execute(
                        sa_text("SELECT DISTINCT trace_id FROM trace_log"),
                    )
                    for row in result.fetchall():
                        trace_ids.add(row[0])
            except Exception:
                pass

        return list(trace_ids)

    async def clear_memory_cache(self, task_id: Optional[str] = None) -> None:
        """
        清理内存缓存。

        参数：
        - task_id: 如果指定，只清理该 task 的缓存；否则清理全部缓存。

        注意：
        - 清理内存缓存不会影响数据库中的持久化数据。
        - 下一次查询时如果内存缓存为空，会自动从数据库加载。
        """
        async with self._cache_lock:
            if task_id is not None:
                self._in_memory_cache.pop(task_id, None)
                self._trace_map = {
                    tid: tid_task
                    for tid, tid_task in self._trace_map.items()
                    if tid_task != task_id
                }
            else:
                self._in_memory_cache.clear()
                self._trace_map.clear()


# ============================================================================
# GlobalTracer - 全局 TraceRecorder 单例
# ============================================================================

class GlobalTracer:
    """
    TraceRecorder 的全局单例管理器。

    设计原因：
    - 整个应用生命周期中只需要一个 TraceRecorder 实例。
    - 使用单例模式避免重复创建数据库连接和内存缓存。
    - 支持延迟初始化：在应用启动阶段注入 session_factory，
      之后 Agent 代码可直接通过 GlobalTracer.get_tracer() 获取实例。

    使用示例：
    ```
    # 应用启动时初始化（如在 fastapi.py 的 lifespan 中）
    from backend.db.session import async_session_factory
    GlobalTracer.initialize(async_session_factory)

    # Agent 代码中直接使用
    tracer = GlobalTracer.get_tracer()
    trace_id = await tracer.start_trace(task_id="task-123")
    ```
    """

    _instance: Optional[TraceRecorder] = None
    _lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    async def initialize(cls, db_session_factory: Callable) -> TraceRecorder:
        """
        初始化全局 TraceRecorder 单例。

        必须在应用启动时调用一次（通常在 FastAPI lifespan 中）。
        如果已经初始化过，返回已有实例（忽略传入的 factory）。

        参数：
        - db_session_factory: 异步数据库会话工厂

        返回：
        - TraceRecorder 实例
        """
        async with cls._lock:
            if cls._instance is None:
                cls._instance = TraceRecorder(db_session_factory=db_session_factory)
            return cls._instance

    @classmethod
    def get_tracer(cls) -> TraceRecorder:
        """
        获取全局 TraceRecorder 单例。

        如果尚未初始化（未调用 initialize()），会抛出 RuntimeError。

        返回：
        - TraceRecorder 实例

        异常：
        - RuntimeError: GlobalTracer 尚未初始化
        """
        if cls._instance is None:
            raise RuntimeError(
                "GlobalTracer 尚未初始化。"
                "请在应用启动时调用 GlobalTracer.initialize(db_session_factory)。"
            )
        return cls._instance

    @classmethod
    def is_initialized(cls) -> bool:
        """检查 GlobalTracer 是否已初始化。"""
        return cls._instance is not None

    @classmethod
    def reset(cls) -> None:
        """
        重置全局单例（主要用于测试环境）。

        注意：
        - 生产环境不应调用此方法。
        - 重置后需要重新调用 initialize() 才能使用。
        """
        cls._instance = None


# ============================================================================
# 便捷函数：从 db_session_factory 直接创建 TraceRecorder
# ============================================================================

def create_trace_recorder(db_session_factory: Callable) -> TraceRecorder:
    """
    工厂函数：创建一个新的 TraceRecorder 实例。

    与 GlobalTracer 不同，此函数每次调用都返回一个新的独立实例。
    适用于需要隔离 Trace 空间的多租户场景或测试场景。

    参数：
    - db_session_factory: 异步数据库会话工厂

    返回：
    - 新创建的 TraceRecorder 实例
    """
    return TraceRecorder(db_session_factory=db_session_factory)
