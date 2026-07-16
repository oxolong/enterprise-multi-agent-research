"""
企业级多Agent智能深度调研系统 - Token 成本追踪工具

提供全局单例 CostTracker，负责：
1. 记录每次 LLM 调用的 Token 消耗和成本
2. 按任务维度聚合成本统计
3. 提供全局和每日成本报表

成本计算逻辑：
- 总成本 = (input_tokens / 1000) * 输入单价 + (output_tokens / 1000) * 输出单价
- DeepSeek-V3: 输入 ¥0.001/1K, 输出 ¥0.002/1K
- GPT-4o Mini: 输入 ¥0.0011/1K, 输出 ¥0.0044/1K
- 成本精确到小数点后6位，确保计费精度

设计理念：
- 双层存储：内存缓存（快速查询）+ 数据库持久化（跨重启保留）
- 单例模式：全局唯一实例，确保数据一致性
- 异步安全：使用 asyncio.Lock 保护共享状态
"""

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from typing import Dict, List, Optional

from backend.config.settings import get_settings, Settings

logger = logging.getLogger(__name__)


# ============================================================================
# 数据结构
# ============================================================================


@dataclass
class CallRecord:
    """单次调用记录"""
    task_id: int
    model_name: str
    input_tokens: int
    output_tokens: int
    cost: float
    call_type: str
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class TaskCostSummary:
    """任务维度成本汇总"""
    task_id: int
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    call_count: int = 0
    by_model: Dict[str, float] = field(default_factory=dict)
    by_type: Dict[str, float] = field(default_factory=dict)


@dataclass
class DailyCostSummary:
    """每日成本汇总"""
    date: date
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    call_count: int = 0


# ============================================================================
# CostTracker 单例
# ============================================================================


class CostTracker:
    """
    Token 成本追踪器（单例模式）。

    使用方式：
        tracker = CostTracker.get_instance()
        tracker.track_call(
            task_id=1,
            model_name="deepseek-chat",
            input_tokens=1500,
            output_tokens=500,
            call_type="llm_call",
        )
        task_cost = tracker.get_task_cost(1)
        global_cost = tracker.get_global_cost()
    """

    _instance: Optional["CostTracker"] = None
    _lock: asyncio.Lock = asyncio.Lock()

    def __init__(self):
        """私有构造，使用 get_instance() 获取实例"""
        self._settings: Settings = get_settings()

        # 内存缓存：按任务ID存储调用记录
        self._task_records: Dict[int, List[CallRecord]] = defaultdict(list)

        # 写锁：保护共享状态
        self._write_lock: asyncio.Lock = asyncio.Lock()

        # 模型费率表（从配置加载，便于运行时查询）
        self._model_rates: Dict[str, tuple[float, float]] = {
            self._settings.DEEPSEEK_MODEL: (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
            self._settings.OPENAI_MODEL: (
                self._settings.GPT4O_MINI_INPUT_COST_PER_1K,
                self._settings.GPT4O_MINI_OUTPUT_COST_PER_1K,
            ),
            # 兼容别名
            "deepseek-chat": (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
            "gpt-4o-mini": (
                self._settings.GPT4O_MINI_INPUT_COST_PER_1K,
                self._settings.GPT4O_MINI_OUTPUT_COST_PER_1K,
            ),
        }

        logger.info(
            "CostTracker 初始化完成。费率: DeepSeek(入¥%.4f/1K, 出¥%.4f/1K), "
            "GPT-4oMini(入¥%.4f/1K, 出¥%.4f/1K)",
            self._settings.DEEPSEEK_INPUT_COST_PER_1K,
            self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            self._settings.GPT4O_MINI_INPUT_COST_PER_1K,
            self._settings.GPT4O_MINI_OUTPUT_COST_PER_1K,
        )

    @classmethod
    async def get_instance(cls) -> "CostTracker":
        """
        获取 CostTracker 单例（异步安全）。

        Returns:
            CostTracker: 全局唯一实例
        """
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def get_instance_sync(cls) -> "CostTracker":
        """
        获取 CostTracker 单例（同步版本）。

        仅在确定无并发竞争的场景使用（如模块初始化时的简单查询）。
        大多数场景请使用 get_instance()。

        Returns:
            CostTracker: 全局唯一实例
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ========================================================================
    # 费率相关
    # ========================================================================

    def _calculate_cost(
        self, model_name: str, input_tokens: int, output_tokens: int
    ) -> float:
        """
        根据模型费率和 Token 数量计算本次调用成本。

        计算公式：
            cost = (input_tokens / 1000) * input_rate + (output_tokens / 1000) * output_rate

        成本精确到小数点后6位（微分级精度）。

        Args:
            model_name: 模型名称（如 "deepseek-chat", "gpt-4o-mini"）
            input_tokens: 输入 Token 数
            output_tokens: 输出 Token 数

        Returns:
            float: 本次调用成本（人民币元）
        """
        # 获取费率，如果模型未知则使用 DeepSeek 默认费率（保守估计）
        input_rate, output_rate = self._model_rates.get(
            model_name,
            (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
        )

        cost = (input_tokens / 1000.0) * input_rate + (output_tokens / 1000.0) * output_rate
        return round(cost, 6)

    def get_model_rate(self, model_name: str) -> tuple[float, float]:
        """
        获取指定模型的输入/输出费率。

        Args:
            model_name: 模型名称

        Returns:
            tuple[float, float]: (输入单价, 输出单价) 单位：元/1K tokens
        """
        return self._model_rates.get(
            model_name,
            (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
        )

    # ========================================================================
    # 追踪记录
    # ========================================================================

    async def track_call(
        self,
        task_id: int,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        call_type: str = "llm_call",
    ) -> float:
        """
        记录一次 LLM 调用，自动计算成本并写入内存缓存和数据库。

        Args:
            task_id: 关联任务 ID
            model_name: 模型名称
            input_tokens: 输入 Token 数
            output_tokens: 输出 Token 数
            call_type: 调用类型（llm_call / tool_call 等）

        Returns:
            float: 本次调用成本（元）
        """
        cost = self._calculate_cost(model_name, input_tokens, output_tokens)

        record = CallRecord(
            task_id=task_id,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            call_type=call_type,
        )

        # 写入内存缓存
        async with self._write_lock:
            self._task_records[task_id].append(record)

        # 异步写入数据库（不阻塞调用返回）
        await self._persist_record(record)

        logger.debug(
            "成本追踪: task_id=%d, model=%s, input=%d, output=%d, cost=¥%.6f, type=%s",
            task_id, model_name, input_tokens, output_tokens, cost, call_type,
        )
        return cost

    async def _persist_record(self, record: CallRecord) -> None:
        """
        将调用记录持久化到数据库。

        使用独立的数据库会话，避免与请求生命周期耦合。
        失败时仅记录日志，不影响主流程（成本数据最终可从 TraceLog 恢复）。

        Args:
            record: 调用记录
        """
        try:
            from backend.db.database import get_session_factory
            from backend.db.models import TokenUsage

            session_factory = get_session_factory()
            async with session_factory() as session:
                usage = TokenUsage(
                    task_id=record.task_id,
                    model_name=record.model_name,
                    input_tokens=record.input_tokens,
                    output_tokens=record.output_tokens,
                    cost=record.cost,
                    call_type=record.call_type,
                )
                session.add(usage)
                await session.commit()
        except Exception as e:
            # 持久化失败不影响主流程
            logger.warning("成本记录持久化失败（非致命）: %s", e)

    # ========================================================================
    # 查询统计
    # ========================================================================

    async def get_task_cost(self, task_id: int) -> TaskCostSummary:
        """
        获取指定任务的总成本统计。

        优先从内存缓存读取，缓存未命中时回退到数据库查询。

        Args:
            task_id: 任务 ID

        Returns:
            TaskCostSummary: 任务成本汇总
        """
        summary = TaskCostSummary(task_id=task_id)

        # 从内存缓存聚合
        async with self._write_lock:
            records = self._task_records.get(task_id, [])

        if records:
            for r in records:
                summary.total_input_tokens += r.input_tokens
                summary.total_output_tokens += r.output_tokens
                summary.total_cost += r.cost
                summary.call_count += 1
                summary.by_model[r.model_name] = (
                    summary.by_model.get(r.model_name, 0.0) + r.cost
                )
                summary.by_type[r.call_type] = (
                    summary.by_type.get(r.call_type, 0.0) + r.cost
                )
            summary.total_cost = round(summary.total_cost, 6)
        else:
            # 回退到数据库查询
            summary = await self._get_task_cost_from_db(task_id)

        return summary

    async def _get_task_cost_from_db(self, task_id: int) -> TaskCostSummary:
        """
        从数据库查询任务成本（缓存未命中时的回退方案）。

        Args:
            task_id: 任务 ID

        Returns:
            TaskCostSummary: 任务成本汇总
        """
        summary = TaskCostSummary(task_id=task_id)
        try:
            from sqlalchemy import select, func
            from backend.db.database import get_session_factory
            from backend.db.models import TokenUsage

            session_factory = get_session_factory()
            async with session_factory() as session:
                # 聚合查询
                stmt = select(
                    func.sum(TokenUsage.input_tokens).label("total_input"),
                    func.sum(TokenUsage.output_tokens).label("total_output"),
                    func.sum(TokenUsage.cost).label("total_cost"),
                    func.count(TokenUsage.id).label("call_count"),
                ).where(TokenUsage.task_id == task_id)

                result = await session.execute(stmt)
                row = result.one_or_none()

                if row and row.total_cost is not None:
                    summary.total_input_tokens = int(row.total_input or 0)
                    summary.total_output_tokens = int(row.total_output or 0)
                    summary.total_cost = round(float(row.total_cost), 6)
                    summary.call_count = int(row.call_count or 0)

        except Exception as e:
            logger.warning("从数据库查询任务成本失败: %s", e)

        return summary

    async def get_global_cost(self) -> TaskCostSummary:
        """
        获取全局总成本统计（所有任务）。

        Returns:
            TaskCostSummary: 全局成本汇总（task_id=-1 表示全局）
        """
        summary = TaskCostSummary(task_id=-1)

        # 聚合所有任务的记录
        async with self._write_lock:
            all_records = []
            for records in self._task_records.values():
                all_records.extend(records)

        for r in all_records:
            summary.total_input_tokens += r.input_tokens
            summary.total_output_tokens += r.output_tokens
            summary.total_cost += r.cost
            summary.call_count += 1
            summary.by_model[r.model_name] = (
                summary.by_model.get(r.model_name, 0.0) + r.cost
            )

        summary.total_cost = round(summary.total_cost, 6)
        return summary

    async def get_daily_costs(self, days: int = 30) -> List[DailyCostSummary]:
        """
        获取最近 N 天的每日成本明细。

        数据来源：数据库 TokenUsage 表（跨服务重启的可靠来源）。

        Args:
            days: 最近天数，默认 30

        Returns:
            List[DailyCostSummary]: 每日成本列表（按日期升序排列）
        """
        daily_costs: Dict[date, DailyCostSummary] = defaultdict(
            lambda: DailyCostSummary(date=date.today())
        )

        try:
            from sqlalchemy import select, func, cast, Date
            from backend.db.database import get_session_factory
            from backend.db.models import TokenUsage

            session_factory = get_session_factory()
            async with session_factory() as session:
                cutoff = datetime.utcnow() - timedelta(days=days)

                stmt = (
                    select(
                        cast(TokenUsage.created_at, Date).label("call_date"),
                        func.sum(TokenUsage.input_tokens).label("total_input"),
                        func.sum(TokenUsage.output_tokens).label("total_output"),
                        func.sum(TokenUsage.cost).label("total_cost"),
                        func.count(TokenUsage.id).label("call_count"),
                    )
                    .where(TokenUsage.created_at >= cutoff)
                    .group_by(cast(TokenUsage.created_at, Date))
                    .order_by(cast(TokenUsage.created_at, Date))
                )

                result = await session.execute(stmt)
                rows = result.all()

                for row in rows:
                    d = row.call_date
                    if isinstance(d, str):
                        d = datetime.strptime(d, "%Y-%m-%d").date()
                    elif isinstance(d, datetime):
                        d = d.date()

                    daily_costs[d] = DailyCostSummary(
                        date=d,
                        total_input_tokens=int(row.total_input or 0),
                        total_output_tokens=int(row.total_output or 0),
                        total_cost=round(float(row.total_cost or 0), 6),
                        call_count=int(row.call_count or 0),
                    )

        except Exception as e:
            logger.warning("从数据库查询每日成本失败: %s", e)

        # 按日期排序返回
        return sorted(daily_costs.values(), key=lambda x: x.date)

    # ========================================================================
    # 管理方法
    # ========================================================================

    async def clear_cache(self, task_id: Optional[int] = None) -> int:
        """
        清除内存缓存。

        Args:
            task_id: 指定任务 ID 则只清除该任务缓存，None 则清空全部

        Returns:
            int: 清除的记录数
        """
        async with self._write_lock:
            if task_id is not None:
                count = len(self._task_records.get(task_id, []))
                self._task_records.pop(task_id, None)
            else:
                count = sum(len(v) for v in self._task_records.values())
                self._task_records.clear()
        logger.info("成本缓存已清除: task_id=%s, 记录数=%d", task_id or "全部", count)
        return count

    async def reload_rates(self) -> None:
        """
        重新加载模型费率（配置更新后调用）。

        当 .env 中的费率配置变更后，调用此方法刷新。
        """
        self._settings = get_settings()
        self._model_rates = {
            self._settings.DEEPSEEK_MODEL: (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
            self._settings.OPENAI_MODEL: (
                self._settings.GPT4O_MINI_INPUT_COST_PER_1K,
                self._settings.GPT4O_MINI_OUTPUT_COST_PER_1K,
            ),
            "deepseek-chat": (
                self._settings.DEEPSEEK_INPUT_COST_PER_1K,
                self._settings.DEEPSEEK_OUTPUT_COST_PER_1K,
            ),
            "gpt-4o-mini": (
                self._settings.GPT4O_MINI_INPUT_COST_PER_1K,
                self._settings.GPT4O_MINI_OUTPUT_COST_PER_1K,
            ),
        }
        logger.info("模型费率已刷新")
