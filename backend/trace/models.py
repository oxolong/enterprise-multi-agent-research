"""
backend/trace/models.py

调用链追踪（Trace）数据模型定义。

架构决策说明：
================
Trace 系统采用"决策级"粒度，不同于传统的请求级追踪。每个 TraceEntry 记录的是
Agent 在推理过程中做出的**一次有意义决策**（LLM 调用、工具调用、决策路由、最终输出、
错误），而非简单的 HTTP 请求/响应对。这样设计的原因：

1. 多 Agent 协作系统中，单个用户请求可能触发 50+ 次 LLM 调用和 100+ 次工具调用，
   请求级追踪会淹没关键决策点。
2. 决策级追踪使得"为什么 Agent A 把任务路由给了 Agent B"这类问题可以被直接查询。
3. 配合 TraceTree 聚合模型，可以快速分析单次任务的总成本、总耗时和 Token 消耗分布。

数据存储策略：
- SQLite TraceLog 表：持久化存储，支持历史查询和审计。
- 内存缓存（deque）：热数据快速访问，避免频繁数据库 IO。
- 异步写入：所有 TraceRecorder 方法均为 async，使用 aiosqlite 连接池。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


# ============================================================================
# 枚举定义
# ============================================================================

class TraceStepType(str, Enum):
    """
    Trace 步骤类型枚举。

    定义了 Agent 调用链中可能出现的所有步骤类型。
    每个步骤类型对应 Agent 推理过程中的一个关键决策点。

    LLM_CALL:
        记录一次对大语言模型的调用。
        包含输入 Prompt（含上下文拼接后的完整 prompt）、输出结果、
        模型名称、Token 消耗和费用。

    TOOL_CALL:
        记录一次通过 MCP 协议调用的外部工具。
        包含工具名称、输入参数、返回结果、耗时和可能的错误信息。
        MCP 工具包括：搜索引擎、爬虫、数据库查询、文件操作等。

    AGENT_DECISION:
        记录 Agent 做出的一次路由/编排决策。
        例如："将用户问题拆分为 5 个子任务"、"路由至 GPT-4o 执行深度分析"、
        "检测到信息不足，触发补充搜索"。
        这是多 Agent 系统最关键的追踪数据，用于解释"为什么这样做"。

    AGENT_OUTPUT:
        记录 Agent 的阶段性或最终输出。
        例如："研究报告生成完毕"、"子任务 3/5 完成"、"摘要提取完成"。

    ERROR:
        记录 Agent 运行过程中的异常和错误。
        包含错误类型（超时、模型不可用、工具异常等）、错误信息和上下文快照。
        用于故障排查和自动重试决策。
    """
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    AGENT_DECISION = "agent_decision"
    AGENT_OUTPUT = "agent_output"
    ERROR = "error"


# ============================================================================
# 数据模型
# ============================================================================

class TraceEntry(BaseModel):
    """
    单条 Trace 记录。

    对应一次 Agent 推理步骤的完整快照，包含输入、输出、资源消耗和错误信息。
    每条记录都有全局唯一的 id（trace_id+step 组合唯一），可以通过 trace_id
    聚合为一个完整的 TraceTree。

    字段说明：
    - id: 本步骤的唯一标识（UUID7，含时间戳信息，便于排序）
    - trace_id: 所属 Trace 的全局唯一标识，由 TraceRecorder.start_trace() 生成
    - task_id: 关联的业务任务 ID，一个 task 对应一个完整的用户请求
    - agent_name: 执行本步骤的 Agent 名称（如 "ResearchAgent", "CriticAgent"）
    - step_type: 步骤类型（LLM_CALL / TOOL_CALL / AGENT_DECISION / AGENT_OUTPUT / ERROR）
    - input_data: 步骤输入数据（完整的 prompt、工具参数、决策上下文等）
    - output_data: 步骤输出数据（LLM 生成的文本、工具返回结果、决策结论等）
    - model_name: 使用的模型名称（仅 LLM_CALL 步骤有效）
    - input_tokens: 输入 Token 数（仅 LLM_CALL 步骤有效，含 system + user + context）
    - output_tokens: 输出 Token 数（仅 LLM_CALL 步骤有效）
    - cost: 本步骤费用（美元，仅 LLM_CALL 步骤有效）
    - duration_ms: 本步骤耗时（毫秒）
    - error_info: 错误信息（仅 ERROR 步骤或工具调用失败时有效）
    - created_at: 记录创建时间（UTC）
    """

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="步骤唯一标识（UUID7格式，含时间戳信息）"
    )
    trace_id: str = Field(
        ...,
        description="所属 Trace 的全局唯一标识"
    )
    task_id: str = Field(
        ...,
        description="关联的业务任务 ID"
    )
    agent_name: str = Field(
        ...,
        description="执行本步骤的 Agent 名称"
    )
    step_type: TraceStepType = Field(
        ...,
        description="步骤类型"
    )
    input_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="步骤输入数据（完整上下文）"
    )
    output_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="步骤输出数据"
    )
    model_name: Optional[str] = Field(
        default=None,
        description="使用的 LLM 模型名称（仅 LLM_CALL 步骤）"
    )
    input_tokens: int = Field(
        default=0,
        ge=0,
        description="输入 Token 数"
    )
    output_tokens: int = Field(
        default=0,
        ge=0,
        description="输出 Token 数"
    )
    cost: float = Field(
        default=0.0,
        ge=0.0,
        description="本步骤费用（美元）"
    )
    duration_ms: int = Field(
        default=0,
        ge=0,
        description="本步骤耗时（毫秒）"
    )
    error_info: Optional[str] = Field(
        default=None,
        description="错误信息（仅 ERROR 步骤或工具调用失败时）"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="记录创建时间（UTC）"
    )

    class Config:
        """Pydantic 模型配置"""
        use_enum_values: bool = True
        json_encoders: Dict[Any, Any] = {
            datetime: lambda v: v.isoformat(),
        }

    @field_validator("cost")
    @classmethod
    def _validate_cost_precision(cls, v: float) -> float:
        """费用精确到小数点后 8 位，避免浮点累加误差。"""
        return round(v, 8)

    def to_dict(self) -> Dict[str, Any]:
        """
        将 TraceEntry 序列化为字典（用于 JSON 序列化和数据库存储）。

        注意：
        - datetime 字段转为 ISO 8601 字符串
        - Enum 字段转为字符串值
        - dict 字段保持原始结构（嵌套 JSON）
        """
        data = self.model_dump(mode="json")
        # 确保 nested dict 可被 JSON 序列化
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceEntry":
        """
        从字典反序列化为 TraceEntry（用于从数据库或 JSON 恢复）。
        自动处理 datetime 字符串解析和类型转换。
        """
        # 处理 datetime 字符串
        if isinstance(data.get("created_at"), str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        # 处理 step_type 枚举
        if isinstance(data.get("step_type"), str):
            data["step_type"] = TraceStepType(data["step_type"])
        return cls(**data)


class TraceTree(BaseModel):
    """
    Trace 聚合树模型。

    将属于同一次任务的所有 TraceEntry 聚合成一个完整的调用链视图。
    提供聚合统计（总耗时、总费用、总 Token 数）用于成本和性能分析。

    使用场景：
    - 前端调用链可视化：按时间轴展示 Agent 决策过程
    - 成本分析：单次任务的 LLM 调用总费用
    - 性能分析：识别耗时最长的步骤
    - 审计追踪：回溯 Agent 的完整推理路径
    """

    trace_id: str = Field(
        ...,
        description="Trace 全局唯一标识"
    )
    task_id: str = Field(
        ...,
        description="关联的业务任务 ID"
    )
    entries: List[TraceEntry] = Field(
        default_factory=list,
        description="该 Trace 下的所有步骤记录（按 created_at 升序排列）"
    )
    total_duration_ms: int = Field(
        default=0,
        ge=0,
        description="总耗时（毫秒），所有步骤 duration_ms 之和"
    )
    total_cost: float = Field(
        default=0.0,
        ge=0.0,
        description="总费用（美元），所有步骤 cost 之和"
    )
    total_tokens: int = Field(
        default=0,
        ge=0,
        description="总 Token 消耗（input + output），所有步骤 Token 之和"
    )

    class Config:
        """Pydantic 模型配置"""
        json_encoders: Dict[Any, Any] = {
            datetime: lambda v: v.isoformat(),
        }

    @classmethod
    def from_entries(
        cls,
        trace_id: str,
        task_id: str,
        entries: List[TraceEntry],
    ) -> "TraceTree":
        """
        从 TraceEntry 列表构建 TraceTree，自动计算聚合统计。

        参数：
        - trace_id: Trace 唯一标识
        - task_id: 业务任务 ID
        - entries: 按时间排序的 TraceEntry 列表

        返回：
        - 包含聚合统计的 TraceTree 实例
        """
        # 按创建时间排序（确保升序）
        sorted_entries = sorted(entries, key=lambda e: e.created_at)

        total_duration_ms = sum(e.duration_ms for e in sorted_entries)
        total_cost = sum(e.cost for e in sorted_entries)
        total_tokens = sum(
            e.input_tokens + e.output_tokens for e in sorted_entries
        )

        return cls(
            trace_id=trace_id,
            task_id=task_id,
            entries=sorted_entries,
            total_duration_ms=total_duration_ms,
            total_cost=round(total_cost, 8),
            total_tokens=total_tokens,
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        将 TraceTree 序列化为字典。

        用于 API 响应，所有嵌套的 TraceEntry 也会递归序列化。
        """
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceTree":
        """
        从字典反序列化 TraceTree。

        会自动处理嵌套的 TraceEntry 反序列化。
        """
        entries_data = data.pop("entries", [])
        entries = [TraceEntry.from_dict(e) for e in entries_data]
        data["entries"] = entries
        return cls(**data)

    def get_steps_by_type(self, step_type: TraceStepType) -> List[TraceEntry]:
        """
        按步骤类型过滤 TraceEntry。

        便捷方法，用于前端展示时按类型分组（如"只看 LLM 调用"）。
        """
        return [e for e in self.entries if e.step_type == step_type]

    def get_llm_calls(self) -> List[TraceEntry]:
        """获取所有 LLM 调用步骤。"""
        return self.get_steps_by_type(TraceStepType.LLM_CALL)

    def get_tool_calls(self) -> List[TraceEntry]:
        """获取所有工具调用步骤。"""
        return self.get_steps_by_type(TraceStepType.TOOL_CALL)

    def get_decisions(self) -> List[TraceEntry]:
        """获取所有 Agent 决策步骤。"""
        return self.get_steps_by_type(TraceStepType.AGENT_DECISION)

    def get_errors(self) -> List[TraceEntry]:
        """获取所有错误步骤。"""
        return self.get_steps_by_type(TraceStepType.ERROR)

    def get_cost_breakdown(self) -> Dict[str, float]:
        """
        按 Agent 分组统计费用分布。

        返回: {"ResearchAgent": 0.023, "CriticAgent": 0.012, ...}

        用于成本归因分析，了解哪个 Agent 消耗了最多的 LLM 费用。
        """
        breakdown: Dict[str, float] = {}
        for entry in self.entries:
            agent = entry.agent_name
            breakdown[agent] = breakdown.get(agent, 0.0) + entry.cost
        return breakdown

    def get_duration_breakdown(self) -> Dict[str, int]:
        """
        按 Agent 分组统计耗时分布（毫秒）。

        用于性能归因分析，了解哪个 Agent 消耗了最多的时间。
        """
        breakdown: Dict[str, int] = {}
        for entry in self.entries:
            agent = entry.agent_name
            breakdown[agent] = breakdown.get(agent, 0) + entry.duration_ms
        return breakdown

    def to_json(self, indent: Optional[int] = 2) -> str:
        """
        将 TraceTree 序列化为 JSON 字符串。

        用于导出、调试和日志记录。
        """
        return json.dumps(
            self.to_dict(),
            indent=indent,
            ensure_ascii=False,
            default=str,
        )
