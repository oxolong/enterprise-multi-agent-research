"""
企业级多Agent智能深度调研系统 - 全局状态定义
Enterprise Multi-Agent Intelligent Deep Research System - Global State

LangGraph StateGraph 的全局 State 结构体，存储全任务上下文。
每个 Agent 节点读写此 State，实现无状态节点 + 有状态流转。

设计思路:
  - 使用 TypedDict 定义状态结构，LangGraph 原生支持
  - 每个字段对应任务执行的一个阶段
  - Checkpoint 持久化时自动序列化整个 State
  - 扩展预留: metadata 字段可存储任意 KV 对
"""

from typing import TypedDict, Annotated, Optional, List, Dict, Any
from langgraph.graph.message import add_messages
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime


# ==================== 枚举定义 ====================

class TaskStatus(str, Enum):
    """任务状态枚举"""
    CREATED = "created"           # 已创建，等待执行
    PLANNING = "planning"         # Planner 规划中
    RESEARCHING = "researching"   # Researcher 检索中
    ANALYZING = "analyzing"       # Analyst 分析中
    WRITING = "writing"           # Writer 撰写中
    REVIEWING = "reviewing"       # Reviewer 审核中
    COMPLETED = "completed"       # 已完成
    FAILED = "failed"             # 执行失败


class AgentRole(str, Enum):
    """Agent 角色枚举"""
    PLANNER = "planner"
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    WRITER = "writer"
    REVIEWER = "reviewer"


class SourceCategory(str, Enum):
    """来源分类枚举 (用于可信度评分)"""
    OFFICIAL_REPORT = "official_report"        # 官方行业报告 (95-100分)
    AUTHORITATIVE_MEDIA = "authoritative_media" # 权威媒体 (80-95分)
    NORMAL_WEB = "normal_web"                  # 普通网页 (50-80分)
    USER_UPLOAD = "user_upload"                # 用户上传文档 (30-60分)
    UNKNOWN = "unknown"                        # 未知来源 (0-30分)


# ==================== 数据类定义 ====================

@dataclass
class SubTask:
    """
    Planner 生成的子任务
    每个子任务对应一个检索方向，分配给 Researcher Agent 执行
    """
    id: str                                          # 子任务唯一ID
    title: str                                       # 子任务标题
    description: str                                 # 详细描述
    keywords: List[str] = field(default_factory=list) # 检索关键词列表
    search_direction: str = ""                       # 检索方向说明
    tool_types: List[str] = field(default_factory=lambda: ["web_search"])  # 使用的MCP工具类型
    assigned_agent: str = "researcher"               # 分配的Agent角色
    priority: int = 1                                # 优先级 1-5
    status: str = "pending"                          # pending/running/completed/failed


@dataclass
class Source:
    """信息来源"""
    url: str = ""                                    # 来源URL
    title: str = ""                                  # 来源标题
    snippet: str = ""                                # 内容摘要
    content: str = ""                                # 完整内容
    source_type: str = "web"                         # web/document/knowledge_base
    authority_score: float = 50.0                    # 权威分数 0-100
    recency_score: float = 50.0                      # 时效分数 0-100
    credibility_score: float = 50.0                  # 综合可信度 0-100
    domain: str = ""                                 # 域名
    publish_date: str = ""                           # 发布日期
    fetched_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ResearchItem:
    """
    Researcher 检索到的原始信息条目
    包含来源信息、原始文本、可信度预评分
    """
    id: str                                          # 条目ID
    subtask_id: str                                  # 所属子任务ID
    content: str                                     # 内容文本
    sources: List[Source] = field(default_factory=list)  # 来源列表
    key_facts: List[str] = field(default_factory=list)   # 提取的关键事实
    relevance_score: float = 0.0                     # 与主题相关度
    researcher_index: int = 0                        # 来自哪个Researcher


@dataclass
class VerifiedFact:
    """
    Analyst 交叉验证后的事实
    包含可信度评分、支持/矛盾来源、置信度等级
    """
    claim: str                                       # 事实陈述
    supporting_sources: List[str] = field(default_factory=list)  # 支持来源URL列表
    contradicting_sources: List[str] = field(default_factory=list)  # 矛盾来源URL列表
    credibility_score: float = 0.0                   # 可信度评分 0-100
    confidence_level: str = "unverified"             # high/medium/low/unverified
    topic_facet: str = ""                            # 所属主题方面


@dataclass
class ConflictItem:
    """冲突信息标记"""
    topic: str                                       # 冲突主题
    claim_a: str                                     # 观点A
    claim_b: str                                     # 观点B
    source_a: str                                    # 观点A来源
    source_b: str                                    # 观点B来源
    resolution_note: str = ""                        # 冲突说明


@dataclass
class Citation:
    """报告引用"""
    index: int                                       # 引用序号
    text: str                                        # 引用文本
    source_url: str                                  # 来源URL
    source_title: str                                # 来源标题
    credibility_score: float                         # 来源可信度


@dataclass
class TokenUsage:
    """Token 消耗统计"""
    model_name: str = ""                             # 模型名称
    input_tokens: int = 0                            # 输入Token数
    output_tokens: int = 0                           # 输出Token数
    total_tokens: int = 0                            # 总Token数
    cost: float = 0.0                                # 费用 (¥)


@dataclass
class ReviewFeedback:
    """Reviewer 审核反馈"""
    overall_score: float = 0.0                       # 综合评分 0-100
    completeness_score: float = 0.0                  # 完整度评分
    accuracy_score: float = 0.0                      # 准确度评分
    coherence_score: float = 0.0                     # 连贯度评分
    citation_score: float = 0.0                      # 引用质量评分
    issues: List[str] = field(default_factory=list)   # 发现的问题
    suggestions: List[str] = field(default_factory=list)  # 修改建议
    requires_revision: bool = True                    # 是否需要修订


# ==================== LangGraph State ====================

class ResearchState(TypedDict, total=False):
    """
    LangGraph 全局状态结构体

    设计思路:
      - 使用 TypedDict 而非 Pydantic，LangGraph 原生更高效
      - 每个字段对应一个执行阶段，字段间通过 Agent 节点传递
      - total=False 允许部分更新，Checkpoint 只保存非空字段
      - Annotated[list, add_messages] 用于 LangGraph 消息合并
    """

    # ── 任务元数据 ──
    task_id: str                                     # 任务唯一ID (UUID)
    topic: str                                       # 调研主题
    depth: int                                       # 调研深度 1-5
    status: str                                      # 任务状态
    created_at: str                                  # 创建时间
    updated_at: str                                  # 更新时间
    uploaded_docs: List[str]                         # 上传的参考文档路径列表
    custom_instructions: str                         # 用户自定义指令

    # ── 配置参数 ──
    max_sources: int                                 # 最大来源数
    enable_web_search: bool                          # 是否启用网页搜索
    enable_kb_search: bool                           # 是否启用知识库查询
    enable_cross_validation: bool                    # 是否启用交叉验证
    max_review_rounds: int                           # 最大审核轮次

    # ── Planner 输出 ──
    subtasks: List[Dict[str, Any]]                   # SubTask 字典列表
    execution_plan: str                              # 执行计划文本描述

    # ── Researcher 输出 ──
    research_results: Dict[str, List[Dict[str, Any]]] # subtask_id → ResearchItem列表
    all_sources: List[Dict[str, Any]]                # 所有来源汇总

    # ── Analyst 输出 ──
    analyzed_facts: List[Dict[str, Any]]             # VerifiedFact 列表
    credibility_score: float                         # 全局可信度评分 0-100
    conflicts: List[Dict[str, Any]]                  # ConflictItem 列表
    analysis_summary: str                            # 分析摘要

    # ── Writer 输出 ──
    draft_report: str                                # 报告草稿 (Markdown)
    final_report: str                                # 最终报告 (Markdown)
    citations: List[Dict[str, Any]]                  # Citation 列表
    report_version: int                              # 报告版本号

    # ── Reviewer 输出 ──
    review_feedback: List[Dict[str, Any]]            # ReviewFeedback 历史
    review_round: int                                # 当前审核轮次
    review_passed: bool                              # 审核是否通过
    review_comments: str                             # 审核意见汇总

    # ── Trace & Cost ──
    trace_id: str                                    # 全局Trace ID
    token_usage: Dict[str, Any]                      # TokenUsage 汇总
    node_history: Annotated[list, add_messages]      # 已执行节点列表 (自动合并)
    error_info: Optional[Dict[str, Any]]             # 错误信息

    # ── 扩展预留 ──
    metadata: Dict[str, Any]                         # 扩展元数据 (K8s集群信息、多向量库配置等)
