"""
企业级多Agent智能深度调研系统 - ORM 数据模型

使用 SQLAlchemy 2.0 的 DeclarativeBase 定义所有数据库表。
所有模型均使用 async 兼容的 SQLAlchemy 2.0 风格。

设计原则：
- 所有表包含 created_at 时间戳，关键表包含 updated_at
- Text 类型用于可能超长的字段（JSON state、报告内容、错误信息）
- JSON 字符串字段使用 sqlalchemy.Text 存储，应用层序列化/反序列化
- 外键关系通过 task_id 建立，支持级联查询
- trace_id 贯穿整个调用链路，方便分布式追踪
"""

from datetime import datetime
from typing import Optional, List

from sqlalchemy import (
    Column,
    Integer,
    BigInteger,
    String,
    Float,
    Text,
    DateTime,
    ForeignKey,
    Index,
    Enum as SAEnum,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ============================================================================
# 声明式基类
# ============================================================================


class Base(DeclarativeBase):
    """
    SQLAlchemy 2.0 声明式基类。
    所有 ORM 模型均继承自此基类。
    """
    pass


# ============================================================================
# 枚举常量定义
# ============================================================================

# 任务状态
TASK_STATUS_PENDING = "pending"
TASK_STATUS_RUNNING = "running"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"
TASK_STATUSES = [TASK_STATUS_PENDING, TASK_STATUS_RUNNING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED]

# 调用类型
CALL_TYPE_LLM = "llm_call"
CALL_TYPE_TOOL = "tool_call"
CALL_TYPE_AGENT_DECISION = "agent_decision"
CALL_TYPE_AGENT_OUTPUT = "agent_output"
CALL_TYPES = [CALL_TYPE_LLM, CALL_TYPE_TOOL, CALL_TYPE_AGENT_DECISION, CALL_TYPE_AGENT_OUTPUT]

# 来源类型
SOURCE_TYPE_WEB = "web"
SOURCE_TYPE_DOCUMENT = "document"
SOURCE_TYPE_KNOWLEDGE_BASE = "knowledge_base"
SOURCE_TYPES = [SOURCE_TYPE_WEB, SOURCE_TYPE_DOCUMENT, SOURCE_TYPE_KNOWLEDGE_BASE]

# 来源可信度分类
CREDIBILITY_CATEGORY_OFFICIAL = "official"
CREDIBILITY_CATEGORY_AUTHORITATIVE_MEDIA = "authoritative_media"
CREDIBILITY_CATEGORY_NORMAL_WEB = "normal_web"
CREDIBILITY_CATEGORY_USER_UPLOAD = "user_upload"
CREDIBILITY_CATEGORIES = [
    CREDIBILITY_CATEGORY_OFFICIAL,
    CREDIBILITY_CATEGORY_AUTHORITATIVE_MEDIA,
    CREDIBILITY_CATEGORY_NORMAL_WEB,
    CREDIBILITY_CATEGORY_USER_UPLOAD,
]


# ============================================================================
# Task - 调研任务主表
# ============================================================================

class Task(Base):
    """
    调研任务主表。

    存储每个调研任务的核心信息，包括主题、深度、状态、进度等。
    通过 task_id 关联子任务、研究材料、报告、Token 用量等子表。

    状态流转：pending → running → (completed | failed)
    """
    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 调研主题，必填
    topic: Mapped[str] = mapped_column(String(500), nullable=False, comment="调研主题")
    # 调研深度：1=浅层概览, 2=标准调研, 3=深度调研, 4=全面调研, 5=极致深度
    depth: Mapped[int] = mapped_column(Integer, default=3, nullable=False, comment="调研深度(1-5)")
    # 任务状态：pending / running / completed / failed
    status: Mapped[str] = mapped_column(
        String(20), default=TASK_STATUS_PENDING, nullable=False, index=True,
        comment="任务状态"
    )
    # 进度百分比 0-100
    progress: Mapped[int] = mapped_column(Integer, default=0, nullable=False, comment="进度(0-100)")
    # 综合可信度评分 0-100，基于所有来源加权计算
    credibility_score: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="综合可信度评分(0-100)"
    )
    # 分布式追踪 ID，关联所有 Agent 调用
    trace_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True, comment="分布式追踪ID"
    )
    # 最终报告文件路径（Markdown）
    report_path: Mapped[Optional[str]] = mapped_column(
        String(500), nullable=True, comment="报告文件路径"
    )
    # 错误信息（任务失败时记录）
    error_message: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="错误信息"
    )
    # 时间戳
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False, comment="更新时间"
    )

    # 关联关系
    sub_tasks: Mapped[List["SubTask"]] = relationship(
        "SubTask", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )
    research_materials: Mapped[List["ResearchMaterial"]] = relationship(
        "ResearchMaterial", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )
    reports: Mapped[List["Report"]] = relationship(
        "Report", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )
    token_usages: Mapped[List["TokenUsage"]] = relationship(
        "TokenUsage", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )
    checkpoints: Mapped[List["Checkpoint"]] = relationship(
        "Checkpoint", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )
    trace_logs: Mapped[List["TraceLog"]] = relationship(
        "TraceLog", back_populates="task", cascade="all, delete-orphan", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Task(id={self.id}, topic='{self.topic[:30]}...', status='{self.status}')>"


# ============================================================================
# Checkpoint - LangGraph 检查点
# ============================================================================

class Checkpoint(Base):
    """
    LangGraph 工作流检查点表。

    保存每个 Agent 节点的状态快照，支持：
    - 任务中断后从最近检查点恢复
    - 工作流调试和审计
    - 状态回溯分析
    """
    __tablename__ = "checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    # LangGraph 节点名称（如 "planner", "researcher", "analyst", "writer"）
    node_name: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="节点名称"
    )
    # 序列化后的状态 JSON（整个 GraphState 的 JSON 快照）
    state_json: Mapped[str] = mapped_column(Text, nullable=False, comment="状态JSON快照")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="checkpoints")

    # 复合索引：加速按 task_id + node_name 查询最近检查点
    __table_args__ = (
        Index("ix_checkpoints_task_node", "task_id", "node_name"),
    )

    def __repr__(self) -> str:
        return f"<Checkpoint(task_id={self.task_id}, node='{self.node_name}')>"


# ============================================================================
# TraceLog - Agent 调用追踪日志
# ============================================================================

class TraceLog(Base):
    """
    Agent 调用追踪日志表。

    记录每一次 LLM 调用、工具调用、Agent 决策和输出的完整信息。
    包括输入/输出数据、Token 消耗、耗时、错误信息等。

    设计意图：
    - 实现全链路可观测性（Observability）
    - 支持成本分析和优化
    - 提供调试和审计能力
    """
    __tablename__ = "trace_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 全局追踪 ID
    trace_id: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True, comment="追踪ID"
    )
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    # Agent 名称（如 "PlannerAgent", "ResearchAgent", "AnalystAgent", "WriterAgent"）
    agent_name: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="Agent名称"
    )
    # 步骤类型：llm_call / tool_call / agent_decision / agent_output
    step_type: Mapped[str] = mapped_column(
        String(30), nullable=False, index=True, comment="步骤类型"
    )
    # 输入数据（JSON 字符串）
    input_data: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="输入数据JSON"
    )
    # 输出数据（JSON 字符串）
    output_data: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="输出数据JSON"
    )
    # 使用的模型名称
    model_name: Mapped[Optional[str]] = mapped_column(
        String(50), nullable=True, comment="模型名称"
    )
    # Token 统计
    input_tokens: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="输入Token数"
    )
    output_tokens: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="输出Token数"
    )
    # 本次调用成本（元）
    cost: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False, comment="调用成本(元)"
    )
    # 调用耗时（毫秒）
    duration_ms: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="耗时(毫秒)"
    )
    # 错误信息（调用失败时记录）
    error_info: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="错误信息"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="trace_logs")

    # 复合索引
    __table_args__ = (
        Index("ix_trace_logs_trace_task", "trace_id", "task_id"),
        Index("ix_trace_logs_task_agent", "task_id", "agent_name"),
    )

    def __repr__(self) -> str:
        return f"<TraceLog(trace_id='{self.trace_id}', agent='{self.agent_name}', step='{self.step_type}')>"


# ============================================================================
# SubTask - 子任务
# ============================================================================

class SubTask(Base):
    """
    子任务表。

    调研任务会被 Planner Agent 拆分为多个子任务，
    每个子任务有独立的研究方向和关键词，便于并行执行。
    """
    __tablename__ = "sub_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    # 子任务标题
    title: Mapped[str] = mapped_column(
        String(300), nullable=False, comment="子任务标题"
    )
    # 关键词列表（JSON 数组字符串，如 '["关键词1", "关键词2"]'）
    keywords: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="关键词JSON数组"
    )
    # 搜索方向描述
    search_direction: Mapped[Optional[str]] = mapped_column(
        String(500), nullable=True, comment="搜索方向"
    )
    # 子任务状态
    status: Mapped[str] = mapped_column(
        String(20), default=TASK_STATUS_PENDING, nullable=False, comment="子任务状态"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="sub_tasks")
    research_materials: Mapped[List["ResearchMaterial"]] = relationship(
        "ResearchMaterial", back_populates="sub_task", cascade="all, delete-orphan", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<SubTask(id={self.id}, title='{self.title[:30]}...', status='{self.status}')>"


# ============================================================================
# ResearchMaterial - 研究素材
# ============================================================================

class ResearchMaterial(Base):
    """
    研究素材表。

    存储从网页、文档、知识库等渠道收集的原始研究材料。
    每条材料记录来源、可信度、相关度等信息，供 Analyst Agent 综合分析。
    """
    __tablename__ = "research_materials"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    sub_task_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("sub_tasks.id", ondelete="SET NULL"), nullable=True, index=True,
        comment="关联子任务ID"
    )
    # 素材正文内容（可能很长）
    content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="素材内容"
    )
    # 来源 URL
    source_url: Mapped[Optional[str]] = mapped_column(
        String(2048), nullable=True, comment="来源URL"
    )
    # 来源标题
    source_title: Mapped[Optional[str]] = mapped_column(
        String(500), nullable=True, comment="来源标题"
    )
    # 来源类型：web / document / knowledge_base
    source_type: Mapped[str] = mapped_column(
        String(30), default=SOURCE_TYPE_WEB, nullable=False, comment="来源类型"
    )
    # 来源可信度评分 0-100
    source_credibility: Mapped[float] = mapped_column(
        Float, default=50.0, nullable=False, comment="来源可信度(0-100)"
    )
    # 与调研主题的相关度评分 0-1
    relevance_score: Mapped[float] = mapped_column(
        Float, default=0.5, nullable=False, comment="相关度评分(0-1)"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="research_materials")
    sub_task: Mapped[Optional["SubTask"]] = relationship("SubTask", back_populates="research_materials")

    # 索引
    __table_args__ = (
        Index("ix_materials_task_credibility", "task_id", "source_credibility"),
        Index("ix_materials_task_relevance", "task_id", "relevance_score"),
    )

    def __repr__(self) -> str:
        return f"<ResearchMaterial(id={self.id}, source='{self.source_title}', credibility={self.source_credibility})>"


# ============================================================================
# Report - 调研报告
# ============================================================================

class Report(Base):
    """
    调研报告表。

    存储由 Writer Agent 生成的最终报告。
    支持多版本管理（用户可要求重新生成）。
    """
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    # Markdown 格式的报告全文
    markdown_content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Markdown报告内容"
    )
    # PDF 文件路径
    pdf_path: Mapped[Optional[str]] = mapped_column(
        String(500), nullable=True, comment="PDF文件路径"
    )
    # 报告版本号（从 1 开始递增）
    version: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False, comment="版本号"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="reports")

    def __repr__(self) -> str:
        return f"<Report(task_id={self.task_id}, version={self.version})>"


# ============================================================================
# TokenUsage - Token 用量统计
# ============================================================================

class TokenUsage(Base):
    """
    Token 用量统计表。

    汇总每次 LLM 调用的 Token 消耗和成本。
    与 TraceLog 的区别：TraceLog 记录调用详情，TokenUsage 用于聚合统计。
    """
    __tablename__ = "token_usages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True,
        comment="关联任务ID"
    )
    # 模型名称
    model_name: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="模型名称"
    )
    # Token 统计
    input_tokens: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="输入Token数"
    )
    output_tokens: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="输出Token数"
    )
    # 成本（元）
    cost: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False, comment="成本(元)"
    )
    # 调用类型
    call_type: Mapped[str] = mapped_column(
        String(30), nullable=False, comment="调用类型"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )

    # 关联关系
    task: Mapped["Task"] = relationship("Task", back_populates="token_usages")

    # 索引
    __table_args__ = (
        Index("ix_token_usages_task_model", "task_id", "model_name"),
        Index("ix_token_usages_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<TokenUsage(task_id={self.task_id}, model='{self.model_name}', cost={self.cost})>"


# ============================================================================
# SourceCredibility - 来源可信度评分
# ============================================================================

class SourceCredibility(Base):
    """
    来源可信度评分表。

    维护域名级别的可信度评分，作为 ResearchMaterial.source_credibility 的计算基础。
    初始数据通过 migrations 种子脚本填充。

    评分机制：
    - official（官方来源）：90-100 分，如 .gov.cn、.edu.cn
    - authoritative_media（权威媒体）：80-95 分，如新华网、人民网
    - normal_web（普通网页）：50-80 分
    - user_upload（用户上传）：30-60 分
    """
    __tablename__ = "source_credibility"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 域名（如 "github.com", "cnki.net"）
    domain: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True, comment="域名"
    )
    # 可信度评分 (0-100)
    credibility_score: Mapped[float] = mapped_column(
        Float, default=50.0, nullable=False, comment="可信度评分(0-100)"
    )
    # 来源分类
    category: Mapped[str] = mapped_column(
        String(30), default=CREDIBILITY_CATEGORY_NORMAL_WEB, nullable=False,
        comment="来源分类"
    )
    # 引用计数（该域名被系统引用的总次数，用于动态调整评分）
    source_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="引用计数"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False, comment="更新时间"
    )

    def __repr__(self) -> str:
        return f"<SourceCredibility(domain='{self.domain}', score={self.credibility_score}, category='{self.category}')>"


# ============================================================================
# Document - 用户上传文档
# ============================================================================

class Document(Base):
    """
    用户上传文档表。

    记录用户上传的研究文档元信息，包括文件类型、分块数量等。
    文档内容经解析后被拆分为 chunk 存入向量数据库。
    """
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 原始文件名
    filename: Mapped[str] = mapped_column(
        String(255), nullable=False, comment="原始文件名"
    )
    # 服务端存储路径
    file_path: Mapped[str] = mapped_column(
        String(500), nullable=False, comment="文件存储路径"
    )
    # 文件类型扩展名
    file_type: Mapped[str] = mapped_column(
        String(20), nullable=False, comment="文件类型"
    )
    # 文档分块数量
    chunk_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="分块数量"
    )
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="上传时间"
    )

    def __repr__(self) -> str:
        return f"<Document(id={self.id}, filename='{self.filename}', chunks={self.chunk_count})>"


# ============================================================================
# CacheEntry - 查询缓存
# ============================================================================

class CacheEntry(Base):
    """
    查询缓存表。

    缓存 LLM 查询结果，避免重复调用浪费 Token。
    使用 SHA256 哈希的标准化查询文本作为键。

    缓存策略：
    - 默认 TTL 1小时
    - 最大 1000 条（LRU 淘汰在应用层实现）
    - 跨服务重启持久化（存在 SQLite 中）
    """
    __tablename__ = "cache_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # SHA256 哈希值（64 位十六进制字符串）
    query_hash: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True, comment="查询哈希(SHA256)"
    )
    # 原始查询文本
    query_text: Mapped[str] = mapped_column(
        Text, nullable=False, comment="查询文本"
    )
    # 缓存结果（JSON 字符串）
    result_json: Mapped[str] = mapped_column(
        Text, nullable=False, comment="结果JSON"
    )
    # 命中次数（用于统计缓存有效性）
    hit_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="命中次数"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, comment="创建时间"
    )
    # 过期时间
    expires_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, comment="过期时间"
    )

    # 索引：加速过期清理
    __table_args__ = (
        Index("ix_cache_expires", "expires_at"),
    )

    def __repr__(self) -> str:
        return f"<CacheEntry(hash='{self.query_hash[:16]}...', hits={self.hit_count})>"
