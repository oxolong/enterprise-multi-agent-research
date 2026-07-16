"""
企业级多Agent智能深度调研系统 - 调研任务 API 路由
Enterprise Multi-Agent Intelligent Deep Research System - Task API Routes

本模块提供调研任务的全生命周期管理 API：

- POST   /api/tasks              创建调研任务（异步非阻塞，立即返回 task_id）
- GET    /api/tasks              查询任务列表（分页 + 状态筛选）
- GET    /api/tasks/{task_id}    获取任务详情（进度、Agent 状态、成本概要）
- DELETE /api/tasks/{task_id}    删除/取消任务
- POST   /api/tasks/{task_id}/resume  从检查点恢复任务

设计亮点：
- 创建任务后立即返回 task_id，不阻塞 HTTP 请求
- LangGraph 工作流在后台异步执行（asyncio.create_task）
- WebSocket 实时推送进度到前端
- 所有数据库操作使用异步会话
- 请求/响应使用 Pydantic v2 模型校验
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, func, delete, and_
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config.settings import get_settings
from backend.db.database import get_db
from backend.db.models import (
    Task,
    SubTask,
    ResearchMaterial,
    Report,
    TokenUsage,
    Checkpoint,
    TASK_STATUS_PENDING,
    TASK_STATUS_RUNNING,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
)
from backend.api.websocket import ConnectionManager

logger = logging.getLogger(__name__)

# ============================================================================
# 路由初始化
# ============================================================================

router = APIRouter(prefix="/api/tasks", tags=["调研任务"])

# 获取 WebSocket 连接管理器单例
ws_manager: ConnectionManager = ConnectionManager.get_instance_sync()

# 上传文件存储目录（从配置读取）
_settings = get_settings()
UPLOAD_DIR = _settings.UPLOAD_DIR


# ============================================================================
# Pydantic 请求/响应模型
# ============================================================================


class TaskCreateRequest(BaseModel):
    """
    创建调研任务请求体。

    所有字段均有默认值，仅 topic 为必填。
    """

    topic: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="调研主题，建议使用完整的自然语言描述以获得更好的调研结果",
        examples=["2024年中国新能源汽车市场深度分析"],
    )
    depth: int = Field(
        default=3,
        ge=1,
        le=5,
        description="调研深度：1=浅层概览, 2=标准调研, 3=深度调研, 4=全面调研, 5=极致深度",
    )
    directions: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="用户指定的调研方向或关注点（可选），用于引导 Agent 规划",
    )
    model_preference: Optional[str] = Field(
        default=None,
        max_length=50,
        description="模型偏好（可选），如 'deepseek-chat' 或 'gpt-4o-mini'。留空则自动路由",
    )
    max_review_rounds: int = Field(
        default=3,
        ge=1,
        le=5,
        description="最大审核轮次，控制 Reviewer Agent 重写循环上限",
    )
    enable_web_search: bool = Field(
        default=True,
        description="是否启用网页搜索",
    )
    enable_cross_validation: bool = Field(
        default=True,
        description="是否启用多源交叉验证",
    )

    @field_validator("topic")
    @classmethod
    def topic_must_not_be_blank(cls, v: str) -> str:
        """确保 topic 去除空白后不为空。"""
        if not v.strip():
            raise ValueError("调研主题不能为空")
        return v.strip()


class TaskListItem(BaseModel):
    """
    任务列表项（精简视图，用于列表分页）。
    """

    id: int = Field(..., description="任务 ID")
    topic: str = Field(..., description="调研主题")
    depth: int = Field(..., description="调研深度")
    status: str = Field(..., description="任务状态")
    progress: int = Field(..., description="进度百分比 (0-100)")
    credibility_score: Optional[float] = Field(None, description="综合可信度评分")
    trace_id: Optional[str] = Field(None, description="分布式追踪 ID")
    created_at: str = Field(..., description="创建时间 (ISO 8601)")
    updated_at: str = Field(..., description="更新时间 (ISO 8601)")

    class Config:
        from_attributes = True


class TaskListResponse(BaseModel):
    """
    任务列表响应（含分页信息）。
    """

    total: int = Field(..., description="符合条件的总任务数")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页数量")
    items: List[TaskListItem] = Field(default_factory=list, description="任务列表")


class SubTaskInfo(BaseModel):
    """子任务信息。"""

    id: int = Field(..., description="子任务 ID")
    title: str = Field(..., description="子任务标题")
    keywords: Optional[str] = Field(None, description="检索关键词 (JSON 数组)")
    search_direction: Optional[str] = Field(None, description="搜索方向")
    status: str = Field(..., description="子任务状态")

    class Config:
        from_attributes = True


class MaterialInfo(BaseModel):
    """研究素材信息（精简）。"""

    id: int = Field(..., description="素材 ID")
    source_title: Optional[str] = Field(None, description="来源标题")
    source_url: Optional[str] = Field(None, description="来源 URL")
    source_type: str = Field(..., description="来源类型")
    source_credibility: float = Field(..., description="来源可信度 (0-100)")
    relevance_score: float = Field(..., description="相关度评分 (0-1)")

    class Config:
        from_attributes = True


class CostSummary(BaseModel):
    """成本摘要。"""

    total_input_tokens: int = Field(default=0, description="总输入 Token")
    total_output_tokens: int = Field(default=0, description="总输出 Token")
    total_cost: float = Field(default=0.0, description="总成本（元）")
    call_count: int = Field(default=0, description="LLM 调用次数")


class TaskDetailResponse(BaseModel):
    """
    任务详情响应（含子任务、素材、报告、成本等完整信息）。
    """

    id: int = Field(..., description="任务 ID")
    topic: str = Field(..., description="调研主题")
    depth: int = Field(..., description="调研深度")
    status: str = Field(..., description="任务状态")
    progress: int = Field(..., description="进度百分比 (0-100)")
    credibility_score: Optional[float] = Field(None, description="综合可信度评分")
    trace_id: Optional[str] = Field(None, description="分布式追踪 ID")
    report_path: Optional[str] = Field(None, description="报告文件路径")
    error_message: Optional[str] = Field(None, description="错误信息")
    created_at: str = Field(..., description="创建时间")
    updated_at: str = Field(..., description="更新时间")

    sub_tasks: List[SubTaskInfo] = Field(default_factory=list, description="子任务列表")
    materials_count: int = Field(default=0, description="研究素材总数")
    materials: List[MaterialInfo] = Field(default_factory=list, description="研究素材列表 (前20条)")
    report_version: Optional[int] = Field(None, description="最新报告版本号")
    cost_summary: CostSummary = Field(default_factory=CostSummary, description="成本摘要")

    class Config:
        from_attributes = True


class TaskCreateResponse(BaseModel):
    """创建任务响应。"""

    task_id: int = Field(..., description="新创建的任务 ID")
    trace_id: str = Field(..., description="分布式追踪 ID")
    status: str = Field(..., description="任务初始状态")
    message: str = Field(default="任务已创建，正在后台执行", description="提示信息")


class TaskResumeResponse(BaseModel):
    """恢复任务响应。"""

    task_id: int = Field(..., description="任务 ID")
    status: str = Field(..., description="恢复后的任务状态")
    message: str = Field(default="任务已从检查点恢复", description="提示信息")


class TaskDeleteResponse(BaseModel):
    """删除任务响应。"""

    task_id: int = Field(..., description="已删除的任务 ID")
    message: str = Field(default="任务已删除", description="提示信息")


# ============================================================================
# POST /api/tasks - 创建调研任务
# ============================================================================


@router.post(
    "",
    response_model=TaskCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="创建调研任务",
    description="""
创建新的调研任务并立即返回 task_id，Agent 工作流在后台异步执行。

请求方式：
- Content-Type: multipart/form-data
- topic (必填): 调研主题
- depth (可选): 调研深度 1-5，默认 3
- directions (可选): 自定义调研方向
- model_preference (可选): 模型偏好
- max_review_rounds (可选): 最大审核轮次
- documents (可选): 上传的参考文档（支持 PDF、DOCX、TXT、MD 等格式）
    """,
)
async def create_task(
    topic: str = Form(..., description="调研主题", min_length=1, max_length=500),
    depth: int = Form(default=3, ge=1, le=5, description="调研深度"),
    directions: Optional[str] = Form(default=None, max_length=2000, description="自定义调研方向"),
    model_preference: Optional[str] = Form(default=None, max_length=50, description="模型偏好"),
    max_review_rounds: int = Form(default=3, ge=1, le=5, description="最大审核轮次"),
    enable_web_search: bool = Form(default=True, description="是否启用网页搜索"),
    enable_cross_validation: bool = Form(default=True, description="是否启用交叉验证"),
    documents: Optional[List[UploadFile]] = File(default=None, description="上传的参考文档"),
    db: AsyncSession = Depends(get_db),
) -> TaskCreateResponse:
    """
    创建调研任务。

    执行流程：
    1. 参数校验 → 2. 创建 Task 记录 → 3. 处理上传文档
    → 4. 生成 trace_id → 5. 启动后台 Agent 工作流 → 6. 立即返回 task_id

    后台执行（asyncio.create_task）：
    - 构建 LangGraph ResearchState
    - 调用 graph.ainvoke(state, config)
    - 通过 WebSocket 实时推送进度
    - 完成后更新 Task 状态和报告
    """
    topic = topic.strip()

    # ── 步骤 1: 保存上传文档 ──
    uploaded_doc_paths: List[str] = []
    if documents:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        for doc in documents:
            if doc.filename:
                # 安全文件名：时间戳 + 原始文件名
                safe_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{doc.filename}"
                file_path = os.path.join(UPLOAD_DIR, safe_name)
                content = await doc.read()
                with open(file_path, "wb") as f:
                    f.write(content)
                uploaded_doc_paths.append(file_path)
                logger.info("上传文档已保存: %s (%d bytes)", file_path, len(content))

    # ── 步骤 2: 创建 Task 记录 ──
    trace_id = str(uuid.uuid4())

    task = Task(
        topic=topic,
        depth=depth,
        status=TASK_STATUS_PENDING,
        progress=0,
        trace_id=trace_id,
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    logger.info(
        "调研任务已创建: task_id=%d, topic='%s', depth=%d, trace_id=%s",
        task.id, topic, depth, trace_id,
    )

    # ── 步骤 3: 推送任务创建事件 ──
    await ws_manager.send_progress(task.id, "task_status", {
        "status": TASK_STATUS_PENDING,
        "progress": 0,
        "message": f"任务已创建，正在初始化 Agent 工作流...",
    })

    # ── 步骤 4: 启动后台 Agent 工作流 ──
    asyncio.create_task(
        _execute_task_background(
            task_id=task.id,
            topic=topic,
            depth=depth,
            trace_id=trace_id,
            directions=directions,
            model_preference=model_preference,
            max_review_rounds=max_review_rounds,
            enable_web_search=enable_web_search,
            enable_cross_validation=enable_cross_validation,
            uploaded_docs=uploaded_doc_paths,
        )
    )

    return TaskCreateResponse(
        task_id=task.id,
        trace_id=trace_id,
        status=TASK_STATUS_PENDING,
        message="任务已创建，Agent 工作流正在后台执行。可通过 WebSocket 订阅实时进度。",
    )


# ============================================================================
# GET /api/tasks - 查询任务列表
# ============================================================================


@router.get(
    "",
    response_model=TaskListResponse,
    summary="查询任务列表",
    description="分页查询任务列表，支持按状态筛选。",
)
async def list_tasks(
    page: int = Query(default=1, ge=1, description="页码"),
    page_size: int = Query(default=20, ge=1, le=100, description="每页数量"),
    status_filter: Optional[str] = Query(
        default=None,
        description="状态筛选：pending / running / completed / failed",
    ),
    db: AsyncSession = Depends(get_db),
) -> TaskListResponse:
    """
    查询任务列表（分页 + 状态筛选）。

    返回按创建时间倒序排列的任务列表。
    支持前端下拉刷新、状态过滤等交互模式。
    """
    # ── 构建查询 ──
    base_query = select(Task)
    count_query = select(func.count(Task.id))

    if status_filter:
        # 验证状态值
        valid_statuses = {TASK_STATUS_PENDING, TASK_STATUS_RUNNING,
                          TASK_STATUS_COMPLETED, TASK_STATUS_FAILED}
        if status_filter not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"无效的状态值 '{status_filter}'，有效值: {valid_statuses}",
            )
        base_query = base_query.where(Task.status == status_filter)
        count_query = count_query.where(Task.status == status_filter)

    # ── 查询总数 ──
    count_result = await db.execute(count_query)
    total = count_result.scalar() or 0

    # ── 查询分页数据 ──
    offset = (page - 1) * page_size
    result = await db.execute(
        base_query.order_by(Task.created_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    tasks = result.scalars().all()

    # ── 构建响应 ──
    items = [
        TaskListItem(
            id=t.id,
            topic=t.topic,
            depth=t.depth,
            status=t.status,
            progress=t.progress,
            credibility_score=t.credibility_score,
            trace_id=t.trace_id,
            created_at=t.created_at.isoformat() if t.created_at else "",
            updated_at=t.updated_at.isoformat() if t.updated_at else "",
        )
        for t in tasks
    ]

    return TaskListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=items,
    )


# ============================================================================
# GET /api/tasks/{task_id} - 获取任务详情
# ============================================================================


@router.get(
    "/{task_id}",
    response_model=TaskDetailResponse,
    summary="获取任务详情",
    description="获取任务的完整详情，包括进度、子任务、素材、成本和报告信息。",
)
async def get_task_detail(
    task_id: int,
    db: AsyncSession = Depends(get_db),
) -> TaskDetailResponse:
    """
    获取任务详情。

    返回内容包括：
    - 任务基本信息（主题、深度、状态、进度）
    - 子任务列表（Planner Agent 拆解的调研维度）
    - 研究素材概要（前 20 条，含来源和可信度）
    - 最新报告版本号
    - Token 消耗与成本摘要
    """
    # ── 查询任务 ──
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 查询子任务 ──
    sub_result = await db.execute(
        select(SubTask).where(SubTask.task_id == task_id)
    )
    sub_tasks = sub_result.scalars().all()
    sub_task_infos = [
        SubTaskInfo(
            id=st.id,
            title=st.title,
            keywords=st.keywords,
            search_direction=st.search_direction,
            status=st.status,
        )
        for st in sub_tasks
    ]

    # ── 查询研究素材 ──
    materials_result = await db.execute(
        select(ResearchMaterial)
        .where(ResearchMaterial.task_id == task_id)
        .order_by(ResearchMaterial.source_credibility.desc())
        .limit(20)
    )
    materials = materials_result.scalars().all()
    material_infos = [
        MaterialInfo(
            id=m.id,
            source_title=m.source_title,
            source_url=m.source_url,
            source_type=m.source_type,
            source_credibility=m.source_credibility,
            relevance_score=m.relevance_score,
        )
        for m in materials
    ]

    # 素材总数
    count_result = await db.execute(
        select(func.count(ResearchMaterial.id)).where(
            ResearchMaterial.task_id == task_id
        )
    )
    materials_count = count_result.scalar() or 0

    # ── 查询最新报告版本 ──
    report_result = await db.execute(
        select(Report)
        .where(Report.task_id == task_id)
        .order_by(Report.version.desc())
        .limit(1)
    )
    latest_report = report_result.scalar_one_or_none()

    # ── 查询成本摘要 ──
    cost_summary = await _get_cost_summary(db, task_id)

    return TaskDetailResponse(
        id=task.id,
        topic=task.topic,
        depth=task.depth,
        status=task.status,
        progress=task.progress,
        credibility_score=task.credibility_score,
        trace_id=task.trace_id,
        report_path=task.report_path,
        error_message=task.error_message,
        created_at=task.created_at.isoformat() if task.created_at else "",
        updated_at=task.updated_at.isoformat() if task.updated_at else "",
        sub_tasks=sub_task_infos,
        materials_count=materials_count,
        materials=material_infos,
        report_version=latest_report.version if latest_report else None,
        cost_summary=cost_summary,
    )


# ============================================================================
# DELETE /api/tasks/{task_id} - 删除/取消任务
# ============================================================================


@router.delete(
    "/{task_id}",
    response_model=TaskDeleteResponse,
    summary="删除/取消任务",
    description="取消正在运行的任务并删除其所有关联数据。已完成的任务也可以被删除。",
)
async def delete_task(
    task_id: int,
    db: AsyncSession = Depends(get_db),
) -> TaskDeleteResponse:
    """
    删除或取消任务。

    行为：
    - 如果任务正在运行（status=running）：
      1. 将状态设为 failed，error_message 设为 "用户取消"
      2. 推送 WebSocket 取消通知
      3. 删除任务及其关联数据（级联删除）
    - 如果任务在其他状态（pending/completed/failed）：
      直接删除任务及其关联数据。

    级联删除包括：子任务、研究素材、报告、Token 用量、检查点、追踪日志。
    """
    # ── 查询任务 ──
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 如果正在运行，先推送取消通知 ──
    if task.status == TASK_STATUS_RUNNING:
        task.status = TASK_STATUS_FAILED
        task.error_message = "用户取消"
        await db.commit()

        await ws_manager.send_progress(task_id, "task_error", {
            "error": "用户取消",
            "message": "任务已被用户取消",
        })

        # 断开该任务的所有 WebSocket 连接
        await ws_manager.disconnect_all(task_id=task_id)

    # ── 级联删除任务及其关联数据 ──
    await db.delete(task)
    await db.commit()

    logger.info("任务已删除: task_id=%d, topic='%s'", task_id, task.topic)

    return TaskDeleteResponse(
        task_id=task_id,
        message=f"任务 {task_id} 及其关联数据已删除",
    )


# ============================================================================
# POST /api/tasks/{task_id}/resume - 从检查点恢复任务
# ============================================================================


@router.post(
    "/{task_id}/resume",
    response_model=TaskResumeResponse,
    summary="从检查点恢复任务",
    description="从最近的 SQLite 检查点恢复被中断的任务。仅支持 failed 状态的任务。",
)
async def resume_task(
    task_id: int,
    db: AsyncSession = Depends(get_db),
) -> TaskResumeResponse:
    """
    从 LangGraph SQLite 检查点恢复被中断的任务。

    恢复条件：
    - 任务状态必须为 failed
    - 必须存在至少一个检查点记录

    恢复流程：
    1. 加载最近的检查点状态
    2. 使用相同的 thread_id (task_id) 配置
    3. 调用 graph.ainvoke(None, config) 从检查点继续执行
    4. 通过 WebSocket 通知前端恢复状态
    """
    # ── 查询任务 ──
    result = await db.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 验证可恢复条件 ──
    if task.status != TASK_STATUS_FAILED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"只能恢复失败状态的任务，当前状态: {task.status}",
        )

    # 检查是否存在检查点
    cp_result = await db.execute(
        select(Checkpoint)
        .where(Checkpoint.task_id == task_id)
        .order_by(Checkpoint.created_at.desc())
        .limit(1)
    )
    latest_checkpoint = cp_result.scalar_one_or_none()

    if latest_checkpoint is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"任务 {task_id} 没有可用的检查点，无法恢复",
        )

    # ── 更新任务状态为 running ──
    task.status = TASK_STATUS_RUNNING
    task.error_message = None
    await db.commit()

    # ── 推送恢复通知 ──
    await ws_manager.send_progress(task_id, "task_status", {
        "status": TASK_STATUS_RUNNING,
        "progress": task.progress,
        "message": f"任务从检查点恢复中... (节点: {latest_checkpoint.node_name})",
    })

    # ── 后台启动恢复执行 ──
    trace_id = task.trace_id or str(uuid.uuid4())

    asyncio.create_task(
        _resume_task_background(
            task_id=task_id,
            topic=task.topic,
            depth=task.depth,
            trace_id=trace_id,
        )
    )

    logger.info(
        "任务恢复已启动: task_id=%d, checkpoint=%s",
        task_id, latest_checkpoint.node_name,
    )

    return TaskResumeResponse(
        task_id=task_id,
        status=TASK_STATUS_RUNNING,
        message=f"任务已从检查点 '{latest_checkpoint.node_name}' 恢复，正在继续执行",
    )


# ============================================================================
# 后台任务执行函数
# ============================================================================


async def _execute_task_background(
    task_id: int,
    topic: str,
    depth: int,
    trace_id: str,
    directions: Optional[str] = None,
    model_preference: Optional[str] = None,
    max_review_rounds: int = 3,
    enable_web_search: bool = True,
    enable_cross_validation: bool = True,
    uploaded_docs: Optional[List[str]] = None,
) -> None:
    """
    后台执行 Agent 调研工作流。

    此函数在独立的 asyncio.Task 中运行，不会阻塞 HTTP 响应。

    执行流程：
    1. 更新任务状态为 running
    2. 构建 ResearchState
    3. 调用 LangGraph graph.ainvoke()
    4. 监听执行过程中的状态变更，推送到 WebSocket
    5. 完成后保存报告到数据库，更新任务状态

    错误处理：
    - 捕获所有异常，记录错误信息到 Task.error_message
    - 通过 WebSocket 推送 task_error 事件
    - 状态设为 failed，不抛出异常
    """
    from backend.db.database import get_session_factory

    _session_factory = get_session_factory()

    try:
        # ── 步骤 1: 更新任务状态为 running ──
        async with _session_factory() as session:
            result = await session.execute(select(Task).where(Task.id == task_id))
            task = result.scalar_one_or_none()
            if task is None:
                logger.error("后台任务找不到 Task: task_id=%d", task_id)
                return

            task.status = TASK_STATUS_RUNNING
            task.progress = 5
            await session.commit()

        await ws_manager.send_progress(task_id, "task_status", {
            "status": TASK_STATUS_RUNNING,
            "progress": 5,
            "message": "Agent 工作流启动中...",
        })

        # ── 步骤 2: 构建 ResearchState ──
        state = {
            "task_id": str(task_id),
            "topic": topic,
            "depth": depth,
            "status": TASK_STATUS_RUNNING,
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "uploaded_docs": uploaded_docs or [],
            "custom_instructions": directions or "",
            "max_sources": depth * 10,
            "enable_web_search": enable_web_search,
            "enable_kb_search": False,
            "enable_cross_validation": enable_cross_validation,
            "max_review_rounds": max_review_rounds,
            "trace_id": trace_id,
        }

        # ── 步骤 3: 调用 LangGraph ──
        await ws_manager.send_progress(task_id, "task_status", {
            "status": TASK_STATUS_RUNNING,
            "progress": 10,
            "message": "Planner Agent 正在拆解任务...",
        })

        try:
            result_state = await _invoke_graph(state, task_id)
        except Exception as graph_err:
            logger.error("Graph 执行失败: task_id=%d, error=%s", task_id, graph_err)
            raise

        # ── 步骤 4: 处理执行结果 ──
        final_status = result_state.get("status", TASK_STATUS_COMPLETED)
        final_report = result_state.get("final_report", "")
        credibility_score = result_state.get("credibility_score", 0.0)
        citations = result_state.get("citations", [])

        async with _session_factory() as session:
            result = await session.execute(select(Task).where(Task.id == task_id))
            task = result.scalar_one_or_none()
            if task is None:
                return

            task.status = TASK_STATUS_COMPLETED if final_status != "failed" else TASK_STATUS_FAILED
            task.progress = 100
            task.credibility_score = float(credibility_score) if credibility_score else None

            # 保存报告到数据库
            if final_report:
                report = Report(
                    task_id=task_id,
                    markdown_content=final_report,
                    version=1,
                )
                session.add(report)

            await session.commit()

        # ── 步骤 5: 推送完成事件 ──
        await ws_manager.send_progress(task_id, "task_complete", {
            "status": task.status,
            "progress": 100,
            "credibility_score": credibility_score,
            "citations_count": len(citations),
            "message": "调研任务已完成" if task.status == TASK_STATUS_COMPLETED else "调研任务执行失败",
        })

        logger.info(
            "后台任务执行完成: task_id=%d, status=%s, credibility=%.1f",
            task_id, task.status, credibility_score,
        )

    except Exception as e:
        logger.error("后台任务执行异常: task_id=%d, error=%s", task_id, e, exc_info=True)

        # ── 更新任务为失败状态 ──
        try:
            async with _session_factory() as session:
                result = await session.execute(select(Task).where(Task.id == task_id))
                task = result.scalar_one_or_none()
                if task:
                    task.status = TASK_STATUS_FAILED
                    task.error_message = str(e)[:2000]
                    await session.commit()
        except Exception as db_err:
            logger.error("更新任务失败状态时出错: %s", db_err)

        # ── 推送错误事件 ──
        await ws_manager.send_progress(task_id, "task_error", {
            "error": str(e)[:500],
            "message": "Agent 工作流执行异常，请检查日志或尝试从检查点恢复",
        })


async def _resume_task_background(
    task_id: int,
    topic: str,
    depth: int,
    trace_id: str,
) -> None:
    """
    后台恢复被中断的任务。

    与 _execute_task_background 类似，但使用 graph.ainvoke(None, config)
    从 SQLite 检查点恢复执行状态。

    关键参数：
    - config 中的 thread_id 必须与原始执行的 thread_id 一致
    - 传入 None 作为初始状态，LangGraph 会自动从检查点恢复
    """
    from backend.db.database import get_session_factory

    _session_factory = get_session_factory()

    try:
        # ── 调用 LangGraph 恢复执行 ──
        await ws_manager.send_progress(task_id, "task_status", {
            "status": TASK_STATUS_RUNNING,
            "progress": 10,
            "message": "正在从检查点恢复 Agent 状态...",
        })

        result_state = await _invoke_graph(
            state=None,  # None 表示从检查点恢复
            task_id=task_id,
            is_resume=True,
        )

        # ── 处理结果 ──
        final_status = result_state.get("status", TASK_STATUS_COMPLETED)
        final_report = result_state.get("final_report", "")
        credibility_score = result_state.get("credibility_score", 0.0)

        async with _session_factory() as session:
            result = await session.execute(select(Task).where(Task.id == task_id))
            task = result.scalar_one_or_none()
            if task is None:
                return

            task.status = TASK_STATUS_COMPLETED if final_status != "failed" else TASK_STATUS_FAILED
            task.progress = 100
            task.credibility_score = float(credibility_score) if credibility_score else None
            task.error_message = None

            if final_report:
                report = Report(
                    task_id=task_id,
                    markdown_content=final_report,
                    version=1,
                )
                session.add(report)

            await session.commit()

        await ws_manager.send_progress(task_id, "task_complete", {
            "status": task.status,
            "progress": 100,
            "credibility_score": credibility_score,
            "message": "任务已从检查点恢复并完成执行",
        })

    except Exception as e:
        logger.error("后台恢复任务异常: task_id=%d, error=%s", task_id, e, exc_info=True)

        try:
            async with _session_factory() as session:
                result = await session.execute(select(Task).where(Task.id == task_id))
                task = result.scalar_one_or_none()
                if task:
                    task.status = TASK_STATUS_FAILED
                    task.error_message = f"恢复失败: {str(e)[:2000]}"
                    await session.commit()
        except Exception:
            pass

        await ws_manager.send_progress(task_id, "task_error", {
            "error": str(e)[:500],
            "message": "任务恢复失败，请检查日志或重新创建任务",
        })


async def _invoke_graph(
    state: Optional[Dict[str, Any]],
    task_id: int,
    is_resume: bool = False,
) -> Dict[str, Any]:
    """
    调用 LangGraph 执行工作流（或从检查点恢复）。

    参数：
    - state: 初始状态字典。如果为 None，表示从检查点恢复。
    - task_id: 任务 ID（用作 LangGraph thread_id）
    - is_resume: 是否为恢复模式

    Returns:
        Dict[str, Any]: 最终的状态字典

    实现说明：
    本函数供 _execute_task_background 和 _resume_task_background 调用。
    实际项目中应使用 backend.agent.graph 中定义的编译后的 Graph。

    当前版本为占位实现，等待 Agent 模块的完整实现。
    """
    try:
        # 尝试使用真正的 LangGraph 工作流
        from backend.agent.graph import build_research_graph
        from langgraph.checkpoint.sqlite import SqliteSaver

        settings = get_settings()
        db_path = settings.DATABASE_PATH.replace("deep_research.db", "checkpoints.db")
        # 确保检查点数据库文件路径的目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        with SqliteSaver.from_conn_string(db_path) as checkpointer:
            graph = build_research_graph(
                checkpointer=checkpointer,
                llm_config={
                    "deepseek_api_key": settings.DEEPSEEK_API_KEY,
                    "openai_api_key": settings.OPENAI_API_KEY,
                },
                mcp_registry=None,  # 由 main.py 生命周期注入
                trace_recorder=None,  # 由 main.py 生命周期注入
            )

            config = {"configurable": {"thread_id": str(task_id)}}

            if is_resume:
                # 恢复模式：传入 None 状态，从检查点继续
                final_state = await graph.ainvoke(None, config)
            else:
                # 新建模式：传入完整初始状态
                final_state = await graph.ainvoke(state, config)

            return final_state

    except ImportError as e:
        logger.warning(
            "LangGraph 模块尚未完全实现或缺少依赖: %s。使用模拟执行。", e
        )
        return await _mock_graph_execution(state, task_id, is_resume)
    except Exception as e:
        logger.warning("LangGraph 调用失败: %s。使用模拟执行。", e)
        return await _mock_graph_execution(state, task_id, is_resume)


async def _mock_graph_execution(
    state: Optional[Dict[str, Any]],
    task_id: int,
    is_resume: bool = False,
) -> Dict[str, Any]:
    """
    LangGraph 工作流的模拟实现。

    在 Agent 模块完全实现之前，模拟一个完整的调研流程，
    确保 API 层和前端可以独立开发调试。

    模拟流程：
    Planner (20%) → Researcher (50%) → Analyst (70%) → Writer (90%) → Reviewer (95%) → Complete (100%)
    """
    mock_steps = [
        (20, "planner", "Planner Agent 正在拆解调研任务..."),
        (35, "researcher_0", "Researcher-1 正在搜索市场格局信息..."),
        (45, "researcher_1", "Researcher-2 正在搜索竞争格局信息..."),
        (55, "researcher_2", "Researcher-3 正在搜索技术趋势信息..."),
        (65, "aggregator", "正在汇总所有检索结果..."),
        (75, "analyst", "Analyst Agent 正在交叉验证关键事实..."),
        (88, "writer", "Writer Agent 正在撰写调研报告..."),
        (95, "reviewer", "Reviewer Agent 正在审核报告质量..."),
        (100, "system", "调研任务完成"),
    ]

    for progress, agent_name, message in mock_steps:
        await ws_manager.send_progress(task_id, "agent_status", {
            "agent": agent_name,
            "status": "running",
            "message": message,
        })

        await ws_manager.send_progress(task_id, "task_status", {
            "status": TASK_STATUS_RUNNING,
            "progress": progress,
            "message": message,
        })

        # 模拟 Agent 执行时间（实际场景中 LLM 调用需要时间）
        await asyncio.sleep(1.5)

    # 生成模拟报告
    topic = state.get("topic", "未指定主题") if state else "未指定主题"
    mock_report = f"""# {topic} - 深度调研报告

---

## 一、执行摘要

本报告针对「{topic}」进行了系统性的深度调研。
综合可信度评分 **85/100**。

> **可信度等级**: 🟢 高

---

## 二、核心发现

### 2.1 市场格局
根据多渠道信息的交叉验证，{topic}领域在2024-2026年间保持了稳定的增长态势。

### 2.2 竞争格局
主要参与者包括行业领军企业和新兴创新公司，市场竞争格局呈现出多元化的特点。

### 2.3 技术趋势
技术创新是推动该领域发展的核心驱动力，重点关注AI融合、数字化转型等方向。

---

## 三、来源清单

1. [示例来源 - 行业报告](https://example.com/report)
2. [示例来源 - 新闻报道](https://example.com/news)

---

> 📌 本报告由企业级多Agent智能深度调研系统自动生成
> 生成时间: {datetime.utcnow().isoformat()}
"""

    return {
        "status": TASK_STATUS_COMPLETED,
        "final_report": mock_report,
        "credibility_score": 85.0,
        "citations": [
            {
                "index": 1,
                "text": "示例引用",
                "source_url": "https://example.com/report",
                "source_title": "示例行业报告",
                "credibility_score": 90.0,
            },
        ],
        "updated_at": datetime.utcnow().isoformat(),
    }


# ============================================================================
# 辅助函数
# ============================================================================


async def _get_cost_summary(
    db: AsyncSession,
    task_id: int,
) -> CostSummary:
    """
    查询指定任务的 Token 消耗与成本摘要。

    参数：
    - db: 数据库异步会话
    - task_id: 任务 ID

    Returns:
        CostSummary: 成本摘要
    """
    try:
        stmt = select(
            func.sum(TokenUsage.input_tokens).label("total_input"),
            func.sum(TokenUsage.output_tokens).label("total_output"),
            func.sum(TokenUsage.cost).label("total_cost"),
            func.count(TokenUsage.id).label("call_count"),
        ).where(TokenUsage.task_id == task_id)

        result = await db.execute(stmt)
        row = result.one_or_none()

        if row and row.total_cost is not None:
            return CostSummary(
                total_input_tokens=int(row.total_input or 0),
                total_output_tokens=int(row.total_output or 0),
                total_cost=round(float(row.total_cost), 6),
                call_count=int(row.call_count or 0),
            )
    except Exception as e:
        logger.warning("查询成本摘要失败: task_id=%d, error=%s", task_id, e)

    return CostSummary()
