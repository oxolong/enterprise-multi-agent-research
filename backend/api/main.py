"""
企业级多Agent智能深度调研系统 - FastAPI 应用入口
Enterprise Multi-Agent Intelligent Deep Research System - API Entry Point

本模块是 FastAPI 应用的核心工厂，负责：
1. 创建和配置 FastAPI 应用实例
2. 注册所有路由（tasks, reports, trace, stats）
3. 配置 CORS 中间件
4. 管理应用生命周期（startup / shutdown）
5. 提供健康检查和就绪检查端点
6. 挂载 WebSocket 端点

生命周期管理设计：
- Startup（顺序执行）:
  1. 创建必要的目录结构
  2. 初始化数据库（运行迁移 + 种子数据）
  3. 初始化 Milvus Lite 向量数据库
  4. 加载 BGE 嵌入模型（单例缓存）
  5. 初始化 MCP 工具注册中心（注册搜索、文档等工具）
  6. 初始化全局 TraceRecorder（注入数据库会话工厂）
  7. 记录系统启动时间和版本信息

- Shutdown（逆序执行）:
  1. 断开所有 WebSocket 连接
  2. 关闭数据库连接池
  3. 关闭 Milvus Lite 连接
  4. 清理 MCP 工具进程资源
  5. 清理全局单例（TraceRecorder、CostTracker）
"""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# 确保项目根目录在 Python path 中
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from backend.config.settings import get_settings, ensure_directories
from backend.db.database import init_db, close_db, get_engine, get_session_factory

logger = logging.getLogger(__name__)

# ============================================================================
# 全局状态变量
# ============================================================================

# 系统启动时间（UTC），用于健康检查和指标统计
_startup_time: Optional[datetime] = None

# 全局服务引用（在 shutdown 时需要清理）
_milvus_store: Optional[object] = None
_embedding_service: Optional[object] = None


# ============================================================================
# 应用生命周期管理
# ============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI 应用生命周期上下文管理器。

    替代旧版的 @app.on_event("startup") / @app.on_event("shutdown") 模式。
    yield 之前的代码在启动时执行，yield 之后的代码在关闭时执行。

    启动顺序（不可颠倒）：
    1. 创建目录结构（data/、logs/、uploads/、reports/）
    2. 初始化数据库（创建表 + 种子数据）
    3. 初始化 Milvus Lite（创建 Collection + 索引）
    4. 加载嵌入模型（单例缓存，避免每次请求重复加载）
    5. 初始化 MCP 工具注册中心
    6. 初始化全局 TraceRecorder

    关闭顺序（与启动顺序相反）：
    1. 断开所有 WebSocket 连接
    2. 关闭数据库连接池
    3. 关闭 Milvus 连接
    4. 清理全局资源
    """
    global _startup_time, _milvus_store, _embedding_service

    # ========================================================================
    # STARTUP
    # ========================================================================

    logger.info("=" * 60)
    logger.info("企业级多Agent智能深度调研系统 - 启动中...")
    logger.info("=" * 60)

    settings = get_settings()

    # 1. 创建必要目录
    logger.info("[启动 1/6] 创建运行时目录...")
    ensure_directories()

    # 2. 初始化数据库
    logger.info("[启动 2/6] 初始化数据库...")
    try:
        from backend.db.migrations import run_migrations
        await run_migrations()
        logger.info("  数据库迁移完成: %s", settings.DATABASE_PATH)
    except Exception as e:
        logger.error("  数据库初始化失败: %s", e)
        raise RuntimeError(f"数据库初始化失败: {e}") from e

    # 3. 初始化 Milvus Lite 向量数据库
    logger.info("[启动 3/6] 初始化 Milvus Lite 向量数据库...")
    try:
        from backend.rag.vector_store import MilvusVectorStore

        _milvus_store = MilvusVectorStore(
            db_path=settings.MILVUS_DB_PATH,
            collection_name=settings.MILVUS_COLLECTION_NAME,
            embedding_dim=settings.VECTOR_DIM,
        )
        await _milvus_store.create_collection()
        logger.info("  Milvus Lite 初始化完成: %s", settings.MILVUS_DB_PATH)
    except ImportError:
        logger.warning("  pymilvus 未安装，跳过 Milvus 初始化。向量搜索功能将不可用。")
        _milvus_store = None
    except Exception as e:
        logger.warning("  Milvus 初始化失败（非致命）: %s", e)
        _milvus_store = None

    # 4. 加载嵌入模型
    logger.info("[启动 4/6] 加载 BGE 嵌入模型...")
    try:
        from backend.rag.embedding import EmbeddingService

        _embedding_service = EmbeddingService(
            model_name=settings.EMBEDDING_MODEL,
            device="cpu",  # 默认使用 CPU，生产环境可配置为 "cuda"
        )
        logger.info("  嵌入模型加载完成: %s (dim=%d)", settings.EMBEDDING_MODEL, _embedding_service.get_dimension())
    except ImportError:
        logger.warning("  sentence-transformers 未安装，跳过嵌入模型加载。")
        _embedding_service = None
    except Exception as e:
        logger.warning("  嵌入模型加载失败（非致命）: %s", e)
        _embedding_service = None

    # 5. 初始化 MCP 工具注册中心
    logger.info("[启动 5/6] 初始化 MCP 工具注册中心...")
    try:
        from backend.mcp_server.base import mcp_registry
        from backend.mcp_server.search_tool import WebSearchTool
        from backend.mcp_server.document_tool import DocumentParseTool
        from backend.mcp_server.knowledge_tool import KnowledgeBaseTool

        # 注册搜索工具
        try:
            search_tool = WebSearchTool()
            mcp_registry.register(search_tool)
            logger.info("  工具注册: web_search")
        except Exception as e:
            logger.warning("  搜索工具注册失败: %s", e)

        # 注册文档解析工具
        try:
            doc_tool = DocumentParseTool()
            mcp_registry.register(doc_tool)
            logger.info("  工具注册: document_parse")
        except Exception as e:
            logger.warning("  文档解析工具注册失败: %s", e)

        # 注册知识库工具
        try:
            kb_tool = KnowledgeBaseTool()
            mcp_registry.register(kb_tool)
            logger.info("  工具注册: knowledge_base_query")
        except Exception as e:
            logger.warning("  知识库工具注册失败: %s", e)

        logger.info("  MCP 工具注册完成，已注册 %d 个工具", len(mcp_registry.list_tool_names()))
    except ImportError as e:
        logger.warning("  MCP 工具模块未完全实现或缺少依赖: %s", e)
    except Exception as e:
        logger.warning("  MCP 工具注册中心初始化失败（非致命）: %s", e)

    # 6. 初始化全局 TraceRecorder
    logger.info("[启动 6/6] 初始化全链路追踪系统...")
    try:
        from backend.trace.tracer import GlobalTracer

        session_factory = get_session_factory()
        await GlobalTracer.initialize(session_factory)
        logger.info("  TraceRecorder 初始化完成")
    except Exception as e:
        logger.warning("  TraceRecorder 初始化失败（非致命）: %s", e)

    # 记录启动完成
    _startup_time = datetime.utcnow()

    logger.info("=" * 60)
    logger.info("系统启动完成！")
    logger.info("服务地址: http://%s:%d", settings.SERVER_HOST, settings.SERVER_PORT)
    logger.info("API 文档: http://%s:%d/docs", settings.SERVER_HOST, settings.SERVER_PORT)
    logger.info("健康检查: http://%s:%d/api/health", settings.SERVER_HOST, settings.SERVER_PORT)
    logger.info("启动耗时: %s", datetime.utcnow().isoformat())
    logger.info("=" * 60)

    # ========================================================================
    # 运行中
    # ========================================================================
    yield

    # ========================================================================
    # SHUTDOWN
    # ========================================================================

    logger.info("=" * 60)
    logger.info("企业级多Agent智能深度调研系统 - 关闭中...")
    logger.info("=" * 60)

    # 1. 断开所有 WebSocket 连接
    logger.info("[关闭 1/4] 断开 WebSocket 连接...")
    try:
        from backend.api.websocket import ConnectionManager
        ws_mgr = ConnectionManager.get_instance_sync()
        count = await ws_mgr.disconnect_all()
        logger.info("  已断开 %d 个 WebSocket 连接", count)
    except Exception as e:
        logger.warning("  WebSocket 清理失败: %s", e)

    # 2. 关闭数据库连接池
    logger.info("[关闭 2/4] 关闭数据库连接...")
    try:
        await close_db()
        logger.info("  数据库连接已关闭")
    except Exception as e:
        logger.warning("  数据库关闭失败: %s", e)

    # 3. 关闭 Milvus 连接
    logger.info("[关闭 3/4] 关闭 Milvus 向量数据库...")
    if _milvus_store is not None:
        try:
            await _milvus_store.close()
            logger.info("  Milvus 连接已关闭")
        except Exception as e:
            logger.warning("  Milvus 关闭失败: %s", e)

    # 4. 清理全局资源
    logger.info("[关闭 4/4] 清理全局资源...")
    try:
        from backend.trace.tracer import GlobalTracer
        GlobalTracer.reset()
    except Exception:
        pass

    logger.info("=" * 60)
    logger.info("系统已安全关闭")
    logger.info("=" * 60)


# ============================================================================
# FastAPI 应用创建
# ============================================================================


def create_app() -> FastAPI:
    """
    创建并配置 FastAPI 应用实例。

    Returns:
        FastAPI: 配置完成的 FastAPI 应用实例

    配置项：
    - title, description, version: API 文档元信息
    - lifespan: 应用生命周期管理
    - CORS: 跨域资源共享（开发环境允许所有来源）
    - 路由注册: tasks, reports, trace, stats
    - WebSocket: 实时进度推送
    - 健康检查: /api/health, /api/health/ready
    - Swagger: /docs
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.PROJECT_NAME,
        description="""
# 企业级多Agent智能深度调研系统

基于 LangGraph 的智能深度调研平台，使用多 Agent 协作自动完成复杂话题的深度调研。

## 核心特性

- **多Agent协作**: Planner → Researcher×3 → Analyst → Writer → Reviewer 五阶段流水线
- **智能路由**: 根据任务复杂度自动选择 DeepSeek-V3（低成本）或 GPT-4o Mini（高质量）
- **全链路追踪**: 每一次 LLM 调用、工具调用、Agent 决策均可追溯
- **检查点恢复**: LangGraph SQLite Checkpoint 机制，中断恢复率 100%
- **MCP 标准工具**: 搜索、爬虫、文档解析、知识库查询统一通过 MCP 协议调用
- **成本优化**: 相比纯 GPT-4o 方案节省约 60-70% API 费用

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| Web 框架 | FastAPI + Pydantic v2 |
| Agent 编排 | LangGraph + StateGraph |
| 数据库 | SQLite + aiosqlite (异步) |
| 向量检索 | Milvus Lite + BGE-M3 |
| 嵌入模型 | BAAI/bge-m3 (1024d) |
| 协议 | MCP (Model Context Protocol) |
| 实时推送 | WebSocket |
| API 文档 | Swagger UI / ReDoc |
        """.strip(),
        version=settings.PROJECT_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        contact={
            "name": "开发团队",
            "url": "https://github.com/your-org/deep-research-system",
        },
        license_info={
            "name": "MIT",
            "url": "https://opensource.org/licenses/MIT",
        },
    )

    # ── CORS 中间件 ──
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS if not settings.DEBUG else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "Content-Length"],
    )

    # ── 注册路由 ──
    from backend.api.routes_tasks import router as tasks_router
    from backend.api.routes_reports import router as reports_router
    from backend.api.routes_trace import router as trace_router
    from backend.api.routes_stats import router as stats_router

    app.include_router(tasks_router)
    app.include_router(reports_router)
    app.include_router(trace_router)
    app.include_router(stats_router)

    # ── 注册 WebSocket 端点 ──
    _register_websocket_endpoint(app)

    # ── 注册健康检查端点 ──
    _register_health_endpoints(app)

    # ── 注册全局异常处理 ──
    _register_exception_handlers(app)

    return app


# ============================================================================
# WebSocket 端点注册
# ============================================================================


def _register_websocket_endpoint(app: FastAPI) -> None:
    """
    注册 WebSocket 实时进度推送端点。

    WebSocket 端点: WS /ws/tasks/{task_id}

    客户端连接后可实时接收以下类型消息：
    - task_status: 任务状态变更
    - agent_status: Agent 执行状态
    - research_update: 检索进度
    - trace_update: 追踪事件
    - task_complete: 任务完成
    - task_error: 任务错误

    客户端示例（JavaScript）:
        const ws = new WebSocket(`ws://localhost:8000/ws/tasks/${taskId}`);
        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            console.log(`[${msg.type}]`, msg.data);
        };
    """

    from backend.api.websocket import ConnectionManager

    @app.websocket("/ws/tasks/{task_id}")
    async def websocket_endpoint(websocket: WebSocket, task_id: int):
        """
        WebSocket 端点：订阅任务实时进度。

        客户端连接到 ws://host:port/ws/tasks/{task_id} 后，
        服务器会自动推送该任务的所有状态更新。
        """
        ws_manager = ConnectionManager.get_instance_sync()

        try:
            await ws_manager.connect(websocket, task_id)
            # 保持连接存活，等待客户端消息
            while True:
                try:
                    # 接收客户端消息（心跳 / ping）
                    data = await websocket.receive_text()
                    # 可选的客户端 → 服务端通信逻辑
                    # 当前版本：服务端仅推送，客户端仅接收
                    if data == "ping":
                        await websocket.send_text('{"type":"pong"}')
                except WebSocketDisconnect:
                    break
                except RuntimeError:
                    # 连接已关闭
                    break
        except WebSocketDisconnect:
            # 客户端主动断开
            pass
        except Exception as e:
            logger.warning("WebSocket 异常: task_id=%d, error=%s", task_id, e)
        finally:
            await ws_manager.disconnect(websocket, task_id)


# ============================================================================
# 健康检查端点
# ============================================================================


def _register_health_endpoints(app: FastAPI) -> None:
    """
    注册健康检查和就绪检查端点。

    - GET /api/health: 存活检查（Kubernetes liveness probe）
      返回 200 表示进程存活，不做深度检查

    - GET /api/health/ready: 就绪检查（Kubernetes readiness probe）
      检查数据库连接、Milvus 连接等关键依赖是否就绪
    """

    @app.get("/api/health", tags=["系统"])
    async def health_check():
        """
        存活检查（Liveness Probe）。

        最简单的健康检查，只验证进程是否在运行。
        适用于 Kubernetes liveness probe 或负载均衡器健康检查。

        响应:
            { "status": "ok", "timestamp": "..." }
        """
        return JSONResponse(
            content={
                "status": "ok",
                "service": get_settings().PROJECT_NAME,
                "version": get_settings().PROJECT_VERSION,
                "timestamp": datetime.utcnow().isoformat(),
            },
            status_code=200,
        )

    @app.get("/api/health/ready", tags=["系统"])
    async def readiness_check():
        """
        就绪检查（Readiness Probe）。

        检查所有关键依赖是否就绪：
        - 数据库连接是否正常
        - Milvus 连接是否正常（如果已启用）
        - 嵌入模型是否加载完成（如果已启用）

        适用于 Kubernetes readiness probe，只有所有检查通过才将 Pod 标记为 Ready。

        响应:
            { "status": "ready", "checks": { ... }, "timestamp": "..." }
        或:
            { "status": "not_ready", "checks": { ... }, "timestamp": "..." }
        """
        checks: dict = {
            "database": {"status": "unknown", "message": ""},
            "milvus": {"status": "unknown", "message": ""},
            "embedding_model": {"status": "unknown", "message": ""},
        }
        all_ready = True

        # 检查数据库
        try:
            engine = get_engine()
            # 简单测试：执行 SELECT 1
            from sqlalchemy import text
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            checks["database"] = {"status": "ready", "message": "数据库连接正常"}
        except Exception as e:
            checks["database"] = {"status": "error", "message": str(e)}
            all_ready = False

        # 检查 Milvus
        if _milvus_store is not None:
            try:
                count = await _milvus_store.count()
                checks["milvus"] = {"status": "ready", "message": f"向量数: {count}"}
            except Exception as e:
                checks["milvus"] = {"status": "error", "message": str(e)}
                all_ready = False
        else:
            checks["milvus"] = {"status": "disabled", "message": "Milvus 未启用"}

        # 检查嵌入模型
        if _embedding_service is not None:
            try:
                dim = _embedding_service.get_dimension()
                checks["embedding_model"] = {"status": "ready", "message": f"模型维度: {dim}"}
            except Exception as e:
                checks["embedding_model"] = {"status": "error", "message": str(e)}
                all_ready = False
        else:
            checks["embedding_model"] = {"status": "disabled", "message": "嵌入模型未启用"}

        status_code = 200 if all_ready else 503

        return JSONResponse(
            content={
                "status": "ready" if all_ready else "not_ready",
                "checks": checks,
                "startup_time": _startup_time.isoformat() if _startup_time else None,
                "uptime_seconds": (datetime.utcnow() - _startup_time).total_seconds() if _startup_time else 0,
                "timestamp": datetime.utcnow().isoformat(),
            },
            status_code=status_code,
        )


# ============================================================================
# 全局异常处理
# ============================================================================


def _register_exception_handlers(app: FastAPI) -> None:
    """
    注册全局异常处理器。

    将所有未捕获的异常转换为结构化的 JSON 错误响应，
    避免 FastAPI 默认的 HTML traceback 页面。
    """

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """
        全局异常处理器。

        捕获所有未被路由级处理器处理的异常，
        返回统一的 JSON 错误格式。
        """
        from fastapi import HTTPException

        if isinstance(exc, HTTPException):
            # FastAPI HTTPException：返回标准格式
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": True,
                    "code": exc.status_code,
                    "message": exc.detail,
                    "path": str(request.url.path),
                },
            )

        # 未知异常：记录完整堆栈，返回 500
        logger.error(
            "未处理异常: path=%s, method=%s, error=%s",
            request.url.path, request.method, exc,
            exc_info=True,
        )

        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "code": 500,
                "message": "服务器内部错误，请稍后重试或联系管理员",
                "detail": str(exc) if get_settings().DEBUG else "Internal Server Error",
                "path": str(request.url.path),
            },
        )


# ============================================================================
# 应用实例创建
# ============================================================================

# 创建全局 FastAPI 应用实例（供 uvicorn 导入）
app: FastAPI = create_app()

# 导出供其他模块使用
__all__ = ["app", "_startup_time"]
