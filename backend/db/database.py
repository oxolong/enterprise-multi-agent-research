"""
企业级多Agent智能深度调研系统 - 异步数据库连接管理

使用 aiosqlite + SQLAlchemy 2.0 异步引擎实现高性能数据库访问。

设计要点：
- 使用 aiosqlite 作为异步 SQLite 驱动，避免同步 I/O 阻塞事件循环
- 连接池配置针对 SQLite 单写特性优化（pool_size=1 避免写冲突）
- 通过 FastAPI 依赖注入模式提供 session，自动管理生命周期
- init_db() 在服务启动时调用，确保所有表已创建
"""

import logging
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    create_async_engine,
    async_sessionmaker,
    AsyncEngine,
)

from backend.config.settings import get_settings
from backend.db.models import Base

logger = logging.getLogger(__name__)

# ============================================================================
# 全局引擎与会话工厂（懒加载单例）
# ============================================================================

# 使用 None 占位，首次调用 get_engine() 时初始化
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_settings_cached():
    """获取配置的轻量封装，避免重复解析 .env"""
    return get_settings()


def get_engine() -> AsyncEngine:
    """
    获取或创建异步 SQLAlchemy 引擎。

    配置说明：
    - echo=False：生产环境不输出 SQL 日志（debug 模式可开启）
    - pool_size=1：SQLite 仅支持单写者，连接池大于1可能导致 "database is locked"
    - pool_recycle=3600：每小时回收连接，防止长时间占用
    - connect_args={"timeout": 30}：SQLite 等待锁释放的最长时间（秒）

    Returns:
        AsyncEngine: 异步 SQLAlchemy 引擎实例
    """
    global _engine
    if _engine is None:
        settings = get_settings_cached()
        _engine = create_async_engine(
            settings.DATABASE_URL,
            echo=settings.DEBUG,
            # pool_size=1,                    # SQLite 单写者限制 SQLite不支持这两个参数
            # max_overflow=0,                 # 不创建额外连接
            pool_recycle=3600,              # 1小时回收连接
            pool_pre_ping=True,             # 使用前验证连接有效性
            connect_args={
                "timeout": 30,              # 等待锁释放超时
                "check_same_thread": False, # aiosqlite 要求关闭同线程检查
            },
        )
        logger.info("数据库引擎已初始化: %s", settings.DATABASE_PATH)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """
    获取或创建异步会话工厂。

    会话配置：
    - expire_on_commit=False：提交后不使对象过期，便于在会话外访问属性
    - class_=AsyncSession：明确使用异步会话类

    Returns:
        async_sessionmaker: 异步会话工厂
    """
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


# ============================================================================
# 数据库初始化
# ============================================================================


async def init_db() -> None:
    """
    初始化数据库，创建所有 ORM 模型对应的表。

    此函数应在 FastAPI 启动事件中调用。
    使用 create_all 而非 Alembic 迁移，适合开发和小规模部署。
    生产环境建议使用 migrations.py 中的 run_migrations()。

    安全性：create_all 不会删除或修改已有表，只创建不存在的表。
    """
    engine = get_engine()
    async with engine.begin() as conn:
        # 在连接上创建所有表（使用 run_sync 因为 create_all 是同步操作）
        await conn.run_sync(Base.metadata.create_all)
    logger.info("数据库表初始化完成")


async def close_db() -> None:
    """
    关闭数据库引擎，释放所有连接。

    此函数应在 FastAPI 关闭事件中调用。
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("数据库引擎已关闭")


# ============================================================================
# FastAPI 依赖注入
# ============================================================================


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI 依赖注入：为每个请求提供独立的数据库会话。

    使用方式：
        @app.get("/tasks")
        async def list_tasks(db: AsyncSession = Depends(get_db)):
            result = await db.execute(select(Task))
            return result.scalars().all()

    会话生命周期：
    1. 请求进入 → 创建会话
    2. 业务逻辑执行
    3. 请求结束 → 提交事务 → 关闭会话
    4. 发生异常 → 回滚事务 → 关闭会话

    Yields:
        AsyncSession: 数据库异步会话
    """
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
            # 请求成功：提交事务
            await session.commit()
        except Exception:
            # 请求失败：回滚事务
            await session.rollback()
        # 会话自动关闭（async with 上下文管理器保证）
