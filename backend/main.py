"""
企业级多Agent智能深度调研系统 - 后端入口
Enterprise Multi-Agent Intelligent Deep Research System - Entry Point

启动方式:
    # 开发模式（热重载，调试日志）
    python -m backend.main

    # 或使用 uvicorn 命令行
    uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload

    # 生产模式（多 worker，无热重载）
    uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --workers 4

环境配置:
    复制 .env.template 为 .env，按需修改配置项。
    必填项: DEEPSEEK_API_KEY（DeepSeek API 密钥）
    可选项: OPENAI_API_KEY（如需使用 GPT-4o Mini）

前置依赖:
    pip install -r requirements.txt
    # 或手动安装核心依赖:
    #   fastapi, uvicorn, pydantic-settings, sqlalchemy[asyncio], aiosqlite
    #   langgraph, pymilvus, sentence-transformers
    #   可选: weasyprint (PDF 导出), markdown (Markdown 渲染)
"""

import logging
import os
import sys
from pathlib import Path

# ============================================================================
# Python 路径配置
# ============================================================================

# 确保项目根目录在 Python path 中，使得 backend.xxx 导入可以正常工作
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# ============================================================================
# 日志配置
# ============================================================================

# 在 uvicorn 接管日志之前，先配置基础日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger(__name__)


def main() -> None:
    """
    应用主入口。

    使用 uvicorn 启动 FastAPI 应用，配置了：
    - host: 0.0.0.0（监听所有网络接口）
    - port: 8000（默认端口，可通过环境变量 SERVER_PORT 覆盖）
    - reload: True（开发模式热重载，生产环境应设为 False）
    - log_level: info（日志级别）

    环境变量覆盖:
        SERVER_HOST=0.0.0.0  # 监听地址
        SERVER_PORT=8000     # 监听端口
        DEBUG=true           # 开启调试模式（更多日志 + CORS 全开放）
    """
    import uvicorn

    from backend.config.settings import get_settings

    settings = get_settings()

    host = os.getenv("SERVER_HOST", settings.SERVER_HOST)
    port = int(os.getenv("SERVER_PORT", str(settings.SERVER_PORT)))
    reload = settings.DEBUG or os.getenv("RELOAD", "true").lower() in ("true", "1", "yes")
    log_level = "debug" if settings.DEBUG else "info"

    logger.info("=" * 60)
    logger.info("企业级多Agent智能深度调研系统")
    logger.info("Enterprise Multi-Agent Intelligent Deep Research System")
    logger.info("=" * 60)
    logger.info("版本: %s", settings.PROJECT_VERSION)
    logger.info("启动模式: %s", "开发模式（热重载）" if reload else "生产模式")
    logger.info("服务地址: http://%s:%d", host, port)
    logger.info("API 文档: http://%s:%d/docs", host, port)
    logger.info("ReDoc 文档: http://%s:%d/redoc", host, port)
    logger.info("WebSocket: ws://%s:%d/ws/tasks/{{task_id}}", host, port)
    logger.info("=" * 60)

    # 启动 uvicorn 服务器
    uvicorn.run(
        "backend.api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=log_level,
        # 生产环境建议的额外配置（按需取消注释）:
        # workers=4,                    # 多 worker 进程
        # proxy_headers=True,           # 信任反向代理头
        # forwarded_allow_ips="*",      # 允许所有转发 IP
        # timeout_keep_alive=30,        # Keep-Alive 超时
        # limit_concurrency=100,        # 最大并发连接数
        # limit_max_requests=10000,     # 每个 worker 最大请求数（防内存泄漏）
    )


if __name__ == "__main__":
    main()
