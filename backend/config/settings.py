"""
企业级多Agent智能深度调研系统 - 全局配置模块

使用 pydantic-settings 的 BaseSettings 从 .env 文件和环境变量中加载配置。
所有配置项均提供合理的默认值，确保在最小配置下系统也能正常运行。

设计原则：
- 敏感信息（API Key）通过环境变量注入，不写入代码
- 成本费率精确到小数点后4位，确保成本核算准确
- 所有路径使用 pathlib.Path 保证跨平台兼容
"""

import os
from pathlib import Path
from functools import lru_cache
from typing import Optional, Dict, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ============================================================================
# 项目根目录推导
# ============================================================================
# 从当前文件向上推3级：backend/config/settings.py → backend/ → 项目根目录
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """
    全局系统配置。

    配置加载优先级（由高到低）：
    1. 环境变量
    2. 项目根目录下的 .env 文件
    3. 代码中的默认值
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # =========================================================================
    # 项目基础信息
    # =========================================================================
    PROJECT_NAME: str = Field(
        default="企业级多Agent智能深度调研系统",
        description="项目名称，用于 API 文档标题和日志标识",
    )
    PROJECT_VERSION: str = Field(
        default="1.0.0",
        description="当前系统版本号",
    )
    DEBUG: bool = Field(
        default=False,
        description="调试模式开关。开启后日志级别降为 DEBUG，启用热重载",
    )

    # =========================================================================
    # LLM API 密钥
    # =========================================================================
    DEEPSEEK_API_KEY: str = Field(
        default="",
        description="DeepSeek API 密钥。必填项，用于调用 DeepSeek-V3 / DeepSeek-R1 模型",
    )
    OPENAI_API_KEY: str = Field(
        default="",
        description="OpenAI API 密钥。用于调用 GPT-4o Mini 等模型",
    )

    # =========================================================================
    # LLM 模型名称配置
    # =========================================================================
    # DeepSeek 系列：deepseek-chat 对应 DeepSeek-V3，deepseek-reasoner 对应 DeepSeek-R1
    DEEPSEEK_MODEL: str = Field(
        default="deepseek-chat",
        description="默认 DeepSeek 模型名称",
    )
    # OpenAI 系列：gpt-4o-mini 作为高质量但经济的选项
    OPENAI_MODEL: str = Field(
        default="gpt-4o-mini",
        description="默认 OpenAI 模型名称",
    )
    # 本地嵌入模型
    EMBEDDING_MODEL: str = Field(
        default="BAAI/bge-small-zh-v1.5",
        description="本地嵌入模型名称，用于文档向量化和语义搜索",
    )

    # =========================================================================
    # LLM API 端点配置
    # =========================================================================
    DEEPSEEK_BASE_URL: str = Field(
        default="https://api.deepseek.com/v1",
        description="DeepSeek API 基础 URL",
    )
    OPENAI_BASE_URL: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI API 基础 URL。可替换为兼容代理地址",
    )

    # =========================================================================
    # LLM 调用超时与并发配置
    # =========================================================================
    LLM_REQUEST_TIMEOUT: int = Field(
        default=120,
        description="单次 LLM 请求超时时间（秒）。复杂推理任务可能耗时较长",
    )
    LLM_MAX_RETRIES: int = Field(
        default=3,
        description="LLM 调用失败时的最大重试次数",
    )
    LLM_CONCURRENCY: int = Field(
        default=3,
        description="LLM 并发调用上限。防止 API 限流",
    )

    # =========================================================================
    # Milvus Lite 向量数据库配置
    # =========================================================================
    MILVUS_DB_PATH: str = Field(
        default=str(PROJECT_ROOT / "data" / "milvus_lite.db"),
        description="Milvus Lite 数据库文件路径。Milvus Lite 基于 SQLite 的轻量向量库",
    )
    MILVUS_COLLECTION_NAME: str = Field(
        default="research_documents",
        description="默认文档向量集合名称",
    )
    VECTOR_DIM: int = Field(
        default=512,
        description="文档嵌入向量维度。BGE-small-zh 模型输出 512 维",
    )

    # =========================================================================
    # SQLite 数据库配置
    # =========================================================================
    DATABASE_PATH: str = Field(
        default=str(PROJECT_ROOT / "data" / "deep_research.db"),
        description="SQLite 主数据库文件路径。存储任务、报告、Token 用量等结构化数据",
    )
    # 构建异步数据库连接 URL
    @property
    def DATABASE_URL(self) -> str:
        """异步 SQLite 连接字符串（使用 aiosqlite 驱动）"""
        return f"sqlite+aiosqlite:///{self.DATABASE_PATH}"

    @property
    def DATABASE_URL_SYNC(self) -> str:
        """同步 SQLite 连接字符串（用于 Alembic 迁移等场景）"""
        return f"sqlite:///{self.DATABASE_PATH}"

    # =========================================================================
    # 服务器配置
    # =========================================================================
    SERVER_HOST: str = Field(
        default="0.0.0.0",
        description="FastAPI 服务绑定地址",
    )
    SERVER_PORT: int = Field(
        default=8000,
        description="FastAPI 服务端口",
    )
    CORS_ORIGINS: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:5173"],
        description="允许跨域请求的前端源列表（Vite / Next.js 开发服务器）",
    )

    # =========================================================================
    # MCP (Model Context Protocol) 工具配置
    # =========================================================================
    # 搜索引擎配置
    SEARCH_ENGINE_URL: str = Field(
        default="https://api.bochaai.com/v1/ai/search",
        description="搜索工具 API 端点。默认使用博查 AI 搜索",
    )
    SEARCH_ENGINE_API_KEY: str = Field(
        default="",
        description="搜索工具 API 密钥",
    )
    SEARCH_RESULTS_LIMIT: int = Field(
        default=10,
        description="每次搜索返回的最大结果数",
    )
    # 网页抓取配置
    WEB_FETCH_TIMEOUT: int = Field(
        default=30,
        description="网页抓取超时时间（秒）",
    )
    WEB_FETCH_USER_AGENT: str = Field(
        default="DeepResearch-Bot/1.0 (Enterprise Research Crawler)",
        description="网页抓取 User-Agent 标识",
    )
    # 重试配置
    MCP_RETRY_MAX: int = Field(
        default=3,
        description="MCP 工具调用最大重试次数",
    )
    MCP_RETRY_BASE_DELAY: float = Field(
        default=1.0,
        description="MCP 重试基础延迟（秒），指数退避：delay * 2^n",
    )
    MCP_RETRY_MAX_DELAY: float = Field(
        default=60.0,
        description="MCP 重试最大延迟上限（秒）",
    )

    # =========================================================================
    # Token 成本费率配置（单位：人民币元 / 1K tokens）
    # =========================================================================
    # DeepSeek-V3 官方定价（2024年）
    #   - 输入：￥0.001 / 1K tokens（缓存命中时 ￥0.0001，此处按标准费率）
    #   - 输出：￥0.002 / 1K tokens
    #   - 设计说明：DeepSeek 成本极低，适合作为默认模型处理大量简单任务
    DEEPSEEK_INPUT_COST_PER_1K: float = Field(
        default=0.001,
        description="DeepSeek-V3 输入成本（元/1K tokens）",
    )
    DEEPSEEK_OUTPUT_COST_PER_1K: float = Field(
        default=0.002,
        description="DeepSeek-V3 输出成本（元/1K tokens）",
    )

    # GPT-4o Mini 官方定价（2024年）
    #   - 输入：￥0.0011 / 1K tokens（≈$0.15/M tokens）
    #   - 输出：￥0.0044 / 1K tokens（≈$0.60/M tokens）
    #   - 设计说明：GPT-4o Mini 推理能力更强，适合复杂分析和报告生成
    GPT4O_MINI_INPUT_COST_PER_1K: float = Field(
        default=0.0011,
        description="GPT-4o Mini 输入成本（元/1K tokens）",
    )
    GPT4O_MINI_OUTPUT_COST_PER_1K: float = Field(
        default=0.0044,
        description="GPT-4o Mini 输出成本（元/1K tokens）",
    )

    # =========================================================================
    # 文件上传配置
    # =========================================================================
    UPLOAD_DIR: str = Field(
        default=str(PROJECT_ROOT / "data" / "uploads"),
        description="用户上传文件存储目录",
    )
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=50,
        description="单文件上传最大体积（MB）",
    )
    ALLOWED_UPLOAD_EXTENSIONS: List[str] = Field(
        default=["pdf", "docx", "txt", "md", "csv", "pptx", "xlsx"],
        description="允许上传的文件扩展名列表",
    )

    # =========================================================================
    # 报告生成配置
    # =========================================================================
    REPORT_OUTPUT_DIR: str = Field(
        default=str(PROJECT_ROOT / "data" / "reports"),
        description="生成报告的输出目录",
    )

    # =========================================================================
    # 任务执行配置
    # =========================================================================
    MAX_CONCURRENT_TASKS: int = Field(
        default=5,
        description="最大并发任务数。超过此数量的任务将排队等待",
    )
    DEFAULT_RESEARCH_DEPTH: int = Field(
        default=3,
        description="默认研究深度。1=浅层概览, 2=标准调研, 3=深度调研, 4=全面调研, 5=极致深度",
    )
    MAX_SUB_TASKS: int = Field(
        default=10,
        description="单任务最大子任务拆分数量",
    )
    TASK_TIMEOUT_MINUTES: int = Field(
        default=60,
        description="单个任务最大执行时间（分钟），超时自动标记失败",
    )

    # =========================================================================
    # 缓存配置
    # =========================================================================
    CACHE_MAX_SIZE: int = Field(
        default=1000,
        description="查询缓存最大条目数。LRU 淘汰策略",
    )
    CACHE_DEFAULT_TTL: int = Field(
        default=3600,
        description="缓存默认过期时间（秒），默认1小时",
    )
    CACHE_ENABLED: bool = Field(
        default=True,
        description="是否启用查询结果缓存",
    )

    # =========================================================================
    # 可信度评估配置
    # =========================================================================
    CREDIBILITY_CROSS_REFERENCE_WEIGHT: float = Field(
        default=0.3,
        description="交叉引用在可信度评分中的权重（0-1）",
    )
    CREDIBILITY_MIN_CROSS_REF_FOR_VALIDATION: int = Field(
        default=2,
        description="事实验证所需的最小交叉引用源数",
    )
    CREDIBILITY_CONTENT_QUALITY_WEIGHT: float = Field(
        default=0.2,
        description="内容质量在可信度评分中的权重（0-1）",
    )

    # =========================================================================
    # 日志配置
    # =========================================================================
    LOG_LEVEL: str = Field(
        default="INFO",
        description="日志级别：DEBUG, INFO, WARNING, ERROR, CRITICAL",
    )
    LOG_DIR: str = Field(
        default=str(PROJECT_ROOT / "logs"),
        description="日志文件存储目录",
    )

    # =========================================================================
    # 验证器 (Validators)
    # =========================================================================
    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """确保日志级别合法"""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"无效的日志级别 '{v}'，必须为: {valid_levels}")
        return v_upper

    @field_validator("MAX_CONCURRENT_TASKS", mode="before")
    @classmethod
    def validate_concurrent_tasks(cls, v: int) -> int:
        """确保并发任务数在合理范围内"""
        v_int = int(v)
        if v_int < 1:
            raise ValueError("MAX_CONCURRENT_TASKS 必须至少为 1")
        if v_int > 20:
            raise ValueError("MAX_CONCURRENT_TASKS 不应超过 20，避免系统过载")
        return v_int

    @field_validator("DEFAULT_RESEARCH_DEPTH", mode="before")
    @classmethod
    def validate_depth(cls, v: int) -> int:
        """确保研究深度在1-5范围内"""
        v_int = int(v)
        if v_int < 1 or v_int > 5:
            raise ValueError("DEFAULT_RESEARCH_DEPTH 必须在 1-5 之间")
        return v_int


# ============================================================================
# 单例模式 - 全局配置实例
# ============================================================================
# 使用 lru_cache 确保 Settings 只被实例化一次
# 这样在整个应用生命周期中，修改 .env 后重启即可生效


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    获取全局配置单例。

    使用方式:
        from backend.config.settings import get_settings
        settings = get_settings()
        print(settings.SERVER_PORT)

    注意: 不要在模块级别调用此函数（会导致循环导入），
          应在函数/方法内部按需调用。
    """
    return Settings()


# ============================================================================
# 便捷导出：模块级别 settings 实例
# ============================================================================
# 对于大多数场景，直接导入此实例即可
settings: Settings = get_settings()

# ============================================================================
# 启动时创建必要目录
# ============================================================================


def ensure_directories() -> None:
    """
    确保所有运行时依赖的目录存在。

    在应用启动时调用一次，创建 data/、logs/、uploads/、reports/ 等目录。
    """
    dirs_to_create = [
        Path(settings.MILVUS_DB_PATH).parent,
        Path(settings.DATABASE_PATH).parent,
        Path(settings.UPLOAD_DIR),
        Path(settings.REPORT_OUTPUT_DIR),
        Path(settings.LOG_DIR),
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
