"""
backend/mcp_server/base.py

MCP (Model Context Protocol) 标准化基础类。

MCP 协议设计说明：
===================

Model Context Protocol（MCP）是 Anthropic 提出的 LLM 与外部工具交互的标准化协议。
本模块实现了 MCP 服务端（Tool Provider）的核心抽象，使得所有外部工具（搜索引擎、
爬虫、数据库查询、文件操作等）都能以统一的方式被 Agent 调用。

核心设计原则：
1. 标准化接口：所有工具都继承 MCPBaseTool，实现 execute() 方法，确保 Agent
   可以通过统一的 MCPToolRegistry 调用任意工具。
2. 输入校验：每个工具通过 MCPToolSchema 声明其参数 schema（JSON Schema 格式），
   调用前自动校验参数合法性。
3. 重试机制：自动指数退避重试（1s -> 2s -> 4s），处理瞬时故障（网络抖动、API 限流等）。
4. 错误标准化：所有错误通过 MCPToolResult 统一封装，包含标准化的 error_code，
   便于 Agent 根据错误类型做出决策（重试 vs 跳过 vs 降级）。
5. 可观测性：每次工具调用的参数、结果、耗时、重试次数都通过 TraceRecorder 记录，
   实现全链路追踪。

错误码标准化策略：
- TIMEOUT: 调用超时（网络延迟、上游服务响应慢）。Agent 应尝试重试。
- RATE_LIMIT: API 频率限制（429 Too Many Requests）。Agent 应等待后重试。
- INVALID_PARAMS: 参数校验失败。Agent 应修正参数后重试。
- UPSTREAM_ERROR: 上游服务错误（500、503 等）。Agent 应等待后重试或降级。
- INTERNAL_ERROR: MCP 工具内部异常（代码 Bug）。Agent 不应重试，应上报错误。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ============================================================================
# MCPToolSchema - 标准化工具输入 Schema 定义
# ============================================================================

class MCPToolSchema(BaseModel):
    """
    MCP 工具输入 Schema 定义。

    遵循 JSON Schema 规范（draft-07），描述工具的输入参数结构。
    每个 MCP 工具在注册时必须提供其 Schema，供 Agent 进行动态工具调用决策，
    也用于 MCP 客户端（LLM）的 function calling 参数生成。

    字段说明：
    - tool_name: 工具的唯一名称标识（如 "web_search", "web_scraper", "database_query"）。
      命名规范：小写字母 + 下划线，动词_名词格式（snake_case）。
    - description: 工具的功能描述（中文），用于 Agent 理解工具用途并做出选择。
      应包含：工具的功能、适用场景、输入要求、输出格式。
    - parameters: JSON Schema 格式的参数定义，描述每个参数的类型、描述、约束条件、
      枚举值等。参见 https://json-schema.org/draft-07/json-schema-validation.html
    - required_params: 必填参数列表，如 ["query", "max_results"]。
      注意：这些参数名必须出现在 parameters.properties 中。

    示例：
    ```python
    MCPToolSchema(
        tool_name="web_search",
        description="搜索引擎工具，根据用户查询返回相关网页的标题、URL 和摘要。"
                    "适用于获取最新信息、事实查询、新闻搜索等场景。",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索查询字符串，建议控制在100字以内以获得最佳结果",
                },
                "max_results": {
                    "type": "integer",
                    "description": "返回的最大结果数量（1-50）",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 50,
                },
                "language": {
                    "type": "string",
                    "description": "搜索结果语言偏好",
                    "enum": ["zh-CN", "en-US", "auto"],
                    "default": "auto",
                },
            },
        },
        required_params=["query"],
    )
    ```
    """

    tool_name: str = Field(
        ...,
        description="工具唯一名称（snake_case格式，如 'web_search'）"
    )
    description: str = Field(
        ...,
        description="工具功能描述（中文），帮助 Agent 理解工具用途"
    )
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema 格式的参数定义（draft-07规范）"
    )
    required_params: List[str] = Field(
        default_factory=list,
        description="必填参数名称列表"
    )

    def get_required_params(self) -> List[str]:
        """获取必填参数列表。"""
        return list(self.required_params)

    def get_param_info(self, param_name: str) -> Optional[Dict[str, Any]]:
        """
        获取指定参数的 Schema 信息。

        参数：
        - param_name: 参数名称

        返回：
        - 参数的 JSON Schema 定义，如果参数不存在返回 None
        """
        properties = self.parameters.get("properties", {})
        return properties.get(param_name)

    def to_openai_function_definition(self) -> Dict[str, Any]:
        """
        将 Schema 转换为 OpenAI function calling 格式。

        用于 Agent 在调用 LLM 时将工具信息注入到 functions 参数中。
        OpenAI 格式要求：
        - name: 函数名称
        - description: 函数描述
        - parameters: JSON Schema 格式的参数定义

        返回：
        - OpenAI function calling 兼容的字典
        """
        return {
            "name": self.tool_name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": self.parameters.get("properties", {}),
                "required": self.required_params,
            },
        }

    def to_anthropic_tool_definition(self) -> Dict[str, Any]:
        """
        将 Schema 转换为 Anthropic tool_use 格式。

        Anthropic 格式要求：
        - name: 工具名称
        - description: 工具描述
        - input_schema: JSON Schema 格式的参数定义

        返回：
        - Anthropic tool_use 兼容的字典
        """
        return {
            "name": self.tool_name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": self.parameters.get("properties", {}),
                "required": self.required_params,
            },
        }


# ============================================================================
# MCPToolResult - 标准化工具输出
# ============================================================================

class MCPToolResult(BaseModel):
    """
    MCP 工具调用结果的标准封装。

    无论工具调用成功还是失败，都返回此结构，确保 Agent 可以统一处理所有结果。

    字段说明：
    - success: 调用是否成功（布尔值，直观判断）
    - data: 成功时的返回数据（可以是 dict、list、str 等任意可序列化类型）
    - error_code: 失败时的标准化错误码（成功时为 None）
    - error_message: 失败时的详细错误描述
    - source_metadata: 数据来源元数据（如搜索结果的来源 URL、检索时间、可信度提示）
    - duration_ms: 工具调用耗时（毫秒）
    - retry_count: 重试次数（0 表示首次调用成功）

    错误码（error_code）取值及含义：
    - "TIMEOUT": 工具调用超时
    - "RATE_LIMIT": API 频率限制
    - "INVALID_PARAMS": 参数校验失败
    - "UPSTREAM_ERROR": 上游服务错误
    - "INTERNAL_ERROR": MCP 工具内部异常
    """

    success: bool = Field(
        ...,
        description="调用是否成功"
    )
    data: Optional[Any] = Field(
        default=None,
        description="成功时的返回数据"
    )
    error_code: Optional[str] = Field(
        default=None,
        description="失败时的标准化错误码"
    )
    error_message: Optional[str] = Field(
        default=None,
        description="失败时的详细错误描述"
    )
    source_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="数据来源元数据（source URL, retrieval time, credibility hints）"
    )
    duration_ms: int = Field(
        default=0,
        ge=0,
        description="工具调用耗时（毫秒）"
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        description="重试次数（0 表示首次调用成功）"
    )

    @classmethod
    def success_result(
        cls,
        data: Any,
        duration_ms: int = 0,
        retry_count: int = 0,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> "MCPToolResult":
        """
        快速构建成功结果。

        参数：
        - data: 返回数据
        - duration_ms: 调用耗时
        - retry_count: 重试次数
        - source_metadata: 来源元数据

        返回：
        - MCPToolResult 实例
        """
        return cls(
            success=True,
            data=data,
            duration_ms=duration_ms,
            retry_count=retry_count,
            source_metadata=source_metadata,
        )

    @classmethod
    def error_result(
        cls,
        error_code: str,
        error_message: str,
        duration_ms: int = 0,
        retry_count: int = 0,
    ) -> "MCPToolResult":
        """
        快速构建错误结果。

        参数：
        - error_code: 标准化错误码
        - error_message: 错误描述
        - duration_ms: 调用耗时
        - retry_count: 重试次数

        返回：
        - MCPToolResult 实例
        """
        return cls(
            success=False,
            error_code=error_code,
            error_message=error_message,
            duration_ms=duration_ms,
            retry_count=retry_count,
        )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典。"""
        return self.model_dump(mode="json", exclude_none=False)

    def is_retryable(self) -> bool:
        """
        判断该错误是否可重试。

        可重试的错误类型：TIMEOUT, RATE_LIMIT, UPSTREAM_ERROR
        不可重试的错误类型：INVALID_PARAMS（参数错误，重试也没用）,
                          INTERNAL_ERROR（代码 Bug，重试也没用）

        返回：
        - True 如果建议重试
        """
        if self.success:
            return False
        return self.error_code in ("TIMEOUT", "RATE_LIMIT", "UPSTREAM_ERROR")


# ============================================================================
# MCPBaseTool - MCP 工具抽象基类
# ============================================================================

class MCPBaseTool(ABC):
    """
    MCP 工具抽象基类。

    所有 MCP 工具（搜索引擎、爬虫、数据库查询、文件操作等）都必须继承此类，
    并实现 execute() 方法。

    子类需要定义的类级属性：
    - tool_name: str - 工具的唯一名称标识
    - tool_description: str - 工具的功能描述（中文）
    - tool_schema: MCPToolSchema - 工具的输入参数 Schema

    子类需要实现的方法：
    - execute(self, params: dict, trace_id: str) -> MCPToolResult
      工具的核心执行逻辑。params 已经过 validate_params() 校验。

    使用示例：
    ```python
    class WebSearchTool(MCPBaseTool):
        tool_name = "web_search"
        tool_description = "搜索引擎工具，根据用户查询返回相关网页信息"
        tool_schema = MCPToolSchema(
            tool_name="web_search",
            description="搜索引擎工具...",
            parameters={...},
            required_params=["query"],
        )

        async def execute(self, params: dict, trace_id: str) -> MCPToolResult:
            # 实际调用搜索引擎 API
            query = params["query"]
            max_results = params.get("max_results", 10)
            results = await search_api.search(query, max_results)
            return MCPToolResult.success_result(data=results)
    ```
    """

    # 子类必须定义以下类级属性
    tool_name: str = ""
    tool_description: str = ""
    tool_schema: MCPToolSchema

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        子类初始化时的自动校验。

        确保子类正确设置了 tool_name、tool_description 和 tool_schema。
        如果子类缺少必要的类属性，会在类定义时立即报错（fail-fast）。
        """
        super().__init_subclass__(**kwargs)

        # 跳过直接继承 MCPBaseTool 但未完成定义的中间类
        if cls.__name__ == "MCPBaseTool":
            return

        # 校验 tool_name
        if not cls.tool_name:
            raise TypeError(
                f"MCP 工具类 '{cls.__name__}' 必须定义类属性 'tool_name'。"
                f"示例: tool_name = 'my_tool'"
            )

        # 校验 tool_description
        if not cls.tool_description:
            raise TypeError(
                f"MCP 工具类 '{cls.__name__}' 必须定义类属性 'tool_description'。"
                f"示例: tool_description = '我的工具描述'"
            )

        # 校验 tool_schema 类型
        if not hasattr(cls, "tool_schema") or cls.tool_schema is None:
            raise TypeError(
                f"MCP 工具类 '{cls.__name__}' 必须定义类属性 'tool_schema' "
                f"(MCPToolSchema 实例)。"
            )
        if not isinstance(cls.tool_schema, MCPToolSchema):
            raise TypeError(
                f"MCP 工具类 '{cls.__name__}' 的 'tool_schema' 必须是 "
                f"MCPToolSchema 类型，当前类型为 {type(cls.tool_schema)}。"
            )

        # 自动同步 tool_schema.tool_name 与 tool_name（如果一致性问题）
        if cls.tool_schema.tool_name != cls.tool_name:
            logger.warning(
                f"MCP 工具类 '{cls.__name__}': "
                f"tool_name='{cls.tool_name}' 与 tool_schema.tool_name="
                f"'{cls.tool_schema.tool_name}' 不一致，将使用 tool_name。"
            )

    async def validate_params(self, params: Dict[str, Any]) -> bool:
        """
        校验输入参数是否符合 Schema 定义。

        校验规则：
        1. 所有 required_params 必须存在且非 None。
        2. 参数类型必须匹配 parameters 中的 type 定义（string, integer, number, boolean）。
        3. 如果定义了 enum，参数值必须在枚举值列表中。
        4. 如果定义了 minimum/maximum，数值参数必须在范围内。

        参数：
        - params: 待校验的参数字典

        返回：
        - True 如果校验通过，False 如果校验失败

        注意：
        - 校验失败时会记录详细日志，便于排查问题。
        - 子类可以重写此方法以实现自定义校验逻辑（但记得调用 super()）。
        """
        schema_properties = self.tool_schema.parameters.get("properties", {})

        # 1. 检查必填参数
        for required_param in self.tool_schema.required_params:
            if required_param not in params or params[required_param] is None:
                logger.warning(
                    f"[{self.tool_name}] 参数校验失败: 缺少必填参数 '{required_param}'"
                )
                return False

        # 2. 检查每个参数的合法性
        for param_name, param_value in params.items():
            if param_name not in schema_properties:
                # 忽略 Schema 中未定义的参数（允许额外参数传递）
                continue

            param_schema = schema_properties[param_name]
            param_type = param_schema.get("type")

            # 类型校验
            if param_type is not None:
                if not self._check_type(param_value, param_type):
                    logger.warning(
                        f"[{self.tool_name}] 参数校验失败: "
                        f"'{param_name}' 期望类型 '{param_type}'，"
                        f"实际类型 '{type(param_value).__name__}'"
                    )
                    return False

            # 枚举值校验
            enum_values = param_schema.get("enum")
            if enum_values is not None and param_value not in enum_values:
                logger.warning(
                    f"[{self.tool_name}] 参数校验失败: "
                    f"'{param_name}' 值 '{param_value}' 不在枚举值 {enum_values} 中"
                )
                return False

            # 数值范围校验
            if param_type in ("integer", "number") and isinstance(param_value, (int, float)):
                minimum = param_schema.get("minimum")
                maximum = param_schema.get("maximum")
                if minimum is not None and param_value < minimum:
                    logger.warning(
                        f"[{self.tool_name}] 参数校验失败: "
                        f"'{param_name}' 值 {param_value} < 最小值 {minimum}"
                    )
                    return False
                if maximum is not None and param_value > maximum:
                    logger.warning(
                        f"[{self.tool_name}] 参数校验失败: "
                        f"'{param_name}' 值 {param_value} > 最大值 {maximum}"
                    )
                    return False

        return True

    @staticmethod
    def _check_type(value: Any, expected_type: str) -> bool:
        """
        检查值是否符合 JSON Schema 类型定义。

        支持的 JSON Schema 类型：
        - "string" -> str
        - "integer" -> int（注意：Python bool 是 int 的子类，需要特殊处理）
        - "number" -> int 或 float
        - "boolean" -> bool
        - "array" -> list
        - "object" -> dict
        - "null" -> NoneType
        """
        if expected_type == "string":
            return isinstance(value, str)
        elif expected_type == "integer":
            # bool 是 int 的子类，但 JSON Schema 中它们是不同的类型
            if isinstance(value, bool):
                return False
            return isinstance(value, int)
        elif expected_type == "number":
            if isinstance(value, bool):
                return False
            return isinstance(value, (int, float))
        elif expected_type == "boolean":
            return isinstance(value, bool)
        elif expected_type == "array":
            return isinstance(value, list)
        elif expected_type == "object":
            return isinstance(value, dict)
        elif expected_type == "null":
            return value is None
        else:
            # 未知类型，宽松处理
            return True

    @abstractmethod
    async def execute(self, params: Dict[str, Any], trace_id: str) -> MCPToolResult:
        """
        执行工具的核心逻辑（子类必须实现）。

        参数：
        - params: 已验证的工具调用参数
        - trace_id: 当前 Trace 的全局唯一 ID（用于 TraceRecorder 记录调用详情）

        返回：
        - MCPToolResult: 标准化工具调用结果

        实现注意事项：
        1. params 已经通过 validate_params() 校验，可以安全使用。
        2. 必须捕获所有异常并返回 MCPToolResult.error_result()，
           不要让异常向上传播（保持 Agent 调用的稳定性）。
        3. 如果工具调用外部 API，需要设置合理的超时时间。
        4. 耗时较大的操作应考虑异步非阻塞实现。
        5. trace_id 用于关联调用链追踪，应传递给底层 API 或日志系统。
        """
        raise NotImplementedError(
            f"工具类 '{self.__class__.__name__}' 必须实现 execute() 方法。"
        )

    async def call_with_retry(
        self,
        params: Dict[str, Any],
        trace_id: str,
        max_retries: int = 3,
    ) -> MCPToolResult:
        """
        带指数退避重试的工具调用包装器。

        重试策略：
        1. 首次调用参数校验失败（INVALID_PARAMS）：不重试，立即返回错误。
        2. 首次调用执行失败：根据 error_code 判断是否可重试。
           - 可重试（TIMEOUT, RATE_LIMIT, UPSTREAM_ERROR）：进入指数退避重试。
           - 不可重试（INVALID_PARAMS, INTERNAL_ERROR）：立即返回错误。
        3. 指数退避间隔：1s -> 2s -> 4s（乘数 2x，上限 30s）。
        4. 每次重试前检查是否需要等待（RATE_LIMIT 时额外等待）。
        5. 记录每次尝试的结果到 Trace。

        参数：
        - params: 工具调用参数
        - trace_id: Trace 标识
        - max_retries: 最大重试次数（不含首次调用），默认 3

        返回：
        - MCPToolResult: 最后一次执行的结果

        说明：
        - 如果所有重试都失败，返回最后一次失败的结果。
        - 重试过程中如果某次成功，立即返回成功结果。
        """
        last_result: Optional[MCPToolResult] = None

        for attempt in range(max_retries + 1):
            attempt_start = time.monotonic()

            try:
                # 1. 参数校验（只在第一次校验，重试时可能修正了参数）
                if attempt == 0:
                    is_valid = await self.validate_params(params)
                    if not is_valid:
                        return MCPToolResult.error_result(
                            error_code="INVALID_PARAMS",
                            error_message=f"参数校验失败: {params}",
                            retry_count=attempt,
                        )

                # 2. 执行工具（带超时保护）
                # 使用 asyncio.wait_for 防止 execute() 无限挂起
                # 默认超时 60s，子类可以通过类属性 TOOL_TIMEOUT_SECONDS 覆盖
                timeout = getattr(self, "TOOL_TIMEOUT_SECONDS", 60)
                try:
                    result = await asyncio.wait_for(
                        self.execute(params, trace_id),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError:
                    result = MCPToolResult.error_result(
                        error_code="TIMEOUT",
                        error_message=f"工具执行超时（>{timeout}秒）",
                        retry_count=attempt,
                        duration_ms=int((time.monotonic() - attempt_start) * 1000),
                    )

                # 3. 设置 duration_ms（如果 execute 未设置）
                if result.duration_ms == 0:
                    result.duration_ms = int(
                        (time.monotonic() - attempt_start) * 1000
                    )

                # 更新重试计数
                result.retry_count = attempt

                # 4. 成功则直接返回
                if result.success:
                    if attempt > 0:
                        logger.info(
                            f"[{self.tool_name}] 第 {attempt + 1} 次尝试成功 "
                            f"(trace_id={trace_id})"
                        )
                    return result

                # 5. 失败则判断是否可重试
                if not result.is_retryable():
                    logger.warning(
                        f"[{self.tool_name}] 不可重试的错误: "
                        f"error_code={result.error_code}, "
                        f"message={result.error_message}"
                    )
                    return result

                last_result = result

            except Exception as e:
                # 捕获 execute() 中未处理的异常
                logger.error(
                    f"[{self.tool_name}] 工具执行未捕获异常 "
                    f"(attempt={attempt + 1}/{max_retries + 1}): {e}",
                    exc_info=True,
                )
                last_result = MCPToolResult.error_result(
                    error_code="INTERNAL_ERROR",
                    error_message=f"工具内部异常: {str(e)}",
                    retry_count=attempt,
                    duration_ms=int((time.monotonic() - attempt_start) * 1000),
                )
                # 内部错误一般不重试
                return last_result

            # 6. 计算退避等待时间
            if attempt < max_retries:
                backoff_seconds = min(2 ** attempt, 30)  # 1s, 2s, 4s, ..., 上限 30s

                # RATE_LIMIT 错误额外等待（从响应头中获取建议等待时间）
                if (
                    last_result is not None
                    and last_result.error_code == "RATE_LIMIT"
                    and last_result.source_metadata
                ):
                    suggested_wait = last_result.source_metadata.get(
                        "retry_after_seconds"
                    )
                    if suggested_wait and isinstance(suggested_wait, (int, float)):
                        backoff_seconds = max(backoff_seconds, suggested_wait)

                logger.info(
                    f"[{self.tool_name}] 第 {attempt + 1} 次尝试失败，"
                    f"将在 {backoff_seconds}s 后进行第 {attempt + 2} 次尝试。"
                    f"错误: {last_result.error_code if last_result else 'unknown'}"
                )

                await asyncio.sleep(backoff_seconds)

        # 所有重试都失败，返回最后一次结果
        return last_result or MCPToolResult.error_result(
            error_code="INTERNAL_ERROR",
            error_message="所有重试均失败，且未获取到有效结果",
            retry_count=max_retries,
        )

    def get_schema(self) -> MCPToolSchema:
        """
        获取工具的 Schema 定义。

        返回：
        - MCPToolSchema: 工具的输入参数 Schema
        """
        return self.tool_schema


# ============================================================================
# MCPToolRegistry - MCP 工具注册中心
# ============================================================================

class MCPToolRegistry:
    """
    MCP 工具注册中心。

    管理所有已注册的 MCP 工具，提供统一的注册、查询和执行接口。
    Agent 通过此注册中心发现和调用工具，无需知道具体工具类的实现细节。

    设计模式：
    - 服务定位器模式（Service Locator）：全局单例存储所有工具实例。
    - 注册表模式（Registry Pattern）：以 tool_name 为 key 管理工具映射。

    使用示例：
    ```python
    # 注册工具（应用启动时）
    from backend.mcp_server.tools.web_search import WebSearchTool
    from backend.mcp_server.base import mcp_registry

    mcp_registry.register(WebSearchTool())
    mcp_registry.register(WebScraperTool())
    mcp_registry.register(DatabaseQueryTool())

    # Agent 代码中调用
    schema = mcp_registry.get_tool("web_search").get_schema()
    result = await mcp_registry.execute_tool(
        "web_search",
        {"query": "量子计算新闻", "max_results": 5},
        trace_id="trace-xxx",
    )
    ```
    """

    def __init__(self) -> None:
        """初始化工具注册中心。"""
        self._registry: Dict[str, MCPBaseTool] = {}

    def register(self, tool: MCPBaseTool) -> None:
        """
        注册一个 MCP 工具。

        如果 tool_name 已存在，会覆盖旧注册（发出警告日志）。
        通常在应用启动阶段批量注册。

        参数：
        - tool: MCPBaseTool 的子类实例

        异常：
        - TypeError: 如果 tool 不是 MCPBaseTool 的实例
        """
        if not isinstance(tool, MCPBaseTool):
            raise TypeError(
                f"注册对象必须是 MCPBaseTool 的子类实例，"
                f"当前类型为 {type(tool)}"
            )

        name = tool.tool_name
        if name in self._registry:
            logger.warning(
                f"[MCPToolRegistry] 工具 '{name}' 已注册，将被新实例覆盖。"
            )

        self._registry[name] = tool
        logger.info(
            f"[MCPToolRegistry] 工具 '{name}' 注册成功。"
        )

    def unregister(self, tool_name: str) -> bool:
        """
        注销一个 MCP 工具。

        参数：
        - tool_name: 工具名称

        返回：
        - True 如果成功注销，False 如果工具未注册
        """
        if tool_name in self._registry:
            del self._registry[tool_name]
            logger.info(f"[MCPToolRegistry] 工具 '{tool_name}' 已注销。")
            return True
        logger.warning(f"[MCPToolRegistry] 工具 '{tool_name}' 未注册，无法注销。")
        return False

    def get_tool(self, name: str) -> MCPBaseTool:
        """
        根据名称获取工具实例。

        参数：
        - name: 工具名称

        返回：
        - MCPBaseTool 实例

        异常：
        - KeyError: 如果工具未注册
        """
        if name not in self._registry:
            raise KeyError(
                f"工具 '{name}' 未注册。"
                f"已注册的工具: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def has_tool(self, name: str) -> bool:
        """
        检查工具是否已注册。

        参数：
        - name: 工具名称

        返回：
        - True 如果工具已注册
        """
        return name in self._registry

    def list_tools(self) -> List[MCPToolSchema]:
        """
        列出所有已注册工具的 Schema。

        用于 Agent 发现可用工具，也用于生成 MCP 协议的 tools/list 响应。

        返回：
        - MCPToolSchema 列表
        """
        return [tool.get_schema() for tool in self._registry.values()]

    def list_tool_names(self) -> List[str]:
        """
        列出所有已注册工具的名称。

        返回：
        - 工具名称列表（按注册顺序）
        """
        return list(self._registry.keys())

    def get_tools_for_llm(
        self,
        format_type: str = "openai",
    ) -> List[Dict[str, Any]]:
        """
        获取所有已注册工具的 LLM function calling 格式定义。

        用于在调用 LLM 时自动注入可用工具列表。

        参数：
        - format_type: 格式类型，"openai"（OpenAI function calling 格式）或
          "anthropic"（Anthropic tool_use 格式）

        返回：
        - 工具定义列表（格式取决于 format_type）

        异常：
        - ValueError: format_type 不合法
        """
        format_type = format_type.lower()
        if format_type == "openai":
            return [
                tool.get_schema().to_openai_function_definition()
                for tool in self._registry.values()
            ]
        elif format_type in ("anthropic", "claude"):
            return [
                tool.get_schema().to_anthropic_tool_definition()
                for tool in self._registry.values()
            ]
        else:
            raise ValueError(
                f"不支持的格式类型 '{format_type}'，"
                f"请使用 'openai' 或 'anthropic'。"
            )

    async def execute_tool(
        self,
        name: str,
        params: Dict[str, Any],
        trace_id: str,
        use_retry: bool = True,
        max_retries: int = 3,
    ) -> MCPToolResult:
        """
        执行指定的 MCP 工具。

        完整的执行流程：
        1. 查找工具（get_tool），未找到返回 INVALID_PARAMS 错误。
        2. 根据 use_retry 决定使用 call_with_retry 或直接 execute。
        3. 返回标准化的 MCPToolResult。

        参数：
        - name: 工具名称
        - params: 工具调用参数
        - trace_id: Trace 标识（用于调用链追踪）
        - use_retry: 是否使用重试机制（默认 True）
        - max_retries: 最大重试次数（仅在 use_retry=True 时有效）

        返回：
        - MCPToolResult: 标准化工具调用结果
        """
        # 1. 查找工具
        try:
            tool = self.get_tool(name)
        except KeyError as e:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message=str(e),
            )

        # 2. 执行工具
        if use_retry:
            return await tool.call_with_retry(
                params=params,
                trace_id=trace_id,
                max_retries=max_retries,
            )
        else:
            # 直接执行（不带重试）
            try:
                return await tool.execute(params, trace_id)
            except Exception as e:
                logger.error(
                    f"[MCPToolRegistry] 工具 '{name}' 执行异常: {e}",
                    exc_info=True,
                )
                return MCPToolResult.error_result(
                    error_code="INTERNAL_ERROR",
                    error_message=f"工具执行异常: {str(e)}",
                )

    async def execute_tool_batch(
        self,
        calls: List[Dict[str, Any]],
        trace_id: str,
        use_retry: bool = True,
        concurrency: int = 5,
    ) -> List[MCPToolResult]:
        """
        批量执行多个工具调用（并发执行）。

        使用 asyncio.Semaphore 控制并发数，避免同时发出过多请求导致上游限流。

        参数：
        - calls: 工具调用列表，每个元素为 {"name": str, "params": dict}
        - trace_id: Trace 标识
        - use_retry: 是否使用重试机制
        - concurrency: 最大并发数（默认 5）

        返回：
        - MCPToolResult 列表（与 calls 顺序一致）
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def _execute_one(call: Dict[str, Any]) -> MCPToolResult:
            async with semaphore:
                name = call["name"]
                params = call.get("params", {})
                return await self.execute_tool(
                    name=name,
                    params=params,
                    trace_id=trace_id,
                    use_retry=use_retry,
                )

        tasks = [_execute_one(call) for call in calls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理 gather 中可能产生的异常（如 task 被取消）
        processed_results: List[MCPToolResult] = []
        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                processed_results.append(
                    MCPToolResult.error_result(
                        error_code="INTERNAL_ERROR",
                        error_message=f"批量执行异常 (call[{i}]): {result}",
                    )
                )
            else:
                processed_results.append(result)

        return processed_results

    def clear(self) -> None:
        """
        清空所有已注册的工具。

        主要用于测试环境重置。
        """
        self._registry.clear()
        logger.info("[MCPToolRegistry] 所有工具已清空。")


# ============================================================================
# 全局单例
# ============================================================================

# 全局 MCP 工具注册中心单例
# 应用启动时在此实例上注册所有工具，Agent 运行时通过此实例发现和调用工具。
mcp_registry = MCPToolRegistry()
