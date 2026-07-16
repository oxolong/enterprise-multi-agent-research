"""
企业级多Agent智能深度调研系统 - 指数退避重试工具

提供异步重试装饰器/函数，适用于：
- LLM API 调用因限流 (429)、服务不可用 (503) 等原因失败
- 网络请求因超时、连接重置等原因失败
- 数据库操作因锁冲突等原因失败

重试策略：
- 指数退避：等待时间 = base_delay * (2 ** attempt)
- 默认重试 3 次，基础延迟 1 秒，最大延迟 60 秒
- 每次重试前记录 WARNING 日志，方便监控和排查
- 所有重试失败后抛出 RetryExhaustedError

设计参考：
- AWS SDK 的 retry mode（standard / adaptive）
- Google Cloud 的 exponential backoff 策略
- Tenacity 库的重试理念（本实现为独立版本，避免额外依赖）
"""

import asyncio
import functools
import logging
import random
from typing import TypeVar, Callable, Awaitable, Any, Optional, Union, Tuple, Type

logger = logging.getLogger(__name__)

# 泛型类型变量：表示被包装的异步函数
F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


# ============================================================================
# 自定义异常
# ============================================================================


class RetryExhaustedError(Exception):
    """
    重试耗尽异常。

    当所有重试次数用尽后，函数仍然失败时抛出。
    包含原始异常信息和重试次数，方便上层进行降级处理。

    Attributes:
        original_error: 最后一次失败的异常对象
        attempts: 总共尝试的次数（1 + max_retries）
        func_name: 失败函数名称
    """

    def __init__(
        self,
        original_error: Exception,
        attempts: int,
        func_name: str = "unknown",
    ):
        self.original_error = original_error
        self.attempts = attempts
        self.func_name = func_name
        super().__init__(
            f"函数 '{func_name}' 在 {attempts} 次尝试后仍然失败。"
            f"最后一次错误: {type(original_error).__name__}: {original_error}"
        )


# ============================================================================
# 可重试异常判断
# ============================================================================

# 默认视为可重试的 HTTP 状态码
RETRYABLE_HTTP_STATUSES: Tuple[int, ...] = (
    429,  # Too Many Requests —— 限流，等待后重试
    500,  # Internal Server Error
    502,  # Bad Gateway
    503,  # Service Unavailable
    504,  # Gateway Timeout
)

# 默认视为可重试的异常类型
RETRYABLE_EXCEPTIONS: Tuple[Type[Exception], ...] = (
    asyncio.TimeoutError,
    ConnectionError,
    ConnectionResetError,
    TimeoutError,
    OSError,  # 包含 ConnectionRefusedError 等
)


def is_retryable(exception: Exception) -> bool:
    """
    判断异常是否值得重试。

    通常以下异常可重试：
    - 网络相关：超时、连接重置、DNS 解析失败
    - 服务端：5xx 错误、限流 429
    - 资源竞争：数据库锁、文件锁

    以下异常不应重试：
    - 客户端错误：400 Bad Request、401 Unauthorized
    - 数据错误：422 Validation Error

    Args:
        exception: 捕获到的异常对象

    Returns:
        True 表示可以重试，False 表示应直接抛出
    """
    # 检查是否为已知可重试异常类型
    if isinstance(exception, RETRYABLE_EXCEPTIONS):
        return True

    # 检查 httpx.HTTPStatusError（不硬导入 httpx 避免耦合）
    exc_type_name = type(exception).__name__
    if "HTTPStatusError" in exc_type_name or "HTTPError" in exc_type_name:
        # 尝试提取状态码
        status_code = getattr(exception, "status_code", None)
        if status_code is None and hasattr(exception, "response"):
            status_code = getattr(exception.response, "status_code", None)
        if status_code is not None and status_code in RETRYABLE_HTTP_STATUSES:
            return True

    # 检查是否包含可重试的关键词
    error_msg = str(exception).lower()
    retryable_keywords = [
        "rate limit",
        "too many requests",
        "timeout",
        "connection",
        "unavailable",
        "database is locked",
        "try again",
    ]
    if any(keyword in error_msg for keyword in retryable_keywords):
        return True

    return False


# ============================================================================
# 核心重试函数
# ============================================================================


async def retry_with_backoff(
    func: Callable[..., Awaitable[Any]],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_check: Optional[Callable[[Exception], bool]] = None,
    **kwargs: Any,
) -> Any:
    """
    对异步函数执行指数退避重试。

    重试延迟序列（base_delay=1.0）：
    - 第1次重试：等待 1.0s
    - 第2次重试：等待 2.0s
    - 第3次重试：等待 4.0s

    说明：总尝试次数 = 1（初始调用）+ max_retries
          即 max_retries=3 时最多共调用 4 次

    为减少"惊群效应"(Thundering Herd)，每次延迟会加入随机抖动 (±25%)：
    - 实际延迟 = delay * random.uniform(0.75, 1.25)

    Args:
        func: 要重试的异步函数
        *args: 函数的位置参数
        max_retries: 最大重试次数（不含初始调用），默认 3
        base_delay: 基础延迟秒数，默认 1.0
        max_delay: 单次最大延迟秒数，默认 60.0
        retryable_check: 自定义可重试判断函数，为 None 则使用默认 is_retryable()
        **kwargs: 函数的关键字参数

    Returns:
        函数成功执行时的返回值

    Raises:
        RetryExhaustedError: 所有重试耗尽后仍失败
        Exception: 不可重试的异常会直接向上抛出
    """
    if retryable_check is None:
        retryable_check = is_retryable

    func_name = getattr(func, "__name__", str(func))
    last_error: Optional[Exception] = None
    total_attempts = max_retries + 1  # 初始 + 重试

    for attempt in range(total_attempts):
        try:
            # 执行函数
            return await func(*args, **kwargs)
        except Exception as e:
            last_error = e

            # 判断是否可重试
            if not retryable_check(e):
                logger.error(
                    "函数 '%s' 遇到不可重试的异常，直接抛出: %s: %s",
                    func_name,
                    type(e).__name__,
                    str(e)[:200],
                )
                raise

            # 已达到最大重试次数
            if attempt >= max_retries:
                logger.error(
                    "函数 '%s' 重试耗尽（共 %d 次尝试）。最后错误: %s: %s",
                    func_name,
                    total_attempts,
                    type(e).__name__,
                    str(e)[:200],
                )
                raise RetryExhaustedError(
                    original_error=e,
                    attempts=total_attempts,
                    func_name=func_name,
                ) from e

            # 计算本次重试延迟（指数退避 + 随机抖动）
            delay = min(base_delay * (2 ** attempt), max_delay)
            jitter = random.uniform(0.75, 1.25)  # ±25% 随机抖动
            actual_delay = delay * jitter

            logger.warning(
                "函数 '%s' 第 %d/%d 次尝试失败 (%s: %s)，"
                "%.1f 秒后进行第 %d 次重试...",
                func_name,
                attempt + 1,
                total_attempts,
                type(e).__name__,
                str(e)[:100],
                actual_delay,
                attempt + 2,
            )

            await asyncio.sleep(actual_delay)

    # 理论上永远不会走到这里（循环内已处理），但保持安全性
    raise RetryExhaustedError(
        original_error=last_error or Exception("未知错误"),
        attempts=total_attempts,
        func_name=func_name,
    )


# ============================================================================
# 装饰器版本
# ============================================================================


def with_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_check: Optional[Callable[[Exception], bool]] = None,
) -> Callable[[F], F]:
    """
    指数退避重试的装饰器版本。

    使用方式：
        @with_retry(max_retries=3, base_delay=1.0)
        async def call_llm(prompt: str) -> str:
            ...

    说明：
        装饰器会创建一个包装函数，保留原函数的 __name__ 和 __doc__。

    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟秒数
        max_delay: 最大延迟秒数
        retryable_check: 自定义可重试判断函数

    Returns:
        装饰后的异步函数
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await retry_with_backoff(
                func,
                *args,
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
                retryable_check=retryable_check,
                **kwargs,
            )

        return wrapper  # type: ignore[return-value]

    return decorator
