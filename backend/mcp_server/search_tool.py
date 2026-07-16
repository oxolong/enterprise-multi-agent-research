"""
backend/mcp_server/search_tool.py

Web 搜索 MCP 工具 —— 实现多源网络搜索与可信度评估。

设计理念：
- 将网络搜索能力标准化为 MCP 工具，供 Agent 在深度调研中调用
- 支持多搜索引擎自动切换（主搜索 + 备用搜索），实现自动降级
- 对搜索结果进行可信度评估，帮助 Agent 判断信息质量
- 内置指数退避重试（通过基类 call_with_retry 实现）

MCP 工具标准化要点：

  1. 输入 Schema 标准化
     - 使用 MCPToolSchema 声明参数类型、约束和默认值
     - 必填参数通过 required_params 明确标注
     - 支持 OpenAI 和 Anthropic 双格式的工具定义导出

  2. 搜索结果格式化
     - 统一返回格式：{title, url, snippet, date, credibility_score}
     - 便于 Agent 解析和进一步处理（如调用爬虫工具获取全文）

  3. 可信度评估策略
     - 基于域名的快速打分（白名单/灰名单/黑名单）
     - .gov/.edu 等权威域名优先
     - 知名媒体和开源社区中等可信
     - 个人博客/匿名来源低可信度

  4. 自动降级策略
     - 主搜索引擎（DuckDuckGo）响应超时或失败时，自动切换备用引擎
     - 备用引擎失败时返回 partial 状态，附带降级说明
     - 单次失败不影响整体 Agent 运行
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus, urlparse

import httpx

from .base import MCPBaseTool, MCPToolResult, MCPToolSchema

logger = logging.getLogger(__name__)


# =============================================================================
# 可信度评分规则
# =============================================================================

# 高可信度域名（权威来源）
HIGH_CREDIBILITY_DOMAINS: Dict[str, float] = {
    ".gov": 0.95,
    ".edu": 0.90,
    ".ac.cn": 0.90,
    "wikipedia.org": 0.85,
    "baike.baidu.com": 0.80,
    "arxiv.org": 0.95,
    "scholar.google": 0.90,
    "pmc.ncbi.nlm.nih.gov": 0.95,
    "ieee.org": 0.90,
    "acm.org": 0.90,
    "nature.com": 0.90,
    "science.org": 0.90,
}

# 中等可信度域名（知名媒体/平台）
MEDIUM_CREDIBILITY_DOMAINS: Dict[str, float] = {
    "reuters.com": 0.80,
    "bbc.com": 0.80,
    "bbc.co.uk": 0.80,
    "bloomberg.com": 0.80,
    "economist.com": 0.80,
    "wsj.com": 0.80,
    "nytimes.com": 0.80,
    "github.com": 0.75,
    "stackoverflow.com": 0.75,
    "medium.com": 0.60,
    "zhihu.com": 0.65,
    "csdn.net": 0.55,
    "jianshu.com": 0.50,
    "cnblogs.com": 0.55,
    "36kr.com": 0.70,
    "huxiu.com": 0.70,
    "jiqizhixin.com": 0.70,
}

# 低可信度域名（个人博客/未知来源）
LOW_CREDIBILITY_PATTERNS: List[str] = [
    r"\.blogspot\.",
    r"\.wordpress\.",
    r"\.tumblr\.",
    r"\.weebly\.",
    r"\.wixsite\.",
]


class WebSearchTool(MCPBaseTool):
    """
    Web 搜索 MCP 工具。

    使用 DuckDuckGo Instant Answer API 作为主搜索引擎，
    备用 Google Custom Search API（如果配置了 API Key）。

    特性：
    - 多引擎自动切换与降级
    - 搜索结果可信度评级
    - 超时保护（30s）
    - 指数退避重试
    - 结果去重

    使用示例:
        tool = WebSearchTool()
        result = await tool.call_with_retry(
            params={"query": "AI Agent 2025年发展趋势", "num_results": 5},
            trace_id="trace-xxx",
        )
    """

    tool_name: str = "web_search"
    tool_description: str = (
        "网络搜索引擎工具，根据用户查询返回相关网页的标题、URL、摘要和发布日期。"
        "适用于获取最新信息、事实查询、新闻搜索、趋势分析等场景。"
        "支持中文和英文搜索，自动评估信息来源可信度。"
    )
    tool_schema: MCPToolSchema = MCPToolSchema(
        tool_name="web_search",
        description=tool_description,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索查询字符串。建议使用自然语言描述或关键词语句，"
                                   "控制在200字以内以获得最佳搜索效果。",
                },
                "num_results": {
                    "type": "integer",
                    "description": "返回的最大结果数量（1-20）",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 20,
                },
                "language": {
                    "type": "string",
                    "description": "搜索结果语言偏好",
                    "enum": ["zh-CN", "en-US", "auto"],
                    "default": "auto",
                },
                "freshness": {
                    "type": "string",
                    "description": "时效性过滤: day/week/month/year（空表示不限）",
                    "enum": ["", "day", "week", "month", "year"],
                    "default": "",
                },
            },
        },
        required_params=["query"],
    )

    # HTTP 客户端配置
    HTTP_TIMEOUT: float = 30.0
    USER_AGENT: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 "
        "EnterpriseResearchBot/1.0"
    )

    # 备用搜索引擎配置
    FALLBACK_SEARCH_URL: str = "https://html.duckduckgo.com/html/"

    def __init__(self, google_api_key: Optional[str] = None, google_cx: Optional[str] = None) -> None:
        """
        初始化 Web 搜索工具。

        Args:
            google_api_key: Google Custom Search API Key（可选，用于备用搜索）。
            google_cx: Google Custom Search Engine ID（可选，用于备用搜索）。
        """
        super().__init__()
        self._google_api_key: Optional[str] = google_api_key
        self._google_cx: Optional[str] = google_cx
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """获取或创建 HTTP 客户端（复用连接）。"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.HTTP_TIMEOUT),
                headers={"User-Agent": self.USER_AGENT},
                follow_redirects=True,
            )
        return self._client

    # =========================================================================
    # 核心执行方法
    # =========================================================================

    async def execute(self, params: Dict[str, Any], trace_id: str) -> MCPToolResult:
        """
        执行 Web 搜索。

        执行流程：
        1. 提取参数（query, num_results, language, freshness）
        2. 调用主搜索引擎（DuckDuckGo Instant Answer API）
        3. 如果主引擎失败，自动切换备用引擎（DuckDuckGo HTML / Google CSE）
        4. 对每条结果进行可信度评估
        5. 格式化为标准返回格式

        Args:
            params: 搜索参数字典。
            trace_id: 调用链追踪 ID。

        Returns:
            MCPToolResult: 标准化搜索结果。
        """
        start_time: float = time.monotonic()
        query: str = params.get("query", "").strip()
        num_results: int = min(params.get("num_results", 10), 20)
        language: str = params.get("language", "auto")
        freshness: str = params.get("freshness", "")

        if not query:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message="搜索查询不能为空",
            )

        logger.info(
            "[web_search] 开始搜索: query='%s', num=%d, lang=%s (trace_id=%s)",
            query[:100], num_results, language, trace_id,
        )

        search_results: List[Dict[str, Any]] = []
        degradation_note: Optional[str] = None

        # 步骤1: 尝试主搜索引擎
        try:
            search_results = await self._search_duckduckgo_api(
                query=query,
                num_results=num_results,
                language=language,
                freshness=freshness,
            )
            logger.info(
                "[web_search] DuckDuckGo API 搜索成功: 返回 %d 条结果",
                len(search_results),
            )
        except Exception as e:
            logger.warning(
                "[web_search] DuckDuckGo API 搜索失败: %s，尝试备用引擎...", e
            )

        # 步骤2: 主引擎失败，尝试备用引擎（自动降级）
        if not search_results:
            try:
                search_results = await self._fallback_search(
                    query=query,
                    num=num_results,
                )
                if search_results:
                    degradation_note = (
                        f"主搜索引擎不可用，已自动降级到备用搜索。"
                        f"返回 {len(search_results)} 条结果。"
                    )
                    logger.info(
                        "[web_search] 备用搜索成功: 返回 %d 条结果",
                        len(search_results),
                    )
            except Exception as e:
                logger.error("[web_search] 备用搜索也失败: %s", e)
                degradation_note = "所有搜索引擎均不可用"

        # 步骤3: 去重和截取
        search_results = self._deduplicate_results(search_results)
        search_results = search_results[:num_results]

        # 步骤4: 评估可信度
        for result in search_results:
            url: str = result.get("url", "")
            result["credibility_score"] = await self._rate_source(url)

        # 步骤5: 构建返回结果
        elapsed_ms: int = int((time.monotonic() - start_time) * 1000)
        source_metadata: Dict[str, Any] = {
            "query": query,
            "total_results_found": len(search_results),
            "search_engine": "duckduckgo" if not degradation_note else "fallback",
            "search_timestamp": datetime.now(timezone.utc).isoformat(),
            "degradation_note": degradation_note,
        }

        if not search_results and not degradation_note:
            return MCPToolResult.success_result(
                data=[],
                duration_ms=elapsed_ms,
                source_metadata=source_metadata,
            )

        if degradation_note and not search_results:
            return MCPToolResult.error_result(
                error_code="UPSTREAM_ERROR",
                error_message=degradation_note,
                duration_ms=elapsed_ms,
            )
        elif degradation_note:
            # 部分成功（降级）
            result = MCPToolResult.success_result(
                data=search_results,
                duration_ms=elapsed_ms,
                source_metadata=source_metadata,
            )
            result.success = True
            return result
        else:
            return MCPToolResult.success_result(
                data=search_results,
                duration_ms=elapsed_ms,
                source_metadata=source_metadata,
            )

    # =========================================================================
    # DuckDuckGo Instant Answer API
    # =========================================================================

    async def _search_duckduckgo_api(
        self,
        query: str,
        num_results: int = 10,
        language: str = "auto",
        freshness: str = "",
    ) -> List[Dict[str, Any]]:
        """
        通过 DuckDuckGo Instant Answer API 搜索。

        DuckDuckGo 提供免费的非官方 API，无需 API Key。
        API 端点: https://api.duckduckgo.com/?q=xxx&format=json

        注意：
        - Instant Answer API 主要返回知识图谱类结果（如 Wikipedia 摘要）
        - 对于常规网页搜索，结果可能较少
        - 如果返回结果不足，会自动降级到 HTML 抓取方式

        Args:
            query: 搜索查询。
            num_results: 期望结果数。
            language: 语言偏好。
            freshness: 时效性过滤。

        Returns:
            List[Dict]: 搜索结果列表。
        """
        client = await self._get_client()

        try:
            # DuckDuckGo Instant Answer API
            api_url: str = "https://api.duckduckgo.com/"
            params: Dict[str, Any] = {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
                "t": "enterprise_research_bot",
            }

            response = await client.get(api_url, params=params)
            response.raise_for_status()
            data: Dict[str, Any] = response.json()

            results: List[Dict[str, Any]] = []

            # 提取 Abstract（知识卡片摘要）
            abstract: str = data.get("Abstract", "")
            abstract_url: str = data.get("AbstractURL", "")
            abstract_source: str = data.get("AbstractSource", "")
            if abstract and abstract_url:
                results.append({
                    "title": data.get("Heading", query),
                    "url": abstract_url,
                    "snippet": abstract,
                    "date": "",
                    "source": abstract_source or "DuckDuckGo",
                })

            # 提取 RelatedTopics（相关主题）
            related_topics: List[Dict[str, Any]] = data.get("RelatedTopics", [])
            for topic in related_topics[:num_results]:
                text: str = topic.get("Text", "")
                first_url: str = topic.get("FirstURL", "")
                if text and first_url:
                    # 解析 "Description - URL" 格式
                    parts = text.rsplit(" - ", 1) if " - " in text else (text, "")
                    title: str = parts[0].strip() if len(parts) > 1 else text[:100]
                    snippet: str = parts[1].strip() if len(parts) > 1 else text
                    results.append({
                        "title": title,
                        "url": first_url,
                        "snippet": snippet,
                        "date": "",
                        "source": "DuckDuckGo Related",
                    })

            return results[:num_results]

        except httpx.TimeoutException as e:
            raise TimeoutError(f"DuckDuckGo API 搜索超时: {e}") from e
        except httpx.HTTPStatusError as e:
            raise ConnectionError(f"DuckDuckGo API 返回错误状态: {e.response.status_code}") from e
        except Exception as e:
            logger.warning("DuckDuckGo API 搜索异常: %s", e)
            raise

    # =========================================================================
    # 备用搜索
    # =========================================================================

    async def _fallback_search(self, query: str, num: int) -> List[Dict[str, Any]]:
        """
        备用搜索引擎 —— DuckDuckGo HTML 页面抓取。

        当 Instant Answer API 不可用时，直接抓取 DuckDuckGo 的 HTML 搜索结果页。

        Args:
            query: 搜索查询。
            num: 期望结果数。

        Returns:
            List[Dict]: 搜索结果列表。
        """
        return await self._search_duckduckgo_html(query, num)

    async def _search_duckduckgo_html(
        self, query: str, num: int = 10
    ) -> List[Dict[str, Any]]:
        """
        DuckDuckGo HTML 搜索（解析 HTML 页面获取结果）。

        这是最可靠的备用方案，因为 DuckDuckGo 的 HTML 搜索结果页稳定性高。
        通过正则表达式从 HTML 中提取标题、URL、摘要。

        Args:
            query: 搜索查询。
            num: 期望结果数。

        Returns:
            List[Dict]: 搜索结果列表。
        """
        client = await self._get_client()

        try:
            response = await client.post(
                self.FALLBACK_SEARCH_URL,
                data={"q": query, "b": "", "kl": "cn-zh"},
            )
            response.raise_for_status()
            html: str = response.text

            results: List[Dict[str, Any]] = []

            # 使用正则从 HTML 提取搜索结果
            # DuckDuckGo HTML 结构: 每个结果包含在 class="result" 的 div 中
            result_blocks: List[str] = re.findall(
                r'<div[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
                html, re.DOTALL,
            )

            # 备用解析：提取所有链接和摘要
            if not result_blocks:
                # 提取链接标题
                links: List[str] = re.findall(
                    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                    html, re.DOTALL,
                )
                # 提取摘要
                snippets: List[str] = re.findall(
                    r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
                    html, re.DOTALL,
                )

                for i, (url, title_html) in enumerate(links[:num]):
                    title = re.sub(r"<[^>]+>", "", title_html).strip()
                    snippet = ""
                    if i < len(snippets):
                        snippet = re.sub(r"<[^>]+>", "", snippets[i]).strip()

                    if url and title:
                        results.append({
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                            "date": "",
                            "source": "DuckDuckGo HTML",
                        })
            else:
                for block in result_blocks[:num]:
                    url_match = re.search(
                        r'href="([^"]+)"', block
                    )
                    title_match = re.search(
                        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>',
                        block, re.DOTALL,
                    )
                    snippet_match = re.search(
                        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
                        block, re.DOTALL,
                    )

                    if url_match:
                        url: str = url_match.group(1)
                        title: str = ""
                        if title_match:
                            title = re.sub(r"<[^>]+>", "", title_match.group(1)).strip()
                        snippet: str = ""
                        if snippet_match:
                            snippet = re.sub(
                                r"<[^>]+>", "", snippet_match.group(1)
                            ).strip()

                        results.append({
                            "title": title or url[:60],
                            "url": url,
                            "snippet": snippet,
                            "date": "",
                            "source": "DuckDuckGo HTML",
                        })

            return results[:num]

        except httpx.TimeoutException as e:
            raise TimeoutError(f"DuckDuckGo HTML 搜索超时: {e}") from e
        except Exception as e:
            logger.warning("DuckDuckGo HTML 搜索异常: %s", e)
            raise

    # =========================================================================
    # 可信度评估
    # =========================================================================

    async def _rate_source(self, url: str) -> float:
        """
        基于域名的快速可信度评分。

        评分规则：
        1. 高可信度（.gov/.edu/权威机构）: 0.85-0.95
        2. 中等可信度（知名媒体/平台）: 0.60-0.85
        3. 默认（非低信誉）: 0.50
        4. 低可信度（个人博客/匿名来源）: 0.20-0.40
        5. 未知（无法解析URL）: 0.50

        评估维度：
        - 域名权威性（40%）
        - TLD 可信度（30%）
        - HTTPS 使用（20%）
        - 路径深度（10%）

        Args:
            url: 待评估的 URL。

        Returns:
            float: 可信度分数（0-1）。
        """
        if not url:
            return 0.50

        try:
            parsed = urlparse(url)
            domain: str = parsed.netloc.lower()
            scheme: str = parsed.scheme.lower()

            score: float = 0.0
            weight_sum: float = 0.0

            # 1. 域名权威性检查（权重 0.4）
            weight: float = 0.4
            weight_sum += weight

            # 检查高可信度域名
            matched: bool = False
            for trusted_domain, trusted_score in HIGH_CREDIBILITY_DOMAINS.items():
                if trusted_domain in domain:
                    score += weight * trusted_score
                    matched = True
                    break

            # 检查中等可信度域名
            if not matched:
                for medium_domain, medium_score in MEDIUM_CREDIBILITY_DOMAINS.items():
                    if medium_domain in domain:
                        score += weight * medium_score
                        matched = True
                        break

            # 检查低可信度模式
            if not matched:
                is_low: bool = False
                for pattern in LOW_CREDIBILITY_PATTERNS:
                    if re.search(pattern, domain):
                        score += weight * 0.30
                        is_low = True
                        break
                if not is_low:
                    # 默认中等偏低
                    score += weight * 0.50

            # 2. TLD 可信度（权重 0.3）
            weight = 0.3
            weight_sum += weight

            tld_match = re.search(r"\.([a-z]{2,})$", domain)
            tld: str = tld_match.group(1) if tld_match else ""

            if tld in ("gov", "edu", "mil"):
                score += weight * 0.95
            elif tld in ("org",):
                score += weight * 0.75
            elif tld in ("com", "net", "co"):
                score += weight * 0.60
            elif tld in ("io", "ai", "dev"):
                score += weight * 0.55
            else:
                score += weight * 0.50

            # 3. HTTPS 使用（权重 0.2）
            weight = 0.2
            weight_sum += weight
            if scheme == "https":
                score += weight * 1.0
            else:
                score += weight * 0.5

            # 4. 路径深度（权重 0.1）—— 更深路径可能包含更具体内容
            weight = 0.1
            weight_sum += weight
            path: str = parsed.path
            depth: int = len([p for p in path.split("/") if p])
            if depth <= 2:
                score += weight * 0.9  # 浅路径通常是主站页面
            elif depth <= 4:
                score += weight * 0.7
            else:
                score += weight * 0.5

            # 归一化到 [0, 1]
            final_score: float = score / weight_sum if weight_sum > 0 else 0.5
            return round(min(max(final_score, 0.0), 1.0), 2)

        except Exception:
            return 0.50

    # =========================================================================
    # 结果去重
    # =========================================================================

    def _deduplicate_results(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        按 URL 去重搜索结果。

        保留首次出现的条目（通常是评分最高的）。

        Args:
            results: 原始搜索结果列表。

        Returns:
            List[Dict]: 去重后的结果列表。
        """
        seen_urls: set = set()
        deduped: List[Dict[str, Any]] = []

        for result in results:
            url: str = result.get("url", "").lower().rstrip("/")
            # 规范化 URL
            url = re.sub(r"[?#].*$", "", url)

            if url and url not in seen_urls:
                seen_urls.add(url)
                deduped.append(result)
            elif not url:
                # 无 URL 的结果（不太可能，但做防御）
                deduped.append(result)

        return deduped

    # =========================================================================
    # 清理
    # =========================================================================

    async def close(self) -> None:
        """关闭 HTTP 客户端连接。"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
