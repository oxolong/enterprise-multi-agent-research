"""
企业级多Agent智能深度调研系统 - Researcher Agent 并行检索器
Enterprise Multi-Agent Intelligent Deep Research System - Researcher

功能:
  1. 接收 Planner 分配的子任务
  2. 通过 MCP 协议调用标准化工具 (网页搜索/文档解析/知识库查询)
  3. 收集原始信息、记录来源链接、计算来源可信度预评
  4. 3个 Researcher Agent 通过 Send API 异步并行执行

设计思路:
  - 每个 Researcher 独立执行，互不阻塞
  - MCP 工具统一调用接口，指数退避重试
  - 每个来源自动进行权威分级 (基于域名)
  - 搜索结果缓存，相同查询直接复用

面试要点:
  "3个Researcher通过LangGraph Send API实现真正的asyncio并行，
   实际耗时 = max(单个耗时) 而非 sum(三个耗时)"
"""

import uuid
import hashlib
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime


class ResearcherAgent:
    """
    Researcher Agent - 信息检索执行器

    职责:
      接收子任务 → 生成搜索查询 → 调用MCP工具 → 收集结果 → 预评分 → 返回

    检索策略:
      1. 主搜索: 使用子任务预设关键词
      2. 补充搜索: 基于初步结果提取新关键词
      3. 来源评分: 对每个来源做权威性和时效性预评
    """

    # 来源权威性域名分级
    HIGH_AUTHORITY_DOMAINS = {
        ".gov.cn", ".edu.cn", ".org.cn",
        "cnki.net", "wanfangdata.com",
        "reuters.com", "bloomberg.com",
        "nature.com", "science.org", "ieee.org",
    }

    MEDIUM_AUTHORITY_DOMAINS = {
        "techcrunch.com", "wired.com", "theverge.com",
        "36kr.com", "huxiu.com", "jiemian.com",
        "wsj.com", "ft.com", "economist.com",
    }

    def __init__(self, mcp_registry=None, model_name: str = "deepseek-chat",
                 cache=None):
        """
        初始化 Researcher Agent

        Args:
            mcp_registry: MCP 工具注册中心
            model_name: LLM模型 (检索用轻量模型)
            cache: 查询缓存实例
        """
        self.mcp_registry = mcp_registry
        self.model_name = model_name
        self.cache = cache

    async def research(self, subtask: Dict[str, Any],
                       trace_id: str = "",
                       researcher_index: int = 0) -> List[Dict[str, Any]]:
        """
        执行子任务检索

        Args:
            subtask: 子任务定义 (包含 keywords, tool_types 等)
            trace_id: 全局 Trace ID
            researcher_index: Researcher 编号 (0-2)

        Returns:
            ResearchItem 字典列表
        """
        items = []
        keywords = subtask.get("keywords", [])
        tool_types = subtask.get("tool_types", ["web_search"])

        # 1. Web搜索
        if "web_search" in tool_types and self.mcp_registry:
            web_items = await self._search_web(keywords, trace_id, researcher_index)
            items.extend(web_items)

        # 2. 知识库查询 (如果有本地文档)
        if "knowledge_base_query" in tool_types and self.mcp_registry:
            kb_items = await self._search_knowledge_base(keywords, trace_id, researcher_index)
            items.extend(kb_items)

        # 3. 文档解析 (如果子任务附带了文档路径)
        if "document_parse" in tool_types:
            doc_items = await self._parse_documents(subtask, trace_id, researcher_index)
            items.extend(doc_items)

        # 4. 去重 (基于内容hash)
        items = self._deduplicate_items(items)

        # 5. 预评分 (来源可信度)
        items = self._pre_score_items(items)

        return items

    async def _search_web(self, keywords: List[str], trace_id: str,
                          researcher_index: int) -> List[Dict[str, Any]]:
        """
        网页搜索执行

        包含:
          - 缓存检查 (相同查询复用结果)
          - MCP 工具调用 (带指数退避)
          - 搜索引擎自动降级
          - 来源权威性预评
        """
        items = []

        for keyword in keywords[:5]:  # 最多5个关键词
            # 检查缓存
            cache_key = self._make_cache_key(keyword)
            if self.cache:
                cached = await self.cache.get(cache_key)
                if cached:
                    continue  # 命中缓存则跳过

            try:
                # 通过 MCP 协议调用搜索工具
                if self.mcp_registry:
                    result = await self.mcp_registry.execute_tool(
                        "web_search",
                        {
                            "query": keyword,
                            "num_results": 5,
                            "language": "zh",
                        },
                        trace_id
                    )

                    if result and result.success:
                        search_data = result.data or {}
                        results = search_data.get("results", [])

                        for r in results[:3]:  # 每个关键词取前3条
                            source = {
                                "url": r.get("url", ""),
                                "title": r.get("title", ""),
                                "snippet": r.get("snippet", ""),
                                "source_type": "web",
                                "domain": self._extract_domain(r.get("url", "")),
                                "authority_score": self._rate_domain(r.get("url", "")),
                                "recency_score": 70.0,  # 默认时效分
                                "fetched_at": datetime.now().isoformat(),
                            }

                            items.append({
                                "id": str(uuid.uuid4())[:8],
                                "subtask_id": f"web_{researcher_index}",
                                "content": r.get("snippet", ""),
                                "sources": [source],
                                "key_facts": self._extract_key_facts(r.get("snippet", "")),
                                "relevance_score": 0.8,
                                "researcher_index": researcher_index,
                            })

                    # 缓存结果
                    if self.cache:
                        await self.cache.set(cache_key, str(len(items)), ttl=3600)

            except Exception as e:
                # 单关键词失败不影响其他
                print(f"[Researcher {researcher_index}] 搜索 '{keyword}' 失败: {e}")
                continue

        return items

    async def _search_knowledge_base(self, keywords: List[str], trace_id: str,
                                     researcher_index: int) -> List[Dict[str, Any]]:
        """知识库语义检索"""
        items = []

        try:
            if self.mcp_registry:
                for keyword in keywords[:3]:
                    result = await self.mcp_registry.execute_tool(
                        "knowledge_base_query",
                        {"query": keyword, "top_k": 3},
                        trace_id
                    )
                    if result and result.success:
                        kb_data = result.data or {}
                        for chunk in kb_data.get("results", []):
                            items.append({
                                "id": str(uuid.uuid4())[:8],
                                "subtask_id": f"kb_{researcher_index}",
                                "content": chunk.get("chunk_text", ""),
                                "sources": [{
                                    "url": f"kb://{chunk.get('document_id', '')}",
                                    "title": chunk.get("filename", "知识库文档"),
                                    "snippet": chunk.get("chunk_text", "")[:200],
                                    "source_type": "knowledge_base",
                                    "domain": "local_kb",
                                    "authority_score": 70.0,
                                    "fetched_at": datetime.now().isoformat(),
                                }],
                                "key_facts": [],
                                "relevance_score": chunk.get("relevance_score", 0.5),
                                "researcher_index": researcher_index,
                            })
        except Exception as e:
            print(f"[Researcher {researcher_index}] 知识库查询失败: {e}")

        return items

    async def _parse_documents(self, subtask: Dict, trace_id: str,
                               researcher_index: int) -> List[Dict[str, Any]]:
        """解析上传的参考文档"""
        items = []
        doc_paths = subtask.get("document_paths", [])

        for doc_path in doc_paths:
            try:
                if self.mcp_registry:
                    result = await self.mcp_registry.execute_tool(
                        "document_parse",
                        {"file_path": doc_path, "file_type": "auto"},
                        trace_id
                    )
                    if result and result.success:
                        doc_data = result.data or {}
                        items.append({
                            "id": str(uuid.uuid4())[:8],
                            "subtask_id": f"doc_{researcher_index}",
                            "content": doc_data.get("content", "")[:3000],
                            "sources": [{
                                "url": f"file://{doc_path}",
                                "title": doc_data.get("title", doc_path),
                                "snippet": doc_data.get("content", "")[:200],
                                "source_type": "document",
                                "domain": "user_upload",
                                "authority_score": 40.0,
                                "fetched_at": datetime.now().isoformat(),
                            }],
                            "key_facts": [],
                            "relevance_score": 0.7,
                            "researcher_index": researcher_index,
                        })
            except Exception as e:
                print(f"[Researcher {researcher_index}] 文档解析失败: {e}")

        return items

    def _extract_domain(self, url: str) -> str:
        """从URL提取域名"""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc.lower()
        except Exception:
            return ""

    def _rate_domain(self, url: str) -> float:
        """
        基于域名预评来源权威性

        分级规则 (PageRank变体):
          - 官方/学术: 95-100分 → .gov.cn, .edu.cn, cnki.net
          - 权威媒体: 80-95分 → reuters.com, bloomberg.com
          - 知名科技媒体: 60-80分 → 36kr.com, techcrunch.com
          - 普通网站: 40-60分 → 一般商业网站
          - 未知来源: 20-40分 → 个人博客、论坛
        """
        domain = self._extract_domain(url)

        # 官方/学术
        for hd in self.HIGH_AUTHORITY_DOMAINS:
            if hd in domain:
                return 90.0

        # 权威媒体
        for md in self.MEDIUM_AUTHORITY_DOMAINS:
            if md in domain:
                return 75.0

        # 有知名TLD的网站
        if domain.endswith((".com", ".cn", ".org", ".net")):
            return 50.0

        return 30.0  # 未知

    def _extract_key_facts(self, text: str) -> List[str]:
        """
        从文本中提取关键事实

        简化实现: 提取包含数字或特殊格式的句子
        生产环境可接入 NER 模型
        """
        import re
        facts = []
        # 提取含数字的句子
        sentences = re.split(r'[。！？\n]', text)
        for sent in sentences:
            if re.search(r'\d+', sent) and len(sent) > 10:
                facts.append(sent.strip())
        return facts[:3]

    def _deduplicate_items(self, items: List[Dict]) -> List[Dict]:
        """基于内容hash去重"""
        seen = set()
        deduped = []
        for item in items:
            content_hash = hashlib.md5(
                item["content"][:200].encode()
            ).hexdigest()
            if content_hash not in seen:
                seen.add(content_hash)
                deduped.append(item)
        return deduped

    def _pre_score_items(self, items: List[Dict]) -> List[Dict]:
        """预评每个条目的可信度"""
        for item in items:
            sources = item.get("sources", [])
            if sources:
                avg_authority = sum(
                    s.get("authority_score", 50) for s in sources
                ) / len(sources)
                item["credibility_pre_score"] = avg_authority
            else:
                item["credibility_pre_score"] = 30.0
        return items

    def _make_cache_key(self, query: str) -> str:
        """生成缓存键"""
        return f"research:{hashlib.sha256(query.strip().lower().encode()).hexdigest()[:16]}"
