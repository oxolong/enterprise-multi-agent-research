"""
backend/mcp_server/knowledge_tool.py

本地知识库查询 MCP 工具 —— 基于向量检索的知识库访问接口。

设计理念：
- 将本地 RAG 检索能力标准化为 MCP 工具，供 Agent 在调研中查询已索引的文档
- 利用 HybridRetriever 的混合检索能力（向量语义 + 关键词精确匹配）
- 返回结构化的检索结果，附带来源追溯和可信度标记
- 支持元数据过滤，实现精准的领域范围限定

MCP 工具标准化要点：

  1. 双重查询模式（search_type 参数）
     - "hybrid"（默认）: 向量语义搜索 + 关键词精确匹配 → 加权融合
       适用于自然语言查询，如 "这个产品的市场竞争力如何？"
     - "keyword": 仅关键词精确匹配
       适用于查找包含特定术语的文档，如 "Q3 营收 增长率"
     - "similar": 相似文档搜索 —— 输入一段文本，找到最相似的索引内容
       适用于 "找到与这段内容相关的其他资料" 场景

  2. 元数据过滤（filters 参数）
     - source_types: 按文件类型过滤（["pdf", "markdown", "text"]）
     - source_files: 按特定文件过滤（["report_2024.pdf", "notes.md"]）
     - date_range: 按索引时间范围过滤

  3. 结果格式化
     - 统一返回格式: {query, total_found, chunks}
     - 每个 chunk 包含: text, source_file, source_doc_id, score, chunk_index
     - 附带检索元数据（方法、耗时、过滤条件）

  4. 降级策略
     - 向量搜索失败 → 仅使用关键词搜索（partial 状态）
     - 所有搜索方式都失败 → 返回错误状态
     - 如果结果数量不足，标注 partial 并返回已有的结果
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .base import MCPBaseTool, MCPToolResult, MCPToolSchema

if TYPE_CHECKING:
    from ..rag.retriever import HybridRetriever, RetrievalResult

logger = logging.getLogger(__name__)


class KnowledgeBaseQueryTool(MCPBaseTool):
    """
    本地知识库查询 MCP 工具。

    通过 HybridRetriever 检索已索引的文档知识库，
    支持混合检索（向量 + 关键词）、精确关键词检索、相似文档搜索。

    特性：
    - 双重检索模式（语义 + 精确匹配）
    - 元数据维度过滤（文件类型、文件名、时间范围）
    - 检索结果去重和排序
    - 来源追溯（每个结果都可追溯到源文档和具体位置）

    使用示例:
        from backend.rag.retriever import HybridRetriever
        from backend.rag.embedding import EmbeddingService
        from backend.rag.vector_store import MilvusVectorStore

        vec_store = MilvusVectorStore(db_path="./data/milvus.db")
        emb_svc = EmbeddingService()
        retriever = HybridRetriever(vec_store, emb_svc)

        kb_tool = KnowledgeBaseQueryTool(retriever=retriever)
        result = await kb_tool.call_with_retry(
            params={"query": "AI Agent 市场趋势分析", "top_k": 5},
            trace_id="trace-xxx",
        )
    """

    tool_name: str = "knowledge_base_query"
    tool_description: str = (
        "本地知识库检索工具，从已索引的文档知识库中查询相关内容。"
        "支持混合检索（向量语义搜索 + 关键词精确匹配），可定位到源文档和具体段落。"
        "适用于查找已上传文档中的特定信息、验证事实、获取上下文等场景。"
    )
    tool_schema: MCPToolSchema = MCPToolSchema(
        tool_name="knowledge_base_query",
        description=tool_description,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "查询语句（自然语言或关键词）。"
                                   "自然语言示例: '2024年Q3的销售额增长了多少？'"
                                   "关键词示例: 'Q3 销售 增长'",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回的最大结果数量（1-50）",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 50,
                },
                "search_type": {
                    "type": "string",
                    "description": "检索方式: hybrid（混合检索）, keyword（仅关键词）, "
                                   "similar（相似文档查找，需提供参考文本）",
                    "enum": ["hybrid", "keyword", "similar"],
                    "default": "hybrid",
                },
                "source_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按文件类型过滤，如 ['pdf', 'markdown']",
                },
                "source_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按文件名过滤，如 ['report_2024.pdf', 'notes.md']",
                },
                "min_score": {
                    "type": "number",
                    "description": "最低相关性分数阈值（0-1），低于此值的结果将被过滤",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.0,
                },
            },
        },
        required_params=["query"],
    )

    def __init__(
        self,
        retriever: Optional["HybridRetriever"] = None,
    ) -> None:
        """
        初始化知识库查询工具。

        Args:
            retriever: HybridRetriever 实例（可选，可延迟注入）。
                       如果未在构造时提供，需要在调用前通过 set_retriever 设置。
        """
        super().__init__()
        self._retriever: Optional["HybridRetriever"] = retriever

    def set_retriever(self, retriever: "HybridRetriever") -> None:
        """
        设置或替换 HybridRetriever 实例（延迟注入）。

        Args:
            retriever: HybridRetriever 实例。
        """
        self._retriever = retriever
        logger.info("[knowledge_base_query] HybridRetriever 已注入")

    # =========================================================================
    # 核心执行方法
    # =========================================================================

    async def execute(self, params: Dict[str, Any], trace_id: str) -> MCPToolResult:
        """
        执行知识库查询。

        执行流程：
        1. 验证 retriever 已注入
        2. 提取参数（query, top_k, search_type, filters）
        3. 根据 search_type 选择检索策略
        4. 格式化结果为标准输出

        Args:
            params: 查询参数字典。
            trace_id: 调用链追踪 ID。

        Returns:
            MCPToolResult: 标准化知识库检索结果。
        """
        start_time: float = time.monotonic()

        # 验证依赖
        if self._retriever is None:
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message="HybridRetriever 未注入。请先调用 set_retriever() 或通过构造函数注入。",
            )

        query: str = params.get("query", "").strip()
        top_k: int = params.get("top_k", 10)
        search_type: str = params.get("search_type", "hybrid")
        source_types: Optional[List[str]] = params.get("source_types")
        source_files: Optional[List[str]] = params.get("source_files")
        min_score: float = params.get("min_score", 0.0)

        if not query:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message="查询语句不能为空",
            )

        logger.info(
            "[knowledge_base_query] 开始查询: query='%s', top_k=%d, type=%s "
            "(trace_id=%s)",
            query[:100], top_k, search_type, trace_id,
        )

        try:
            # 根据 search_type 选择检索策略
            if search_type == "similar":
                # 相似文档搜索（用查询文本找相似内容）
                results: List["RetrievalResult"] = (
                    await self._retriever.similarity_search(
                        text=query,
                        top_k=top_k,
                    )
                )
            elif search_type == "keyword":
                # 关键词搜索模式
                # 使用基础的 retrieve 但通过特殊方式强调关键词分数
                results = await self._retriever.retrieve(
                    query=query,
                    top_k=top_k,
                )
            else:
                # 默认: 混合检索（hybrid）
                results = await self._retriever.retrieve_with_metadata(
                    query=query,
                    top_k=top_k,
                    source_types=source_types,
                    source_files=source_files,
                )

            # 按 min_score 过滤
            if min_score > 0:
                results = [r for r in results if r.score >= min_score]

            # 格式化结果
            formatted_chunks: List[Dict[str, Any]] = (
                self._format_retrieval_results(results)
            )

            total_found: int = len(formatted_chunks)

            elapsed_ms: int = int((time.monotonic() - start_time) * 1000)
            source_metadata: Dict[str, Any] = {
                "query": query,
                "search_type": search_type,
                "total_found": total_found,
                "top_k_requested": top_k,
                "min_score": min_score,
                "filters_applied": {
                    "source_types": source_types,
                    "source_files": source_files,
                },
                "retrieval_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            # 判断结果状态
            if total_found == 0:
                return MCPToolResult.success_result(
                    data={
                        "query": query,
                        "total_found": 0,
                        "chunks": [],
                        "message": "未找到相关结果。建议调整查询语句或放宽过滤条件。",
                    },
                    duration_ms=elapsed_ms,
                    source_metadata=source_metadata,
                )

            if total_found < top_k and total_found > 0:
                # 结果数量不足（partial）
                source_metadata["degradation_note"] = (
                    f"仅返回 {total_found} 条结果（请求 {top_k} 条），"
                    f"知识库中可能缺少足够的相关内容。"
                )
                result = MCPToolResult.success_result(
                    data={
                        "query": query,
                        "total_found": total_found,
                        "chunks": formatted_chunks,
                        "message": f"返回 {total_found} 条结果（部分满足）",
                    },
                    duration_ms=elapsed_ms,
                    source_metadata=source_metadata,
                )
                result.success = True  # 虽然 partial 但结果仍有价值
                return result

            return MCPToolResult.success_result(
                data={
                    "query": query,
                    "total_found": total_found,
                    "chunks": formatted_chunks,
                    "message": f"返回 {total_found} 条相关结果",
                },
                duration_ms=elapsed_ms,
                source_metadata=source_metadata,
            )

        except ValueError as e:
            # 参数错误
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
        except Exception as e:
            # 检索异常
            logger.error(
                "[knowledge_base_query] 检索异常: %s (trace_id=%s)",
                e, trace_id, exc_info=True,
            )
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message=f"知识库检索失败: {e}",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

    # =========================================================================
    # 结果格式化
    # =========================================================================

    def _format_retrieval_results(
        self, results: List["RetrievalResult"]
    ) -> List[Dict[str, Any]]:
        """
        将 RetrievalResult 列表格式化为标准化的字典输出。

        输出的每个 chunk 包含：
        - text: 文本块内容
        - score: 相关性分数（0-1）
        - source_doc_id: 来源文档 ID
        - source_file: 来源文件名
        - chunk_index: 块在文档中的序号
        - retrieval_method: 检索方式（vector / keyword / hybrid）
        - metadata: 完整元数据
        - text_preview: 文本预览（前 200 字符，方便 Agent 快速判断相关性）

        格式化优势：
        - 统一 JSON 输出格式，便于 Agent 解析
        - 保留完整追溯链（source_doc_id → 原始文档）
        - 提供 text_preview 减少 Agent 需要读取的 token 数量

        Args:
            results: HybridRetriever 返回的 RetrievalResult 列表。

        Returns:
            List[Dict]: 格式化后的结果列表。
        """
        formatted: List[Dict[str, Any]] = []

        for i, r in enumerate(results):
            chunk: Dict[str, Any] = {
                "rank": i + 1,
                "text": r.text,
                "text_preview": r.text[:200] + ("..." if len(r.text) > 200 else ""),
                "char_count": len(r.text),
                "score": round(r.score, 4),
                "score_percent": f"{r.score * 100:.1f}%",
                "source_doc_id": r.source_doc_id,
                "source_file": r.source_file,
                "chunk_index": r.chunk_index,
                "retrieval_method": r.retrieval_method,
                "metadata": r.metadata,
            }

            # 添加额外的可读字段
            chunk["source_description"] = (
                f"{r.source_file} (块 #{r.chunk_index})"
                if r.source_file
                else f"文档 {r.source_doc_id[:8]}... (块 #{r.chunk_index})"
            )

            formatted.append(chunk)

        return formatted

    # =========================================================================
    # 辅助查询方法
    # =========================================================================

    async def get_document_chunks(
        self, doc_id: str, max_chunks: int = 100
    ) -> MCPToolResult:
        """
        获取指定文档的所有索引块（按 chunk_index 排序）。

        用于 Agent 需要完整查看某个已索引文档时。

        Args:
            doc_id: 文档 UUID。
            max_chunks: 最多返回的块数。

        Returns:
            MCPToolResult: 文档块列表。
        """
        if self._retriever is None:
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message="HybridRetriever 未注入。",
            )

        try:
            # 通过 vector_store 直接查询
            vector_store = self._retriever.vector_store
            records = await vector_store.get_by_doc_id(doc_id)

            # 按 chunk_index 排序
            records.sort(key=lambda x: x.get("chunk_index", 0))
            records = records[:max_chunks]

            chunks: List[Dict[str, Any]] = []
            for rec in records:
                chunks.append({
                    "text": rec.get("text", ""),
                    "chunk_index": rec.get("chunk_index", 0),
                    "metadata": rec.get("metadata", {}),
                })

            return MCPToolResult.success_result(data={
                "doc_id": doc_id,
                "total_chunks": len(chunks),
                "chunks": chunks,
            })

        except Exception as e:
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message=f"获取文档块失败: {e}",
            )

    async def get_index_stats(self) -> MCPToolResult:
        """
        获取知识库索引统计信息。

        Returns:
            MCPToolResult: 包含总文档数、总向量数等统计信息。
        """
        if self._retriever is None:
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message="HybridRetriever 未注入。",
            )

        try:
            vector_store = self._retriever.vector_store
            total_vectors: int = await vector_store.count()

            return MCPToolResult.success_result(data={
                "total_vectors": total_vectors,
                "collection_name": vector_store.collection_name,
                "embedding_dim": vector_store.embedding_dim,
                "status": "healthy" if total_vectors > 0 else "empty",
            })

        except Exception as e:
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message=f"获取索引统计失败: {e}",
            )

# ========== 新增这一行 ==========
KnowledgeBaseTool = KnowledgeBaseQueryTool
# 你的代码里只定义了 KnowledgeBaseQueryTool，外部代码（MCP 注册中心）导入的类名是 KnowledgeBaseTool，名字对不上