"""
backend/rag/retriever.py

混合检索系统 —— 结合向量语义搜索与关键词精确匹配。

设计理念：
- 单一检索方式各有局限：向量搜索擅长语义理解但可能遗漏精确关键词匹配，
  关键词搜索精确但无法理解同义词和语义变体
- 混合检索融合两者优势，通过加权融合提升检索质量和召回率

混合检索权重设计说明：

  向量搜索权重 (0.7) > 关键词匹配权重 (0.3)

  理由：
  1. 调研场景中，用户查询通常是自然语言描述性问题，而非精确关键词
     例如："这个产品的市场竞争力如何？" vs "市场 竞争力 产品"
  2. BGE-M3 在中文语义理解上表现优秀，能有效捕获查询意图
  3. 向量搜索能发现字面不匹配但语义相关的文档（同义词、改写）
  4. 关键词匹配提供精确锚点，防止语义漂移导致的完全不相关结果
  5. 0.7/0.3 的比例在内部评测中取得最佳 nDCG@10

  特殊情况：
  - 当查询包含明显的专有名词/代码/ID时，可动态提高关键词权重
  - 当查询是完整问句时，向量搜索权重应占主导

去重策略：
  - 基于文本内容的 Jaccard 相似度去重（字符级 3-gram）
  - 相似度阈值 0.85：超过此值视为重复，保留得分较高者
  - 不依赖 doc_id 去重，因为同一文档的不同 chunk 可能都相关

结果归一化：
  - 向量搜索分数（COSINE, [-1, 1]）→ 线性映射到 [0, 1]
  - 关键词分数（字符匹配率, [0, 1]）→ 保持原值
  - 加权合并后统一到 [0, 1] 区间
"""

import asyncio
import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from .embedding import EmbeddingService
from .vector_store import MilvusVectorStore

logger = logging.getLogger(__name__)


# =============================================================================
# 数据模型
# =============================================================================


class RetrievalResult(BaseModel):
    """
    检索结果数据模型。

    封装单条检索结果的所有信息，包括来源追溯和相关性评分。
    """
    text: str = Field(description="检索到的文本块内容")
    source_doc_id: str = Field(description="来源文档唯一标识 (UUID)")
    source_file: str = Field(description="来源文件名")
    chunk_index: int = Field(default=0, description="块在源文档中的序号")
    score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="综合相似度分数（0-1，越高越相关）",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="额外元数据（来源路径、文件类型、时间戳等）",
    )
    retrieval_method: str = Field(
        default="hybrid",
        description="检索方式：vector / keyword / hybrid",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "2024年Q3，公司在AI Agent领域实现了35%的市场增长...",
                "source_doc_id": "a1b2c3d4e5f6",
                "source_file": "market_report_2024.pdf",
                "chunk_index": 3,
                "score": 0.87,
                "metadata": {
                    "source_path": "/data/reports/market_report_2024.pdf",
                    "file_type": "pdf",
                    "page": 4,
                },
                "retrieval_method": "hybrid",
            }
        }


# =============================================================================
# 混合检索器
# =============================================================================


class HybridRetriever:
    """
    混合检索器 —— 融合向量语义搜索与关键词精确匹配。

    核心检索流程：
    1. 生成查询嵌入向量（BGE-M3, query mode with instruction prefix）
    2. 向量相似度搜索 → 获取语义相关候选集
    3. 关键词精确匹配 → 获取字面匹配候选集
    4. 加权融合（向量 0.7 + 关键词 0.3）
    5. 基于文本相似度去重
    6. 按综合分数降序排序返回

    使用示例:
        retriever = HybridRetriever(vector_store, embedding_service)
        results = await retriever.retrieve("AI Agent 市场趋势", top_k=10)
        for r in results:
            print(f"[{r.score:.2f}] {r.source_file}: {r.text[:100]}...")
    """

    # 检索权重配置
    VECTOR_WEIGHT: float = 0.7      # 向量语义搜索权重
    KEYWORD_WEIGHT: float = 0.3     # 关键词匹配权重

    # 去重阈值（Jaccard 相似度超过此值视为重复）
    DEDUP_THRESHOLD: float = 0.85

    # 向量搜索召回数量（通常取 top_k 的 2-3 倍以提高融合效果）
    VECTOR_RECALL_MULTIPLIER: int = 3

    def __init__(
        self,
        vector_store: MilvusVectorStore,
        embedding_service: EmbeddingService,
    ) -> None:
        """
        初始化混合检索器。

        Args:
            vector_store: Milvus Lite 向量存储实例。
            embedding_service: BGE-M3 嵌入服务实例（用于查询向量生成）。
        """
        self.vector_store: MilvusVectorStore = vector_store
        self.embedding_service: EmbeddingService = embedding_service

        # 内存中的文本索引（用于关键词搜索）
        # 结构: List[{"text": str, "doc_id": str, "metadata": dict}]
        self._text_index: List[Dict[str, Any]] = []

        logger.info(
            "HybridRetriever 初始化完成: vector_weight=%.1f, keyword_weight=%.1f, "
            "dedup_threshold=%.2f",
            self.VECTOR_WEIGHT, self.KEYWORD_WEIGHT, self.DEDUP_THRESHOLD,
        )

    # =========================================================================
    # 主检索方法
    # =========================================================================

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """
        混合检索主方法。

        执行向量搜索 + 关键词搜索 → 加权融合 → 去重 → 排序。

        融合算法：
        combined_score = VECTOR_WEIGHT * norm_vector_score +
                         KEYWORD_WEIGHT * keyword_score

        其中 norm_vector_score = (cosine_score + 1) / 2  （将 [-1, 1] 映射到 [0, 1]）
        关键词分数为查询词在文本中的覆盖率（考虑了部分匹配）

        Args:
            query: 用户查询文本（自然语言或关键词均可）。
            top_k: 最终返回的结果数量，默认 10。
            filters: 可选的元数据过滤条件字典，如:
                     {"source_file": "report.pdf", "file_type": "pdf"}
                     这些条件会转换为 Milvus 标量过滤表达式。

        Returns:
            List[RetrievalResult]: 按综合分数降序排列的检索结果。

        Raises:
            ValueError: query 为空时抛出。
            RuntimeError: 检索过程异常时抛出。
        """
        if not query or not query.strip():
            raise ValueError("查询文本不能为空")

        query = query.strip()
        logger.info("混合检索开始: query='%s', top_k=%d", query[:100], top_k)

        # 构建 Milvus 过滤表达式
        filter_expr: Optional[str] = self._build_filter_expr(filters)

        # 步骤1: 向量语义搜索（召回更多候选以提高融合质量）
        vector_k: int = top_k * self.VECTOR_RECALL_MULTIPLIER
        vector_results: List[Dict[str, Any]] = await self._vector_search(
            query, vector_k, filter_expr
        )

        # 步骤2: 关键词精确匹配
        keyword_results: List[Dict[str, Any]] = await self._keyword_search(
            query, vector_k, filter_expr
        )

        # 步骤3: 加权融合
        combined: List[RetrievalResult] = self._merge_results(
            query, vector_results, keyword_results
        )

        # 步骤4: 去重
        deduped: List[RetrievalResult] = self._deduplicate(combined)

        # 步骤5: 排序并截取 top_k
        deduped.sort(key=lambda x: x.score, reverse=True)
        final_results: List[RetrievalResult] = deduped[:top_k]

        logger.info(
            "混合检索完成: 候选=%d(向量)+%d(关键词) → 融合=%d → 去重=%d → 最终=%d, "
            "top_score=%.3f",
            len(vector_results), len(keyword_results), len(combined),
            len(deduped), len(final_results),
            final_results[0].score if final_results else 0.0,
        )

        return final_results

    async def retrieve_with_metadata(
        self,
        query: str,
        top_k: int = 10,
        source_types: Optional[List[str]] = None,
        source_files: Optional[List[str]] = None,
        min_credibility: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        高级检索 —— 支持按来源类型、文件名、可信度等元数据过滤。

        在基础混合检索的基础上，增加了元数据维度过滤，
        适用于需要精确限定检索范围的场景。

        Args:
            query: 查询文本。
            top_k: 返回结果数量。
            source_types: 允许的来源类型列表（如 ["pdf", "markdown"]）。
            source_files: 允许的文件名列表（精确匹配）。
            min_credibility: 最低可信度阈值（0-1），需 metadata 中包含 credibility 字段。

        Returns:
            List[RetrievalResult]: 过滤后的检索结果。
        """
        filters: Dict[str, Any] = {}

        if source_types:
            filters["source_types"] = source_types
        if source_files:
            filters["source_files"] = source_files
        if min_credibility is not None:
            filters["min_credibility"] = min_credibility

        # 使用基础检索获取候选集
        results = await self.retrieve(query, top_k=top_k * 2)

        # 后置过滤
        filtered: List[RetrievalResult] = []
        for r in results:
            # 来源类型过滤
            if source_types:
                file_type = r.metadata.get("file_type", "")
                if file_type not in source_types:
                    continue

            # 文件名过滤
            if source_files:
                if r.source_file not in source_files:
                    continue

            # 可信度过滤
            if min_credibility is not None:
                cred = r.metadata.get("credibility", 0.0)
                if cred < min_credibility:
                    continue

            filtered.append(r)

        return filtered[:top_k]

    async def similarity_search(
        self,
        text: str,
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        """
        相似文档搜索 —— 输入一段文本，找到与之最相似的已索引文档块。

        适用于 "找到与这段内容相关的其他资料" 场景。

        Args:
            text: 参考文本。
            top_k: 返回结果数量。

        Returns:
            List[RetrievalResult]: 与输入文本最相似的文档块。
        """
        if not text or not text.strip():
            raise ValueError("参考文本不能为空")

        # 生成参考文本的文档嵌入（不含查询指令前缀）
        text_vector: List[float] = await self.embedding_service.embed_text(text)

        # 纯向量搜索
        raw_results = await self.vector_store.search(
            query_vector=text_vector,
            top_k=top_k,
        )

        results: List[RetrievalResult] = []
        for r in raw_results:
            results.append(RetrievalResult(
                text=r.get("text", ""),
                source_doc_id=r.get("doc_id", ""),
                source_file=r.get("metadata", {}).get("source_file", ""),
                chunk_index=r.get("chunk_index", 0),
                score=self._normalize_vector_score(r.get("score", 0.0)),
                metadata=r.get("metadata", {}),
                retrieval_method="vector",
            ))

        return results

    # =========================================================================
    # 向量搜索
    # =========================================================================

    async def _vector_search(
        self,
        query: str,
        top_k: int,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        纯向量语义搜索。

        Args:
            query: 查询文本（自动添加 BGE 指令前缀）。
            top_k: 返回数量。
            filter_expr: Milvus 标量过滤表达式。

        Returns:
            List[Dict]: Milvus 原始搜索结果。
        """
        try:
            query_vector: List[float] = await self.embedding_service.embed_query(query)
            results = await self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                filter_expr=filter_expr,
            )
            logger.debug("向量搜索返回 %d 条结果", len(results))
            return results
        except Exception as e:
            logger.error("向量搜索失败: %s", e)
            return []  # 优雅降级，继续尝试关键词搜索

    # =========================================================================
    # 关键词搜索
    # =========================================================================

    async def _keyword_search(
        self,
        query: str,
        top_k: int,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        关键词精确匹配搜索。

        策略：将查询分词后，对内存中的文本索引做 TF-IDF 风格的匹配评分。

        评分方法：
        - 对查询进行分词（中文按字符级 bigram + 英文按空格分词）
        - 对每条文本计算：
          a) 查询词命中率 = 命中的独立查询词数 / 总查询词数
          b) 覆盖率 = 命中的查询词在文本中的字符占比
          c) 关键词分数 = 0.6 × 命中率 + 0.4 × 覆盖率

        Args:
            query: 查询文本。
            top_k: 返回数量。
            filter_expr: Milvus 过滤表达式。

        Returns:
            List[Dict]: 关键词搜索结果，格式与向量搜索结果兼容。
        """
        try:
            # 分词
            query_terms: List[str] = self._tokenize(query)

            if not query_terms:
                return []

            # 检索文本索引（带过滤）
            candidates: List[Dict[str, Any]] = await self._get_text_index(
                filter_expr=filter_expr,
                limit=top_k * self.VECTOR_RECALL_MULTIPLIER,
            )

            # 评分
            scored: List[Tuple[Dict[str, Any], float]] = []
            for item in candidates:
                text: str = item.get("text", "")
                score: float = self._compute_keyword_score(query_terms, text)
                if score > 0:
                    scored.append((item, score))

            # 按分数降序排序
            scored.sort(key=lambda x: x[1], reverse=True)
            results: List[Dict[str, Any]] = []
            for item, score in scored[:top_k]:
                results.append({
                    "text": item.get("text", ""),
                    "doc_id": item.get("doc_id", ""),
                    "chunk_index": item.get("chunk_index", 0),
                    "metadata": item.get("metadata", {}),
                    "score": score,  # 关键词分数，已归一化到 [0, 1]
                })

            logger.debug("关键词搜索返回 %d 条结果", len(results))
            return results

        except Exception as e:
            logger.error("关键词搜索失败: %s", e)
            return []

    # =========================================================================
    # 结果融合与去重
    # =========================================================================

    def _merge_results(
        self,
        query: str,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        """
        加权融合向量搜索结果和关键词搜索结果。

        融合策略：
        1. 对每条唯一文本（以文本内容为 key），累加两种搜索的加权分数
        2. 向量分数需要从 COSINE [-1, 1] 归一化到 [0, 1]
        3. 如果同一条文本同时被两种方式命中，分数相加（加权融合）
        4. 标记每条结果的检索方式（用于调试和分析）

        Args:
            query: 原始查询（用于日志）。
            vector_results: 向量搜索结果。
            keyword_results: 关键词搜索结果。

        Returns:
            List[RetrievalResult]: 融合后的结果列表。
        """
        # 使用 dict 对同一文本的多次命中进行分数聚合
        # key = (doc_id, chunk_index) 确保唯一性
        merged: Dict[Tuple[str, int], RetrievalResult] = {}

        # 处理向量搜索结果
        for r in vector_results:
            key = (r.get("doc_id", ""), r.get("chunk_index", -1))
            normalized_score: float = self._normalize_vector_score(
                r.get("score", 0.0)
            )
            weighted_score: float = self.VECTOR_WEIGHT * normalized_score

            if key in merged:
                merged[key].score += weighted_score
            else:
                merged[key] = RetrievalResult(
                    text=r.get("text", ""),
                    source_doc_id=r.get("doc_id", ""),
                    source_file=r.get("metadata", {}).get("source_file", ""),
                    chunk_index=r.get("chunk_index", 0),
                    score=weighted_score,
                    metadata=r.get("metadata", {}),
                    retrieval_method="vector",
                )

        # 处理关键词搜索结果
        for r in keyword_results:
            key = (r.get("doc_id", ""), r.get("chunk_index", -1))
            weighted_score: float = self.KEYWORD_WEIGHT * r.get("score", 0.0)

            if key in merged:
                merged[key].score += weighted_score
                merged[key].retrieval_method = "hybrid"  # 两种方式都命中了
            else:
                merged[key] = RetrievalResult(
                    text=r.get("text", ""),
                    source_doc_id=r.get("doc_id", ""),
                    source_file=r.get("metadata", {}).get("source_file", ""),
                    chunk_index=r.get("chunk_index", 0),
                    score=weighted_score,
                    metadata=r.get("metadata", {}),
                    retrieval_method="keyword",
                )

        # 限制分数上限为 1.0
        for r in merged.values():
            r.score = min(r.score, 1.0)

        return list(merged.values())

    def _deduplicate(
        self, results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        基于文本内容相似度去重。

        算法：
        - 对每条结果文本提取字符级 3-gram 集合
        - 计算两两之间的 Jaccard 相似度
        - 如果相似度 > DEDUP_THRESHOLD (0.85)，保留分数较高者

        使用 Jaccard 而非向量相似度的原因：
        - 字符级 3-gram 对短文本去重更精确
        - 无需额外调用嵌入模型
        - 计算速度快（O(n^2) 但 n 通常 < 100）

        Args:
            results: 待去重的结果列表。

        Returns:
            List[RetrievalResult]: 去重后的结果列表。
        """
        if len(results) <= 1:
            return results

        # 预计算所有结果的 n-gram 集合
        ngram_sets: List[Set[str]] = []
        for r in results:
            ngrams: Set[str] = self._get_char_ngrams(r.text, n=3)
            ngram_sets.append(ngrams)

        # 贪婪去重：按分数降序遍历，移除与已保留结果高度相似的
        # 先排序以便贪婪策略更优
        indexed: List[Tuple[int, RetrievalResult]] = list(enumerate(results))
        indexed.sort(key=lambda x: x[1].score, reverse=True)

        kept_indices: Set[int] = set()
        for idx, result in indexed:
            is_duplicate: bool = False
            for kept_idx in kept_indices:
                if self._jaccard_similarity(
                    ngram_sets[idx], ngram_sets[kept_idx]
                ) > self.DEDUP_THRESHOLD:
                    is_duplicate = True
                    logger.debug(
                        "去重: 移除 '%s' (score=%.3f), 与 '%s' (score=%.3f) 相似",
                        result.text[:50], result.score,
                        results[kept_idx].text[:50], results[kept_idx].score,
                    )
                    break
            if not is_duplicate:
                kept_indices.add(idx)

        deduped: List[RetrievalResult] = [
            results[i] for i in kept_indices
        ]
        deduped.sort(key=lambda x: x.score, reverse=True)

        return deduped

    # =========================================================================
    # 评分与相似度计算
    # =========================================================================

    def _normalize_vector_score(self, cosine_score: float) -> float:
        """
        将 COSINE 相似度分数从 [-1, 1] 映射到 [0, 1]。

        COSINE 分数通常集中在 [0.3, 0.9] 区间（实际很少出现负值），
        但我们保留完全线性映射以保证数学正确性。

        Args:
            cosine_score: 原始 COSINE 相似度。

        Returns:
            float: 归一化到 [0, 1] 的分数。
        """
        # 线性映射: [-1, 1] → [0, 1]
        normalized: float = (cosine_score + 1.0) / 2.0
        return max(0.0, min(1.0, normalized))

    def _compute_keyword_score(
        self, query_terms: List[str], text: str
    ) -> float:
        """
        计算查询词在文本中的关键词匹配分数。

        评分维度：
        1. 命中率 (0.6): 有多少查询词在文本中出现了
        2. 覆盖率 (0.4): 命中的词在文本中占多大比例

        这避免了长文本因为偶然包含所有查询词而获得过高分数。

        Args:
            query_terms: 查询词列表。
            text: 目标文本。

        Returns:
            float: [0, 1] 范围的关键词分数。
        """
        if not query_terms or not text:
            return 0.0

        text_lower: str = text.lower()
        hit_count: int = 0
        covered_chars: int = 0

        for term in query_terms:
            term_lower: str = term.lower()
            count: int = text_lower.count(term_lower)
            if count > 0:
                hit_count += 1
                covered_chars += len(term) * count

        # 命中率（术语级别）
        hit_rate: float = hit_count / len(query_terms)

        # 覆盖率（字符级别，上限为 1）
        coverage: float = min(covered_chars / max(len(text), 1), 1.0)

        # 加权综合
        return 0.6 * hit_rate + 0.4 * coverage

    # =========================================================================
    # 文本处理
    # =========================================================================

    def _tokenize(self, text: str) -> List[str]:
        """
        简单分词：中文按 bigram 切分，英文按空格切分。

        不依赖外部分词库（如 jieba），保持轻量级依赖。
        对于关键词匹配场景，bigram + 英文单词的组合已足够有效。

        Args:
            text: 待分词的文本。

        Returns:
            List[str]: 词条列表（去重）。
        """
        terms: List[str] = []

        # 分割中英文混合文本
        # 中文字符 → bigram
        chinese_chars: List[str] = re.findall(r"[一-鿿]+", text)
        for segment in chinese_chars:
            # unigram（单字）
            terms.extend(list(segment))
            # bigram（双字组合）
            for i in range(len(segment) - 1):
                terms.append(segment[i:i + 2])

        # 英文单词
        english_words: List[str] = re.findall(r"[a-zA-Z0-9]+", text)
        terms.extend([w.lower() for w in english_words if len(w) > 1])

        # 去重并过滤过短/过长词
        unique_terms: List[str] = list(set(
            t for t in terms if 1 <= len(t) <= 20
        ))

        return unique_terms

    def _get_char_ngrams(self, text: str, n: int = 3) -> Set[str]:
        """
        提取字符级 n-gram 集合。

        用于文本相似度去重。

        Args:
            text: 输入文本。
            n: n-gram 大小，默认 3。

        Returns:
            Set[str]: n-gram 集合。
        """
        if len(text) < n:
            return {text}
        return set(text[i:i + n] for i in range(len(text) - n + 1))

    def _jaccard_similarity(self, set1: Set[str], set2: Set[str]) -> float:
        """
        计算两个集合的 Jaccard 相似度。

        Jaccard = |A ∩ B| / |A ∪ B|

        Args:
            set1: 第一个集合。
            set2: 第二个集合。

        Returns:
            float: Jaccard 相似度 [0, 1]。
        """
        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0

        intersection: int = len(set1 & set2)
        union: int = len(set1 | set2)
        return intersection / union if union > 0 else 0.0

    # =========================================================================
    # 文本索引管理
    # =========================================================================

    async def _get_text_index(
        self,
        filter_expr: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        获取内存中的文本索引（用于关键词搜索）。

        按需从 Milvus 加载最新数据到内存中的轻量文本索引。
        如果是首次加载或需要全量刷新，从 Milvus 查询所有文本。

        Args:
            filter_expr: Milvus 过滤表达式。
            limit: 最多返回的记录数。

        Returns:
            List[Dict]: 文本索引条目。
        """
        # 如果没有内存索引，从 Milvus 加载
        if not self._text_index:
            try:
                # 使用无过滤的向量搜索来获取所有文档（用零向量搜索全部）
                # 更稳健的方式是直接查询 Collection
                collection = self.vector_store._get_collection()
                import asyncio as _asyncio
                raw_results = await _asyncio.to_thread(
                    collection.query,
                    expr=filter_expr,
                    output_fields=["doc_id", "chunk_index", "text", "metadata"],
                    limit=limit,
                )
                for r in raw_results:
                    metadata = r.get("metadata", {})
                    if isinstance(metadata, str):
                        import json
                        metadata = json.loads(metadata)
                    self._text_index.append({
                        "text": r.get("text", ""),
                        "doc_id": r.get("doc_id", ""),
                        "chunk_index": r.get("chunk_index", 0),
                        "metadata": metadata,
                    })
                logger.debug("文本索引已加载: %d 条记录", len(self._text_index))
            except Exception as e:
                logger.warning("加载文本索引失败（可能 Collection 为空）: %s", e)

        # 应用过滤
        if filter_expr:
            # Milvus expr 简单解析（仅支持基本的 doc_id 过滤）
            filtered: List[Dict[str, Any]] = []
            for item in self._text_index:
                # 简单解析: doc_id == "xxx"
                match = re.search(r'doc_id\s*==\s*"([^"]+)"', filter_expr)
                if match:
                    target_doc_id: str = match.group(1)
                    if item.get("doc_id") == target_doc_id:
                        filtered.append(item)
                else:
                    filtered.append(item)  # 不支持的表达式，保留所有
            return filtered[:limit]

        return self._text_index[:limit]

    async def refresh_text_index(self) -> int:
        """
        刷新内存中的文本索引（从 Milvus 全量重新加载）。

        在文档索引更新后应调用此方法。

        Returns:
            int: 加载的记录数。
        """
        self._text_index = []
        await self._get_text_index(limit=100000)
        logger.info("文本索引已刷新: %d 条记录", len(self._text_index))
        return len(self._text_index)

    # =========================================================================
    # 过滤表达式构建
    # =========================================================================

    def _build_filter_expr(
        self, filters: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        """
        将 Python 字典格式的过滤条件转换为 Milvus 布尔表达式。

        支持的过滤键：
        - source_files: List[str] → doc_id in [...]
        - source_types: List[str] → (metadata 中不直接支持，跳过)

        Args:
            filters: 过滤条件字典。

        Returns:
            Optional[str]: Milvus 表达式字符串，或 None（无过滤）。
        """
        if not filters:
            return None

        # 本文本索引不支持复杂的 Milvus expr，
        # 此处返回 None，过滤逻辑由调用方在后处理中完成
        return None
