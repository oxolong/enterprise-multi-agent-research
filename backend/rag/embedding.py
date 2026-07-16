"""
backend/rag/embedding.py

BGE-M3 嵌入服务封装。

设计理念：
- 使用 BAAI/bge-m3 多语言模型，支持中英文混合场景
- BGE-M3 输出 1024 维稠密向量，同时支持稀疏向量（本模块仅使用稠密向量）
- 单例模型实例缓存，避免重复加载（模型约 2.2GB）
- 区分文档嵌入和查询嵌入：查询嵌入添加 BGE 标准指令前缀以提升检索效果

BGE-M3 核心特性：
- 多语言 (Multi-Lingual): 支持 100+ 种语言
- 多功能 (Multi-Functionality): 同时支持稠密、稀疏、ColBERT 检索
- 多粒度 (Multi-Granularity): 支持不同长度的输入（最大 8192 tokens）

查询指令前缀说明：
  BGE 模型在训练时使用了指令微调，在查询侧添加 "为这个句子生成表示以用于检索相关文章："
  前缀可以显著提升检索精度（约 3-5% 的 nDCG 提升）。
  文档侧不需要添加前缀，这是 BGE 系列模型的最佳实践。
"""

import asyncio
import logging
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    BGE-M3 嵌入服务。

    封装 sentence-transformers 库的 BGE-M3 模型，
    提供文档嵌入、批量嵌入和查询嵌入的统一接口。

    性能说明：
    - 单条嵌入延迟: 约 20-50ms（CPU）/ 5-10ms（GPU）
    - 批量嵌入吞吐: 约 50-100 条/秒（CPU, batch_size=32）
    - 模型首次加载约 5-15 秒（取决于网络和磁盘速度）

    使用示例:
        service = EmbeddingService(device="cuda")
        vec = await service.embed_text("这是测试文本")
        vecs = await service.embed_batch(["文本1", "文本2"])
        query_vec = await service.embed_query("查询语句")
    """

    # BGE 查询指令前缀（提升检索精度）
    QUERY_INSTRUCTION_PREFIX: str = (
        "为这个句子生成表示以用于检索相关文章："
    )

    # 模型维度
    EMBEDDING_DIM: int = 1024

    # 类级别模型缓存（单例模式，避免重复加载）
    _model_cache: Optional[SentenceTransformer] = None
    _model_cache_name: Optional[str] = None

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        """
        初始化 BGE-M3 嵌入服务。

        Args:
            model_name: HuggingFace 模型名称或本地路径。
                        默认 "BAAI/bge-m3"。
            device: 运行设备，"cpu" / "cuda" / "cuda:0" / "mps"。
                    默认 "cpu"，生产环境建议 "cuda"。
            normalize_embeddings: 是否对向量做 L2 归一化。
                                  归一化后余弦相似度等价于内积，推荐开启。
        """
        self.model_name: str = model_name
        self.device: str = device
        self.normalize_embeddings: bool = normalize_embeddings

        # 加载模型（优先使用缓存）
        self._model: SentenceTransformer = self._load_model()

        logger.info(
            "EmbeddingService 初始化完成: model=%s, device=%s, normalize=%s",
            model_name, device, normalize_embeddings,
        )

    def _load_model(self) -> SentenceTransformer:
        """
        加载 BGE-M3 模型（带实例/类级别缓存）。

        缓存策略：
        - 如果同类已加载过相同模型，复用已有实例（节省内存）
        - 同一实例内不会重复加载
        - 通过类变量 _model_cache 实现跨实例共享

        Returns:
            SentenceTransformer 模型实例。
        """
        # 检查类级别缓存
        if (
            EmbeddingService._model_cache is not None
            and EmbeddingService._model_cache_name == self.model_name
        ):
            logger.info("复用已缓存的 BGE-M3 模型实例: %s", self.model_name)
            return EmbeddingService._model_cache

        logger.info("正在加载 BGE-M3 模型: %s (device=%s) ...", self.model_name, self.device)
        try:
            model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
            )
            # 更新类级别缓存
            EmbeddingService._model_cache = model
            EmbeddingService._model_cache_name = self.model_name
            logger.info("BGE-M3 模型加载成功，向量维度: %d", model.get_sentence_embedding_dimension())
            return model
        except Exception as e:
            logger.error("加载 BGE-M3 模型失败: %s", e)
            raise RuntimeError(f"无法加载模型 {self.model_name}: {e}") from e

    def get_dimension(self) -> int:
        """
        返回嵌入向量的维度。

        Returns:
            int: 固定返回 1024（BGE-M3 标准输出维度）。
        """
        return self.EMBEDDING_DIM

    # =========================================================================
    # 单条文本嵌入
    # =========================================================================

    async def embed_text(self, text: str) -> List[float]:
        """
        对单条文本进行嵌入（文档侧，不添加指令前缀）。

        适用场景：
        - 文档索引时逐块嵌入
        - 文档片段的语义表示

        Args:
            text: 待嵌入的文本。建议长度 < 8192 tokens（BGE-M3 最大上下文）。

        Returns:
            List[float]: 1024 维浮点数向量。

        Raises:
            ValueError: 输入为空字符串时抛出。
            RuntimeError: 嵌入计算失败时抛出。
        """
        if not text or not text.strip():
            raise ValueError("输入文本不能为空")

        return await self._encode(text, is_query=False)

    # =========================================================================
    # 查询嵌入
    # =========================================================================

    async def embed_query(self, query: str) -> List[float]:
        """
        对查询文本进行嵌入（查询侧，自动添加 BGE 指令前缀）。

        BGE-M3 查询侧最佳实践：
        - 查询时添加指令前缀 "为这个句子生成表示以用于检索相关文章："
        - 文档侧不添加前缀，保持原始语义
        - 这种不对称编码是 BGE 系列模型的训练范式，偏离会降低检索精度

        Args:
            query: 查询文本。建议长度 < 512 tokens（查询一般较短）。

        Returns:
            List[float]: 1024 维浮点数向量。

        Raises:
            ValueError: 输入为空字符串时抛出。
            RuntimeError: 嵌入计算失败时抛出。
        """
        if not query or not query.strip():
            raise ValueError("查询文本不能为空")

        return await self._encode(query, is_query=True)

    # =========================================================================
    # 批量嵌入
    # =========================================================================

    async def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> List[List[float]]:
        """
        批量文本嵌入（文档侧，不添加指令前缀）。

        对于大量文本（如文档切分后的所有块），批量处理比逐条调用快 5-10 倍。

        性能优化要点：
        - batch_size 设置: CPU 推荐 16-32，GPU 推荐 64-128
        - 大 batch_size 提高 GPU 利用率，但增加内存占用
        - 内部使用模型自带的 encode 批量方法，比手动循环快

        Args:
            texts: 待嵌入的文本列表。
            batch_size: 每批处理的文本数量，默认 32。
            show_progress: 是否显示进度条，默认 False。

        Returns:
            List[List[float]]: 嵌入向量列表，每个向量长度 1024。

        Raises:
            ValueError: texts 为空列表时抛出。
            RuntimeError: 嵌入计算失败时抛出。
        """
        if not texts:
            raise ValueError("文本列表不能为空")

        total: int = len(texts)
        logger.info("开始批量嵌入: 共 %d 条文本, batch_size=%d", total, batch_size)

        try:
            # 使用 sentence-transformers 内置批量编码
            # encode 内部已实现高效的分批处理
            embeddings_np: np.ndarray = await asyncio.to_thread(
                self._model.encode,
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )

            # 转换为 Python list
            embeddings: List[List[float]] = embeddings_np.tolist()

            logger.info(
                "批量嵌入完成: 成功 %d 条, 维度 %d",
                len(embeddings),
                embeddings[0].__len__() if embeddings else 0,
            )
            return embeddings

        except Exception as e:
            logger.error("批量嵌入失败: %s", e)
            raise RuntimeError(f"批量嵌入失败 (共 {total} 条): {e}") from e

    # =========================================================================
    # 内部方法
    # =========================================================================

    async def _encode(self, text: str, is_query: bool = False) -> List[float]:
        """
        内部编码方法：在线程池中执行模型推理（避免阻塞事件循环）。

        BGE 模型编码策略：
        - 查询模式 (is_query=True):  添加指令前缀 → tokenize → encode → normalize
        - 文档模式 (is_query=False): 直接 tokenize → encode → normalize

        Args:
            text: 待编码的文本。
            is_query: 是否为查询文本。

        Returns:
            List[float]: 1024 维向量。
        """
        # 查询文本添加指令前缀
        if is_query:
            text = self.QUERY_INSTRUCTION_PREFIX + text

        try:
            # 在默认线程池中运行模型推理，避免阻塞 asyncio 事件循环
            embedding_np: np.ndarray = await asyncio.to_thread(
                self._model.encode,
                [text],                       # 包装为列表以复用批量接口
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )
            # 提取单条结果并转换为 Python list
            return embedding_np[0].tolist()

        except Exception as e:
            mode: str = "查询" if is_query else "文档"
            logger.error("%s嵌入失败: text_len=%d, error=%s", mode, len(text), e)
            raise RuntimeError(f"{mode}嵌入失败: {e}") from e

    # =========================================================================
    # 工具方法
    # =========================================================================

    def get_model_info(self) -> dict:
        """
        获取当前模型信息。

        Returns:
            dict: 包含 model_name、device、dimension、max_seq_length 等信息。
        """
        return {
            "model_name": self.model_name,
            "device": str(self.device),
            "dimension": self.EMBEDDING_DIM,
            "max_seq_length": self._model.max_seq_length,
            "normalize_embeddings": self.normalize_embeddings,
        }

    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        计算两个向量的余弦相似度。

        当 normalize_embeddings=True 时，可简化为内积计算。

        Args:
            vec1: 第一个向量。
            vec2: 第二个向量。

        Returns:
            float: 余弦相似度，范围 [-1, 1]。
        """
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
