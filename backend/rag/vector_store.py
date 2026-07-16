"""
backend/rag/vector_store.py

Milvus Lite 向量数据库封装层。

设计理念：
- 使用 pymilvus + milvus-lite 实现本地轻量级向量存储，无需部署独立 Milvus 服务
- BGE-M3 模型输出 1024 维向量，本模块以此作为默认维度
- 自动管理连接生命周期（connect/disconnect），支持异步操作
- 提供 CRUD + 向量相似度搜索的完整接口，供文档摄取管道和检索器使用

技术选型理由：
- Milvus Lite 是 Milvus 的嵌入式版本，数据持久化到本地文件，适合单机部署
- 与完整 Milvus 完全兼容的 API，后续可无缝迁移到分布式 Milvus 集群
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
    utility,
)

logger = logging.getLogger(__name__)


class MilvusVectorStore:
    """
    Milvus Lite 向量数据库封装。

    负责管理 Collection 的创建、向量插入、相似度搜索和删除操作。
    BGE-M3 嵌入模型固定输出 1024 维向量，本类以此作为默认配置。

    使用示例:
        store = MilvusVectorStore(db_path="./milvus_data.db")
        await store.create_collection()
        await store.insert_vectors(vectors, texts, doc_id, metadata_list)
        results = await store.search(query_vector, top_k=10)
    """

    # Collection schema 常量
    DEFAULT_COLLECTION_NAME: str = "research_docs"
    DEFAULT_EMBEDDING_DIM: int = 1024  # BGE-M3 输出维度
    MAX_TEXT_LENGTH: int = 65535       # VARCHAR 最大长度
    METRIC_TYPE: str = "COSINE"        # 余弦相似度，值域 [-1, 1]，越接近 1 越相似

    def __init__(
        self,
        db_path: str,
        collection_name: str = "research_docs",
        embedding_dim: int = 1024,
    ) -> None:
        """
        初始化 Milvus Lite 向量存储。

        Args:
            db_path: Milvus Lite 数据库文件路径（如 "./data/milvus.db"）。
                     如果文件不存在，Milvus Lite 会自动创建。
            collection_name: Collection 名称，默认为 "research_docs"。
            embedding_dim: 向量维度，默认 1024（BGE-M3 输出维度）。
        """
        self.db_path: str = db_path
        self.collection_name: str = collection_name
        self.embedding_dim: int = embedding_dim

        # Milvus Lite 客户端（延迟初始化）
        self._client: Optional[MilvusClient] = None
        # pymilvus Collection 对象（延迟初始化）
        self._collection: Optional[Collection] = None
        # 连接别名
        self._alias: str = f"milvus_lite_{collection_name}"

        logger.info(
            "MilvusVectorStore 初始化完成: db_path=%s, collection=%s, dim=%d",
            db_path, collection_name, embedding_dim,
        )

    # =========================================================================
    # 连接管理
    # =========================================================================

    def _ensure_connection(self) -> MilvusClient:
        """
        确保与 Milvus Lite 的连接已建立（懒加载 + 自动重连）。

        连接策略：
        - 首次调用时建立连接
        - 如果连接已断开（客户端为 None），自动重新连接
        - 使用 milvus-lite 本地文件作为后端存储

        Returns:
            MilvusClient 实例。

        Raises:
            RuntimeError: 连接建立失败时抛出。
        """
        if self._client is not None:
            return self._client

        try:
            # 使用 connect() 建立连接，指定 milvus-lite 引擎
            connections.connect(
                alias=self._alias,
                uri=self.db_path,  # milvus-lite 使用本地文件路径
            )
            self._client = MilvusClient(uri=self.db_path)
            logger.info("已连接到 Milvus Lite: %s", self.db_path)
            return self._client
        except Exception as e:
            logger.error("连接 Milvus Lite 失败: %s", e)
            raise RuntimeError(f"无法连接到 Milvus Lite ({self.db_path}): {e}") from e

    async def close(self) -> None:
        """
        清理资源，断开与 Milvus Lite 的连接。

        应在应用关闭时调用，确保数据正确刷盘。
        """
        try:
            if self._collection is not None:
                self._collection.release()
                self._collection = None
                logger.info("已释放 Collection: %s", self.collection_name)

            if self._alias is not None:
                try:
                    connections.disconnect(alias=self._alias)
                except Exception:
                    pass  # 连接可能已经被断开
                logger.info("已断开 Milvus Lite 连接: %s", self._alias)

            self._client = None
        except Exception as e:
            logger.warning("关闭 MilvusVectorStore 时出现异常: %s", e)

    # =========================================================================
    # Collection 管理
    # =========================================================================

    async def create_collection(self) -> None:
        """
        创建向量存储 Collection。

        Schema 设计说明：
        - id: int64 主键，自动递增，确保每条记录唯一标识
        - doc_id: varchar(256)，关联的文档 UUID，支持按文档粒度删除
        - chunk_index: int32，块在文档中的序号，用于排序和上下文恢复
        - text: varchar(65535)，原始文本内容，供检索结果展示
        - embedding: float_vector(1024)，BGE-M3 文本向量，用于相似度计算
        - metadata: varchar(65535)，JSON 格式元数据（来源、页码、时间戳等）

        索引策略：
        - 使用 IVF_FLAT 索引，nlist=128（适合中小规模数据集）
        - 度量类型为 COSINE（余弦相似度）
        - 如果 Collection 已存在，先删除再重建（幂等性保证）

        Raises:
            RuntimeError: Collection 创建失败时抛出。
        """
        client = self._ensure_connection()

        try:
            # 如果 Collection 已存在，先删除（幂等性）
            if utility.has_collection(self.collection_name, using=self._alias):
                logger.info(
                    "Collection '%s' 已存在，将删除后重建", self.collection_name
                )
                utility.drop_collection(self.collection_name, using=self._alias)

            # 定义 Schema 字段
            fields: List[FieldSchema] = [
                FieldSchema(
                    name="id",
                    dtype=DataType.INT64,
                    is_primary=True,
                    auto_id=True,
                    description="自增主键ID",
                ),
                FieldSchema(
                    name="doc_id",
                    dtype=DataType.VARCHAR,
                    max_length=256,
                    description="文档唯一标识（UUID）",
                ),
                FieldSchema(
                    name="chunk_index",
                    dtype=DataType.INT32,
                    description="块在文档中的序号（从0开始）",
                ),
                FieldSchema(
                    name="text",
                    dtype=DataType.VARCHAR,
                    max_length=self.MAX_TEXT_LENGTH,
                    description="文本块原始内容",
                ),
                FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=self.embedding_dim,
                    description="BGE-M3 文本嵌入向量（1024维）",
                ),
                FieldSchema(
                    name="metadata",
                    dtype=DataType.VARCHAR,
                    max_length=self.MAX_TEXT_LENGTH,
                    description="JSON格式元数据（来源文件、页码、时间戳等）",
                ),
            ]

            schema = CollectionSchema(
                fields=fields,
                description="深度调研系统文档向量存储 - BGE-M3 1024维嵌入",
                enable_dynamic_field=False,
            )

            # 创建 Collection
            self._collection = Collection(
                name=self.collection_name,
                schema=schema,
                using=self._alias,
            )

            # 创建向量索引
            index_params: Dict[str, Any] = {
                "metric_type": self.METRIC_TYPE,
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128},
            }
            self._collection.create_index(
                field_name="embedding",
                index_params=index_params,
            )

            logger.info(
                "Collection '%s' 创建成功 (dim=%d, metric=%s, index=IVF_FLAT/nlist=128)",
                self.collection_name, self.embedding_dim, self.METRIC_TYPE,
            )

            # 加载 Collection 到内存（必须，否则无法搜索）
            self._collection.load()

        except Exception as e:
            logger.error("创建 Collection 失败: %s", e)
            raise RuntimeError(f"无法创建 Collection '{self.collection_name}': {e}") from e

    def _get_collection(self) -> Collection:
        """
        获取已加载的 Collection 对象（懒加载 + 自动加载）。

        Returns:
            Collection 实例。

        Raises:
            RuntimeError: Collection 不存在或加载失败时抛出。
        """
        if self._collection is not None:
            return self._collection

        try:
            self._ensure_connection()
            if not utility.has_collection(self.collection_name, using=self._alias):
                raise RuntimeError(
                    f"Collection '{self.collection_name}' 不存在，请先调用 create_collection()"
                )

            self._collection = Collection(
                name=self.collection_name,
                using=self._alias,
            )
            self._collection.load()
            logger.debug("Collection '%s' 已加载到内存", self.collection_name)
            return self._collection
        except Exception as e:
            logger.error("获取 Collection 失败: %s", e)
            raise RuntimeError(f"无法获取 Collection '{self.collection_name}': {e}") from e

    # =========================================================================
    # 向量插入
    # =========================================================================

    async def insert_vectors(
        self,
        vectors: List[List[float]],
        texts: List[str],
        doc_id: str,
        metadata_list: List[Dict[str, Any]],
    ) -> int:
        """
        批量插入向量、文本和元数据。

        将单个文档切分后的所有块一次性插入，保证原子性和 doc_id 一致性。

        插入流程：
        1. 验证输入参数一致性（向量数 == 文本数 == 元数据数）
        2. 将 metadata dict 序列化为 JSON 字符串
        3. 构建批量数据并调用 Milvus insert
        4. 强制 flush 确保数据持久化

        Args:
            vectors: 向量列表，每个向量长度必须等于 embedding_dim。
            texts: 文本列表，与向量一一对应。
            doc_id: 文档唯一标识（UUID），插入后可通过此 ID 批量删除。
            metadata_list: 元数据字典列表，包含 source_file、page、timestamp 等。

        Returns:
            int: 插入成功的向量数量。

        Raises:
            ValueError: 输入参数长度不一致时抛出。
            RuntimeError: 插入操作失败时抛出。
        """
        # 参数校验
        if len(vectors) != len(texts) or len(vectors) != len(metadata_list):
            raise ValueError(
                f"输入长度不一致: vectors={len(vectors)}, texts={len(texts)}, "
                f"metadata={len(metadata_list)}，三者长度必须相等"
            )
        if len(vectors) == 0:
            logger.warning("insert_vectors 收到空列表，跳过插入")
            return 0

        collection = self._get_collection()

        # 准备插入数据（metadata 需要序列化为 JSON 字符串）
        chunk_indices: List[int] = list(range(len(vectors)))
        doc_ids: List[str] = [doc_id] * len(vectors)
        metadata_jsons: List[str] = [
            json.dumps(meta, ensure_ascii=False) for meta in metadata_list
        ]

        insert_data: List[list] = [
            doc_ids,           # doc_id 列
            chunk_indices,     # chunk_index 列
            texts,             # text 列
            vectors,           # embedding 列
            metadata_jsons,    # metadata 列
        ]

        try:
            # 执行插入（在独立线程中运行以避免阻塞事件循环）
            result = await asyncio.to_thread(
                collection.insert,
                insert_data,
            )

            insert_count: int = result.insert_count
            logger.info(
                "成功插入 %d 条向量: doc_id=%s, collection=%s",
                insert_count, doc_id, self.collection_name,
            )

            # 强制 flush 确保数据持久化到磁盘
            await asyncio.to_thread(collection.flush)
            logger.debug("Collection '%s' 已 flush", self.collection_name)

            return insert_count

        except Exception as e:
            logger.error("插入向量失败: doc_id=%s, error=%s", doc_id, e)
            raise RuntimeError(f"向量插入失败 (doc_id={doc_id}): {e}") from e

    # =========================================================================
    # 向量搜索
    # =========================================================================

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        向量相似度搜索。

        使用 COSINE 度量计算查询向量与存储向量之间的相似度，
        返回最相似的 top_k 个结果。

        搜索流程：
        1. 验证 query_vector 维度
        2. 构建 search_params (IVF_FLAT nprobe=16)
        3. 执行向量搜索
        4. 解析返回结果，提取 text、metadata、score 等字段

        Args:
            query_vector: 查询向量（1024维浮点数列表）。
            top_k: 返回的最相似结果数量，默认 10。
            filter_expr: 可选的标量过滤表达式（如 'doc_id == "xxx"' 或 'chunk_index > 0'）。
                        遵循 Milvus 布尔表达式语法。

        Returns:
            List[Dict]: 搜索结果列表，每项包含:
                - text: str - 文本内容
                - metadata: dict - 反序列化的元数据
                - score: float - 相似度分数（COSINE，范围 [-1, 1]）
                - doc_id: str - 文档标识
                - chunk_index: int - 块序号

        Raises:
            ValueError: query_vector 维度不匹配时抛出。
            RuntimeError: 搜索操作失败时抛出。
        """
        if len(query_vector) != self.embedding_dim:
            raise ValueError(
                f"查询向量维度 ({len(query_vector)}) 与 Collection 维度 "
                f"({self.embedding_dim}) 不匹配"
            )

        collection = self._get_collection()

        # 搜索参数
        search_params: Dict[str, Any] = {
            "metric_type": self.METRIC_TYPE,
            "params": {"nprobe": 16},  # 搜索时扫描的聚类数，较大值提高召回率
        }

        # 需要返回的字段
        output_fields: List[str] = [
            "doc_id", "chunk_index", "text", "metadata"
        ]

        # 构建搜索表达式（向量搜索条件）
        search_expr: List[Tuple[str, List[List[float]]]] = [
            ("embedding", [query_vector])
        ]

        try:
            # 执行搜索
            results = await asyncio.to_thread(
                collection.search,
                data=[query_vector],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=filter_expr,
                output_fields=output_fields,
            )

            # 解析结果
            formatted_results: List[Dict[str, Any]] = []
            for hits in results:
                for hit in hits:
                    entity = hit.entity
                    metadata_str = entity.get("metadata", "{}")

                    formatted_results.append({
                        "id": entity.get("id"),
                        "doc_id": entity.get("doc_id", ""),
                        "chunk_index": entity.get("chunk_index", -1),
                        "text": entity.get("text", ""),
                        "metadata": json.loads(metadata_str) if metadata_str else {},
                        "score": float(hit.score),
                    })

            logger.debug(
                "向量搜索完成: top_k=%d, 实际返回=%d, filter=%s",
                top_k, len(formatted_results), filter_expr or "无",
            )
            return formatted_results

        except Exception as e:
            logger.error("向量搜索失败: %s", e)
            raise RuntimeError(f"向量搜索失败: {e}") from e

    # =========================================================================
    # 删除操作
    # =========================================================================

    async def delete_by_doc_id(self, doc_id: str) -> int:
        """
        按文档 ID 删除所有关联向量。

        当文档被删除或需要重新索引时使用此方法。

        Args:
            doc_id: 要删除的文档 UUID。

        Returns:
            int: 删除的向量数量。

        Raises:
            RuntimeError: 删除操作失败时抛出。
        """
        collection = self._get_collection()

        try:
            expr: str = f'doc_id == "{doc_id}"'

            # 先查询数量
            query_result = await asyncio.to_thread(
                collection.query,
                expr=expr,
                output_fields=["id"],
            )
            before_count: int = len(query_result)
            if before_count == 0:
                logger.info("未找到 doc_id='%s' 的记录，跳过删除", doc_id)
                return 0

            # 执行删除
            delete_result = await asyncio.to_thread(
                collection.delete,
                expr=expr,
            )

            logger.info(
                "已删除 doc_id='%s' 的 %d 条向量记录", doc_id, before_count
            )
            return before_count

        except Exception as e:
            logger.error("按 doc_id 删除失败: doc_id=%s, error=%s", doc_id, e)
            raise RuntimeError(f"删除文档向量失败 (doc_id={doc_id}): {e}") from e

    async def delete_by_ids(self, ids: List[int]) -> int:
        """
        按主键 ID 列表删除向量。

        Args:
            ids: 要删除的主键 ID 列表。

        Returns:
            int: 删除的向量数量。

        Raises:
            RuntimeError: 删除操作失败时抛出。
        """
        if not ids:
            return 0

        collection = self._get_collection()
        try:
            # 构建 IN 表达式
            id_str: str = ", ".join(str(i) for i in ids)
            expr: str = f"id in [{id_str}]"

            delete_result = await asyncio.to_thread(
                collection.delete,
                expr=expr,
            )
            logger.info("已按 ID 列表删除 %d 条向量记录", len(ids))
            return len(ids)

        except Exception as e:
            logger.error("按 ID 列表删除失败: %s", e)
            raise RuntimeError(f"按 ID 列表删除失败: {e}") from e

    # =========================================================================
    # 统计与查询
    # =========================================================================

    async def count(self) -> int:
        """
        返回 Collection 中的总向量数。

        用于监控索引状态、判断是否需要重建索引等。

        Returns:
            int: 向量总数。

        Raises:
            RuntimeError: 查询失败时抛出。
        """
        collection = self._get_collection()
        try:
            total: int = await asyncio.to_thread(
                collection.num_entities
            )
            return total
        except Exception as e:
            logger.error("查询向量总数失败: %s", e)
            raise RuntimeError(f"查询向量总数失败: {e}") from e

    async def get_by_doc_id(self, doc_id: str) -> List[Dict[str, Any]]:
        """
        查询指定文档的所有向量记录。

        用于检查文档索引状态或调试。

        Args:
            doc_id: 文档 UUID。

        Returns:
            List[Dict]: 文档的所有块记录。
        """
        collection = self._get_collection()
        try:
            expr: str = f'doc_id == "{doc_id}"'
            results = await asyncio.to_thread(
                collection.query,
                expr=expr,
                output_fields=["id", "doc_id", "chunk_index", "text", "metadata"],
                limit=10000,
            )
            for r in results:
                if "metadata" in r and isinstance(r["metadata"], str):
                    r["metadata"] = json.loads(r["metadata"])
            return results
        except Exception as e:
            logger.error("查询 doc_id 失败: %s", e)
            raise RuntimeError(f"查询文档记录失败 (doc_id={doc_id}): {e}") from e

    async def drop_collection(self) -> None:
        """
        删除整个 Collection。

        谨慎使用！此操作不可逆，会永久删除所有索引数据。
        """
        try:
            self._ensure_connection()
            if utility.has_collection(self.collection_name, using=self._alias):
                if self._collection is not None:
                    self._collection.release()
                    self._collection = None
                utility.drop_collection(self.collection_name, using=self._alias)
                logger.warning("已删除 Collection: %s", self.collection_name)
            else:
                logger.info("Collection '%s' 不存在，无需删除", self.collection_name)
        except Exception as e:
            logger.error("删除 Collection 失败: %s", e)
            raise RuntimeError(f"删除 Collection 失败: {e}") from e
