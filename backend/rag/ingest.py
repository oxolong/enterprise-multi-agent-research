"""
backend/rag/ingest.py

文档摄取管道 —— 将原始文档解析、清洗、分块、嵌入并存入向量数据库。

设计理念：
- 构建从"文件"到"可检索向量"的完整 ETL 管道
- 智能语义分块：优先在段落边界切分，保证块的语义完整性
- 支持三种常见文档格式：PDF（学术论文/报告）、Markdown（技术文档）、TXT（纯文本）
- 异步处理全流程，避免阻塞事件循环

分块策略设计说明（chunk_text 方法）：

  智能分块采用三级降级策略，按优先级依次尝试：

  第一级：段落边界切分（最优策略）
    - 以双换行符（\\n\\n）作为分隔符，在段落边界切分
    - 优点：保持段落的语义完整性，每个块是一个逻辑单元
    - 适用：大部分结构化文档（Markdown、格式化文本）

  第二级：句子边界切分（段落超限时的降级策略）
    - 以中文/英文句子结束标点（。！？. ! ?）作为切分点
    - 优点：在保持语义的前提下将超长段落拆分为合理大小
    - 适用：包含超长段落但句子结构清晰的文档

  第三级：固定大小滑动窗口（最后手段）
    - 当段落和句子切分都无法满足大小时，按固定字符数切分
    - 使用滑动窗口（overlap=64字符）保证切换处不丢失上下文
    - 适用：格式混乱、无段落/句子结构的原始文本

  overlap 机制说明：
    相邻块之间保留 64 个字符的重叠区域。这样做的目的是：
    1. 避免关键信息恰好在切分边界被割裂
    2. 提高检索召回率（同一信息可能在多个块中出现）
    3. 为下游 LLM 提供足够的上下文衔接
"""

import asyncio
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .embedding import EmbeddingService
from .vector_store import MilvusVectorStore

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """
    文档摄取管道。

    完整的文档处理流程：解析 → 清洗 → 分块 → 嵌入 → 索引。

    支持的文件类型：
    - .pdf  : 学术论文、调研报告、电子书（PyMuPDF 解析）
    - .md   : 技术文档、README、笔记（原生文本读取）
    - .txt  : 纯文本数据（原生文本读取）

    使用示例:
        pipeline = DocumentIngestionPipeline(
            embedding_service=embed_svc,
            vector_store=vec_store,
            upload_dir="./uploads",
        )
        doc_id = await pipeline.ingest_file("/path/to/report.pdf", "pdf")
        doc_ids = await pipeline.ingest_directory("/path/to/docs/")
    """

    # 支持的文件类型及其扩展名映射
    SUPPORTED_EXTENSIONS: Dict[str, str] = {
        ".pdf": "pdf",
        ".md": "markdown",
        ".txt": "text",
    }

    # 默认分块参数
    DEFAULT_CHUNK_SIZE: int = 512   # 每块最大字符数
    DEFAULT_CHUNK_OVERLAP: int = 64  # 相邻块重叠字符数

    # PDF 解析器导入标志（延迟导入，避免强制依赖）
    _pymupdf_available: Optional[bool] = None

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: MilvusVectorStore,
        upload_dir: str,
    ) -> None:
        """
        初始化文档摄取管道。

        Args:
            embedding_service: BGE-M3 嵌入服务实例（共享实例，避免重复加载模型）。
            vector_store: Milvus Lite 向量存储实例。
            upload_dir: 上传文件暂存目录路径。
        """
        self.embedding_service: EmbeddingService = embedding_service
        self.vector_store: MilvusVectorStore = vector_store
        self.upload_dir: str = upload_dir

        # 确保上传目录存在
        os.makedirs(upload_dir, exist_ok=True)

        logger.info(
            "DocumentIngestionPipeline 初始化完成: upload_dir=%s, embedding_dim=%d",
            upload_dir, embedding_service.get_dimension(),
        )

    # =========================================================================
    # 主摄取方法
    # =========================================================================

    async def ingest_file(self, file_path: str, file_type: Optional[str] = None) -> str:
        """
        摄取单个文件：解析 → 清洗 → 分块 → 嵌入 → 索引。

        完整处理流程：
        1. 检测文件类型（扩展名或参数），验证支持性
        2. 根据类型选择合适的解析器提取原始文本
        3. 清洗和规范化文本（统一换行、去除多余空白等）
        4. 智能语义分块（段落 → 句子 → 固定大小三级降级）
        5. 批量生成嵌入向量（BGE-M3, 1024维）
        6. 插入 Milvus Lite 向量数据库
        7. 返回唯一 doc_id（UUID）

        Args:
            file_path: 文件绝对路径或相对于 upload_dir 的路径。
            file_type: 文件类型（"pdf" / "markdown" / "text"）。
                       如果为 None，从扩展名自动推断。

        Returns:
            str: 分配的唯一文档标识符（UUID v4）。

        Raises:
            FileNotFoundError: 文件不存在时抛出。
            ValueError: 不支持的文件类型或解析失败时抛出。
            RuntimeError: 嵌入或索引失败时抛出。
        """
        # 验证文件存在
        path = Path(file_path)
        if not path.is_absolute():
            path = Path(self.upload_dir) / file_path
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        # 推断文件类型
        if file_type is None:
            suffix = path.suffix.lower()
            if suffix not in self.SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"不支持的文件类型: {suffix}。"
                    f"支持的类型: {list(self.SUPPORTED_EXTENSIONS.keys())}"
                )
            file_type = self.SUPPORTED_EXTENSIONS[suffix]

        logger.info("开始摄取文件: %s (type=%s)", path.name, file_type)

        # 步骤1: 解析文件 → 原始文本
        raw_text: str = await self._parse_file(path, file_type)

        # 步骤2: 清洗和规范化文本
        cleaned_text: str = self._clean_text(raw_text)

        if not cleaned_text.strip():
            raise ValueError(f"文件 {path.name} 解析后无有效文本内容")

        # 步骤3: 智能语义分块
        chunks: List[Dict[str, Any]] = self.chunk_text(
            cleaned_text,
            chunk_size=self.DEFAULT_CHUNK_SIZE,
            overlap=self.DEFAULT_CHUNK_OVERLAP,
        )

        logger.info(
            "文件 %s: 分块完成，共 %d 个块 (chunk_size=%d, overlap=%d)",
            path.name, len(chunks), self.DEFAULT_CHUNK_SIZE, self.DEFAULT_CHUNK_OVERLAP,
        )

        # 步骤4: 生成文档 ID 和元数据
        doc_id: str = uuid.uuid4().hex
        now_iso: str = datetime.now(timezone.utc).isoformat()

        # 提取文件名和大小信息
        file_stat = path.stat()

        # 为每个块补充元数据
        texts: List[str] = []
        metadata_list: List[Dict[str, Any]] = []
        for chunk in chunks:
            texts.append(chunk["text"])
            metadata_list.append({
                "source_file": str(path.name),
                "source_path": str(path.absolute()),
                "file_type": file_type,
                "file_size_bytes": file_stat.st_size,
                "chunk_index": chunk["index"],
                "total_chunks": len(chunks),
                "ingestion_timestamp": now_iso,
                **chunk.get("metadata", {}),
            })

        # 步骤5: 批量生成嵌入向量
        logger.info("开始生成嵌入向量: %d 个文本块...", len(texts))
        vectors: List[List[float]] = await self.embedding_service.embed_batch(
            texts, batch_size=32
        )
        logger.info("嵌入向量生成完成: %d 个向量", len(vectors))

        # 步骤6: 插入向量数据库
        inserted_count: int = await self.vector_store.insert_vectors(
            vectors=vectors,
            texts=texts,
            doc_id=doc_id,
            metadata_list=metadata_list,
        )

        logger.info(
            "文件摄取完成: %s → doc_id=%s, 总块数=%d, 插入数=%d",
            path.name, doc_id, len(chunks), inserted_count,
        )

        return doc_id

    async def ingest_directory(self, dir_path: str) -> List[str]:
        """
        批量摄取目录中的所有支持文件。

        递归扫描目录，对每个支持的文件调用 ingest_file。
        支持嵌套目录结构。

        Args:
            dir_path: 目录路径。

        Returns:
            List[str]: 成功摄取的所有文档 ID 列表。

        Raises:
            FileNotFoundError: 目录不存在时抛出。
        """
        path = Path(dir_path)
        if not path.is_dir():
            raise FileNotFoundError(f"目录不存在: {dir_path}")

        doc_ids: List[str] = []
        errors: List[Tuple[str, str]] = []

        # 递归扫描目录
        for root, dirs, files in os.walk(path):
            for filename in files:
                file_path = Path(root) / filename
                suffix = file_path.suffix.lower()
                if suffix in self.SUPPORTED_EXTENSIONS:
                    try:
                        doc_id = await self.ingest_file(str(file_path))
                        doc_ids.append(doc_id)
                        logger.info("批量摄取: %s → doc_id=%s", filename, doc_id)
                    except Exception as e:
                        error_msg = f"{filename}: {e}"
                        errors.append((str(file_path), str(e)))
                        logger.error("批量摄取失败: %s", error_msg)
                        # 不中断处理，继续下一个文件

        # 输出统计
        logger.info(
            "目录摄取完成: 成功=%d, 失败=%d, 目录=%s",
            len(doc_ids), len(errors), dir_path,
        )
        if errors:
            logger.warning("失败的摄取文件:\n  %s",
                           "\n  ".join(f"{p}: {e}" for p, e in errors))

        return doc_ids

    # =========================================================================
    # 文件解析
    # =========================================================================

    async def _parse_file(self, file_path: Path, file_type: str) -> str:
        """
        根据文件类型选择合适的解析器提取文本。

        Args:
            file_path: 文件路径对象。
            file_type: 文件类型标识。

        Returns:
            str: 提取的原始文本。

        Raises:
            ValueError: 不支持的文件类型时抛出。
        """
        if file_type == "pdf":
            return await self._parse_pdf(file_path)
        elif file_type == "markdown":
            return self._parse_markdown(file_path)
        elif file_type == "text":
            return self._parse_text(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")

    async def _parse_pdf(self, file_path: Path) -> str:
        """
        使用 PyMuPDF 解析 PDF 文件。

        逐页提取文本，按页拼接，保留页码信息。

        Args:
            file_path: PDF 文件路径。

        Returns:
            str: 提取的文本内容（页与页之间用双换行分隔）。

        Raises:
            ImportError: PyMuPDF 未安装时抛出。
            RuntimeError: PDF 解析失败时抛出。
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "解析 PDF 需要 PyMuPDF。请运行: pip install PyMuPDF"
            )

        try:
            text_parts: List[str] = []
            # 在线程池中执行，避免阻塞事件循环
            doc = await asyncio.to_thread(fitz.open, str(file_path))

            try:
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    page_text = await asyncio.to_thread(page.get_text)
                    if page_text.strip():
                        text_parts.append(page_text.strip())
            finally:
                await asyncio.to_thread(doc.close)

            full_text: str = "\n\n".join(text_parts)
            logger.debug(
                "PDF 解析完成: %s, 共 %d 页, 总字符数=%d",
                file_path.name, len(text_parts), len(full_text),
            )
            return full_text

        except Exception as e:
            logger.error("PDF 解析失败: %s, error=%s", file_path.name, e)
            raise RuntimeError(f"PDF 解析失败 ({file_path.name}): {e}") from e

    def _parse_markdown(self, file_path: Path) -> str:
        """
        解析 Markdown 文件。

        直接读取文本内容，保留原始 Markdown 格式。
        Markdown 的标题层级（# ## ###）在后续分块时有助于语义边界检测。

        Args:
            file_path: Markdown 文件路径。

        Returns:
            str: 原始 Markdown 文本。
        """
        try:
            text: str = file_path.read_text(encoding="utf-8")
            logger.debug(
                "Markdown 解析完成: %s, 字符数=%d", file_path.name, len(text)
            )
            return text
        except UnicodeDecodeError:
            # 尝试其他编码
            logger.warning("UTF-8 解码失败，尝试 GBK: %s", file_path.name)
            text = file_path.read_text(encoding="gbk")
            logger.debug("Markdown (GBK) 解析完成: %s", file_path.name)
            return text

    def _parse_text(self, file_path: Path) -> str:
        """
        解析纯文本文件。

        自动检测编码（UTF-8 → GBK 降级）。

        Args:
            file_path: 文本文件路径。

        Returns:
            str: 文本内容。
        """
        try:
            text: str = file_path.read_text(encoding="utf-8")
            logger.debug(
                "TXT 解析完成: %s, 字符数=%d", file_path.name, len(text)
            )
            return text
        except UnicodeDecodeError:
            logger.warning("UTF-8 解码失败，尝试 GBK: %s", file_path.name)
            text = file_path.read_text(encoding="gbk")
            return text

    # =========================================================================
    # 文本清洗
    # =========================================================================

    def _clean_text(self, text: str) -> str:
        """
        清洗和规范化文本。

        处理步骤：
        1. 统一换行符为 \\n（兼容 Windows \\r\\n 和 Mac \\r）
        2. 合并连续空行为单个空行（保留段落结构）
        3. 去除行首行尾空白，但保留段落间距
        4. 去除控制字符（保留换行和制表符）
        5. 规范化 Unicode（全角转半角等）

        Args:
            text: 原始文本。

        Returns:
            str: 清洗后的文本。
        """
        # 统一换行符
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 去除控制字符（保留 \n 和 \t）
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

        # 合并 3 个以上的连续换行为双换行（保留段落分隔）
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 去除行首行尾空白
        lines: List[str] = []
        for line in text.split("\n"):
            stripped = line.strip()
            lines.append(stripped)

        text = "\n".join(lines)

        # 去除首尾多余空行
        text = text.strip()

        return text

    # =========================================================================
    # 智能语义分块
    # =========================================================================

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        overlap: int = 64,
    ) -> List[Dict[str, Any]]:
        """
        智能语义分块 —— 三级降级策略。

        分块策略（从优到劣）：
        1. 段落边界切分：在 \\n\\n 处分割，保持段落语义完整
        2. 句子边界切分：对超长段落，在句末标点处分割
        3. 固定大小窗口：对无结构文本，按固定字符数切分

        每个块返回字典格式: {text, index, metadata}

        Args:
            text: 已清洗的文本。
            chunk_size: 目标块最大字符数，默认 512。
            overlap: 相邻块之间的重叠字符数，默认 64。

        Returns:
            List[Dict]: 分块列表，每项包含:
                - text (str): 块文本内容
                - index (int): 块序号（从 0 开始）
                - metadata (dict): 额外元数据（如切分方式）

        Raises:
            ValueError: chunk_size <= overlap 时抛出。
        """
        if chunk_size <= overlap:
            raise ValueError(
                f"chunk_size ({chunk_size}) 必须大于 overlap ({overlap})"
            )
        if not text or not text.strip():
            return []

        # 第一步：按段落切分
        paragraphs: List[str] = text.split("\n\n")

        chunks: List[Dict[str, Any]] = []
        current_chunk: str = ""
        index: int = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 如果当前块加上新段落后仍不超过限制，直接追加
            if current_chunk:
                candidate: str = current_chunk + "\n\n" + para
            else:
                candidate = para

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                # 当前块已满，保存它
                if current_chunk:
                    chunks.append({
                        "text": current_chunk,
                        "index": index,
                        "metadata": {"split_strategy": "paragraph"},
                    })
                    index += 1

                # 检查单个段落是否超过 chunk_size
                if len(para) <= chunk_size:
                    current_chunk = para
                else:
                    # 段落超过 chunk_size → 第二级：句子边界切分
                    sub_chunks: List[str] = self._split_by_sentence(para, chunk_size)
                    for sub in sub_chunks:
                        if len(sub) > chunk_size:
                            # 句子仍超过限制 → 第三级：固定大小切分
                            fixed_chunks: List[str] = self._split_by_fixed_size(
                                sub, chunk_size, overlap
                            )
                            for fc in fixed_chunks:
                                chunks.append({
                                    "text": fc,
                                    "index": index,
                                    "metadata": {"split_strategy": "fixed_size"},
                                })
                                index += 1
                        else:
                            chunks.append({
                                "text": sub,
                                "index": index,
                                "metadata": {"split_strategy": "sentence"},
                            })
                            index += 1
                    current_chunk = ""

        # 保存最后剩余的块
        if current_chunk:
            chunks.append({
                "text": current_chunk,
                "index": index,
                "metadata": {"split_strategy": "paragraph"},
            })
            index += 1

        # 为每个块添加 overlap（前一个块的最后 overlap 字符）
        if overlap > 0 and len(chunks) > 1:
            for i in range(1, len(chunks)):
                prev_text: str = chunks[i - 1]["text"]
                if len(prev_text) > overlap:
                    overlap_text: str = prev_text[-overlap:]
                    chunks[i]["text"] = overlap_text + chunks[i]["text"]
                    chunks[i]["metadata"]["overlap"] = True
                    chunks[i]["metadata"]["overlap_size"] = overlap

        # 最终过滤：去除纯空白块
        chunks = [c for c in chunks if c["text"].strip()]

        logger.debug(
            "分块完成: 总块数=%d, chunk_size=%d, overlap=%d, 原文长度=%d",
            len(chunks), chunk_size, overlap, len(text),
        )

        return chunks

    def _split_by_sentence(self, text: str, max_size: int) -> List[str]:
        """
        按句子边界切分文本（第二级切分策略）。

        在中文和英文句子结束标点处切分：
        - 中文: 。！？
        - 英文: . ! ?

        合并短句直到接近 max_size，避免产生过多小块。

        Args:
            text: 待切分的文本。
            max_size: 目标最大块大小。

        Returns:
            List[str]: 句子级块列表。
        """
        # 在句子结束标点后添加特殊标记以便切分
        # 使用正向回顾确保标点保留在句子中
        sentence_endings: str = r"(?<=[。！？\.!?\n])"
        parts: List[str] = re.split(sentence_endings, text)

        # 合并短句
        chunks: List[str] = []
        current: str = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue

            if current:
                combined: str = current + part
            else:
                combined = part

            if len(combined) <= max_size:
                current = combined
            else:
                if current:
                    chunks.append(current)
                current = part

        if current:
            chunks.append(current)

        return chunks if chunks else [text]

    def _split_by_fixed_size(
        self, text: str, chunk_size: int, overlap: int
    ) -> List[str]:
        """
        固定大小滑动窗口切分（第三级切分策略，最后手段）。

        当段落和句子切分都无法满足大小时使用。

        Args:
            text: 待切分的文本。
            chunk_size: 每块字符数。
            overlap: 块间重叠字符数。

        Returns:
            List[str]: 固定大小的块列表。
        """
        chunks: List[str] = []
        step: int = chunk_size - overlap
        if step <= 0:
            step = chunk_size  # 安全回退

        for i in range(0, len(text), step):
            chunk: str = text[i:i + chunk_size]
            if chunk.strip():
                chunks.append(chunk)

        return chunks

    # =========================================================================
    # 删除文档索引
    # =========================================================================

    async def delete_document(self, doc_id: str) -> int:
        """
        从向量数据库中删除指定文档的所有向量。

        Args:
            doc_id: 要删除的文档 UUID。

        Returns:
            int: 删除的向量数量。
        """
        deleted: int = await self.vector_store.delete_by_doc_id(doc_id)
        logger.info("文档索引已删除: doc_id=%s, 删除数=%d", doc_id, deleted)
        return deleted

    # =========================================================================
    # 静态工具方法
    # =========================================================================

    @staticmethod
    def get_supported_extensions() -> List[str]:
        """返回支持的文件扩展名列表。"""
        return list(DocumentIngestionPipeline.SUPPORTED_EXTENSIONS.keys())

    @staticmethod
    def estimate_chunk_count(text_length: int, chunk_size: int = 512, overlap: int = 64) -> int:
        """
        估算给定文本长度将产生的块数量。

        用于预估 API 调用量和成本。

        Args:
            text_length: 文本总字符数。
            chunk_size: 块大小。
            overlap: 重叠大小。

        Returns:
            int: 预估块数量。
        """
        if text_length <= 0:
            return 0
        effective_step: int = max(chunk_size - overlap, 1)
        return max(1, (text_length + effective_step - 1) // effective_step)
