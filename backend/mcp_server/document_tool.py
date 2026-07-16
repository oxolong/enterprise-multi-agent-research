"""
backend/mcp_server/document_tool.py

文档解析 MCP 工具 —— 将多种格式的文档解析为结构化内容。

设计理念：
- 将文档解析能力标准化为 MCP 工具，供 Agent 在调研中解析上传的文档
- 支持 PDF、Markdown、TXT 三种格式，覆盖大多数调研文档场景
- 自动提取元数据（标题、作者、页数、创建日期），丰富检索上下文
- 分章节输出结构化内容，便于下游 LLM 理解和引用

MCP 工具标准化要点：

  1. 统一输入接口
     - 支持 file_path（服务端文件路径）和 file_content（直接传输内容）两种模式
     - file_content 模式适合 Agent 间直接传递小文本文件内容

  2. 结构化输出
     - 统一返回格式: {metadata, sections, full_text}
     - metadata: 标题、作者、页数、文件类型、大小等
     - sections: 按章节/页结构化的内容数组
     - full_text: 完整文本（供全文检索使用）

  3. 编码兼容性
     - 自动检测 UTF-8 / GBK / GB2312 编码
     - 对无法解码的字符使用 replace 策略（不丢失其他内容）

  4. PDF 解析增强
     - 逐页提取文本，保留页码信息
     - 提取内嵌元数据（PDF Info 字典）
     - 尝试检测标题（首段或最大字体的文本）
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import MCPBaseTool, MCPToolResult, MCPToolSchema

logger = logging.getLogger(__name__)


class DocumentParseTool(MCPBaseTool):
    """
    文档解析 MCP 工具。

    支持格式：
    - PDF (.pdf): 学术论文、调研报告、电子书（使用 PyMuPDF 解析）
    - Markdown (.md): 技术文档、README、笔记
    - 纯文本 (.txt): 纯文本数据

    特性：
    - 自动编码检测（UTF-8 → GBK → GB2312 → Latin-1）
    - 元数据提取（标题、作者、页数、文件大小）
    - 章节/段落结构化输出
    - 支持 file_path 和 file_content 两种输入模式

    使用示例:
        tool = DocumentParseTool()
        result = await tool.call_with_retry(
            params={"file_path": "/data/reports/market_analysis.pdf"},
            trace_id="trace-xxx",
        )
    """

    tool_name: str = "document_parse"
    tool_description: str = (
        "文档解析工具，支持 PDF、Markdown、TXT 格式的文档内容提取和结构化。"
        "自动提取文档元数据（标题、作者、页数等），按章节/段落输出结构化内容。"
        "适用于 Agent 在深度调研中解析用户上传的文档资料。"
    )
    tool_schema: MCPToolSchema = MCPToolSchema(
        tool_name="document_parse",
        description=tool_description,
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "要解析的文件路径（服务端路径或绝对路径）。"
                                   "与 file_content 二选一，优先使用 file_path。",
                },
                "file_content": {
                    "type": "string",
                    "description": "直接传入的文件文本内容（适用于小文本文件）。"
                                   "与 file_path 二选一。",
                },
                "file_type": {
                    "type": "string",
                    "description": "文件类型提示。如果未指定，从 file_path 扩展名推断。",
                    "enum": ["pdf", "markdown", "text", "auto"],
                    "default": "auto",
                },
                "extract_tables": {
                    "type": "boolean",
                    "description": "是否尝试从 PDF 中提取表格（仅 PDF 有效）",
                    "default": False,
                },
                "max_pages": {
                    "type": "integer",
                    "description": "最多解析的页数（仅 PDF 有效，0 表示无限制）",
                    "default": 0,
                    "minimum": 0,
                },
            },
        },
        required_params=[],
    )

    # 支持的文件扩展名映射
    EXTENSION_TYPE_MAP: Dict[str, str] = {
        ".pdf": "pdf",
        ".md": "markdown",
        ".markdown": "markdown",
        ".txt": "text",
        ".text": "text",
        ".log": "text",
        ".csv": "text",
    }

    def __init__(self, upload_dir: str = "./uploads") -> None:
        """
        初始化文档解析工具。

        Args:
            upload_dir: 上传文件默认目录（用于相对路径解析）。
        """
        super().__init__()
        self.upload_dir: str = upload_dir

    # =========================================================================
    # 核心执行方法
    # =========================================================================

    async def execute(self, params: Dict[str, Any], trace_id: str) -> MCPToolResult:
        """
        执行文档解析。

        执行流程：
        1. 判断输入模式（file_path 或 file_content）
        2. 确定文件类型（自动检测或手动指定）
        3. 调用对应解析器（PDF/MD/TXT）
        4. 统一格式化输出

        Args:
            params: 解析参数字典。
            trace_id: 调用链追踪 ID。

        Returns:
            MCPToolResult: 标准化文档解析结果。
        """
        start_time: float = time.monotonic()
        file_path: Optional[str] = params.get("file_path")
        file_content: Optional[str] = params.get("file_content")
        file_type: str = params.get("file_type", "auto")
        extract_tables: bool = params.get("extract_tables", False)
        max_pages: int = params.get("max_pages", 0)

        # 参数校验
        if not file_path and not file_content:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message="必须提供 file_path 或 file_content 参数之一",
            )

        try:
            if file_path:
                # 模式1: 文件路径
                resolved_path: Path = self._resolve_path(file_path)
                if file_type == "auto":
                    file_type = self._detect_type(resolved_path)

                result_data: Dict[str, Any] = await self._parse_by_type(
                    resolved_path, file_type, extract_tables, max_pages
                )
            else:
                # 模式2: 直接文本内容
                file_type = file_type if file_type != "auto" else "text"
                result_data = await self._parse_content(
                    file_content, file_type  # type: ignore[arg-type]
                )

            elapsed_ms: int = int((time.monotonic() - start_time) * 1000)
            source_metadata: Dict[str, Any] = {
                "parse_timestamp": datetime.now().isoformat(),
                "file_type": file_type,
            }
            if file_path:
                source_metadata["file_path"] = file_path
                source_metadata["file_name"] = os.path.basename(file_path)

            return MCPToolResult.success_result(
                data=result_data,
                duration_ms=elapsed_ms,
                source_metadata=source_metadata,
            )

        except FileNotFoundError as e:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message=f"文件不存在: {e}",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
        except ValueError as e:
            return MCPToolResult.error_result(
                error_code="INVALID_PARAMS",
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
        except Exception as e:
            logger.error("[document_parse] 解析异常: %s", e, exc_info=True)
            return MCPToolResult.error_result(
                error_code="INTERNAL_ERROR",
                error_message=f"文档解析失败: {e}",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

    # =========================================================================
    # 路径与类型检测
    # =========================================================================

    def _resolve_path(self, file_path: str) -> Path:
        """
        解析文件路径，支持相对路径和绝对路径。

        Args:
            file_path: 文件路径字符串。

        Returns:
            Path: 解析后的绝对路径。

        Raises:
            FileNotFoundError: 文件不存在时抛出。
        """
        path = Path(file_path)
        if not path.is_absolute():
            # 先尝试相对于 upload_dir
            candidate = Path(self.upload_dir) / file_path
            if candidate.exists():
                return candidate
            # 再尝试相对于当前工作目录
            candidate = Path.cwd() / file_path
            if candidate.exists():
                return candidate

        if not path.exists():
            raise FileNotFoundError(f"找不到文件: {file_path}")

        return path

    def _detect_type(self, file_path: Path) -> str:
        """
        根据文件扩展名自动检测文件类型。

        Args:
            file_path: 文件路径。

        Returns:
            str: 文件类型（"pdf" / "markdown" / "text"）。

        Raises:
            ValueError: 无法识别的文件类型。
        """
        suffix: str = file_path.suffix.lower()
        file_type: Optional[str] = self.EXTENSION_TYPE_MAP.get(suffix)
        if file_type is None:
            raise ValueError(
                f"不支持的文件类型: {suffix}。"
                f"支持的类型: {list(self.EXTENSION_TYPE_MAP.keys())}"
            )
        return file_type

    # =========================================================================
    # 解析路由
    # =========================================================================

    async def _parse_by_type(
        self,
        file_path: Path,
        file_type: str,
        extract_tables: bool = False,
        max_pages: int = 0,
    ) -> Dict[str, Any]:
        """
        根据文件类型路由到对应解析器。

        Args:
            file_path: 文件路径。
            file_type: 文件类型。
            extract_tables: 是否提取表格。
            max_pages: 最大解析页数。

        Returns:
            Dict: 解析结果。
        """
        file_stat = file_path.stat()

        if file_type == "pdf":
            result: Dict[str, Any] = await self._parse_pdf(
                str(file_path), extract_tables, max_pages
            )
        elif file_type == "markdown":
            result = self._parse_markdown(str(file_path))
        elif file_type == "text":
            result = self._parse_text(str(file_path))
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")

        # 补充通用元数据
        result.setdefault("metadata", {})
        result["metadata"].update({
            "file_name": file_path.name,
            "file_size_bytes": file_stat.st_size,
            "file_size_display": self._format_file_size(file_stat.st_size),
            "file_type": file_type,
            "modified_time": datetime.fromtimestamp(file_stat.st_mtime).isoformat(),
        })

        return result

    async def _parse_content(self, content: str, file_type: str) -> Dict[str, Any]:
        """
        解析直接传入的文本内容。

        Args:
            content: 文本内容。
            file_type: 文件类型。

        Returns:
            Dict: 解析结果。
        """
        if file_type in ("markdown", "md"):
            return self._structure_markdown_content(content)
        else:
            return self._structure_text_content(content)

    # =========================================================================
    # PDF 解析
    # =========================================================================

    async def _parse_pdf(
        self,
        file_path: str,
        extract_tables: bool = False,
        max_pages: int = 0,
    ) -> Dict[str, Any]:
        """
        使用 PyMuPDF 解析 PDF 文件。

        完整功能：
        1. 提取元数据（标题、作者、主题、创建日期、修改日期、页数）
        2. 逐页提取文本内容
        3. 保持页级结构，为每页生成独立 section
        4. 可选：尝试提取表格（使用 PyMuPDF 的 table detection）

        Args:
            file_path: PDF 文件路径。
            extract_tables: 是否提取表格。
            max_pages: 最多解析页数（0 = 全部）。

        Returns:
            Dict: {metadata, sections, full_text, tables (可选)}

        Raises:
            ImportError: PyMuPDF 未安装。
            RuntimeError: PDF 解析失败。
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("解析 PDF 需要 PyMuPDF。请运行: pip install PyMuPDF")

        doc = await asyncio.to_thread(fitz.open, file_path)
        try:
            # 提取 PDF 元数据
            pdf_meta = doc.metadata or {}
            total_pages: int = len(doc)

            # 确定实际解析的页数
            effective_pages: int = (
                min(total_pages, max_pages) if max_pages > 0 else total_pages
            )

            # 逐页提取文本
            sections: List[Dict[str, Any]] = []
            full_text_parts: List[str] = []
            tables: List[Dict[str, Any]] = []

            for page_num in range(effective_pages):
                page = doc[page_num]

                # 提取文本
                page_text: str = await asyncio.to_thread(page.get_text)
                page_text = page_text.strip()

                if page_text:
                    sections.append({
                        "section_type": "page",
                        "index": page_num + 1,
                        "title": f"第 {page_num + 1} 页",
                        "content": page_text,
                        "char_count": len(page_text),
                    })
                    full_text_parts.append(page_text)

                # 可选: 提取表格
                if extract_tables:
                    try:
                        page_tables = page.find_tables()
                        if page_tables and page_tables.tables:
                            for tab_idx, table in enumerate(page_tables.tables):
                                tables.append({
                                    "page": page_num + 1,
                                    "table_index": tab_idx,
                                    "row_count": len(table.extract()),
                                    "headers": (
                                        table.header.names if table.header else []
                                    ),
                                    "data": table.extract(),
                                })
                    except Exception as e:
                        logger.debug(
                            "PDF 表格提取跳过 (page=%d): %s", page_num + 1, e
                        )

            # 推测标题
            title: str = (
                pdf_meta.get("title", "")
                or self._guess_title_from_text(full_text_parts)
                or os.path.basename(file_path)
            )

            metadata: Dict[str, Any] = {
                "title": title,
                "author": pdf_meta.get("author", ""),
                "subject": pdf_meta.get("subject", ""),
                "creator": pdf_meta.get("creator", ""),
                "producer": pdf_meta.get("producer", ""),
                "total_pages": total_pages,
                "parsed_pages": effective_pages,
                "format": pdf_meta.get("format", "PDF"),
                "creation_date": pdf_meta.get("creationDate", ""),
                "modification_date": pdf_meta.get("modDate", ""),
            }

            result: Dict[str, Any] = {
                "metadata": metadata,
                "sections": sections,
                "full_text": "\n\n".join(full_text_parts),
                "total_char_count": sum(len(s["content"]) for s in sections),
            }

            if extract_tables and tables:
                result["tables"] = tables

            logger.info(
                "[document_parse] PDF 解析完成: %s, %d 页, %d 字符, %d 表格",
                os.path.basename(file_path), effective_pages,
                result["total_char_count"], len(tables),
            )

            return result

        finally:
            await asyncio.to_thread(doc.close)

    # =========================================================================
    # Markdown 解析
    # =========================================================================

    def _parse_markdown(self, file_path: str) -> Dict[str, Any]:
        """
        解析 Markdown 文件，按标题层级结构化。

        提取策略：
        - 以 # 开头的标题行作为 section 边界
        - # → 一级标题, ## → 二级标题, 以此类推
        - 无标题的正文放在第一个 section 中
        - 保留原始 Markdown 格式（不转换为 HTML）

        Args:
            file_path: Markdown 文件路径。

        Returns:
            Dict: {metadata, sections, full_text, headings}
        """
        content: str = self._read_file_with_encoding_detection(file_path)
        return self._structure_markdown_content(content, file_path)

    def _structure_markdown_content(
        self, content: str, file_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        将 Markdown 文本按标题层级结构化。

        Args:
            content: Markdown 文本。
            file_path: 可选的源文件路径。

        Returns:
            Dict: 结构化结果。
        """
        lines: List[str] = content.split("\n")
        sections: List[Dict[str, Any]] = []
        current_section_lines: List[str] = []
        current_heading: str = ""
        current_level: int = 0

        # 收集所有标题
        headings: List[Dict[str, Any]] = []
        title: str = ""

        for line in lines:
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

            if heading_match:
                # 保存前一个 section
                if current_section_lines:
                    section_text: str = "\n".join(current_section_lines).strip()
                    if section_text:
                        sections.append({
                            "section_type": f"h{current_level}" if current_level else "preamble",
                            "index": len(sections),
                            "title": current_heading or "正文",
                            "content": section_text,
                            "char_count": len(section_text),
                        })

                level: int = len(heading_match.group(1))
                heading: str = heading_match.group(2).strip()
                headings.append({"level": level, "text": heading})

                if not title and level == 1:
                    title = heading
                elif not title:
                    title = heading

                current_heading = heading
                current_level = level
                current_section_lines = [line]
            else:
                current_section_lines.append(line)

        # 最后一个 section
        if current_section_lines:
            section_text = "\n".join(current_section_lines).strip()
            if section_text:
                sections.append({
                    "section_type": f"h{current_level}" if current_level else "preamble",
                    "index": len(sections),
                    "title": current_heading or "正文",
                    "content": section_text,
                    "char_count": len(section_text),
                })

        # 如果没有找到 Markdown 标题，整体作为一个 section
        if not sections and content.strip():
            sections = [{
                "section_type": "body",
                "index": 0,
                "title": "正文",
                "content": content.strip(),
                "char_count": len(content.strip()),
            }]

        metadata: Dict[str, Any] = {
            "title": title or (os.path.basename(file_path) if file_path else "未命名文档"),
            "format": "Markdown",
            "section_count": len(sections),
            "heading_count": len(headings),
        }

        return {
            "metadata": metadata,
            "sections": sections,
            "full_text": content.strip(),
            "headings": headings,
            "total_char_count": len(content.strip()),
        }

    # =========================================================================
    # 纯文本解析
    # =========================================================================

    def _parse_text(self, file_path: str) -> Dict[str, Any]:
        """
        解析纯文本文件，按段落分节。

        段落检测：以连续空行作为段落边界。

        Args:
            file_path: 文本文件路径。

        Returns:
            Dict: {metadata, sections, full_text}
        """
        content: str = self._read_file_with_encoding_detection(file_path)
        return self._structure_text_content(content, file_path)

    def _structure_text_content(
        self, content: str, file_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        将纯文本内容按段落结构化。

        Args:
            content: 文本内容。
            file_path: 可选的源文件路径。

        Returns:
            Dict: 结构化结果。
        """
        # 按空行分割段落
        paragraphs: List[str] = re.split(r"\n\s*\n", content.strip())

        sections: List[Dict[str, Any]] = []
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if para:
                # 尝试检测标题（首段落、较短、不含标点结尾）
                is_heading: bool = (
                    i == 0 and len(para) < 100 and not re.search(r"[。！？.!?\n]", para)
                )
                sections.append({
                    "section_type": "heading" if is_heading else "paragraph",
                    "index": i,
                    "title": para if is_heading else f"段落 {i + 1}",
                    "content": para,
                    "char_count": len(para),
                })

        # 推测标题
        title: str = ""
        if sections and sections[0]["section_type"] == "heading":
            title = sections[0]["content"]

        metadata: Dict[str, Any] = {
            "title": title or (os.path.basename(file_path) if file_path else "未命名文档"),
            "format": "Plain Text",
            "paragraph_count": len(sections),
        }

        return {
            "metadata": metadata,
            "sections": sections,
            "full_text": content.strip(),
            "total_char_count": len(content.strip()),
        }

    # =========================================================================
    # 工具方法
    # =========================================================================

    def _read_file_with_encoding_detection(self, file_path: str) -> str:
        """
        读取文件内容，自动检测编码。

        编码检测顺序：UTF-8 → GBK → GB2312 → Latin-1

        Args:
            file_path: 文件路径。

        Returns:
            str: 解码后的文件内容。

        Raises:
            FileNotFoundError: 文件不存在。
            RuntimeError: 所有编码尝试均失败。
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        encodings: List[str] = ["utf-8", "gbk", "gb2312", "latin-1"]

        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    content: str = f.read()
                logger.debug(
                    "文件 %s 使用编码 %s 成功读取",
                    os.path.basename(file_path), encoding,
                )
                return content
            except UnicodeDecodeError:
                continue
            except Exception as e:
                logger.warning(
                    "编码 %s 读取失败: %s", encoding, e
                )
                continue

        # 最后的 fallback：使用 errors="replace"
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            logger.warning(
                "文件 %s 使用 UTF-8 replace 模式读取（部分字符可能丢失）",
                os.path.basename(file_path),
            )
            return content
        except Exception as e:
            raise RuntimeError(f"无法读取文件 {file_path}: {e}") from e

    def _guess_title_from_text(self, text_parts: List[str]) -> str:
        """
        从文本首段推测文档标题。

        启发式规则：
        - 取第一个非空段落
        - 如果长度 < 80 字符且不包含句末标点，视为标题

        Args:
            text_parts: 文本段落列表（按页/段）。

        Returns:
            str: 推测的标题，如果无法推测返回空字符串。
        """
        if not text_parts:
            return ""

        first_part: str = text_parts[0].strip()
        lines: List[str] = first_part.split("\n")

        # 找第一个非空行
        for line in lines[:5]:
            line = line.strip()
            if (
                line
                and len(line) < 80
                and not re.search(r"[。！？.!?]$", line)
            ):
                return line

        return ""

    def _format_file_size(self, size_bytes: int) -> str:
        """
        格式化文件大小为人类可读格式。

        Args:
            size_bytes: 文件大小（字节）。

        Returns:
            str: 格式化后的字符串（如 "1.5 MB"）。
        """
        for unit in ["B", "KB", "MB", "GB"]:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} TB"

    # =========================================================================
    # 静态工具方法
    # =========================================================================

    @staticmethod
    def get_supported_formats() -> List[str]:
        """返回支持的文档格式列表。"""
        return [".pdf", ".md", ".markdown", ".txt", ".text", ".log", ".csv"]
