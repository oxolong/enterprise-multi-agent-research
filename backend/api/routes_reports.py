"""
企业级多Agent智能深度调研系统 - 调研报告 API 路由
Enterprise Multi-Agent Intelligent Deep Research System - Report API Routes

本模块提供调研报告的查询、导出和引用管理 API：

- GET /api/tasks/{task_id}/report        获取 Markdown 格式调研报告
- GET /api/tasks/{task_id}/report/pdf    生成并下载 PDF 格式报告
- GET /api/tasks/{task_id}/citations     获取报告的所有引用来源

设计亮点：
- Markdown 报告完整保存于数据库，查询即返回
- PDF 生成使用双重策略：优先 weasyprint，回退到简单 HTML
- 引用数据包含来源 URL 和可信度评分，支持前端逐条点击溯源
- 所有响应均包含完整元数据（版本号、生成时间、可信度评分）
"""

import asyncio
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config.settings import get_settings
from backend.db.database import get_db
from backend.db.models import (
    Task,
    Report,
    ResearchMaterial,
    TASK_STATUS_COMPLETED,
)

logger = logging.getLogger(__name__)

# ============================================================================
# 路由初始化
# ============================================================================

router = APIRouter(tags=["调研报告"])


# ============================================================================
# Pydantic 响应模型
# ============================================================================


class CitationInfo(BaseModel):
    """
    单条引用信息。

    每条引用包含原文摘录、来源 URL、来源标题和可信度评分。
    前端可据此渲染引用卡片，支持点击跳转到原始来源。
    """

    index: int = Field(..., description="引用序号")
    text: str = Field(..., description="引用文本摘录")
    source_url: str = Field(..., description="来源 URL")
    source_title: str = Field(..., description="来源标题")
    credibility_score: float = Field(..., description="来源可信度评分 (0-100)")
    source_type: str = Field(default="web", description="来源类型: web/document/knowledge_base")


class CitationListResponse(BaseModel):
    """引用列表响应。"""

    task_id: int = Field(..., description="任务 ID")
    total: int = Field(..., description="引用总数")
    citations: List[CitationInfo] = Field(default_factory=list, description="引用列表")


class ReportMetadata(BaseModel):
    """报告元数据。"""

    task_id: int = Field(..., description="任务 ID")
    topic: str = Field(..., description="调研主题")
    version: int = Field(..., description="报告版本号")
    credibility_score: Optional[float] = Field(None, description="综合可信度评分 (0-100)")
    created_at: str = Field(..., description="报告生成时间 (ISO 8601)")
    word_count: int = Field(default=0, description="报告字数（中文字符数）")
    char_count: int = Field(default=0, description="报告字符总数")


class ReportResponse(BaseModel):
    """
    调研报告完整响应。

    包含 Markdown 内容、元数据和报告统计信息。
    """

    task_id: int = Field(..., description="任务 ID")
    topic: str = Field(..., description="调研主题")
    content: str = Field(..., description="Markdown 格式的报告全文")
    metadata: ReportMetadata = Field(..., description="报告元数据")
    citations_count: int = Field(default=0, description="引用来源数量")


# ============================================================================
# GET /api/tasks/{task_id}/report - 获取 Markdown 报告
# ============================================================================


@router.get(
    "/api/tasks/{task_id}/report",
    response_model=ReportResponse,
    summary="获取调研报告（Markdown）",
    description="获取指定任务的最新版本调研报告。返回 Markdown 格式全文及元数据。",
)
async def get_report(
    task_id: int,
    version: Optional[int] = Query(
        default=None,
        ge=1,
        description="指定报告版本号，默认返回最新版本",
    ),
    db: AsyncSession = Depends(get_db),
) -> ReportResponse:
    """
    获取调研报告的 Markdown 格式全文。

    请求示例:
        GET /api/tasks/1/report          # 获取最新版本
        GET /api/tasks/1/report?version=2  # 获取指定版本

    响应包含:
    - content: Markdown 格式的完整报告
    - metadata: 报告元数据（版本、字数、生成时间等）
    - citations_count: 引用来源总数
    """
    # ── 查询任务 ──
    task_result = await db.execute(select(Task).where(Task.id == task_id))
    task = task_result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 查询报告 ──
    report_query = select(Report).where(Report.task_id == task_id)

    if version is not None:
        report_query = report_query.where(Report.version == version)
    else:
        report_query = report_query.order_by(Report.version.desc())

    report_result = await db.execute(report_query.limit(1))
    report = report_result.scalar_one_or_none()

    if report is None:
        if task.status == TASK_STATUS_COMPLETED:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"任务 {task_id} 已完成但报告数据丢失，请重新生成",
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"任务 {task_id} 尚未完成，当前状态: {task.status}。请等待任务完成后重试。",
            )

    # ── 统计引用数量 ──
    citation_count_result = await db.execute(
        select(func.count(ResearchMaterial.id)).where(
            ResearchMaterial.task_id == task_id
        )
    )
    citations_count = citation_count_result.scalar() or 0

    # ── 计算字数 ──
    content = report.markdown_content
    # 中文字符 + 英文单词混合统计
    chinese_chars = sum(1 for c in content if '一' <= c <= '鿿')
    english_words = len([w for w in content.split() if w.isascii() and w.isalpha()])
    word_count = chinese_chars + english_words
    char_count = len(content)

    metadata = ReportMetadata(
        task_id=task_id,
        topic=task.topic,
        version=report.version,
        credibility_score=task.credibility_score,
        created_at=report.created_at.isoformat() if report.created_at else "",
        word_count=word_count,
        char_count=char_count,
    )

    return ReportResponse(
        task_id=task_id,
        topic=task.topic,
        content=content,
        metadata=metadata,
        citations_count=citations_count,
    )


# ============================================================================
# GET /api/tasks/{task_id}/report/pdf - 导出 PDF 报告
# ============================================================================


@router.get(
    "/api/tasks/{task_id}/report/pdf",
    summary="导出 PDF 报告",
    description="将 Markdown 报告转换为 PDF 文件下载。优先使用 WeasyPrint 引擎，不可用时回退到 HTML 格式。",
    responses={
        200: {
            "content": {"application/pdf": {}, "text/html": {}},
            "description": "PDF 文件（或 HTML 回退）",
        },
    },
)
async def export_report_pdf(
    task_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    导出调研报告为 PDF 格式。

    生成策略（双重回退）：
    1. 尝试使用 WeasyPrint 将 Markdown → HTML → PDF
       - 支持 CSS 打印样式、中文字体、分页
       - 依赖: weasyprint, markdown
    2. 如果 WeasyPrint 不可用，使用简单 HTML 格式
       - 将 Markdown 转为基本 HTML，作为 HTML 文件下载
       - 依赖: markdown（Python 标准库的 markdown）
    3. 如果 markdown 库也不可用，返回原始文本

    响应头：
    - Content-Disposition: attachment; filename="report_{task_id}.pdf"
    - Content-Type: application/pdf（或 text/html 回退）
    """
    # ── 查询报告 ──
    report_result = await db.execute(
        select(Report)
        .where(Report.task_id == task_id)
        .order_by(Report.version.desc())
        .limit(1)
    )
    report = report_result.scalar_one_or_none()

    if report is None:
        # 查询任务确认是否存在
        task_result = await db.execute(select(Task).where(Task.id == task_id))
        task = task_result.scalar_one_or_none()

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"任务不存在: task_id={task_id}",
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"任务 {task_id} 尚未生成报告，当前状态: {task.status}",
        )

    markdown_content = report.markdown_content

    # 查询任务主题（用于 PDF 元数据）
    task_result = await db.execute(select(Task).where(Task.id == task_id))
    task = task_result.scalar_one_or_none()
    title = task.topic if task else f"调研报告 #{task_id}"

    # ── 尝试 WeasyPrint → PDF ──
    pdf_bytes = await _generate_pdf_weasyprint(markdown_content, title)
    if pdf_bytes is not None:
        filename = f"report_{task_id}_v{report.version}.pdf"
        return StreamingResponse(
            iter([pdf_bytes]),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )

    # ── 回退到 HTML ──
    html_content = await _generate_html_from_markdown(markdown_content, title)
    if html_content is not None:
        filename = f"report_{task_id}_v{report.version}.html"
        return HTMLResponse(
            content=html_content,
            status_code=200,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    # ── 最终回退：纯文本 ──
    filename = f"report_{task_id}_v{report.version}.md"
    return StreamingResponse(
        iter([markdown_content.encode("utf-8")]),
        media_type="text/markdown",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


# ============================================================================
# GET /api/tasks/{task_id}/citations - 获取引用列表
# ============================================================================


@router.get(
    "/api/tasks/{task_id}/citations",
    response_model=CitationListResponse,
    summary="获取报告引用列表",
    description="获取指定任务报告中引用的所有来源，含 URL 和可信度评分。",
)
async def get_citations(
    task_id: int,
    min_credibility: Optional[float] = Query(
        default=None,
        ge=0,
        le=100,
        description="最低可信度评分筛选（0-100）",
    ),
    source_type: Optional[str] = Query(
        default=None,
        description="来源类型筛选: web / document / knowledge_base",
    ),
    db: AsyncSession = Depends(get_db),
) -> CitationListResponse:
    """
    获取调研报告的所有引用来源。

    每条引用包含：
    - 来源 URL（可点击跳转到原文）
    - 来源标题
    - 可信度评分（0-100）
    - 来源类型（网页/文档/知识库）

    支持按可信度和来源类型过滤。

    前端使用场景：
    - 报告底部引用列表
    - 点击引用编号跳转到对应来源
    - 可信度过滤（只看高可信度来源）
    """
    # ── 验证任务存在 ──
    task_result = await db.execute(select(Task).where(Task.id == task_id))
    task = task_result.scalar_one_or_none()

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务不存在: task_id={task_id}",
        )

    # ── 查询素材作为引用来源 ──
    # 只返回有 URL 的素材（可被引用的来源）
    query = select(ResearchMaterial).where(
        ResearchMaterial.task_id == task_id,
        ResearchMaterial.source_url.isnot(None),
        ResearchMaterial.source_url != "",
    )

    if min_credibility is not None:
        query = query.where(ResearchMaterial.source_credibility >= min_credibility)

    if source_type is not None:
        valid_types = {"web", "document", "knowledge_base"}
        if source_type not in valid_types:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"无效的来源类型 '{source_type}'，有效值: {valid_types}",
            )
        query = query.where(ResearchMaterial.source_type == source_type)

    # 按可信度降序排列
    query = query.order_by(ResearchMaterial.source_credibility.desc())

    result = await db.execute(query)
    materials = result.scalars().all()

    # ── 构建引用列表 ──
    citations = []
    for i, material in enumerate(materials, start=1):
        citations.append(CitationInfo(
            index=i,
            text=material.content[:200] if material.content else "",
            source_url=material.source_url or "",
            source_title=material.source_title or f"来源 {i}",
            credibility_score=material.source_credibility,
            source_type=material.source_type,
        ))

    return CitationListResponse(
        task_id=task_id,
        total=len(citations),
        citations=citations,
    )


# ============================================================================
# PDF 生成辅助函数
# ============================================================================


async def _generate_pdf_weasyprint(
    markdown_content: str,
    title: str,
) -> Optional[bytes]:
    """
    使用 WeasyPrint 将 Markdown 转换为 PDF。

    双重转换流程: Markdown → HTML → PDF

    参数：
    - markdown_content: Markdown 格式的报告内容
    - title: 报告标题（用于 PDF 元数据和页面标题）

    Returns:
        bytes: PDF 二进制数据，如果 WeasyPrint 不可用则返回 None
    """
    try:
        # 尝试导入依赖
        import markdown as md_lib
        from weasyprint import HTML

        # Markdown → HTML
        md_extensions = [
            "markdown.extensions.tables",
            "markdown.extensions.fenced_code",
            "markdown.extensions.codehilite",
            "markdown.extensions.toc",
            "markdown.extensions.nl2br",
        ]

        html_body = md_lib.markdown(markdown_content, extensions=md_extensions)

        # 构建完整 HTML 文档（包含打印友好的 CSS）
        html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <title>{title}</title>
    <style>
        @page {{
            size: A4;
            margin: 2.5cm 2cm 2.5cm 2cm;
            @top-center {{
                content: "{title}";
                font-size: 10pt;
                color: #666;
                font-family: "SimSun", "Microsoft YaHei", sans-serif;
            }}
            @bottom-center {{
                content: "第 " counter(page) " 页";
                font-size: 9pt;
                color: #999;
                font-family: "SimSun", "Microsoft YaHei", sans-serif;
            }}
        }}
        @page :first {{
            @top-center {{
                content: none;
            }}
        }}
        body {{
            font-family: "SimSun", "Microsoft YaHei", "Noto Sans SC", sans-serif;
            font-size: 12pt;
            line-height: 1.8;
            color: #333;
        }}
        h1 {{
            font-size: 22pt;
            text-align: center;
            margin-bottom: 1.5cm;
            padding-bottom: 0.5cm;
            border-bottom: 2px solid #1a1a2e;
        }}
        h2 {{
            font-size: 16pt;
            margin-top: 1.5cm;
            color: #1a1a2e;
            border-bottom: 1px solid #ddd;
            padding-bottom: 0.3cm;
        }}
        h3 {{
            font-size: 14pt;
            color: #333;
        }}
        blockquote {{
            border-left: 4px solid #1a1a2e;
            margin: 1em 0;
            padding: 0.5em 1em;
            background: #f5f5f5;
            color: #555;
        }}
        code {{
            background: #f0f0f0;
            padding: 2px 5px;
            border-radius: 3px;
            font-family: "Courier New", monospace;
            font-size: 10pt;
        }}
        pre {{
            background: #f5f5f5;
            padding: 1em;
            border-radius: 5px;
            overflow-x: auto;
            font-size: 10pt;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 1em 0;
        }}
        table th, table td {{
            border: 1px solid #ddd;
            padding: 8px 12px;
            text-align: left;
        }}
        table th {{
            background: #f0f0f0;
            font-weight: bold;
        }}
        a {{
            color: #1a73e8;
            text-decoration: none;
        }}
        hr {{
            border: none;
            border-top: 1px solid #ddd;
            margin: 2em 0;
        }}
        .page-break {{
            page-break-before: always;
        }}
    </style>
</head>
<body>
{html_body}
</body>
</html>"""

        # HTML → PDF（在异步线程池中执行，避免阻塞事件循环）
        pdf_bytes = await asyncio.to_thread(
            lambda: HTML(string=html_doc).write_pdf()
        )

        logger.info(
            "PDF 报告生成成功 (WeasyPrint): size=%d bytes, title='%s'",
            len(pdf_bytes), title,
        )
        return pdf_bytes

    except ImportError as e:
        logger.info(
            "WeasyPrint 或 markdown 库不可用 (%s)，将使用 HTML 回退方案", e
        )
        return None
    except Exception as e:
        logger.warning("WeasyPrint PDF 生成失败: %s，将使用 HTML 回退方案", e)
        return None


async def _generate_html_from_markdown(
    markdown_content: str,
    title: str,
) -> Optional[str]:
    """
    将 Markdown 转换为 HTML（PDF 生成失败时的回退方案）。

    使用 Python markdown 库进行转换，添加基本的页面样式。

    参数：
    - markdown_content: Markdown 格式的报告内容
    - title: 页面标题

    Returns:
        str: HTML 文档字符串，如果 markdown 库不可用则返回 None
    """
    try:
        import markdown as md_lib

        md_extensions = [
            "markdown.extensions.tables",
            "markdown.extensions.fenced_code",
            "markdown.extensions.codehilite",
            "markdown.extensions.toc",
            "markdown.extensions.nl2br",
        ]

        html_body = md_lib.markdown(markdown_content, extensions=md_extensions)

        html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
            font-size: 14px;
            line-height: 1.8;
            color: #333;
            max-width: 900px;
            margin: 40px auto;
            padding: 20px;
        }}
        h1 {{
            font-size: 28px;
            text-align: center;
            border-bottom: 2px solid #1a1a2e;
            padding-bottom: 16px;
            margin-bottom: 32px;
        }}
        h2 {{
            font-size: 22px;
            margin-top: 32px;
            border-bottom: 1px solid #ddd;
            padding-bottom: 8px;
        }}
        h3 {{ font-size: 18px; margin-top: 24px; }}
        blockquote {{
            border-left: 4px solid #1a1a2e;
            margin: 16px 0;
            padding: 8px 16px;
            background: #f5f5f5;
            color: #555;
        }}
        code {{
            background: #f0f0f0;
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 13px;
        }}
        pre {{
            background: #f5f5f5;
            padding: 16px;
            border-radius: 6px;
            overflow-x: auto;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 16px 0;
        }}
        table th, table td {{
            border: 1px solid #ddd;
            padding: 8px 12px;
            text-align: left;
        }}
        table th {{
            background: #f0f0f0;
            font-weight: bold;
        }}
        hr {{
            border: none;
            border-top: 1px solid #ddd;
            margin: 32px 0;
        }}
        @media print {{
            body {{ max-width: none; margin: 0; padding: 20px; }}
            h1 {{ page-break-before: avoid; }}
            h2 {{ page-break-after: avoid; }}
        }}
    </style>
</head>
<body>
{html_body}
<hr>
<footer style="text-align:center;color:#999;font-size:12px;margin-top:40px;">
    <p>本报告由企业级多Agent智能深度调研系统自动生成 | {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
</footer>
</body>
</html>"""

        logger.info(
            "HTML 报告生成成功 (Markdown回退): title='%s', size=%d chars",
            title, len(html_doc),
        )
        return html_doc

    except ImportError:
        logger.info("markdown 库不可用，无法生成 HTML 报告")
        return None
    except Exception as e:
        logger.warning("HTML 报告生成失败: %s", e)
        return None
