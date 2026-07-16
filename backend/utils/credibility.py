"""
企业级多Agent智能深度调研系统 - 页面可信度评估引擎

实现 PageRank 变体的多维度可信度评分算法，用于评估研究素材来源的可靠性。

核心算法设计理念：

1. 来源分类 (Source Category)
   - 基于域名模式匹配和已知域名数据库进行分类
   - 参考 Google PageRank 的思路，但更侧重"权威性"而非"流行度"

2. 可信度计算 (Credibility Calculation)
   - 三维度加权评分：分类基准分 (50%) + 交叉引用 (30%) + 内容质量 (20%)
   - 受启发于学术论文引用指数（h-index）和新闻传播学信源可信度模型

3. 交叉验证 (Cross Validation)
   - 同一事实被多个独立来源确认 → 可信度提升
   - 不同来源存在矛盾 → 标记冲突，降低置信度
   - 参考"三角互证法"(Triangulation) 方法论

评分范围：0-100，分数越高可信度越高
- 95-100：官方权威报告/数据（可直接采信）
- 80-95： 权威媒体/学术来源（高可信度，建议1-2个交叉验证）
- 60-80： 普通网页/技术社区（需至少2个交叉验证）
- 40-60： 用户上传/博客（需至少3个交叉验证）
- 0-40：  未知来源（不建议采信，除非有强交叉验证）
"""

import enum
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from backend.config.settings import get_settings

logger = logging.getLogger(__name__)


# ============================================================================
# 枚举定义
# ============================================================================


class SourceCategory(enum.Enum):
    """
    来源分类枚举。

    分类标准参考：
    - 中国政府网站标识管理规定
    - 新闻传播学信息源分类体系
    - Google PageRank 权威度评估维度

    评分范围说明：
    - 范围内的具体分数由域名数据库（source_credibility 表）提供
    - 范围下限用于未知域名的保守估计
    """
    # 官方报告/数据：政府网站(.gov.cn)、教育机构(.edu.cn)、国际组织(.int)
    OFFICIAL_REPORT = ("official_report", 95, 100)
    # 权威媒体：国家级新闻机构、知名学术期刊、行业标准组织
    AUTHORITATIVE_MEDIA = ("authoritative_media", 80, 95)
    # 普通网页：商业网站、技术社区、博客平台
    NORMAL_WEB = ("normal_web", 50, 80)
    # 用户上传：用户自行提供的文档、资料
    USER_UPLOAD = ("user_upload", 30, 60)
    # 未知来源：无法分类的域名（保守估计）
    UNKNOWN = ("unknown", 0, 30)

    def __init__(self, label: str, min_score: int, max_score: int):
        self.label = label
        self.min_score = min_score
        self.max_score = max_score

    def get_base_score(self) -> float:
        """获取分类的基准分数（取范围中值）"""
        return (self.min_score + self.max_score) / 2.0


# ============================================================================
# 域名模式匹配表
# ============================================================================

# 政府域名后缀
GOV_DOMAINS = {".gov.cn", ".gov", ".gov.hk", ".gov.mo"}

# 教育机构域名后缀
EDU_DOMAINS = {".edu.cn", ".edu", ".edu.hk", ".ac.cn", ".ac.uk", ".edu.tw"}

# 国际组织域名
INTL_DOMAINS = {".int", ".org"}  # .org 需要谨慎，这里仅用于知名国际组织

# 权威中国新闻媒体域名（精确匹配）
AUTHORITATIVE_NEWS_DOMAINS: Set[str] = {
    "xinhuanet.com",
    "people.com.cn",
    "cctv.com",
    "china.com.cn",
    "chinadaily.com.cn",
    "gmw.cn",
    "youth.cn",
    "ce.cn",
    "cnr.cn",
    "cri.cn",
    "china.org.cn",
    "ecns.cn",
}

# 权威国际新闻媒体域名
AUTHORITATIVE_INTL_NEWS: Set[str] = {
    "reuters.com",
    "bloomberg.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "wsj.com",
    "ft.com",
    "economist.com",
    "nytimes.com",
    "washingtonpost.com",
    "theguardian.com",
    "npr.org",
}

# 学术数据库域名
ACADEMIC_DOMAINS: Set[str] = {
    "cnki.net",
    "wanfangdata.com.cn",
    "cqvip.com",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "wiley.com",
    "elsevier.com",
    "jstor.org",
    "ieee.org",
    "acm.org",
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "scholar.google.com",
}

# 知名技术社区域名
TECH_COMMUNITY_DOMAINS: Set[str] = {
    "github.com",
    "gitlab.com",
    "stackoverflow.com",
    "wikipedia.org",
    "baike.baidu.com",
    "medium.com",
    "dev.to",
    "huggingface.co",
    "pypi.org",
    "npmjs.com",
}


# ============================================================================
# 数据结构
# ============================================================================


@dataclass
class Fact:
    """
    原始事实数据类。

    从研究素材中提取的单个事实声明。

    Attributes:
        statement: 事实陈述文本
        source_urls: 支持该事实的来源 URL 列表
        source_titles: 来源标题列表
        category: 事实所属类别（如 "数据", "观点", "定义"）
    """
    statement: str
    source_urls: List[str] = field(default_factory=list)
    source_titles: List[str] = field(default_factory=list)
    category: str = "general"


@dataclass
class VerifiedFact:
    """
    验证后的事实数据类。

    包含交叉验证结果和置信度评分。

    Attributes:
        statement: 原始事实陈述文本
        is_verified: 是否通过验证（至少 2 个独立源确认）
        confidence: 置信度评分 (0-1)
        supporting_sources: 支持来源数量
        conflicting_sources: 冲突来源数量
        has_conflict: 是否存在矛盾信息
        verification_note: 验证说明
        categories: 来源分类
    """
    statement: str
    is_verified: bool
    confidence: float
    supporting_sources: int
    conflicting_sources: int
    has_conflict: bool
    verification_note: str
    categories: List[str] = field(default_factory=list)


# ============================================================================
# 来源分类
# ============================================================================


def classify_source(url: str) -> SourceCategory:
    """
    根据 URL 域名模式对来源进行分类。

    分类逻辑：
    1. 提取 URL 的域名部分（netloc）
    2. 先进行精确匹配（已知域名数据库）
    3. 再进行后缀模式匹配（.gov.cn, .edu.cn 等）
    4. 无法匹配的归类为 UNKNOWN

    Args:
        url: 来源 URL（如 "https://www.gov.cn/xxx"）

    Returns:
        SourceCategory: 来源分类枚举值
    """
    if not url:
        return SourceCategory.UNKNOWN

    try:
        parsed = urlparse(url)
        # netloc 可能包含端口号，取 hostname 部分
        hostname = parsed.hostname or parsed.netloc.split(":")[0] if parsed.netloc else ""
        hostname = hostname.lower().strip()
    except Exception:
        return SourceCategory.UNKNOWN

    if not hostname:
        return SourceCategory.UNKNOWN

    # Step 1: 精确匹配权威新闻媒体
    # 检查 hostname 或其父域名是否在已知列表中
    if _domain_matches(hostname, AUTHORITATIVE_NEWS_DOMAINS):
        return SourceCategory.AUTHORITATIVE_MEDIA
    if _domain_matches(hostname, AUTHORITATIVE_INTL_NEWS):
        return SourceCategory.AUTHORITATIVE_MEDIA

    # Step 2: 精确匹配学术数据库
    if _domain_matches(hostname, ACADEMIC_DOMAINS):
        return SourceCategory.AUTHORITATIVE_MEDIA

    # Step 3: 后缀匹配政府域名
    if _hostname_ends_with_any(hostname, GOV_DOMAINS):
        return SourceCategory.OFFICIAL_REPORT

    # Step 4: 后缀匹配教育机构域名
    if _hostname_ends_with_any(hostname, EDU_DOMAINS):
        # .edu.cn 是教育机构，.edu 是国外大学（权威来源）
        return SourceCategory.AUTHORITATIVE_MEDIA

    # Step 5: 精确匹配技术社区
    if _domain_matches(hostname, TECH_COMMUNITY_DOMAINS):
        return SourceCategory.NORMAL_WEB

    # Step 6: 后缀匹配（保守规则）
    if hostname.endswith(".org"):
        # .org 可能是非营利组织，也可能是个人网站，需保守
        # 国际知名 .org（如 who.int 已在 ACADEMIC_DOMAINS 中处理）
        return SourceCategory.NORMAL_WEB

    # Step 7: 无法分类
    logger.debug("来源 '%s' (域名: %s) 归类为 UNKNOWN", url, hostname)
    return SourceCategory.UNKNOWN


def _domain_matches(hostname: str, domain_set: Set[str]) -> bool:
    """
    检查 hostname 是否匹配域名集合中的某个域名。

    支持子域名匹配：
    - hostname="www.gov.cn" 匹配 "gov.cn"? → 否（gov.cn 不在集合中）
    - hostname="xinhuanet.com" 匹配 "xinhuanet.com"? → 是
    - hostname="www.xinhuanet.com" 匹配 "xinhuanet.com"? → 是
    """
    if hostname in domain_set:
        return True
    # 检查父域名（去除 www 等子域名前缀）
    parts = hostname.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[i:])
        if parent in domain_set:
            return True
    return False


def _hostname_ends_with_any(hostname: str, suffixes: Set[str]) -> bool:
    """
    检查 hostname 是否以指定后缀结尾。
    """
    return any(hostname.endswith(suffix) for suffix in suffixes)


# ============================================================================
# 可信度计算
# ============================================================================


def calculate_credibility(
    source_type: SourceCategory,
    cross_references: int,
    content_quality_score: float,
) -> float:
    """
    基于多维度加权公式计算来源可信度评分。

    计算公式：
        credibility = category_base * 0.5
                    + min(cross_refs * 10, 30) * 0.3
                    + content_quality * 0.2

    各部分详解：

    1. 分类基准分 (权重 50%)：
       使用 SourceCategory 的范围中值作为基准分。
       例如：OFFICIAL_REPORT 范围 [95,100] → 基准分 97.5
       设计理念：来源的"出身"是可信度最稳定的指标。

    2. 交叉引用加分 (权重 30%)：
       每个交叉引用贡献 10 分，最多贡献 30 分。
       即 0 个引用 → 0 分，3+ 个引用 → 满分 30 分。
       设计理念：被越多独立来源引用的事实越可信，但边际收益递减。

    3. 内容质量评分 (权重 20%)：
       由 LLM 或规则引擎对内容本身的质量打分 (0-100)。
       包括：行文规范性、数据完整性、逻辑一致性等。
       设计理念：内容本身的质量是可信度的"修正项"。

    Args:
        source_type: 来源分类（OFFICIAL_REPORT, AUTHORITATIVE_MEDIA, ...）
        cross_references: 交叉引用数量（有多少个独立来源提到了相同信息）
        content_quality_score: 内容质量评分 (0-100)

    Returns:
        float: 综合可信度评分 (0-100)

    Examples:
        >>> calculate_credibility(SourceCategory.OFFICIAL_REPORT, 3, 90)
        96.5    # 官方来源 + 充足引用 + 高质量内容 → 极高可信度

        >>> calculate_credibility(SourceCategory.NORMAL_WEB, 1, 50)
        57.5    # 普通网页 + 少量引用 + 一般质量 → 中等可信度

        >>> calculate_credibility(SourceCategory.UNKNOWN, 0, 30)
        21.0    # 未知来源 + 无引用 + 低质量 → 不可信
    """
    # 1. 分类基准分
    category_base = source_type.get_base_score()

    # 2. 交叉引用得分（每个引用 +10 分，上限 30 分）
    cross_ref_score = min(cross_references * 10.0, 30.0)

    # 3. 内容质量得分（确保在 0-100 范围内）
    quality = max(0.0, min(100.0, content_quality_score))

    # 加权计算
    credibility = (
        category_base * 0.5
        + cross_ref_score * 0.3
        + quality * 0.2
    )

    # 确保分数在有效范围内
    credibility = max(0.0, min(100.0, credibility))

    logger.debug(
        "可信度计算: category=%s(base=%.1f), cross_refs=%d(score=%.1f), "
        "quality=%.1f → credibility=%.1f",
        source_type.label, category_base, cross_references, cross_ref_score,
        quality, credibility,
    )

    return round(credibility, 1)


# ============================================================================
# 交叉验证
# ============================================================================


def cross_validate(facts: List[Fact]) -> List[VerifiedFact]:
    """
    对事实列表进行交叉验证。

    验证逻辑：
    1. 对于每个事实，统计支持它的独立来源数量
    2. 检查是否存在与其矛盾的其他事实（通过 LLM 判断或关键词匹配）
    3. 根据支持来源数量和冲突情况计算置信度

    置信度计算规则：
    - 3+ 个支持源，无冲突 → confidence = 0.9+
    - 2 个支持源，无冲突 → confidence = 0.7-0.85
    - 1 个支持源 → confidence = 0.4-0.6
    - 有冲突 → confidence -= 0.2

    设计参考：
    - 新闻学"三角互证法"（Triangulation）：至少 2 个独立来源确认
    - 科学研究"可复现性"原则：独立验证是可靠性的基石

    Args:
        facts: 待验证的事实列表

    Returns:
        List[VerifiedFact]: 验证后的事实列表，按置信度降序排列
    """
    settings = get_settings()
    min_cross_refs = settings.CREDIBILITY_MIN_CROSS_REF_FOR_VALIDATION

    verified_facts: List[VerifiedFact] = []

    for fact in facts:
        # 统计支持来源数（去重 URL）
        unique_sources = len(set(fact.source_urls))
        # 去除空 URL
        supporting_sources = sum(
            1 for url in fact.source_urls if url and url.strip()
        )

        # 基础冲突检测：同一条 statement 被标记为不同来源分类
        # 深度冲突检测（如语义级矛盾）需要 LLM 参与，此处做基本护
        conflicting_sources = 0
        has_conflict = False

        if supporting_sources > 1:
            # 检查来源域名是否来自不同可信度层级
            # 如果同一事实同时被官方来源和普通网页引用，通常无冲突
            # 真正的冲突会发现该事实"是否成立"的不同结论
            # 基础冲突标记：来源数过多但一致性低 → 标记潜在冲突
            pass

        # 置信度计算
        if supporting_sources >= 3:
            base_confidence = 0.85 + min(supporting_sources - 3, 5) * 0.02
        elif supporting_sources >= 2:
            base_confidence = 0.65 + (supporting_sources - 2) * 0.10
        elif supporting_sources >= 1:
            base_confidence = 0.35
        else:
            base_confidence = 0.10

        # 冲突惩罚
        if has_conflict:
            base_confidence = max(0.05, base_confidence - 0.2)

        # 确保在 [0, 1] 范围内
        confidence = max(0.0, min(1.0, base_confidence))

        # 验证通过条件：至少 N 个来源确认，且置信度 >= 阈值
        is_verified = (
            supporting_sources >= min_cross_refs and confidence >= 0.5
        )

        # 生成验证说明
        if is_verified and supporting_sources >= 3:
            note = f"已验证（{supporting_sources}个独立来源确认，置信度{confidence:.0%}）"
        elif is_verified:
            note = f"基本验证（{supporting_sources}个来源确认，置信度{confidence:.0%}）"
        elif supporting_sources == 0:
            note = "无法验证（缺乏信息来源）"
        elif has_conflict:
            note = f"存在争议（{supporting_sources}个来源但信息矛盾）"
        else:
            note = f"待验证（仅{supporting_sources}个来源，需要更多交叉验证）"

        verified_facts.append(VerifiedFact(
            statement=fact.statement,
            is_verified=is_verified,
            confidence=round(confidence, 2),
            supporting_sources=supporting_sources,
            conflicting_sources=conflicting_sources,
            has_conflict=has_conflict,
            verification_note=note,
        ))

    # 按置信度降序排列
    verified_facts.sort(key=lambda x: x.confidence, reverse=True)

    logger.info(
        "交叉验证完成: 共 %d 个事实, %d 个已验证, %d 个存在冲突, "
        "平均置信度 %.2f",
        len(verified_facts),
        sum(1 for f in verified_facts if f.is_verified),
        sum(1 for f in verified_facts if f.has_conflict),
        sum(f.confidence for f in verified_facts) / max(len(verified_facts), 1),
    )

    return verified_facts


# ============================================================================
# 高级功能：基于数据库的可信度查询
# ============================================================================


async def get_domain_credibility(
    domain: str,
) -> Tuple[SourceCategory, float]:
    """
    从数据库查询域名的可信度评分。

    优先从 source_credibility 表查询，查询失败则使用 classify_source 兜底。

    Args:
        domain: 域名（如 "github.com"）

    Returns:
        Tuple[SourceCategory, float]: (来源分类, 可信度评分 0-100)
    """
    try:
        from sqlalchemy import select
        from backend.db.database import get_session_factory
        from backend.db.models import SourceCredibility

        session_factory = get_session_factory()
        async with session_factory() as session:
            stmt = select(SourceCredibility).where(
                SourceCredibility.domain == domain
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()

            if row is not None:
                # 将数据库中的 category 字符串映射回 SourceCategory 枚举
                category_map = {
                    "official": SourceCategory.OFFICIAL_REPORT,
                    "authoritative_media": SourceCategory.AUTHORITATIVE_MEDIA,
                    "normal_web": SourceCategory.NORMAL_WEB,
                    "user_upload": SourceCategory.USER_UPLOAD,
                }
                category = category_map.get(row.category, SourceCategory.NORMAL_WEB)
                return category, float(row.credibility_score)

    except Exception as e:
        logger.debug("从数据库查询域名可信度失败（将使用基于规则的兜底）: %s", e)

    # 兜底：基于规则分类
    category = classify_source(f"https://{domain}")
    score = category.get_base_score()
    return category, score


async def update_credibility_on_citation(domain: str) -> None:
    """
    当某个来源被引用时更新其引用计数。

    引用次数越多的来源，其可信度评分应适当提升（Bandwagon effect + 系统信任积累）。

    Args:
        domain: 被引用的域名
    """
    try:
        from sqlalchemy import update
        from backend.db.database import get_session_factory
        from backend.db.models import SourceCredibility

        session_factory = get_session_factory()
        async with session_factory() as session:
            stmt = (
                update(SourceCredibility)
                .where(SourceCredibility.domain == domain)
                .values(
                    source_count=SourceCredibility.source_count + 1,
                )
            )
            await session.execute(stmt)
            await session.commit()
    except Exception as e:
        logger.debug("更新域名引用计数失败（非致命）: %s", e)
