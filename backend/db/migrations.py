"""
企业级多Agent智能深度调研系统 - 数据库迁移与种子数据

设计说明：
- 使用 SQLAlchemy 的 metadata.create_all 创建所有表（幂等操作）
- 种子数据使用 INSERT OR IGNORE 语法，重复运行不会报错
- source_credibility 初始数据覆盖常见权威网站域名
- 分类标准参照中国政府网站可信度评估规范
"""

import logging
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.db.database import get_engine
from backend.db.models import Base

logger = logging.getLogger(__name__)

# ============================================================================
# 初始种子数据：来源可信度评分
# ============================================================================

# 评分分类体系（参考 PageRank 变体和新闻传播学可信度模型）：
#
#   official（官方来源）：90-100 分
#     - .gov.cn 政府域名、.edu.cn 教育机构、国际组织官网
#     - 特点：权威性最高，信息经过严格审核，可直接作为事实依据
#
#   authoritative_media（权威媒体）：80-95 分
#     - 国家级新闻机构、知名学术数据库、行业标准组织
#     - 特点：有专业编辑审核机制，信息准确性高
#
#   normal_web（普通网页）：50-80 分
#     - 一般商业网站、技术社区、博客平台
#     - 特点：信息质量参差不齐，需要交叉验证
#
#   user_upload（用户上传）：30-60 分
#     - 用户自行上传的文档资料
#     - 特点：未经审核，需与其他来源交叉验证

INITIAL_SOURCE_CREDIBILITY: list[tuple[str, float, str]] = [
    # ---- 政府与官方机构 (official, 90-100) ----
    ("gov.cn", 90.0, "official"),
    ("www.gov.cn", 95.0, "official"),
    ("stats.gov.cn", 92.0, "official"),       # 国家统计局
    ("moe.gov.cn", 90.0, "official"),          # 教育部
    ("most.gov.cn", 90.0, "official"),         # 科技部
    ("miit.gov.cn", 90.0, "official"),         # 工信部
    ("ndrc.gov.cn", 90.0, "official"),         # 发改委
    ("pbc.gov.cn", 92.0, "official"),          # 人民银行
    ("csrc.gov.cn", 92.0, "official"),         # 证监会
    ("customs.gov.cn", 90.0, "official"),      # 海关总署

    # ---- 教育学术机构 (official, 85-95) ----
    ("edu.cn", 85.0, "official"),
    ("cnki.net", 95.0, "authoritative_media"), # 中国知网
    ("wanfangdata.com.cn", 90.0, "authoritative_media"),  # 万方数据
    ("cqvip.com", 88.0, "authoritative_media"),  # 维普
    ("cas.cn", 90.0, "official"),              # 中科院
    ("cae.cn", 90.0, "official"),              # 工程院
    ("cass.cn", 90.0, "official"),             # 社科院

    # ---- 国际组织 (official, 90-95) ----
    ("who.int", 93.0, "official"),             # 世界卫生组织
    ("un.org", 93.0, "official"),              # 联合国
    ("worldbank.org", 90.0, "official"),        # 世界银行
    ("imf.org", 90.0, "official"),             # 国际货币基金组织
    ("oecd.org", 90.0, "official"),            # 经合组织
    ("wto.org", 90.0, "official"),             # WTO

    # ---- 权威媒体 (authoritative_media, 80-95) ----
    ("xinhuanet.com", 90.0, "authoritative_media"),    # 新华网
    ("people.com.cn", 90.0, "authoritative_media"),    # 人民网
    ("cctv.com", 88.0, "authoritative_media"),          # 央视网
    ("china.com.cn", 85.0, "authoritative_media"),      # 中国网
    ("chinadaily.com.cn", 88.0, "authoritative_media"), # 中国日报
    ("gmw.cn", 85.0, "authoritative_media"),             # 光明网
    ("youth.cn", 83.0, "authoritative_media"),           # 中国青年网
    ("ce.cn", 85.0, "authoritative_media"),              # 中国经济网
    ("cnr.cn", 85.0, "authoritative_media"),             # 央广网
    ("reuters.com", 90.0, "authoritative_media"),        # 路透社
    ("bloomberg.com", 88.0, "authoritative_media"),      # 彭博社
    ("wsj.com", 85.0, "authoritative_media"),            # 华尔街日报
    ("ft.com", 87.0, "authoritative_media"),             # 金融时报
    ("economist.com", 86.0, "authoritative_media"),      # 经济学人

    # ---- 学术与标准组织 (authoritative_media, 80-90) ----
    ("ieee.org", 90.0, "authoritative_media"),           # IEEE
    ("acm.org", 88.0, "authoritative_media"),            # ACM
    ("arxiv.org", 82.0, "authoritative_media"),          # ArXiv 预印本
    ("nature.com", 92.0, "authoritative_media"),         # Nature
    ("science.org", 92.0, "authoritative_media"),        # Science
    ("sciencedirect.com", 90.0, "authoritative_media"),  # ScienceDirect
    ("springer.com", 88.0, "authoritative_media"),       # Springer
    ("wiley.com", 87.0, "authoritative_media"),          # Wiley
    ("elsevier.com", 88.0, "authoritative_media"),       # Elsevier
    ("jstor.org", 88.0, "authoritative_media"),          # JSTOR

    # ---- 技术社区与平台 (normal_web, 60-85) ----
    ("github.com", 80.0, "normal_web"),                  # GitHub（开源项目权威度取决于项目）
    ("gitlab.com", 75.0, "normal_web"),                  # GitLab
    ("stackoverflow.com", 78.0, "normal_web"),           # Stack Overflow
    ("wikipedia.org", 82.0, "normal_web"),               # 维基百科（社区编辑）
    ("zh.wikipedia.org", 82.0, "normal_web"),            # 中文维基百科
    ("baike.baidu.com", 75.0, "normal_web"),             # 百度百科
    ("zhihu.com", 55.0, "normal_web"),                   # 知乎（UGC 平台）
    ("jianshu.com", 50.0, "normal_web"),                 # 简书
    ("csdn.net", 58.0, "normal_web"),                    # CSDN
    ("juejin.cn", 55.0, "normal_web"),                   # 掘金
    ("segmentfault.com", 55.0, "normal_web"),            # SegmentFault
    ("medium.com", 60.0, "normal_web"),                  # Medium
    ("reddit.com", 52.0, "normal_web"),                  # Reddit

    # ---- 行业研究机构 (normal_web ~ authoritative_media, 75-90) ----
    ("gartner.com", 88.0, "authoritative_media"),        # Gartner
    ("idc.com", 86.0, "authoritative_media"),            # IDC
    ("mckinsey.com", 88.0, "authoritative_media"),       # 麦肯锡
    ("deloitte.com", 87.0, "authoritative_media"),       # 德勤
    ("pwc.com", 87.0, "authoritative_media"),            # 普华永道
    ("accenture.com", 85.0, "authoritative_media"),      # 埃森哲
    ("bcg.com", 87.0, "authoritative_media"),            # BCG
    ("bain.com", 86.0, "authoritative_media"),           # 贝恩
    ("forrester.com", 84.0, "authoritative_media"),      # Forrester
    ("statista.com", 82.0, "normal_web"),                # Statista

    # ---- 中国行业数据 (normal_web, 70-85) ----
    ("qianzhan.com", 70.0, "normal_web"),                # 前瞻产业研究院
    ("iresearch.cn", 72.0, "normal_web"),                # 艾瑞咨询
    ("analysys.cn", 70.0, "normal_web"),                 # 易观分析
    ("askci.com", 68.0, "normal_web"),                   # 中商产业研究院
    ("tianyancha.com", 65.0, "normal_web"),              # 天眼查
    ("qichacha.com", 65.0, "normal_web"),                # 企查查
    ("企查查.com", 65.0, "normal_web"),
]


async def run_migrations() -> None:
    """
    执行数据库迁移和种子数据填充。

    步骤：
    1. 创建所有 ORM 模型对应的表（幂等，不删除已有表）
    2. 填充 source_credibility 种子数据（INSERT OR IGNORE，不覆盖已有记录）

    在 FastAPI start up 事件中调用此函数。
    """
    engine: AsyncEngine = get_engine()

    # ---- 第1步：创建所有表 ----
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("数据库迁移完成：所有表已创建")

    # ---- 第2步：填充来源可信度种子数据 ----
    await _seed_source_credibility(engine)


async def _seed_source_credibility(engine: AsyncEngine) -> None:
    """
    填充来源可信度初始数据。

    使用 INSERT OR IGNORE 确保重复执行不会报错，
    也不会覆盖管理员手动修改后的评分。
    """
    now = datetime.utcnow().isoformat()

    # 构建批量插入 SQL
    # INSERT OR IGNORE：如果 domain 已存在则跳过，保留现有评分
    insert_sql = text("""
        INSERT OR IGNORE INTO source_credibility
            (domain, credibility_score, category, source_count, updated_at)
        VALUES
            (:domain, :score, :category, :count, :updated_at)
    """)

    async with engine.begin() as conn:
        inserted_count = 0
        for domain, score, category in INITIAL_SOURCE_CREDIBILITY:
            result = await conn.execute(
                insert_sql,
                {
                    "domain": domain,
                    "score": score,
                    "category": category,
                    "count": 0,
                    "updated_at": now,
                },
            )
            # rowcount > 0 表示实际插入了新行（IGNORE 跳过的行 rowcount 为 0）
            if result.rowcount and result.rowcount > 0:
                inserted_count += 1

    logger.info(
        "来源可信度种子数据填充完成：共 %d 条初始记录，本次新增 %d 条",
        len(INITIAL_SOURCE_CREDIBILITY),
        inserted_count,
    )
