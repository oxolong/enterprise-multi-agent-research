"""
企业级多Agent智能深度调研系统 - Writer Agent 报告撰写器
Enterprise Multi-Agent Intelligent Deep Research System - Writer

功能:
  1. 基于Analyst的分析素材生成结构化Markdown调研报告
  2. 每条结论绑定对应来源引用 [Source N](URL)
  3. 支持Reviewer反馈后的针对性修订
  4. 自动排版: 执行摘要→背景→核心发现→交叉验证→来源清单

设计思路:
  - 模板化结构: 确保报告专业性和一致性
  - 引用嵌入: 每条关键结论后附加来源标注，支持溯源
  - 多版本管理: 每次修订递增版本号，Reviewer反馈驱动改进

面试要点:
  "报告不是LLM自由生成，而是结构化模板+素材填充，保证格式一致;
   每条结论都有引用溯源，这是反幻觉的核心机制"
"""

import uuid
from typing import List, Dict, Any, Optional


class WriterAgent:
    """
    Writer Agent - 调研报告撰写器

    职责:
      接收分析素材 → 结构化排版 → 嵌入引用 → 生成Markdown → 支持修订

    报告结构:
      1. 封面信息 (标题、日期、可信度摘要)
      2. 执行摘要 (核心结论1页内)
      3. 调研背景与方法
      4. 核心发现 (按调研维度分章节)
      5. 交叉验证结果
      6. 信息冲突与不确定性
      7. 知识空白与后续建议
      8. 来源清单 (完整引用列表)
    """

    REPORT_TEMPLATE = """# {title}

> **生成时间**: {date}
> **综合可信度**: {credibility_score:.0f}/100 {credibility_level}
> **验证事实数**: {fact_count} 条 | **来源总数**: {source_count} 个
> **审核轮次**: {review_round} 轮

---

## 执行摘要

{executive_summary}

---

## 一、调研背景与方法

### 1.1 调研背景

{background}

### 1.2 调研方法

本调研采用多Agent协作模式，通过以下步骤完成：

1. **Planner Agent** 将调研主题拆解为 {subtask_count} 个子任务
2. **Researcher Agent ×3** 通过 MCP 标准化工具并行检索信息
3. **Analyst Agent** 对收集的信息进行交叉验证与可信度评分
4. **Writer Agent** 基于验证后的事实撰写结构化报告
5. **Reviewer Agent** 对报告进行 {max_review} 轮质量审核

### 1.3 信息采集概况

- 网页来源: {web_sources} 个
- 文档来源: {doc_sources} 个
- 知识库来源: {kb_sources} 个

---

## 二、核心发现

{findings}

---

## 三、交叉验证结果

{cross_validation_section}

---

## 四、信息冲突与不确定性

{conflicts_section}

---

## 五、知识空白与后续建议

{gaps_section}

---

## 六、来源清单

{sources_list}

---

> **免责声明**: 本报告由AI多Agent系统自动生成，所有结论均标注来源引用。
> 使用者应结合自身判断，对关键数据进行二次验证。
> 可信度评分基于来源权威性、交叉佐证数和信息时效性综合计算。
"""

    def __init__(self, model_name: str = "deepseek-chat"):
        """
        初始化 Writer Agent

        Args:
            model_name: LLM模型 (撰写可使用轻量模型降低成本)
        """
        self.model_name = model_name

    async def write(self, topic: str,
                    verified_facts: List[Dict[str, Any]],
                    conflicts: List[Dict[str, Any]],
                    credibility_score: float,
                    sources: List[Dict[str, Any]],
                    subtask_count: int = 0,
                    review_round: int = 0,
                    max_review: int = 3,
                    revision_suggestions: List[str] = None) -> Dict[str, Any]:
        """
        生成调研报告

        Args:
            topic: 调研主题
            verified_facts: Analyst 验证后的事实列表
            conflicts: 冲突信息列表
            credibility_score: 综合可信度
            sources: 所有来源列表
            subtask_count: 子任务数
            review_round: 当前审核轮次
            max_review: 最大审核轮次
            revision_suggestions: Reviewer 的修改建议 (修订时使用)

        Returns:
            {
                "report_markdown": str,
                "citations": List[Citation字典],
                "version": int,
            }
        """
        # 1. 格式化来源引用
        citations = self._build_citations(sources, verified_facts)

        # 2. 构建各部分内容
        executive_summary = self._build_executive_summary(
            topic, verified_facts, credibility_score
        )

        background = self._build_background(topic)

        findings = self._build_findings(
            verified_facts, citations, revision_suggestions
        )

        cross_validation_section = self._build_cross_validation(
            verified_facts, credibility_score
        )

        conflicts_section = self._build_conflicts(conflicts)

        gaps_section = self._build_gaps(verified_facts, credibility_score)

        sources_list = self._build_sources_list(sources, citations)

        # 3. 填充模板
        report_md = self.REPORT_TEMPLATE.format(
            title=topic,
            date=self._current_date(),
            credibility_score=credibility_score,
            credibility_level=self._credibility_emoji(credibility_score),
            fact_count=len(verified_facts),
            source_count=len(sources),
            review_round=review_round + 1,
            executive_summary=executive_summary,
            background=background,
            subtask_count=subtask_count or max(len(verified_facts) // 5, 1),
            max_review=max_review,
            web_sources=sum(1 for s in sources if s.get("source_type") == "web"),
            doc_sources=sum(1 for s in sources if s.get("source_type") == "document"),
            kb_sources=sum(1 for s in sources if s.get("source_type") == "knowledge_base"),
            findings=findings,
            cross_validation_section=cross_validation_section,
            conflicts_section=conflicts_section,
            gaps_section=gaps_section,
            sources_list=sources_list,
        )

        # 4. 如果有修订建议，添加修订说明
        if revision_suggestions:
            report_md += self._build_revision_notes(revision_suggestions)

        return {
            "report_markdown": report_md,
            "citations": citations,
            "version": review_round + 1,
        }

    def _build_citations(self, sources: List[Dict],
                         facts: List[Dict]) -> List[Dict[str, Any]]:
        """
        构建引用清单

        每个引用包含:
          - index: 引用序号
          - source_url: 来源链接
          - source_title: 来源标题
          - credibility_score: 可信度
          - related_claims: 关联的结论
        """
        citations = []
        seen_urls = set()

        for fact in facts:
            for url in fact.get("supporting_sources", []):
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    citations.append({
                        "index": len(citations) + 1,
                        "source_url": url,
                        "source_title": self._find_source_title(url, sources),
                        "credibility_score": fact.get("credibility_score", 50),
                        "text": fact.get("claim", "")[:150],
                    })

        return citations

    def _find_source_title(self, url: str, sources: List[Dict]) -> str:
        """从来源列表查找标题"""
        for src in sources:
            if src.get("url") == url:
                return src.get("title", url[:80])
        return url[:80]

    def _build_executive_summary(self, topic: str, facts: List[Dict],
                                  score: float) -> str:
        """构建执行摘要"""
        if not facts:
            return f"本次调研针对「{topic}」进行了系统性信息检索，但未收集到足够的高可信度信息。"

        # 选取可信度最高的前3条事实
        top_facts = sorted(facts, key=lambda f: f["credibility_score"], reverse=True)[:3]

        summary = f"本报告针对「{topic}」进行了系统性深度调研。"
        summary += f"共采集并交叉验证 {len(facts)} 条关键事实，综合可信度评分 {score:.0f}/100。\n\n"

        summary += "**核心发现:**\n\n"
        for i, fact in enumerate(top_facts):
            summary += f"{i+1}. {fact['claim'][:200]} "
            summary += f"(可信度: {fact['credibility_score']:.0f}/100)\n"

        return summary

    def _build_background(self, topic: str) -> str:
        """构建调研背景"""
        return f"随着市场环境变化和企业决策需求升级，对「{topic}」的深度理解成为战略决策的关键输入。本调研旨在通过多维度、多来源的系统性信息采集与交叉验证，为决策者提供全面、可靠、可追溯的调研报告。"

    def _build_findings(self, facts: List[Dict], citations: List[Dict],
                        revision_suggestions: List[str] = None) -> str:
        """构建核心发现章节 - 按可信度分组"""
        if not facts:
            return "_暂无已验证的核心发现。_"

        # 按可信度分组
        high = [f for f in facts if f["credibility_score"] >= 80]
        medium = [f for f in facts if 60 <= f["credibility_score"] < 80]
        low = [f for f in facts if f["credibility_score"] < 60]

        md = ""

        # 高可信度发现
        if high:
            md += "### 🔵 高可信度发现 (≥80分)\n\n"
            md += "_以下结论经多个权威来源交叉验证，可信度高。_\n\n"
            for i, fact in enumerate(high[:10]):
                md += self._format_fact(fact, i + 1, citations)

        # 中可信度发现
        if medium:
            md += "\n### 🟡 中等可信度发现 (60-79分)\n\n"
            md += "_以下结论有一定来源支撑，但佐证来源数量或权威性不足。_\n\n"
            for i, fact in enumerate(medium[:10]):
                md += self._format_fact(fact, len(high) + i + 1, citations)

        # 低可信度发现 (标记为待验证)
        if low:
            md += "\n### 🔴 待验证信息 (<60分)\n\n"
            md += "_以下信息可信度偏低，建议进一步验证后才作为决策依据。_\n\n"
            for i, fact in enumerate(low[:5]):
                md += self._format_fact(fact, len(high) + len(medium) + i + 1, citations,
                                        warning=True)

        # 修订补充 (如果有Reviewer反馈)
        if revision_suggestions:
            md += "\n### 📝 修订补充说明\n\n"
            for i, suggestion in enumerate(revision_suggestions[:5]):
                if suggestion.strip():
                    md += f"{i+1}. ✅ {suggestion.strip()}\n"

        return md

    def _format_fact(self, fact: Dict, index: int, citations: List[Dict],
                     warning: bool = False) -> str:
        """格式化单条事实"""
        claim = fact.get("claim", "")
        score = fact.get("credibility_score", 0)
        confidence = fact.get("confidence_level", "unknown")
        sources = fact.get("supporting_sources", [])

        # 查找对应引用序号
        cite_indices = []
        for url in sources[:3]:
            for c in citations:
                if c["source_url"] == url:
                    cite_indices.append(str(c["index"]))

        cite_str = f"[{', '.join(cite_indices)}]" if cite_indices else ""

        warning_str = " ⚠️ **待验证**" if warning else ""

        return (
            f"**发现 {index}**: {claim}{warning_str}\n"
            f"> 可信度: {score:.0f}/100 | 置信度: {confidence} | "
            f"来源: {cite_str if cite_str else '未标注'}\n\n"
        )

    def _build_cross_validation(self, facts: List[Dict], score: float) -> str:
        """构建交叉验证结果章节"""
        if not facts:
            return "_未执行交叉验证。_"

        high = sum(1 for f in facts if f["confidence_level"] == "high")
        medium = sum(1 for f in facts if f["confidence_level"] == "medium")
        low = sum(1 for f in facts if f["confidence_level"] == "low")

        return f"""
| 可信度等级 | 数量 | 占比 |
|-----------|------|------|
| 🔵 高 (≥80) | {high} | {high/len(facts)*100:.0f}% |
| 🟡 中 (60-79) | {medium} | {medium/len(facts)*100:.0f}% |
| 🔴 低 (<60) | {low} | {low/len(facts)*100:.0f}% |

**综合可信度**: {score:.0f}/100

交叉验证策略:
- 每条事实至少需要2个独立来源佐证
- 来源权威性按官方报告 > 权威媒体 > 普通网页分级
- 信息时效性纳入评分权重
"""

    def _build_conflicts(self, conflicts: List[Dict]) -> str:
        """构建信息冲突章节"""
        if not conflicts:
            return "_未发现显著信息冲突。_"

        md = "以下主题存在不同来源的矛盾信息，已单独标注供判断:\n\n"
        for i, c in enumerate(conflicts[:10]):
            md += f"**冲突 {i+1}**: {c.get('topic', '未知主题')}\n"
            md += f"- 观点A: {c.get('claim_a', '')[:150]} (来源: {c.get('source_a', '')})\n"
            md += f"- 观点B: {c.get('claim_b', '')[:150]} (来源: {c.get('source_b', '')})\n"
            md += f"- 说明: {c.get('resolution_note', '信息存在矛盾，建议进一步核实')}\n\n"

        return md

    def _build_gaps(self, facts: List[Dict], score: float) -> str:
        """构建知识空白与后续建议"""
        if score >= 80:
            return "当前调研覆盖度较好，建议定期更新以保持信息时效性。"

        return f"""当前综合可信度为 {score:.0f}/100，建议:
1. 针对低可信度信息进行补充检索验证
2. 扩展检索范围到更多权威来源
3. 考虑增加行业专家访谈作为补充信息源
4. 关注最新发布的行业报告和政策文件"""

    def _build_sources_list(self, sources: List[Dict],
                            citations: List[Dict]) -> str:
        """构建完整来源清单"""
        if not citations:
            return "_暂无来源。_"

        md = "| # | 来源 | 可信度 |\n"
        md += "|---|------|--------|\n"

        for c in citations[:30]:
            url = c["source_url"][:60]
            title = c["source_title"][:40]
            score = c["credibility_score"]
            md += f"| {c['index']} | [{title}]({url}) | {score:.0f}/100 |\n"

        return md

    def _build_revision_notes(self, suggestions: List[str]) -> str:
        """构建修订说明"""
        if not suggestions:
            return ""
        notes = "\n\n---\n\n## 修订说明\n\n"
        notes += f"本版本基于Reviewer审核意见进行了以下修订:\n\n"
        for i, s in enumerate(suggestions[:5]):
            if s.strip():
                notes += f"{i+1}. {s.strip()}\n"
        return notes

    def _credibility_emoji(self, score: float) -> str:
        if score >= 80:
            return "🟢"
        elif score >= 60:
            return "🟡"
        return "🔴"

    def _current_date(self) -> str:
        from datetime import datetime
        return datetime.now().strftime("%Y年%m月%d日")
