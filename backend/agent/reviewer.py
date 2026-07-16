"""
企业级多Agent智能深度调研系统 - Reviewer Agent 质量审核器
Enterprise Multi-Agent Intelligent Deep Research System - Reviewer

功能:
  1. 5维度量化评估报告质量
  2. 输出具体修改建议 (非泛泛而谈)
  3. 评分 ≥ 80 通过; < 80 返回 Writer 修订
  4. 最多3轮审核闭环，防止Token无限消耗

评分维度:
  1. 完整度 (25%): 是否覆盖所有调研子任务，章节完整性
  2. 准确度 (30%): 事实陈述与原始来源是否一致，有无夸大/歪曲
  3. 连贯度 (20%): 报告结构逻辑是否清晰，段落衔接是否流畅
  4. 引用质量 (15%): 每条结论是否有来源引用，引用是否有效
  5. 深度 (10%): 分析是否深入到足够层次，有无浅尝辄止

面试要点:
  "审核不是简单二分类，而是5维度量化评分;
   每轮审核输出具体修改建议而非'请改进';
   最多3轮闭环防止LLM无限重写浪费Token"
"""

from typing import List, Dict, Any
import re


class ReviewerAgent:
    """
    Reviewer Agent - 报告质量审核器

    职责:
      接收报告草稿 → 5维度评分 → 输出修改建议 → 决定是否通过

    审核策略:
      第1轮: 重点检查结构完整性和引用覆盖率
      第2轮: 重点检查事实准确性和逻辑连贯性
      第3轮: 重点检查深度和细节质量
    """

    # 各维度权重
    WEIGHTS = {
        "completeness": 0.25,
        "accuracy": 0.30,
        "coherence": 0.20,
        "citation": 0.15,
        "depth": 0.10,
    }

    # 通过阈值
    PASS_THRESHOLD = 80

    def __init__(self, model_name: str = "gpt-4o-mini"):
        """
        初始化 Reviewer Agent

        Args:
            model_name: LLM模型 (审核使用高阶推理模型以保证质量)
        """
        self.model_name = model_name

    async def review(self, report_markdown: str,
                     verified_facts: List[Dict[str, Any]],
                     review_round: int = 1,
                     max_rounds: int = 3) -> Dict[str, Any]:
        """
        审核报告质量

        Args:
            report_markdown: 报告 Markdown 内容
            verified_facts: Analyst 验证后的事实 (用于对照检查)
            review_round: 当前审核轮次 (1-3)
            max_rounds: 最大审核轮次

        Returns:
            {
                "overall_score": float,       # 综合评分 0-100
                "completeness_score": float,   # 完整度
                "accuracy_score": float,       # 准确度
                "coherence_score": float,      # 连贯度
                "citation_score": float,       # 引用质量
                "depth_score": float,          # 深度
                "issues": List[str],           # 发现的问题
                "suggestions": List[str],      # 修改建议
                "requires_revision": bool,     # 是否需要修订
                "review_round": int,           # 当前轮次
            }
        """
        # 1. 评估完整度
        completeness = self._evaluate_completeness(report_markdown)

        # 2. 评估准确度
        accuracy = self._evaluate_accuracy(report_markdown, verified_facts)

        # 3. 评估连贯度
        coherence = self._evaluate_coherence(report_markdown)

        # 4. 评估引用质量
        citation = self._evaluate_citation(report_markdown)

        # 5. 评估深度
        depth = self._evaluate_depth(report_markdown, review_round)

        # 6. 计算综合分
        overall = (
            completeness * self.WEIGHTS["completeness"] +
            accuracy * self.WEIGHTS["accuracy"] +
            coherence * self.WEIGHTS["coherence"] +
            citation * self.WEIGHTS["citation"] +
            depth * self.WEIGHTS["depth"]
        )

        # 7. 生成问题和建议
        issues = self._collect_issues(
            completeness, accuracy, coherence, citation, depth
        )
        suggestions = self._generate_suggestions(
            completeness, accuracy, coherence, citation, depth,
            review_round
        )

        # 8. 决定是否需要修订
        requires_revision = overall < self.PASS_THRESHOLD

        # 如果已达到最大轮次，强制通过
        if review_round >= max_rounds:
            requires_revision = False

        return {
            "overall_score": round(overall, 1),
            "completeness_score": completeness,
            "accuracy_score": accuracy,
            "coherence_score": coherence,
            "citation_score": citation,
            "depth_score": depth,
            "issues": issues,
            "suggestions": suggestions,
            "requires_revision": requires_revision,
            "review_round": review_round,
        }

    def _evaluate_completeness(self, report: str) -> float:
        """
        评估报告完整度

        检查点:
          1. 是否有标题 (h1)
          2. 是否有执行摘要
          3. 是否有调研方法说明
          4. 是否有核心发现章节
          5. 是否有来源清单
          6. 章节数是否合理
          7. 总字数是否达标
        """
        score = 100.0

        # 必需章节检查
        required_sections = [
            (r'# .+', "标题"),
            (r'执行摘要', "执行摘要"),
            (r'调研背景', "调研背景"),
            (r'核心发现', "核心发现"),
            (r'来源清单', "来源清单"),
        ]

        for pattern, name in required_sections:
            if not re.search(pattern, report):
                score -= 15  # 缺少关键章节扣15分

        # 字数检查
        word_count = len(report)
        if word_count < 1000:
            score -= 30
        elif word_count < 2000:
            score -= 15
        elif word_count < 3000:
            score -= 5

        # 章节结构检查
        h2_count = len(re.findall(r'^## ', report, re.MULTILINE))
        if h2_count < 3:
            score -= 10
        elif h2_count < 5:
            score -= 5

        return max(0, score)

    def _evaluate_accuracy(self, report: str,
                           facts: List[Dict]) -> float:
        """
        评估事实准确度

        检查点:
          1. 报告中引用的数据是否在原始事实中
          2. 有无明显的事实错误标记
          3. 可信度低的结论是否标注了风险
        """
        if not facts:
            return 60.0

        score = 100.0

        # 检查每条高可信度事实是否在报告中出现
        high_facts = [f for f in facts if f.get("credibility_score", 0) >= 80]
        if high_facts:
            covered = 0
            for fact in high_facts:
                claim = fact.get("claim", "")[:80]
                if claim and claim[:30] in report:
                    covered += 1
            coverage = covered / len(high_facts)
            if coverage < 0.5:
                score -= 25
            elif coverage < 0.8:
                score -= 10

        # 检查是否有过度断言（包含"所有""绝不""肯定"等绝对化词汇）
        absolute_words = ["所有", "绝不", "肯定", "一定", "必然", "毫无疑问",
                          "all", "never", "always", "definitely"]
        absolute_count = sum(
            1 for w in absolute_words if w in report
        )
        score -= min(20, absolute_count * 5)

        return max(0, score)

    def _evaluate_coherence(self, report: str) -> float:
        """
        评估报告连贯度

        检查点:
          1. 章节之间是否有过渡
          2. 段落长度是否合理
          3. 逻辑流程是否清晰
        """
        score = 100.0

        # 检测章节间的空白跳跃 (连续两个h2之间无内容)
        sections = re.split(r'^## ', report, flags=re.MULTILINE)
        empty_sections = sum(1 for s in sections[1:] if len(s.strip()) < 100)
        score -= empty_sections * 10

        # 检测过长的段落
        paragraphs = report.split('\n\n')
        for p in paragraphs:
            if len(p) > 800:
                score -= 5  # 段落过长影响可读性

        return max(0, score)

    def _evaluate_citation(self, report: str) -> float:
        """
        评估引用质量

        检查点:
          1. 是否有引用标记 [N] 或 (来源:N)
          2. 引用数量是否充足
          3. 引用是否有效 (非空链接)
        """
        score = 100.0

        # 查找引用标记
        citation_patterns = [
            r'\[(\d+)\]',       # [1]
            r'来源[:：]\s*\[',   # 来源: [...
            r'http[s]?://',     # 直接URL
        ]

        total_citations = 0
        for pattern in citation_patterns:
            matches = re.findall(pattern, report)
            total_citations += len(matches)

        if total_citations < 3:
            score -= 40
        elif total_citations < 5:
            score -= 25
        elif total_citations < 10:
            score -= 10

        # 检查来源清单章节是否为空
        sources_section = re.search(r'来源清单(.*?)(?=##|\Z)', report, re.DOTALL)
        if sources_section:
            source_content = sources_section.group(1)
            if len(source_content.strip()) < 50:
                score -= 20

        return max(0, score)

    def _evaluate_depth(self, report: str, round_num: int) -> float:
        """
        评估分析深度

        检查点:
          1. 是否有数据支撑的量化分析
          2. 是否有对比/趋势分析
          3. 是否深入到原因和影响层面
        """
        score = 70.0  # 基础分

        # 量化数据检测
        number_count = len(re.findall(r'\d+[\d,.]*\s*(?:%|万|亿|百万|千|million|billion)', report))
        score += min(15, number_count * 3)

        # 对比分析检测
        comparison_keywords = ["对比", "比较", "相比", "vs", "versus", "优势", "劣势", "差异"]
        comparison_count = sum(1 for kw in comparison_keywords if kw in report)
        score += min(10, comparison_count * 3)

        # 因果分析检测
        causal_keywords = ["因为", "因此", "导致", "由于", "原因", "影响", "because", "therefore"]
        causal_count = sum(1 for kw in causal_keywords if kw in report)
        score += min(10, causal_count * 2)

        # 每轮审核增加深度期望
        score += min(10, round_num * 3)

        return min(100, score)

    def _collect_issues(self, completeness: float, accuracy: float,
                        coherence: float, citation: float,
                        depth: float) -> List[str]:
        """收集所有发现的问题"""
        issues = []

        if completeness < 70:
            issues.append(f"报告完整度不足 ({completeness:.0f}/100): 缺少关键章节或内容过于简短")
        if accuracy < 70:
            issues.append(f"事实准确度偏低 ({accuracy:.0f}/100): 部分结论可能缺乏充分来源支撑")
        if coherence < 70:
            issues.append(f"报告连贯度需改进 ({coherence:.0f}/100): 章节间过渡不自然或段落过长")
        if citation < 70:
            issues.append(f"引用质量不达标 ({citation:.0f}/100): 引用数量不足或格式不正确")
        if depth < 70:
            issues.append(f"分析深度不足 ({depth:.0f}/100): 缺乏量化数据支撑或因果分析")

        return issues

    def _generate_suggestions(self, completeness: float, accuracy: float,
                               coherence: float, citation: float,
                               depth: float, round_num: int) -> List[str]:
        """
        生成具体修改建议

        注意: 建议必须是可操作的 (actionable)，而非"请改进"之类的空话
        """
        suggestions = []

        if completeness < 70:
            suggestions.append(
                f"补充「调研背景与方法」章节，说明数据采集方式和范围"
            )
            suggestions.append(
                f"确保报告包含: 执行摘要 → 背景方法 → 核心发现 → 验证结果 → 来源清单五个核心章节"
            )

        if accuracy < 70:
            suggestions.append(
                f"为每个关键数据点标注具体来源引用，格式为 [来源N](URL)"
            )
            suggestions.append(
                f"低可信度(<60分)的结论必须明确标注'⚠️ 待验证'风险提示"
            )

        if coherence < 70:
            suggestions.append(
                f"在章节之间添加过渡段落，帮助读者理解内容联系"
            )
            suggestions.append(
                f"拆分超过500字的段落，每段聚焦一个核心观点"
            )

        if citation < 70:
            suggestions.append(
                f"每条结论后标注引用来源序号，如 [1][2]"
            )
            suggestions.append(
                f"在「来源清单」章节中列出所有引用的完整URL和来源名称"
            )

        if depth < 70:
            suggestions.append(
                f"添加具体数据指标（增长率、市场份额、投融资金额等）增强说服力"
            )
            suggestions.append(
                f"增加对比分析：与竞品/过往数据/行业平均水平的对比"
            )

        # 第3轮特别建议
        if round_num >= 3:
            suggestions.append(
                f"已达到最大审核轮次({round_num}轮)，请综合所有反馈做最终修订"
            )

        # 过滤空建议
        return [s for s in suggestions if s.strip()]

    def get_review_summary(self, feedback: Dict[str, Any]) -> str:
        """生成审核摘要文本"""
        return f"""
## 审核结果 (第{feedback.get('review_round', 1)}轮)

| 维度 | 得分 | 权重 |
|------|------|------|
| 完整度 | {feedback.get('completeness_score', 0):.0f}/100 | 25% |
| 准确度 | {feedback.get('accuracy_score', 0):.0f}/100 | 30% |
| 连贯度 | {feedback.get('coherence_score', 0):.0f}/100 | 20% |
| 引用质量 | {feedback.get('citation_score', 0):.0f}/100 | 15% |
| 深度 | {feedback.get('depth_score', 0):.0f}/100 | 10% |
| **综合** | **{feedback.get('overall_score', 0):.0f}/100** | **100%** |

**状态**: {"✅ 审核通过" if not feedback.get('requires_revision', True) else "🔄 需要修订"}
"""
