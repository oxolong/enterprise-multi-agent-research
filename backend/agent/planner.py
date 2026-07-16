"""
企业级多Agent智能深度调研系统 - Planner Agent 任务规划器
Enterprise Multi-Agent Intelligent Deep Research System - Planner

功能:
  1. 解析调研主题，识别关键调研维度
  2. 将复杂主题拆解为3-7个可独立检索的子任务DAG
  3. 为每个子任务生成检索关键词、检索方向、推荐工具
  4. 输出结构化执行计划

设计思路:
  - Plan-and-Execute模式: 先制定完整计划，再分步执行
  - 子任务粒度: 每个子任务应能在5分钟内独立完成检索
  - 关键词生成: 基于主题实体识别+同义词扩展
  - 扩展预留: 支持接入LLM做智能拆解，当前为规则+模板混合

面试要点:
  "Plan-and-Execute保证任务可追溯，每个子任务独立执行、独立Checkpoint"
"""

import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ResearchDimension:
    """调研维度定义"""
    name: str                        # 维度名称
    description: str                 # 维度描述
    keywords: List[str]              # 检索关键词
    search_direction: str            # 检索方向
    priority: int = 1                # 优先级 1-5
    estimated_sources: int = 5       # 预计来源数


class PlannerAgent:
    """
    Planner Agent - 调研任务规划器

    职责:
      接收调研主题 → 分析维度 → 生成子任务DAG → 输出执行计划

    规划策略 (3级深度):
      Level 1 (快速概览): 1-2个子任务，宏观层面
      Level 3 (标准深度): 3-5个子任务，覆盖市场/竞争/政策/技术
      Level 5 (深度研究): 5-7个子任务，全面覆盖+细分领域
    """

    # 预定义调研维度模板 (行业调研标准框架)
    DIMENSION_TEMPLATES = {
        "market": ResearchDimension(
            name="市场格局与规模",
            description="分析目标市场的总体规模、增长趋势、细分结构",
            keywords=["市场规模", "增长率", "市场份额", "行业报告", "market size"],
            search_direction="搜索行业报告、市场数据、增长预测",
            priority=1
        ),
        "competitor": ResearchDimension(
            name="竞争格局分析",
            description="识别主要竞争者、市场份额分布、竞争策略对比",
            keywords=["竞争格局", "主要企业", "市场份额", "竞争优势", "competitor analysis"],
            search_direction="搜索企业信息、竞争报告、SWOT分析",
            priority=1
        ),
        "policy": ResearchDimension(
            name="政策法规环境",
            description="梳理相关法律法规、政策趋势、监管要求",
            keywords=["政策法规", "监管", "行业标准", "合规要求", "regulations"],
            search_direction="搜索政府网站、法规文件、政策解读",
            priority=2
        ),
        "technology": ResearchDimension(
            name="技术发展趋势",
            description="分析核心技术方向、创新热点、技术成熟度",
            keywords=["技术发展", "创新", "研发方向", "专利", "technology trends"],
            search_direction="搜索技术报告、专利数据库、学术论文",
            priority=2
        ),
        "finance": ResearchDimension(
            name="财务与投资分析",
            description="分析行业融资情况、投资趋势、盈利能力",
            keywords=["融资", "投资", "营收", "利润", "估值", "funding"],
            search_direction="搜索财经数据、投资报告、上市公司财报",
            priority=3
        ),
        "user": ResearchDimension(
            name="用户需求洞察",
            description="分析目标用户画像、需求变化、满意度与痛点",
            keywords=["用户需求", "消费者行为", "满意度", "痛点", "user insights"],
            search_direction="搜索用户调研报告、评论分析、社交媒体舆情",
            priority=3
        ),
        "risk": ResearchDimension(
            name="风险与挑战评估",
            description="识别主要风险因素、应对策略、行业不确定性",
            keywords=["风险", "挑战", "不确定性", "SWOT", "risk assessment"],
            search_direction="搜索风险分析报告、行业预警、专家观点",
            priority=4
        ),
    }

    def __init__(self, model_name: str = "deepseek-chat"):
        """
        初始化 Planner Agent

        Args:
            model_name: 使用的LLM模型 (Planner使用轻量模型以降低成本)
        """
        self.model_name = model_name

    async def plan(self, topic: str, depth: int = 3,
                   directions: List[str] = None,
                   custom_instructions: str = "") -> Dict[str, Any]:
        """
        生成调研执行计划

        Args:
            topic: 调研主题
            depth: 调研深度 1-5
            directions: 用户选择的调研方向列表 (如 ["market", "competitor"])
            custom_instructions: 用户自定义指令

        Returns:
            {
                "subtasks": List[SubTask字典],
                "execution_plan": str,
                "dimensions_covered": List[str],
                "estimated_time_minutes": int,
                "estimated_sources": int,
            }
        """
        # 1. 确定调研维度
        if directions is None:
            # 根据深度自动选择维度
            directions = self._select_dimensions_by_depth(depth)

        # 2. 生成子任务
        subtasks = []
        for i, dim_key in enumerate(directions):
            dim = self.DIMENSION_TEMPLATES.get(dim_key)
            if dim is None:
                continue

            subtask = {
                "id": str(uuid.uuid4())[:8],
                "title": dim.name,
                "description": self._build_subtask_description(topic, dim),
                "keywords": self._expand_keywords(topic, dim.keywords, depth),
                "search_direction": dim.search_direction,
                "tool_types": self._select_tools(dim_key),
                "assigned_agent": "researcher",
                "priority": dim.priority,
                "status": "pending",
            }
            subtasks.append(subtask)

        # 3. 按优先级排序
        subtasks.sort(key=lambda s: s["priority"])

        # 4. 生成执行计划文本
        execution_plan = self._build_execution_plan(topic, subtasks, depth)

        return {
            "subtasks": subtasks,
            "execution_plan": execution_plan,
            "dimensions_covered": directions,
            "estimated_time_minutes": len(subtasks) * 3,
            "estimated_sources": len(subtasks) * 5,
        }

    def _select_dimensions_by_depth(self, depth: int) -> List[str]:
        """根据深度自动选择调研维度"""
        if depth <= 1:
            return ["market"]
        elif depth <= 2:
            return ["market", "competitor"]
        elif depth <= 3:
            return ["market", "competitor", "policy", "technology"]
        elif depth <= 4:
            return ["market", "competitor", "policy", "technology", "finance", "user"]
        else:
            return ["market", "competitor", "policy", "technology", "finance", "user", "risk"]

    def _build_subtask_description(self, topic: str, dim: ResearchDimension) -> str:
        """构建子任务详细描述"""
        return f"针对「{topic}」进行{dim.name}调研。{dim.description}。检索方向: {dim.search_direction}"

    def _expand_keywords(self, topic: str, base_keywords: List[str], depth: int) -> List[str]:
        """
        扩展检索关键词

        策略:
          1. 基础关键词 (模板预设)
          2. 主题相关关键词 (从topic提取关键实体)
          3. 扩展倍数 = depth (深度越高，关键词越多)
        """
        keywords = list(base_keywords)

        # 简单地从主题中提取关键短语作为额外关键词
        topic_words = topic.replace("、", " ").replace("，", " ").split()
        for word in topic_words[:5]:  # 取前5个词
            if len(word) >= 2 and word not in keywords:
                keywords.append(word)

        # 根据深度扩展
        if depth >= 4:
            # 添加英文对应词、同义词变体
            extra = [f"{k} 2024" for k in base_keywords[:2]]
            extra += [f"{k} 2025" for k in base_keywords[:2]]
            keywords.extend(extra)

        return keywords[:15]  # 最多15个关键词

    def _select_tools(self, dimension_key: str) -> List[str]:
        """根据调研维度选择合适工具"""
        tool_map = {
            "market": ["web_search", "knowledge_base_query"],
            "competitor": ["web_search"],
            "policy": ["web_search", "document_parse"],
            "technology": ["web_search", "knowledge_base_query"],
            "finance": ["web_search"],
            "user": ["web_search"],
            "risk": ["web_search", "document_parse"],
        }
        return tool_map.get(dimension_key, ["web_search"])

    def _build_execution_plan(self, topic: str, subtasks: List[Dict],
                               depth: int) -> str:
        """生成人类可读的执行计划"""
        depth_labels = {1: "快速概览", 3: "标准深度", 5: "深度研究"}
        label = depth_labels.get(depth, f"深度{depth}")

        plan = f"""## 调研执行计划

**主题**: {topic}
**深度**: {label}
**子任务数**: {len(subtasks)}
**预计耗时**: {len(subtasks) * 3} 分钟
**预计来源数**: {len(subtasks) * 5} 个

---

### 执行流程

```
Planner (规划) → Researcher ×3 (并行检索) → Analyst (交叉验证) → Writer (报告撰写) → Reviewer (质量审核)
```

### 子任务列表

"""
        for i, st in enumerate(subtasks):
            plan += f"""#### 子任务 {i+1}: {st['title']}
- **描述**: {st['description']}
- **关键词**: {', '.join(st['keywords'][:5])}
- **工具**: {', '.join(st['tool_types'])}
- **优先级**: {'🔴 高' if st['priority'] <= 2 else '🟡 中' if st['priority'] <= 3 else '🟢 低'}

"""
        return plan
