# Agent.md — AI Coding Agent 操作手册

> 本文档写给 AI Coding Agent（Claude Code / Cursor / Copilot 等），用于快速理解项目结构、技术约定、修改入口和注意事项。

---

## 项目概述

**企业级多Agent智能深度调研系统** 是一个基于 LangGraph + MCP 协议的生产级多Agent协作系统。输入调研主题 → 5角色Agent自动协作 → 输出标准化可信调研报告（含引用溯源+可信度评分）。

## 技术栈硬约束

| 层级 | 技术 | 不可替换 |
|------|------|---------|
| Agent编排 | LangGraph 0.2+ StateGraph | ✅ 不可换 |
| 工具协议 | MCP (Model Context Protocol) | ✅ 不可换 |
| 后端 | Python 3.10+ + FastAPI 异步 | ✅ 不可换 |
| 向量库 | Milvus Lite (pymilvus) | 可换 Milvus 集群版 |
| Embedding | BGE-M3 (sentence-transformers) | 可换 |
| 前端 | Vue3 + Element Plus + Vite | ✅ 不可换 |
| 数据库 | SQLite (aiosqlite + SQLAlchemy async) | 可换 PostgreSQL |
| 大模型 | DeepSeek-V3 + GPT-4o Mini | 可扩展 |
| 部署 | Docker Compose | ✅ |

## 目录结构速查

```
企业级多Agent智能深度调研系统/
├── backend/
│   ├── agent/          ← 【核心】5角色Agent + LangGraph状态机
│   │   ├── state.py        — ResearchState TypedDict + 所有dataclass
│   │   ├── graph.py        — StateGraph 构建+节点工厂+条件路由
│   │   ├── planner.py      — PlannerAgent (任务拆解)
│   │   ├── researcher.py   — ResearcherAgent (MCP工具检索)
│   │   ├── analyst.py      — AnalystAgent (交叉验证+可信度)
│   │   ├── writer.py       — WriterAgent (Markdown报告)
│   │   └── reviewer.py     — ReviewerAgent (5维度审核)
│   ├── mcp_server/     ← MCP标准化工具服务
│   │   ├── base.py         — MCPToolSchema/MCPToolResult/MCPBaseTool/MCPToolRegistry
│   │   ├── search_tool.py  — WebSearchTool (DuckDuckGo)
│   │   ├── document_tool.py— DocumentParseTool (PyMuPDF)
│   │   └── knowledge_tool.py— KnowledgeBaseQueryTool (Milvus)
│   ├── rag/            ← RAG管线
│   │   ├── vector_store.py — MilvusVectorStore
│   │   ├── embedding.py    — EmbeddingService (BGE-M3)
│   │   ├── ingest.py       — DocumentIngestionPipeline
│   │   └── retriever.py    — HybridRetriever
│   ├── trace/          ← 全链路Trace
│   │   ├── models.py       — TraceEntry/TraceTree
│   │   └── tracer.py       — TraceRecorder/GlobalTracer
│   ├── api/            ← FastAPI接口
│   │   ├── main.py         — app创建+lifespan+CORS+路由注册
│   │   ├── routes_tasks.py — 任务CRUD + 后台执行
│   │   ├── routes_reports.py— 报告获取+PDF生成
│   │   ├── routes_trace.py — Trace查询
│   │   ├── routes_stats.py — 成本统计+系统指标
│   │   └── websocket.py    — ConnectionManager
│   ├── config/settings.py ← .env配置加载
│   ├── db/             ← SQLite数据库
│   │   ├── database.py     — 异步引擎+session工厂
│   │   ├── models.py       — 10表ORM (Task/Checkpoint/TraceLog/...)
│   │   └── migrations.py   — 建表+种子数据
│   ├── utils/          ← 工具库
│   │   ├── model_router.py — 任务复杂度评估+模型路由
│   │   ├── cost_tracker.py — Token成本追踪
│   │   ├── retry.py        — 指数退避重试
│   │   ├── credibility.py  — PageRank变体可信度评分
│   │   └── cache.py        — 查询缓存(LRU+SQLite)
│   └── main.py         ← 启动入口
├── frontend/           ← Vue3前端
│   └── src/
│       ├── views/          — 5个页面 (HomePage/TaskDashboard/TaskDetail/ReportPage/CostMonitor)
│       ├── components/     — 5个组件 (TaskForm/StateGraph/TaskProgress/TraceTree/SourceCitation)
│       ├── stores/         — Pinia (task.js + websocket.js)
│       ├── api/index.js    — Axios封装
│       └── router/index.js — Vue Router
├── tests/              ← 测试
│   ├── test_agents.py      — Agent单元测试
│   └── test_integration.py — 集成测试
├── docker-compose.yml
├── .env.template
└── README.md
```

## 核心数据流

```
POST /api/tasks (topic, depth, documents)
  → routes_tasks.py 创建DB记录
  → asyncio.create_task() 后台启动LangGraph
  → graph.ainvoke(initial_state, config={thread_id=task_id})
  
LangGraph 状态流转:
  plan_node → Send API fanout → researcher_node ×3 (并行)
  → aggregate_node → analyst_node → writer_node
  → reviewer_node
  → [writer_node (if review fails & round<3)] 
  → [finalize_node (if review passes)]

每个节点完成 → SqliteSaver 自动 Checkpoint
每个步骤 → TraceRecorder 写入 trace_logs 表
每步进度 → WebSocket push 到前端
```

## 关键类与接口

### LangGraph State (agent/state.py)

```python
class ResearchState(TypedDict, total=False):
    task_id: str          # UUID
    topic: str            # 调研主题
    depth: int            # 1-5
    status: str           # TaskStatus枚举
    subtasks: List[Dict]  # Planner生成的子任务
    research_results: Dict[str, List[Dict]]  # subtask_id → ResearchItem列表
    all_sources: List[Dict]       # 所有来源
    analyzed_facts: List[Dict]    # VerifiedFact列表
    credibility_score: float      # 0-100
    conflicts: List[Dict]         # 矛盾信息
    draft_report: str             # Markdown报告
    final_report: str
    citations: List[Dict]
    review_feedback: List[Dict]   # 审核历史
    review_round: int
    review_passed: bool
    trace_id: str
    token_usage: Dict
    node_history: List[str]       # 已执行节点(自动合并)
    error_info: Optional[Dict]
```

### MCP工具接口 (mcp_server/base.py)

```python
class MCPBaseTool(ABC):
    tool_name: str
    tool_description: str
    tool_schema: MCPToolSchema
    
    async def validate_params(params: dict) -> bool
    @abstractmethod
    async def execute(params: dict, trace_id: str) -> MCPToolResult
    async def call_with_retry(params, trace_id, max_retries=3) -> MCPToolResult

class MCPToolRegistry:
    registry: Dict[str, MCPBaseTool]
    def register(tool) / def get_tool(name) / def list_tools()
    async def execute_tool(name, params, trace_id) -> MCPToolResult

mcp_registry = MCPToolRegistry()  # 全局单例
```

### 模型路由 (utils/model_router.py)

```python
class TaskComplexity(enum.Enum): LOW, MEDIUM, HIGH

def evaluate_complexity(input_text, task_type, context, output_length, domain) -> ComplexityEvaluation
# 6因子加权: input_length(10%) + task_type(30%) + reasoning_depth(30%) 
#            + domain_specificity(10%) + multi_step(10%) + creativity(10%)
# 阈值0.5: < 0.5 → DeepSeek-V3, >= 0.5 → GPT-4o Mini

def route_model(complexity: TaskComplexity, call_type: str) -> str
```

### 可信度评分 (utils/credibility.py)

```python
class SourceCategory(enum.Enum): 
    OFFICIAL_REPORT, AUTHORITATIVE_MEDIA, NORMAL_WEB, USER_UPLOAD, UNKNOWN

class Fact: claim, sources, context
class VerifiedFact: claim, supporting_sources, contradicting_sources, 
                    credibility_score, confidence_level

def classify_source(url: str) -> SourceCategory  # 域名模式匹配
def calculate_credibility(source_type, cross_references, content_quality) -> float
# 公式: category_base*0.5 + min(cross_refs*10,30)*0.3 + quality*0.2

def cross_validate(facts: List[Fact]) -> List[VerifiedFact]
# 同一观点 >=2来源佐证 → 可信
```

## 数据库表（10张）

| 表名 | 用途 | 关键字段 |
|------|------|---------|
| tasks | 任务主表 | id, topic, status, progress, credibility_score, trace_id |
| checkpoints | LangGraph断点 | thread_id, checkpoint_ns, checkpoint_id, checkpoint(BLOB) |
| trace_logs | 全链路Trace | trace_id, agent_name, span_type, input/output/tokens/cost |
| sub_tasks | 子任务 | task_id, description, search_queries(JSON), status |
| research_materials | 检索素材 | task_id, content, source_url, source_credibility |
| reports | 报告 | task_id, markdown_content, pdf_path, version |
| token_usage | Token消耗 | task_id, model_name, input/output_tokens, cost |
| source_credibility | 来源可信度 | domain, credibility_score, category |
| documents | 上传文档 | filename, file_path, file_type, chunk_count |
| cache_entries | 查询缓存 | query_hash, result_json, expires_at |

## 修改指南

### 添加新Agent角色
1. `agent/state.py` — 添加新角色到 `AgentRole` 枚举
2. `agent/new_agent.py` — 实现新Agent类
3. `agent/graph.py` — 添加节点工厂函数 + 插入到StateGraph
4. `frontend/src/components/StateGraph.vue` — 更新流程节点

### 添加新MCP工具
1. `mcp_server/new_tool.py` — 继承 `MCPBaseTool`，实现 `execute()`
2. `mcp_server/base.py` — 在 `mcp_registry` 中注册
3. `agent/researcher.py` — 在 `_select_tools()` 中添加工具类型

### 添加新API端点
1. `api/routes_xxx.py` — 创建新路由文件
2. `api/main.py` — 在 `register_routers()` 中 include_router

### 前端添加新页面
1. `views/NewPage.vue` — 创建页面组件
2. `router/index.js` — 添加路由
3. `App.vue` — 添加侧边栏菜单项

## 环境变量必填项

```bash
# .env 中必须配置的:
DEEPSEEK_API_KEY=sk-xxx    # 必填
OPENAI_API_KEY=sk-xxx      # 可选 (不填则全部使用DeepSeek)
```

## 常用命令

```bash
# 后端开发启动
cd backend && python main.py

# 只启动后端 (跳过前端)
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload

# Docker完整启动
docker compose up -d --build

# 运行测试
cd tests
pytest test_agents.py -v         # Agent单元测试
pytest test_integration.py -v    # 集成测试

# 查看数据库
sqlite3 data/research_system.db ".tables"
sqlite3 data/research_system.db "SELECT * FROM tasks;"

# API测试
curl -X POST http://localhost:8000/api/tasks \
  -F "topic=中国新能源汽车市场分析" -F "depth=3"
```

## 注意事项

1. **LangGraph Checkpoint**: 使用 `thread_id=task_id` 配置项，中断后同ID调用自动恢复
2. **asyncio并发**: 所有Agent节点都是async函数，3个Researcher通过Send API并行
3. **WebSocket生命周期**: 前端连接在TaskDetail页面挂载时建立，离开时断开
4. **SQLite单写**: pool_size=1，避免并发写入锁冲突
5. **MCP工具重试**: 基类自动指数退避(1s→2s→4s)，最多3次
6. **报告PDF生成**: 优先WeasyPrint，不可用时降级为HTML，再降级为原始Markdown
7. **前端代理**: 开发模式下Vite代理 /api → localhost:8000, /ws → localhost:8000
