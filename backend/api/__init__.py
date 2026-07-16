"""
企业级多Agent智能深度调研系统 - API 层
Enterprise Multi-Agent Intelligent Deep Research System - API Layer

本模块包含所有 FastAPI 路由定义、WebSocket 实时通信、以及应用入口点。

模块结构：
- main.py: FastAPI 应用工厂，CORS、中间件、生命周期管理、路由注册
- routes_tasks.py: 调研任务 CRUD API（创建、查询、删除、恢复）
- routes_reports.py: 调研报告 API（Markdown 获取、PDF 导出、引用查询）
- routes_trace.py: 全链路追踪查询 API（TraceTree、事件明细）
- routes_stats.py: 统计与成本分析 API（成本报表、系统指标）
- websocket.py: WebSocket 实时进度推送（任务状态、Agent 状态、进度更新）

设计原则：
- 所有路由均使用异步处理（async/await）
- 数据库会话通过 FastAPI Depends(get_db) 注入
- 请求/响应使用 Pydantic v2 模型校验
- 错误处理统一使用 HTTPException，返回结构化错误信息
- WebSocket 连接管理器支持按任务广播
"""
