"""
企业级多Agent智能深度调研系统 - WebSocket 实时进度推送
Enterprise Multi-Agent Intelligent Deep Research System - WebSocket Real-time Progress

本模块实现基于 WebSocket 的实时任务进度推送系统。

架构设计：
- ConnectionManager 单例模式：管理所有 WebSocket 连接的生命周期
- 按 task_id 分组广播：每个任务有独立的连接池，状态更新只推送给订阅者
- 消息类型化：使用 type 字段区分不同种类的推送消息
- 自动清理：连接断开自动移除，任务完成后批量清理

消息类型定义：
- task_status: 任务整体状态变更（pending → running → completed/failed）
- agent_status: 单个 Agent 状态变更（Planner/Researcher/Analyst/Writer/Reviewer）
- research_update: 检索进度更新（已获取来源数、当前关键词等）
- trace_update: 追踪事件更新（LLM 调用、工具调用、决策记录）
- task_complete: 任务完成通知（含最终报告摘要）
- task_error: 任务错误通知（含错误详情）

设计亮点：
- asyncio.Lock 保护连接池并发安全
- 发送失败自动清理死连接，不影响其他连接
- 支持优雅关闭（disconnect_all）
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Set
from datetime import datetime

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

logger = logging.getLogger(__name__)


# ============================================================================
# 连接管理器（单例模式）
# ============================================================================


class ConnectionManager:
    """
    WebSocket 连接管理器。

    职责：
    - 管理按 task_id 分组的 WebSocket 连接池
    - 提供 connect/disconnect/broadcast/send_progress 接口
    - 确保并发安全（asyncio.Lock）
    - 自动清理断开的连接

    使用方式：
        manager = ConnectionManager()

        # 路由中接受连接
        @app.websocket("/ws/tasks/{task_id}")
        async def ws_endpoint(websocket: WebSocket, task_id: int):
            await manager.connect(websocket, task_id)
            try:
                while True:
                    data = await websocket.receive_text()
            except WebSocketDisconnect:
                await manager.disconnect(websocket, task_id)

        # Agent 执行过程中推送进度
        await manager.send_progress(task_id, "agent_status", {
            "agent": "Researcher",
            "status": "searching",
            "message": "正在检索关键词: 量子计算",
        })
    """

    # 全局单例
    _instance: Optional["ConnectionManager"] = None
    _instance_lock: asyncio.Lock = asyncio.Lock()

    def __init__(self) -> None:
        """
        初始化连接管理器。

        数据结构：
        - _connections: {task_id: {WebSocket, WebSocket, ...}}
          每个任务维护一个 WebSocket 集合，支持一个任务被多个客户端同时订阅。
        - _lock: 异步锁，保护 _connections 的并发读写。
        """
        # task_id (int) → Set[WebSocket]
        self._connections: Dict[int, Set[WebSocket]] = {}
        # 记录每个连接对应的 task_id，便于 disconnect 时快速查找
        self._conn_task_map: Dict[WebSocket, int] = {}
        # 并发安全锁
        self._lock: asyncio.Lock = asyncio.Lock()

        logger.info("[ConnectionManager] WebSocket 连接管理器已初始化")

    @classmethod
    async def get_instance(cls) -> "ConnectionManager":
        """
        获取 ConnectionManager 单例（异步安全）。

        Returns:
            ConnectionManager: 全局唯一实例
        """
        if cls._instance is None:
            async with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def get_instance_sync(cls) -> "ConnectionManager":
        """
        获取 ConnectionManager 单例（同步版本，仅在单线程安全场景使用）。

        Returns:
            ConnectionManager: 全局唯一实例
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # 连接生命周期管理
    # ------------------------------------------------------------------

    async def connect(self, websocket: WebSocket, task_id: int) -> None:
        """
        接受 WebSocket 连接并注册到指定任务的连接池。

        调用时机：WebSocket 路由处理函数中，在 accept() 之后立即调用。

        参数：
        - websocket: FastAPI WebSocket 实例
        - task_id: 要订阅的任务 ID

        注意：
        - 调用此方法前必须先调用 await websocket.accept()
        - 如果 task_id 对应的任务不存在，连接仍会被接受，
          但后续推送会被静默忽略（由 broadcast 方法处理）。
        """
        await websocket.accept()

        async with self._lock:
            if task_id not in self._connections:
                self._connections[task_id] = set()
            self._connections[task_id].add(websocket)
            self._conn_task_map[websocket] = task_id

        logger.info(
            "[ConnectionManager] WebSocket 连接已建立: task_id=%d, "
            "当前连接数=%d, 总连接数=%d",
            task_id,
            len(self._connections.get(task_id, set())),
            len(self._conn_task_map),
        )

        # 发送连接确认消息
        await self._send_json(websocket, {
            "type": "connected",
            "task_id": task_id,
            "timestamp": datetime.utcnow().isoformat(),
            "message": f"已成功连接到任务 {task_id} 的实时进度推送",
        })

    async def disconnect(self, websocket: WebSocket, task_id: int) -> None:
        """
        从连接池中移除 WebSocket 连接。

        调用时机：WebSocketDisconnect 异常捕获后，或主动关闭连接时。

        参数：
        - websocket: 要移除的 WebSocket 实例
        - task_id: 连接所属的任务 ID

        注意：
        - 如果 task_id 的连接池为空，自动清理空集合。
        - 该方法幂等：重复调用不会有副作用。
        """
        async with self._lock:
            if task_id in self._connections:
                self._connections[task_id].discard(websocket)
                # 清理空集合
                if not self._connections[task_id]:
                    del self._connections[task_id]

            self._conn_task_map.pop(websocket, None)

        logger.info(
            "[ConnectionManager] WebSocket 连接已断开: task_id=%d, "
            "剩余连接数=%d",
            task_id,
            len(self._connections.get(task_id, set())),
        )

    # ------------------------------------------------------------------
    # 消息广播
    # ------------------------------------------------------------------

    async def broadcast(self, task_id: int, message: Dict[str, Any]) -> int:
        """
        向订阅了指定任务的所有 WebSocket 连接广播消息。

        参数：
        - task_id: 目标任务 ID
        - message: 要发送的消息字典（会自动序列化为 JSON）

        Returns:
            int: 成功发送的连接数

        注意：
        - 发送失败（如连接已断开但未清理）会自动移除死连接。
        - 如果 task_id 没有订阅者，返回 0。
        """
        async with self._lock:
            connections = set(self._connections.get(task_id, set()))

        if not connections:
            return 0

        sent_count = 0
        dead_connections: List[WebSocket] = []

        for websocket in connections:
            try:
                if websocket.client_state == WebSocketState.CONNECTED:
                    await self._send_json(websocket, message)
                    sent_count += 1
                else:
                    dead_connections.append(websocket)
            except Exception as e:
                logger.warning(
                    "[ConnectionManager] 消息发送失败: task_id=%d, error=%s",
                    task_id, e,
                )
                dead_connections.append(websocket)

        # 清理死连接
        if dead_connections:
            async with self._lock:
                if task_id in self._connections:
                    for dead in dead_connections:
                        self._connections[task_id].discard(dead)
                        self._conn_task_map.pop(dead, None)
                    if not self._connections[task_id]:
                        del self._connections[task_id]

        return sent_count

    async def send_progress(
        self,
        task_id: int,
        msg_type: str,
        data: Dict[str, Any],
    ) -> int:
        """
        发送类型化的进度消息。

        这是推荐的推送方式，自动添加 type 字段和时间戳。

        参数：
        - task_id: 目标任务 ID
        - msg_type: 消息类型，必须是以下之一：
          - "task_status": 任务状态变更
          - "agent_status": Agent 状态变更
          - "research_update": 检索进度更新
          - "trace_update": 追踪事件更新
          - "task_complete": 任务完成通知
          - "task_error": 任务错误通知
        - data: 与消息类型对应的数据载荷

        Returns:
            int: 成功发送的连接数

        示例：
            await manager.send_progress(task_id, "agent_status", {
                "agent": "Researcher-1",
                "status": "searching",
                "current_keyword": "量子计算",
                "sources_found": 5,
            })
        """
        message: Dict[str, Any] = {
            "type": msg_type,
            "task_id": task_id,
            "timestamp": datetime.utcnow().isoformat(),
            "data": data,
        }

        return await self.broadcast(task_id, message)

    # ------------------------------------------------------------------
    # 批量操作
    # ------------------------------------------------------------------

    async def disconnect_all(self, task_id: Optional[int] = None) -> int:
        """
        批量断开连接。

        参数：
        - task_id: 如果指定，只断开该任务的所有连接；否则断开所有连接。

        Returns:
            int: 断开的连接数
        """
        closed_count = 0

        async with self._lock:
            if task_id is not None:
                connections = set(self._connections.pop(task_id, set()))
            else:
                connections = set()
                for conn_set in self._connections.values():
                    connections.update(conn_set)
                self._connections.clear()
                self._conn_task_map.clear()

        for websocket in connections:
            try:
                if websocket.client_state == WebSocketState.CONNECTED:
                    await websocket.close(code=1000, reason="服务端主动关闭连接")
                closed_count += 1
            except Exception as e:
                logger.debug("[ConnectionManager] 关闭连接时出错: %s", e)

        logger.info(
            "[ConnectionManager] 批量断开连接完成: task_id=%s, 关闭数=%d",
            task_id or "全部", closed_count,
        )
        return closed_count

    async def get_connection_count(self, task_id: Optional[int] = None) -> int:
        """
        获取当前活跃连接数。

        参数：
        - task_id: 如果指定，只统计该任务的连接数；否则统计所有连接。

        Returns:
            int: 活跃连接数
        """
        async with self._lock:
            if task_id is not None:
                return len(self._connections.get(task_id, set()))
            return len(self._conn_task_map)

    async def get_active_task_ids(self) -> List[int]:
        """
        获取所有有活跃连接的任务 ID 列表。

        Returns:
            List[int]: 任务 ID 列表
        """
        async with self._lock:
            return list(self._connections.keys())

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    @staticmethod
    async def _send_json(websocket: WebSocket, message: Dict[str, Any]) -> None:
        """
        向单个 WebSocket 发送 JSON 消息。

        参数：
        - websocket: 目标 WebSocket 实例
        - message: 要发送的消息字典

        异常：
        - 发送失败时抛出原始异常（由调用方处理重试/清理逻辑）
        """
        # 序列化时处理 datetime 等特殊类型
        json_str = json.dumps(message, ensure_ascii=False, default=str)
        await websocket.send_text(json_str)


# ============================================================================
# 全局单例暴露
# ============================================================================

# 全局 WebSocket 连接管理器单例
# 所有模块通过此实例进行 WebSocket 推送
ws_manager: ConnectionManager = ConnectionManager.get_instance_sync()
