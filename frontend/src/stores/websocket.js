/**
 * 企业级多Agent智能深度调研系统 - WebSocket 连接管理 (Pinia)
 * Enterprise Multi-Agent Intelligent Deep Research System
 */
import { defineStore } from 'pinia'
import { ref } from 'vue'

export const useWebSocketStore = defineStore('websocket', () => {
  // ==================== 状态 ====================
  const socket = ref(null)
  const connected = ref(false)
  const currentTaskId = ref(null)
  const taskProgress = ref({})
  const agentStatuses = ref([])
  const reconnectAttempts = ref(0)
  const maxReconnectAttempts = 5

  // ==================== 操作 ====================

  /** 连接 WebSocket */
  function connect(taskId) {
    if (socket.value && connected.value) {
      disconnect()
    }

    currentTaskId.value = taskId
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${protocol}//${window.location.host}/ws/tasks/${taskId}`

    socket.value = new WebSocket(wsUrl)

    socket.value.onopen = () => {
      connected.value = true
      reconnectAttempts.value = 0
      console.log(`[WebSocket] 已连接: ${taskId}`)
    }

    socket.value.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        handleMessage(data)
      } catch (e) {
        console.error('[WebSocket] 消息解析失败:', e)
      }
    }

    socket.value.onclose = (event) => {
      connected.value = false
      console.log(`[WebSocket] 断开: code=${event.code}`)

      // 自动重连 (指数退避)
      if (reconnectAttempts.value < maxReconnectAttempts && currentTaskId.value) {
        const delay = Math.min(1000 * Math.pow(2, reconnectAttempts.value), 30000)
        reconnectAttempts.value++
        console.log(`[WebSocket] ${delay}ms 后重连 (${reconnectAttempts.value}/${maxReconnectAttempts})`)
        setTimeout(() => {
          if (currentTaskId.value) {
            connect(currentTaskId.value)
          }
        }, delay)
      }
    }

    socket.value.onerror = (error) => {
      console.error('[WebSocket] 错误:', error)
    }
  }

  /** 处理消息 */
  function handleMessage(data) {
    const { type, payload } = data

    switch (type) {
      case 'task_status':
        taskProgress.value = {
          ...taskProgress.value,
          status: payload.status,
          progress: payload.progress,
          message: payload.message
        }
        break

      case 'agent_status':
        // 更新 Agent 状态列表
        const idx = agentStatuses.value.findIndex(a => a.name === payload.agent_name)
        if (idx >= 0) {
          agentStatuses.value[idx] = { ...agentStatuses.value[idx], ...payload }
        } else {
          agentStatuses.value.push(payload)
        }
        break

      case 'research_update':
        taskProgress.value.materials_collected = payload.count
        break

      case 'trace_update':
        // Trace 实时更新
        break

      case 'task_complete':
        taskProgress.value = {
          ...taskProgress.value,
          status: 'completed',
          progress: 100,
          credibility_score: payload.credibility_score,
          total_cost: payload.total_cost,
          total_time: payload.total_time
        }
        break

      case 'task_error':
        taskProgress.value = {
          ...taskProgress.value,
          status: 'failed',
          error: payload.error
        }
        break

      default:
        console.log('[WebSocket] 未知消息类型:', type)
    }
  }

  /** 断开连接 */
  function disconnect() {
    if (socket.value) {
      socket.value.close()
      socket.value = null
    }
    connected.value = false
    currentTaskId.value = null
    taskProgress.value = {}
    agentStatuses.value = []
    reconnectAttempts.value = 0
  }

  return {
    socket,
    connected,
    currentTaskId,
    taskProgress,
    agentStatuses,
    connect,
    disconnect
  }
})
