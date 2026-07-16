<!--
  企业级多Agent智能深度调研系统 - 任务详情页
  包含: LangGraph状态流程图、全链路Trace、Agent输入输出日志
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="task-detail">
    <div class="page-header">
      <el-button text @click="$router.push('/tasks')">
        <el-icon><ArrowLeft /></el-icon> 返回任务列表
      </el-button>
      <h2>{{ task?.topic || '加载中...' }}</h2>
    </div>

    <!-- 任务概览 -->
    <el-row :gutter="16" class="overview-row" v-if="task">
      <el-col :span="4" v-for="item in overviewItems" :key="item.label">
        <el-card shadow="hover" class="overview-card">
          <div class="overview-value" :style="{ color: item.color }">{{ item.value }}</div>
          <div class="overview-label">{{ item.label }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16">
      <!-- 状态流程图 -->
      <el-col :span="14">
        <el-card shadow="hover" class="section-card">
          <template #header>
            <span><el-icon><Share /></el-icon> LangGraph 状态流程图</span>
          </template>
          <StateGraph :task="task" :agent-statuses="wsStore.agentStatuses" />
        </el-card>

        <!-- 实时进度 -->
        <el-card shadow="hover" class="section-card" style="margin-top: 16px">
          <template #header>
            <span><el-icon><Loading /></el-icon> 实时执行进度</span>
          </template>
          <TaskProgress :task="task" :progress="wsStore.taskProgress" />
        </el-card>
      </el-col>

      <!-- 右侧面板 -->
      <el-col :span="10">
        <!-- Agent 状态 -->
        <el-card shadow="hover" class="section-card">
          <template #header>
            <span><el-icon><User /></el-icon> Agent 执行状态</span>
          </template>
          <div v-if="wsStore.agentStatuses.length === 0" class="empty-tip">
            等待任务开始...
          </div>
          <div v-for="agent in wsStore.agentStatuses" :key="agent.name" class="agent-status-item">
            <div class="agent-name">
              <el-tag :type="agentStatusColor(agent.status)" size="small">
                {{ agent.name }}
              </el-tag>
            </div>
            <div class="agent-info">
              <span class="agent-status-text">{{ agent.message || agent.status }}</span>
              <span v-if="agent.elapsed" class="agent-time">{{ agent.elapsed }}s</span>
            </div>
          </div>
        </el-card>

        <!-- 操作按钮 -->
        <el-card shadow="hover" class="section-card" style="margin-top: 16px">
          <template #header>
            <span><el-icon><Operation /></el-icon> 操作</span>
          </template>
          <div class="action-buttons">
            <el-button
              v-if="task?.status === 'completed'"
              type="success"
              @click="$router.push(`/tasks/${task.id}/report`)"
            >
              <el-icon><Document /></el-icon> 查看报告
            </el-button>
            <el-button
              v-if="task?.status === 'failed'"
              type="warning"
              :loading="resuming"
              @click="handleResume"
            >
              <el-icon><RefreshRight /></el-icon> 从断点恢复
            </el-button>
            <el-button
              type="primary"
              :loading="traceLoading"
              @click="loadTrace"
            >
              <el-icon><Search /></el-icon> 查看全链路Trace
            </el-button>
            <el-button
              v-if="task?.report_path"
              @click="downloadReport"
            >
              <el-icon><Download /></el-icon> 下载PDF
            </el-button>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <!-- Trace 树形面板 -->
    <el-card shadow="hover" class="section-card" style="margin-top: 16px" v-if="showTrace">
      <template #header>
        <div class="trace-header">
          <span><el-icon><DataAnalysis /></el-icon> 全链路决策Trace</span>
          <el-button text size="small" @click="showTrace = false">收起</el-button>
        </div>
      </template>
      <TraceTree :trace="currentTrace" />
    </el-card>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { useRoute } from 'vue-router'
import { useTaskStore } from '@/stores/task'
import { useWebSocketStore } from '@/stores/websocket'
import StateGraph from '@/components/StateGraph.vue'
import TaskProgress from '@/components/TaskProgress.vue'
import TraceTree from '@/components/TraceTree.vue'

const route = useRoute()
const taskStore = useTaskStore()
const wsStore = useWebSocketStore()

const taskId = computed(() => route.params.id)
const task = computed(() => taskStore.currentTask)
const currentTrace = computed(() => taskStore.currentTrace)
const showTrace = ref(false)
const traceLoading = ref(false)
const resuming = ref(false)

const overviewItems = computed(() => {
  if (!task.value) return []
  return [
    { label: '状态', value: statusText(task.value.status), color: statusColor(task.value.status) },
    { label: '进度', value: `${task.value.progress || 0}%`, color: '#1890ff' },
    { label: '可信度', value: task.value.credibility_score ? `${task.value.credibility_score}/100` : '-', color: '#52c41a' },
    { label: 'Token成本', value: task.value.total_cost ? `¥${Number(task.value.total_cost).toFixed(4)}` : '-', color: '#faad14' },
    { label: '审核轮次', value: task.value.review_rounds ? `${task.value.review_rounds}轮` : '-', color: '#722ed1' },
    { label: '耗时', value: task.value.duration_seconds ? formatDuration(task.value.duration_seconds) : '-', color: '#13c2c2' }
  ]
})

onMounted(async () => {
  await taskStore.fetchTaskDetail(taskId.value)
  // 连接 WebSocket 获取实时进度
  if (task.value?.status === 'running') {
    wsStore.connect(taskId.value)
  }
})

onUnmounted(() => {
  wsStore.disconnect()
})

async function loadTrace() {
  traceLoading.value = true
  try {
    await taskStore.fetchTrace(taskId.value)
    showTrace.value = true
  } finally {
    traceLoading.value = false
  }
}

async function handleResume() {
  resuming.value = true
  try {
    await taskStore.resumeTaskById(taskId.value)
    await taskStore.fetchTaskDetail(taskId.value)
    wsStore.connect(taskId.value)
  } finally {
    resuming.value = false
  }
}

function downloadReport() {
  if (task.value?.id) {
    window.open(`/api/tasks/${task.value.id}/report/pdf`, '_blank')
  }
}

function statusColor(s) {
  const map = { pending: 'info', running: 'warning', completed: 'success', failed: 'danger' }
  return map[s] || 'info'
}
function statusText(s) {
  const map = { pending: '等待中', running: '执行中', completed: '已完成', failed: '失败' }
  return map[s] || s
}
function agentStatusColor(s) {
  const map = { running: 'warning', completed: 'success', error: 'danger', pending: 'info' }
  return map[s] || 'info'
}
function formatDuration(sec) {
  if (!sec) return '-'
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60)
  return `${m}分${s}秒`
}
</script>

<style scoped>
.task-detail {
  max-width: 1400px;
  margin: 0 auto;
}
.page-header {
  margin-bottom: 20px;
}
.page-header h2 {
  font-size: 18px;
  margin-top: 8px;
}
.overview-row {
  margin-bottom: 20px;
}
.overview-card {
  text-align: center;
}
.overview-value {
  font-size: 22px;
  font-weight: 700;
}
.overview-label {
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 4px;
}
.section-card {
  margin-bottom: 0;
}
.empty-tip {
  text-align: center;
  color: var(--text-secondary);
  padding: 20px;
}
.agent-status-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 0;
  border-bottom: 1px solid var(--border-color);
}
.agent-info {
  display: flex;
  gap: 12px;
  align-items: center;
}
.agent-time {
  font-size: 12px;
  color: var(--text-secondary);
}
.action-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.trace-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>
