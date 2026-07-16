<!--
  企业级多Agent智能深度调研系统 - 首页·创建任务
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="home-page">
    <!-- Hero 区域 -->
    <div class="hero-section">
      <h1 class="hero-title">企业级多Agent智能深度调研系统</h1>
      <p class="hero-desc">
        基于 LangGraph 状态机架构，5角色Agent协作完成行业/竞品/政策深度调研，
        自动生成标准化可信调研报告，全链路Trace可回溯
      </p>
      <div class="hero-features">
        <el-tag size="large" type="success">LangGraph 状态机</el-tag>
        <el-tag size="large" type="warning">MCP 协议标准化</el-tag>
        <el-tag size="large" type="danger">交叉验证反幻觉</el-tag>
        <el-tag size="large" type="primary">分层模型路由</el-tag>
        <el-tag size="large">断点续跑</el-tag>
      </div>
    </div>

    <el-row :gutter="24">
      <!-- 任务创建表单 -->
      <el-col :span="16">
        <el-card class="create-card" shadow="hover">
          <template #header>
            <div class="card-header">
              <el-icon><DocumentAdd /></el-icon>
              <span>创建调研任务</span>
            </div>
          </template>
          <TaskForm @submit="handleCreateTask" :loading="taskStore.loading" />
        </el-card>

        <!-- 系统指标卡片 -->
        <el-row :gutter="16" style="margin-top: 24px">
          <el-col :span="8">
            <el-card shadow="hover" class="metric-card">
              <el-statistic title="已完成任务" :value="metrics?.total_tasks || 0">
                <template #prefix><el-icon><Checked /></el-icon></template>
              </el-statistic>
            </el-card>
          </el-col>
          <el-col :span="8">
            <el-card shadow="hover" class="metric-card">
              <el-statistic title="平均可信度" :value="metrics?.avg_credibility || 0" suffix="/ 100">
                <template #prefix><el-icon><TrendCharts /></el-icon></template>
              </el-statistic>
            </el-card>
          </el-col>
          <el-col :span="8">
            <el-card shadow="hover" class="metric-card">
              <el-statistic title="Token总消耗" :value="formatCost(metrics?.total_cost || 0)" suffix="¥">
                <template #prefix><el-icon><Money /></el-icon></template>
              </el-statistic>
            </el-card>
          </el-col>
        </el-row>
      </el-col>

      <!-- 最近任务 -->
      <el-col :span="8">
        <el-card class="recent-card" shadow="hover">
          <template #header>
            <div class="card-header">
              <el-icon><Timer /></el-icon>
              <span>最近任务</span>
            </div>
          </template>
          <div v-if="recentTasks.length === 0" class="empty-state">
            <el-empty description="暂无任务" :image-size="80" />
          </div>
          <div v-else class="recent-list">
            <div
              v-for="task in recentTasks"
              :key="task.id"
              class="recent-item"
              @click="$router.push(`/tasks/${task.id}`)"
            >
              <div class="recent-topic">{{ task.topic }}</div>
              <div class="recent-meta">
                <el-tag :type="statusColor(task.status)" size="small">
                  {{ statusText(task.status) }}
                </el-tag>
                <span class="recent-time">{{ formatTime(task.created_at) }}</span>
              </div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useTaskStore } from '@/stores/task'
import TaskForm from '@/components/TaskForm.vue'

const router = useRouter()
const taskStore = useTaskStore()

const metrics = ref(null)
const recentTasks = ref([])

onMounted(async () => {
  try {
    const [tasksResult, metricsResult] = await Promise.all([
      taskStore.fetchTasks({ limit: 5 }),
      taskStore.fetchSystemMetrics()
    ])
    recentTasks.value = tasksResult?.slice(0, 5) || []
    metrics.value = metricsResult
  } catch (e) {
    // 后端未启动时的优雅降级
    console.log('后端服务未连接，展示空状态')
  }
})

/** 创建任务 */
async function handleCreateTask(params) {
  try {
    const result = await taskStore.submitTask(params)
    router.push(`/tasks/${result.task_id || result.id}`)
  } catch (e) {
    // 错误已在 interceptor 处理
  }
}

/** 状态颜色 */
function statusColor(status) {
  const map = { pending: 'info', running: 'warning', completed: 'success', failed: 'danger' }
  return map[status] || 'info'
}

/** 状态文本 */
function statusText(status) {
  const map = { pending: '等待中', running: '执行中', completed: '已完成', failed: '失败' }
  return map[status] || status
}

/** 格式化成本 */
function formatCost(cost) {
  return Number(cost).toFixed(4)
}

/** 格式化时间 */
function formatTime(time) {
  if (!time) return ''
  const d = new Date(time)
  return d.toLocaleDateString('zh-CN') + ' ' + d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
}
</script>

<style scoped>
.home-page {
  max-width: 1200px;
  margin: 0 auto;
}

.hero-section {
  text-align: center;
  padding: 40px 20px;
  margin-bottom: 24px;
  background: linear-gradient(135deg, #1890ff 0%, #096dd9 100%);
  border-radius: 12px;
  color: #fff;
}

.hero-title {
  font-size: 28px;
  font-weight: 700;
  margin-bottom: 12px;
}

.hero-desc {
  font-size: 14px;
  opacity: 0.9;
  margin-bottom: 20px;
  line-height: 1.8;
}

.hero-features {
  display: flex;
  gap: 8px;
  justify-content: center;
  flex-wrap: wrap;
}

.create-card {
  min-height: 400px;
}

.card-header {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 16px;
  font-weight: 600;
}

.metric-card {
  text-align: center;
}

.recent-card {
  min-height: 400px;
}

.recent-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.recent-item {
  padding: 12px;
  border: 1px solid var(--border-color);
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.2s;
}

.recent-item:hover {
  border-color: var(--primary-color);
  background-color: #e6f7ff;
}

.recent-topic {
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 8px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.recent-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.recent-time {
  font-size: 12px;
  color: var(--text-secondary);
}

.empty-state {
  padding: 40px 0;
}
</style>
