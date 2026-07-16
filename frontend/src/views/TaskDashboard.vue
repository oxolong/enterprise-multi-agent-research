<!--
  企业级多Agent智能深度调研系统 - 任务管理面板
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="task-dashboard">
    <div class="page-header">
      <h2>任务管理面板</h2>
      <el-button type="primary" @click="$router.push('/')">
        <el-icon><Plus /></el-icon> 新建任务
      </el-button>
    </div>

    <!-- 统计卡片 -->
    <el-row :gutter="16" class="stats-row">
      <el-col :span="6" v-for="stat in statsCards" :key="stat.label">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value" :style="{ color: stat.color }">{{ stat.value }}</div>
          <div class="stat-label">{{ stat.label }}</div>
        </el-card>
      </el-col>
    </el-row>

    <!-- 任务表格 -->
    <el-card shadow="hover">
      <el-table
        :data="taskStore.tasks"
        v-loading="taskStore.loading"
        stripe
        style="width: 100%"
        @row-click="(row) => $router.push(`/tasks/${row.id}`)"
      >
        <el-table-column prop="topic" label="调研主题" min-width="250" show-overflow-tooltip />
        <el-table-column label="状态" width="100">
          <template #default="{ row }">
            <el-tag :type="statusColor(row.status)" size="small">
              {{ statusText(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="进度" width="150">
          <template #default="{ row }">
            <el-progress
              :percentage="row.progress || 0"
              :status="row.status === 'failed' ? 'exception' : undefined"
              :stroke-width="8"
            />
          </template>
        </el-table-column>
        <el-table-column label="可信度" width="100">
          <template #default="{ row }">
            <span v-if="row.credibility_score !== null" :style="{ color: credColor(row.credibility_score) }">
              {{ row.credibility_score }}/100
            </span>
            <span v-else class="na-text">-</span>
          </template>
        </el-table-column>
        <el-table-column label="Token成本" width="120">
          <template #default="{ row }">
            <span v-if="row.total_cost">¥{{ Number(row.total_cost).toFixed(4) }}</span>
            <span v-else class="na-text">-</span>
          </template>
        </el-table-column>
        <el-table-column label="耗时" width="100">
          <template #default="{ row }">
            <span v-if="row.duration_seconds">{{ formatDuration(row.duration_seconds) }}</span>
            <span v-else class="na-text">-</span>
          </template>
        </el-table-column>
        <el-table-column label="创建时间" width="170">
          <template #default="{ row }">
            {{ formatDateTime(row.created_at) }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="180" fixed="right">
          <template #default="{ row }">
            <el-button-group>
              <el-button size="small" @click.stop="$router.push(`/tasks/${row.id}`)">
                详情
              </el-button>
              <el-button
                v-if="row.status === 'completed'"
                size="small"
                type="success"
                @click.stop="$router.push(`/tasks/${row.id}/report`)"
              >
                报告
              </el-button>
              <el-button
                v-if="row.status === 'failed'"
                size="small"
                type="warning"
                @click.stop="handleResume(row)"
              >
                恢复
              </el-button>
              <el-button
                v-if="row.status === 'running' || row.status === 'pending'"
                size="small"
                type="danger"
                @click.stop="handleCancel(row)"
              >
                取消
              </el-button>
            </el-button-group>
          </template>
        </el-table-column>
      </el-table>

      <div class="pagination-wrap" v-if="taskStore.tasks.length > 0">
        <el-pagination
          v-model:current-page="page"
          :page-size="pageSize"
          :total="total"
          layout="total, prev, pager, next"
          @current-change="loadTasks"
        />
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useTaskStore } from '@/stores/task'
import { ElMessageBox } from 'element-plus'

const taskStore = useTaskStore()
const page = ref(1)
const pageSize = ref(20)
const total = ref(0)

const statsCards = computed(() => [
  { label: '总任务数', value: taskStore.tasks.length, color: '#1890ff' },
  { label: '运行中', value: taskStore.runningTasks.length, color: '#faad14' },
  { label: '已完成', value: taskStore.completedTasks.length, color: '#52c41a' },
  { label: '失败', value: taskStore.failedTasks.length, color: '#f5222d' }
])

onMounted(() => loadTasks())

async function loadTasks() {
  const result = await taskStore.fetchTasks({ page: page.value, page_size: pageSize.value })
  total.value = result?.total || taskStore.tasks.length
}

async function handleResume(task) {
  try {
    await ElMessageBox.confirm(`确认从断点恢复任务 "${task.topic}"?`, '恢复任务', {
      confirmButtonText: '确认恢复',
      type: 'info'
    })
    await taskStore.resumeTaskById(task.id)
    await loadTasks()
  } catch { /* 取消 */ }
}

async function handleCancel(task) {
  try {
    await ElMessageBox.confirm(`确认取消任务 "${task.topic}"?`, '取消任务', {
      confirmButtonText: '确认取消',
      type: 'warning'
    })
    await taskStore.cancelTask(task.id)
    await loadTasks()
  } catch { /* 取消 */ }
}

function statusColor(s) {
  const map = { pending: 'info', running: 'warning', completed: 'success', failed: 'danger' }
  return map[s] || 'info'
}
function statusText(s) {
  const map = { pending: '等待中', running: '执行中', completed: '已完成', failed: '失败' }
  return map[s] || s
}
function credColor(score) {
  if (score >= 80) return '#52c41a'
  if (score >= 60) return '#faad14'
  return '#f5222d'
}
function formatDuration(seconds) {
  if (!seconds) return '-'
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return m > 0 ? `${m}分${s}秒` : `${s}秒`
}
function formatDateTime(d) {
  if (!d) return '-'
  return new Date(d).toLocaleString('zh-CN')
}
</script>

<style scoped>
.task-dashboard {
  max-width: 1400px;
  margin: 0 auto;
}
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 24px;
}
.page-header h2 {
  font-size: 20px;
  font-weight: 600;
}
.stats-row {
  margin-bottom: 24px;
}
.stat-card {
  text-align: center;
}
.stat-value {
  font-size: 28px;
  font-weight: 700;
}
.stat-label {
  font-size: 13px;
  color: var(--text-secondary);
  margin-top: 4px;
}
.na-text {
  color: var(--text-secondary);
}
.pagination-wrap {
  margin-top: 16px;
  display: flex;
  justify-content: flex-end;
}
</style>
