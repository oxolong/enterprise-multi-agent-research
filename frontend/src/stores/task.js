/**
 * 企业级多Agent智能深度调研系统 - 任务状态管理 (Pinia)
 * Enterprise Multi-Agent Intelligent Deep Research System
 */
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import {
  createTask,
  getTaskList,
  getTaskDetail,
  deleteTask,
  resumeTask,
  getReportMarkdown,
  getTaskTrace,
  getCostStats,
  getSystemMetrics
} from '@/api'

export const useTaskStore = defineStore('task', () => {
  // ==================== 状态 ====================
  const tasks = ref([])
  const currentTask = ref(null)
  const currentReport = ref(null)
  const currentTrace = ref(null)
  const costStats = ref(null)
  const systemMetrics = ref(null)
  const loading = ref(false)

  // ==================== 计算属性 ====================
  const runningTasks = computed(() => tasks.value.filter(t => t.status === 'running'))
  const completedTasks = computed(() => tasks.value.filter(t => t.status === 'completed'))
  const failedTasks = computed(() => tasks.value.filter(t => t.status === 'failed'))

  // ==================== 操作 ====================

  /** 创建新任务 */
  async function submitTask(params) {
    loading.value = true
    try {
      const result = await createTask(params)
      ElMessage.success('调研任务创建成功，正在启动...')
      return result
    } finally {
      loading.value = false
    }
  }

  /** 加载任务列表 */
  async function fetchTasks(params = {}) {
    loading.value = true
    try {
      const result = await getTaskList(params)
      tasks.value = result.tasks || result || []
      return tasks.value
    } finally {
      loading.value = false
    }
  }

  /** 加载任务详情 */
  async function fetchTaskDetail(taskId) {
    loading.value = true
    try {
      const result = await getTaskDetail(taskId)
      currentTask.value = result
      return result
    } finally {
      loading.value = false
    }
  }

  /** 取消任务 */
  async function cancelTask(taskId) {
    await deleteTask(taskId)
    tasks.value = tasks.value.filter(t => t.id !== taskId)
    if (currentTask.value?.id === taskId) {
      currentTask.value = null
    }
  }

  /** 恢复任务 */
  async function resumeTaskById(taskId) {
    loading.value = true
    try {
      const result = await resumeTask(taskId)
      ElMessage.success('任务已从断点恢复')
      return result
    } finally {
      loading.value = false
    }
  }

  /** 加载报告 */
  async function fetchReport(taskId) {
    loading.value = true
    try {
      const result = await getReportMarkdown(taskId)
      currentReport.value = result
      return result
    } finally {
      loading.value = false
    }
  }

  /** 加载 Trace */
  async function fetchTrace(taskId) {
    const result = await getTaskTrace(taskId)
    currentTrace.value = result
    return result
  }

  /** 加载成本统计 */
  async function fetchCostStats(params = {}) {
    const result = await getCostStats(params)
    costStats.value = result
    return result
  }

  /** 加载系统指标 */
  async function fetchSystemMetrics() {
    const result = await getSystemMetrics()
    systemMetrics.value = result
    return result
  }

  return {
    // 状态
    tasks,
    currentTask,
    currentReport,
    currentTrace,
    costStats,
    systemMetrics,
    loading,
    // 计算属性
    runningTasks,
    completedTasks,
    failedTasks,
    // 操作
    submitTask,
    fetchTasks,
    fetchTaskDetail,
    cancelTask,
    resumeTaskById,
    fetchReport,
    fetchTrace,
    fetchCostStats,
    fetchSystemMetrics
  }
})
