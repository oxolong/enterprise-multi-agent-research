/**
 * 企业级多Agent智能深度调研系统 - API 封装层
 * Enterprise Multi-Agent Intelligent Deep Research System
 */
import axios from 'axios'
import { ElMessage } from 'element-plus'

// 创建 Axios 实例
const apiClient = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 响应拦截器 - 统一错误处理
apiClient.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const message = error.response?.data?.detail || error.message || '请求失败'
    ElMessage.error(message)
    return Promise.reject(error)
  }
)

// ==================== 任务管理 API ====================

/**
 * 创建调研任务
 * @param {{ topic: string, depth: number, documents?: File[] }} params
 */
export function createTask(params) {
  const formData = new FormData()
  formData.append('topic', params.topic)
  formData.append('depth', params.depth || 3)
  if (params.documents) {
    params.documents.forEach((file) => formData.append('documents', file))
  }
  return apiClient.post('/tasks', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 60000
  })
}

/** 获取任务列表 */
export function getTaskList(params = {}) {
  return apiClient.get('/tasks', { params })
}

/** 获取任务详情 */
export function getTaskDetail(taskId) {
  return apiClient.get(`/tasks/${taskId}`)
}

/** 删除/取消任务 */
export function deleteTask(taskId) {
  return apiClient.delete(`/tasks/${taskId}`)
}

/** 从断点恢复任务 */
export function resumeTask(taskId) {
  return apiClient.post(`/tasks/${taskId}/resume`)
}

// ==================== 报告 API ====================

/** 获取报告 Markdown */
export function getReportMarkdown(taskId) {
  return apiClient.get(`/tasks/${taskId}/report`)
}

/** 下载报告 PDF */
export function downloadReportPdf(taskId) {
  return apiClient.get(`/tasks/${taskId}/report/pdf`, {
    responseType: 'blob'
  })
}

/** 获取报告引用列表 */
export function getCitations(taskId) {
  return apiClient.get(`/tasks/${taskId}/citations`)
}

// ==================== Trace API ====================

/** 获取任务完整 Trace */
export function getTaskTrace(taskId) {
  return apiClient.get(`/tasks/${taskId}/trace`)
}

/** 获取单个 Trace 详情 */
export function getTraceDetail(traceId) {
  return apiClient.get(`/trace/${traceId}`)
}

// ==================== 统计 API ====================

/** 获取成本统计 */
export function getCostStats(params = {}) {
  return apiClient.get('/stats/cost', { params })
}

/** 获取系统指标 */
export function getSystemMetrics() {
  return apiClient.get('/stats/metrics')
}

// ==================== 文档 API ====================

/** 上传文档 */
export function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)
  return apiClient.post('/documents/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000
  })
}

/** 获取文档列表 */
export function getDocumentList() {
  return apiClient.get('/documents')
}

export default apiClient
