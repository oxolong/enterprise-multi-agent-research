/**
 * 企业级多Agent智能深度调研系统 - Vue Router 配置
 * Enterprise Multi-Agent Intelligent Deep Research System
 */
import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  {
    path: '/',
    name: 'Home',
    component: () => import('@/views/HomePage.vue'),
    meta: { title: '首页·创建任务' }
  },
  {
    path: '/tasks',
    name: 'TaskDashboard',
    component: () => import('@/views/TaskDashboard.vue'),
    meta: { title: '任务管理面板' }
  },
  {
    path: '/tasks/:id',
    name: 'TaskDetail',
    component: () => import('@/views/TaskDetail.vue'),
    meta: { title: '任务详情' }
  },
  {
    path: '/tasks/:id/report',
    name: 'ReportPage',
    component: () => import('@/views/ReportPage.vue'),
    meta: { title: '报告预览' }
  },
  {
    path: '/cost',
    name: 'CostMonitor',
    component: () => import('@/views/CostMonitor.vue'),
    meta: { title: '成本监控面板' }
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

// 路由标题更新
router.beforeEach((to) => {
  document.title = to.meta.title
    ? `${to.meta.title} - 企业级多Agent智能深度调研系统`
    : '企业级多Agent智能深度调研系统'
})

export default router
