<!--
  企业级多Agent智能深度调研系统 - 根组件
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div id="research-app">
    <el-container class="app-container">
      <!-- 侧边栏导航 -->
      <el-aside :width="isCollapse ? '64px' : '220px'" class="app-sidebar">
        <div class="sidebar-header">
          <img src="/favicon.svg" alt="Logo" class="sidebar-logo" v-show="!isCollapse" />
          <span class="sidebar-title" v-show="!isCollapse">智能调研系统</span>
        </div>
        <el-menu
          :default-active="activeMenu"
          :collapse="isCollapse"
          :collapse-transition="false"
          router
          background-color="#001529"
          text-color="#ffffffa6"
          active-text-color="#ffffff"
        >
          <el-menu-item index="/">
            <el-icon><HomeFilled /></el-icon>
            <span>首页·创建任务</span>
          </el-menu-item>
          <el-menu-item index="/tasks">
            <el-icon><List /></el-icon>
            <span>任务管理面板</span>
          </el-menu-item>
          <el-menu-item index="/cost">
            <el-icon><DataLine /></el-icon>
            <span>成本监控面板</span>
          </el-menu-item>
        </el-menu>
      </el-aside>

      <!-- 主内容区 -->
      <el-container>
        <el-header class="app-header">
          <div class="header-left">
            <el-button
              :icon="isCollapse ? 'Expand' : 'Fold'"
              @click="isCollapse = !isCollapse"
              text
            />
            <span class="header-title">企业级多Agent智能深度调研系统</span>
          </div>
          <div class="header-right">
            <el-tag type="info" size="small">
              系统状态: <span class="status-dot online"></span> 运行中
            </el-tag>
          </div>
        </el-header>

        <el-main class="app-main">
          <router-view />
        </el-main>
      </el-container>
    </el-container>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const isCollapse = ref(false)

const activeMenu = computed(() => route.path)
</script>

<style>
/* 全局样式 */
:root {
  --primary-color: #1890ff;
  --success-color: #52c41a;
  --warning-color: #faad14;
  --danger-color: #f5222d;
  --bg-dark: #001529;
  --bg-light: #f0f2f5;
  --text-primary: #262626;
  --text-secondary: #8c8c8c;
  --border-color: #f0f0f0;
}

* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC',
    'Microsoft YaHei', sans-serif;
  background-color: var(--bg-light);
}

.app-container {
  height: 100vh;
}

/* 侧边栏 */
.app-sidebar {
  background-color: var(--bg-dark);
  overflow-x: hidden;
  transition: width 0.3s;
}

.sidebar-header {
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
}

.sidebar-logo {
  width: 32px;
  height: 32px;
  margin-right: 8px;
}

.sidebar-title {
  color: #fff;
  font-size: 16px;
  font-weight: 600;
  white-space: nowrap;
}

/* 顶部栏 */
.app-header {
  background: #fff;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 24px;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
  height: 56px;
}

.header-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.header-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--text-primary);
}

.status-dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  margin: 0 4px;
}

.status-dot.online {
  background-color: var(--success-color);
  animation: pulse 2s infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.4; }
}

/* 主内容 */
.app-main {
  padding: 24px;
  background: var(--bg-light);
  overflow-y: auto;
}

/* Element Plus 自定义 */
.el-menu {
  border-right: none !important;
}

.el-menu-item.is-active {
  background-color: var(--primary-color) !important;
}
</style>
