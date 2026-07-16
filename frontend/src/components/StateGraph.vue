<!--
  企业级多Agent智能深度调研系统 - LangGraph状态流程图可视化
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="state-graph">
    <div class="graph-canvas">
      <!-- 流程节点 -->
      <div class="flow-pipeline">
        <div
          v-for="(node, idx) in flowNodes"
          :key="node.key"
          class="flow-node-wrapper"
        >
          <!-- 连线 -->
          <div
            v-if="idx < flowNodes.length - 1"
            class="flow-connector"
            :class="{ active: node.completed }"
          >
            <div class="connector-line"></div>
            <div class="connector-arrow">→</div>
          </div>

          <!-- 节点 -->
          <div
            class="flow-node"
            :class="{
              active: node.active,
              completed: node.completed,
              error: node.error,
              pending: !node.active && !node.completed && !node.error
            }"
            @click="$emit('nodeClick', node)"
          >
            <div class="node-icon">
              <el-icon :size="20">
                <component :is="node.icon" />
              </el-icon>
            </div>
            <div class="node-label">{{ node.label }}</div>
            <div class="node-status">
              <el-tag
                v-if="node.active"
                type="warning"
                size="small"
                :disable-transitions="false"
              >
                执行中
              </el-tag>
              <el-tag v-else-if="node.completed" type="success" size="small">
                <el-icon><Check /></el-icon>
              </el-tag>
              <el-tag v-else-if="node.error" type="danger" size="small">
                <el-icon><Close /></el-icon>
              </el-tag>
            </div>
            <div class="node-duration" v-if="node.duration">
              {{ node.duration }}
            </div>
          </div>
        </div>
      </div>

      <!-- 并行 Researcher 分支 -->
      <div class="parallel-section" v-if="showResearchers">
        <div class="parallel-label">异步并行检索</div>
        <div class="parallel-nodes">
          <div
            v-for="r in researcherNodes"
            :key="r.key"
            class="researcher-node"
            :class="{
              active: r.active,
              completed: r.completed,
              error: r.error
            }"
          >
            <div class="researcher-icon">
              <el-icon><Search /></el-icon>
            </div>
            <div class="researcher-label">{{ r.label }}</div>
            <el-progress
              v-if="r.active"
              :percentage="r.progress || 0"
              :stroke-width="4"
              :show-text="false"
            />
            <el-tag v-if="r.completed" type="success" size="small">完成</el-tag>
          </div>
        </div>
      </div>

      <!-- 审核循环指示 -->
      <div class="review-loop" v-if="reviewRounds > 1">
        <el-tag type="info">
          <el-icon><Refresh /></el-icon>
          审核循环: 第 {{ reviewRounds }} 轮
        </el-tag>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  task: { type: Object, default: null },
  agentStatuses: { type: Array, default: () => [] }
})

defineEmits(['nodeClick'])

const reviewRounds = computed(() => props.task?.review_rounds || 0)

const showResearchers = computed(() =>
  props.task?.status === 'researching' || props.task?.status === 'analyzing' ||
  props.task?.status === 'writing' || props.task?.status === 'reviewing' ||
  props.task?.status === 'completed'
)

const flowNodes = computed(() => {
  const status = props.task?.status || 'pending'
  const history = props.task?.node_history || []

  const completed = (key) => history?.includes(key) || isAfter(key, status)
  const active = (key) => getActiveNode(status) === key

  return [
    { key: 'planner', label: 'Planner\n任务规划', icon: 'Edit', active: active('planner'), completed: completed('planner'), error: false, duration: getDuration('planner') },
    { key: 'research', label: 'Researcher ×3\n并行检索', icon: 'Search', active: active('research'), completed: completed('research'), error: false, duration: getDuration('research') },
    { key: 'analyst', label: 'Analyst\n交叉验证', icon: 'DataAnalysis', active: active('analyst'), completed: completed('analyst'), error: false, duration: getDuration('analyst') },
    { key: 'writer', label: 'Writer\n报告撰写', icon: 'Document', active: active('writer'), completed: completed('writer'), error: false, duration: getDuration('writer') },
    { key: 'reviewer', label: 'Reviewer\n质量审核', icon: 'Checked', active: active('reviewer'), completed: completed('reviewer'), error: false, duration: getDuration('reviewer') }
  ]
})

const researcherNodes = computed(() => [
  { key: 'r1', label: 'Researcher #1\n网页搜索', active: isResearcherActive(0), completed: isResearcherDone(0), progress: getAgentProgress(0), error: false },
  { key: 'r2', label: 'Researcher #2\n文档解析', active: isResearcherActive(1), completed: isResearcherDone(1), progress: getAgentProgress(1), error: false },
  { key: 'r3', label: 'Researcher #3\n知识库查询', active: isResearcherActive(2), completed: isResearcherDone(2), progress: getAgentProgress(2), error: false }
])

function getActiveNode(status) {
  const map = {
    'pending': null, 'planning': 'planner', 'researching': 'research',
    'analyzing': 'analyst', 'writing': 'writer', 'reviewing': 'reviewer',
    'completed': null, 'failed': null
  }
  return map[status] || null
}

function isAfter(key, status) {
  const order = ['planner', 'research', 'analyst', 'writer', 'reviewer']
  const activeIdx = order.indexOf(getActiveNode(status))
  const keyIdx = order.indexOf(key)
  if (activeIdx === -1) return status === 'completed' || status === 'failed'
  return keyIdx < activeIdx
}

function getDuration(nodeKey) {
  const agent = props.agentStatuses?.find(a => a.name?.toLowerCase().includes(nodeKey))
  return agent?.elapsed ? `${agent.elapsed}s` : null
}

function isResearcherActive(idx) {
  return props.agentStatuses?.some(a => a.name === `researcher_${idx + 1}` && a.status === 'running')
}

function isResearcherDone(idx) {
  return props.agentStatuses?.some(a => a.name === `researcher_${idx + 1}` && a.status === 'completed')
}

function getAgentProgress(idx) {
  const agent = props.agentStatuses?.find(a => a.name === `researcher_${idx + 1}`)
  return agent?.progress || 0
}
</script>

<style scoped>
.state-graph {
  padding: 16px;
}
.flow-pipeline {
  display: flex;
  align-items: flex-start;
  justify-content: center;
  flex-wrap: wrap;
  gap: 0;
}
.flow-node-wrapper {
  display: flex;
  align-items: center;
}
.flow-connector {
  width: 40px;
  display: flex;
  align-items: center;
  margin: 0 -4px;
}
.connector-line {
  flex: 1;
  height: 2px;
  background: #d9d9d9;
}
.flow-connector.active .connector-line {
  background: #52c41a;
}
.connector-arrow {
  color: #d9d9d9;
  font-size: 16px;
}
.flow-connector.active .connector-arrow {
  color: #52c41a;
}
.flow-node {
  width: 90px;
  padding: 12px 8px;
  border: 2px solid #d9d9d9;
  border-radius: 12px;
  text-align: center;
  transition: all 0.3s;
  background: #fafafa;
  cursor: pointer;
}
.flow-node.active {
  border-color: #faad14;
  background: #fffbe6;
  box-shadow: 0 0 8px rgba(250, 173, 20, 0.3);
  animation: pulse-border 1.5s infinite;
}
.flow-node.completed {
  border-color: #52c41a;
  background: #f6ffed;
}
.flow-node.error {
  border-color: #f5222d;
  background: #fff1f0;
}
@keyframes pulse-border {
  0%, 100% { box-shadow: 0 0 4px rgba(250, 173, 20, 0.3); }
  50% { box-shadow: 0 0 12px rgba(250, 173, 20, 0.6); }
}
.node-icon {
  margin-bottom: 4px;
}
.node-label {
  font-size: 11px;
  font-weight: 500;
  white-space: pre-line;
  line-height: 1.4;
}
.node-status {
  margin-top: 4px;
}
.node-duration {
  font-size: 10px;
  color: var(--text-secondary);
  margin-top: 2px;
}
.parallel-section {
  margin-top: 16px;
  padding: 12px;
  background: #f0f7ff;
  border-radius: 8px;
  border: 1px dashed #1890ff;
}
.parallel-label {
  text-align: center;
  font-size: 12px;
  color: var(--primary-color);
  margin-bottom: 8px;
  font-weight: 500;
}
.parallel-nodes {
  display: flex;
  gap: 12px;
  justify-content: center;
}
.researcher-node {
  flex: 1;
  max-width: 150px;
  padding: 10px;
  border-radius: 8px;
  border: 1px solid #d9d9d9;
  text-align: center;
  background: #fff;
  transition: all 0.3s;
}
.researcher-node.active {
  border-color: #faad14;
  background: #fffbe6;
}
.researcher-node.completed {
  border-color: #52c41a;
}
.researcher-label {
  font-size: 11px;
  margin: 4px 0;
  white-space: pre-line;
}
.review-loop {
  margin-top: 16px;
  text-align: center;
}
</style>
