<!--
  企业级多Agent智能深度调研系统 - 全链路Trace树形可视化
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="trace-tree">
    <!-- Trace 统计摘要 -->
    <div class="trace-summary" v-if="summary">
      <el-row :gutter="12">
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">{{ summary.total_events || 0 }}</div>
            <div class="summary-label">总事件数</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">{{ formatDuration(summary.total_duration_ms) }}</div>
            <div class="summary-label">总耗时</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">{{ formatNumber(summary.total_tokens) }}</div>
            <div class="summary-label">总Token</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">¥{{ Number(summary.total_cost || 0).toFixed(4) }}</div>
            <div class="summary-label">总成本</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">{{ summary.llm_call_count || 0 }}</div>
            <div class="summary-label">LLM调用</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="summary-item">
            <div class="summary-value">{{ summary.tool_call_count || 0 }}</div>
            <div class="summary-label">工具调用</div>
          </div>
        </el-col>
      </el-row>
    </div>

    <!-- 筛选 -->
    <div class="trace-filter">
      <el-radio-group v-model="filterType" size="small">
        <el-radio-button value="all">全部</el-radio-button>
        <el-radio-button value="llm_call">LLM调用</el-radio-button>
        <el-radio-button value="tool_call">工具调用</el-radio-button>
        <el-radio-button value="agent_decision">Agent决策</el-radio-button>
        <el-radio-button value="agent_output">Agent输出</el-radio-button>
        <el-radio-button value="error">错误</el-radio-button>
      </el-radio-group>
    </div>

    <!-- 树形Trace -->
    <el-tree
      :data="filteredTreeData"
      :props="treeProps"
      node-key="event_id"
      default-expand-all
      :expand-on-click-node="false"
      highlight-current
    >
      <template #default="{ node, data }">
        <div class="trace-node" @click="selectNode(data)">
          <!-- 图标 -->
          <el-tag :type="spanTypeTag(data.span_type)" size="small" class="trace-tag">
            {{ spanTypeText(data.span_type) }}
          </el-tag>

          <!-- Agent/Node 名称 -->
          <span class="trace-agent">{{ data.agent_role || data.node_name }}</span>

          <!-- 摘要 -->
          <span class="trace-summary-text">{{ data.input_summary || data.output_summary || '-' }}</span>

          <!-- 耗时 -->
          <span class="trace-duration" v-if="data.duration_ms">
            {{ data.duration_ms }}ms
          </span>

          <!-- Token -->
          <span class="trace-tokens" v-if="data.token_count_total">
            {{ data.token_count_total }} tokens
          </span>

          <!-- 成本 -->
          <span class="trace-cost" v-if="data.cost_estimate">
            ¥{{ Number(data.cost_estimate).toFixed(6) }}
          </span>

          <!-- 状态 -->
          <el-tag
            :type="data.status === 'success' ? 'success' : data.status === 'error' ? 'danger' : 'info'"
            size="small"
          >
            {{ data.status }}
          </el-tag>
        </div>
      </template>
    </el-tree>

    <!-- 详情弹窗 -->
    <el-dialog
      v-model="detailVisible"
      title="Trace 详情"
      width="800px"
      destroy-on-close
    >
      <div v-if="selectedNode" class="trace-detail">
        <el-descriptions :column="2" border size="small">
          <el-descriptions-item label="事件ID">{{ selectedNode.event_id }}</el-descriptions-item>
          <el-descriptions-item label="Trace ID">{{ selectedNode.trace_id }}</el-descriptions-item>
          <el-descriptions-item label="Agent">{{ selectedNode.agent_role }}</el-descriptions-item>
          <el-descriptions-item label="节点">{{ selectedNode.node_name }}</el-descriptions-item>
          <el-descriptions-item label="类型">{{ spanTypeText(selectedNode.span_type) }}</el-descriptions-item>
          <el-descriptions-item label="模型">{{ selectedNode.model_name || '-' }}</el-descriptions-item>
          <el-descriptions-item label="耗时">{{ selectedNode.duration_ms }}ms</el-descriptions-item>
          <el-descriptions-item label="Token">{{ selectedNode.token_count_total || 0 }}</el-descriptions-item>
          <el-descriptions-item label="成本">¥{{ Number(selectedNode.cost_estimate || 0).toFixed(6) }}</el-descriptions-item>
          <el-descriptions-item label="状态">
            <el-tag :type="selectedNode.status === 'success' ? 'success' : 'danger'" size="small">
              {{ selectedNode.status }}
            </el-tag>
          </el-descriptions-item>
        </el-descriptions>

        <el-divider>输入 (Input)</el-divider>
        <div class="trace-io">
          <pre>{{ formatJson(selectedNode.input_data || selectedNode.input_summary) }}</pre>
        </div>

        <el-divider>输出 (Output)</el-divider>
        <div class="trace-io">
          <pre>{{ formatJson(selectedNode.output_data || selectedNode.output_summary) }}</pre>
        </div>

        <div v-if="selectedNode.error_info" class="trace-error">
          <el-divider>错误信息</el-divider>
          <el-alert :title="selectedNode.error_info" type="error" :closable="false" />
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'

const props = defineProps({
  trace: { type: Object, default: null }
})

const filterType = ref('all')
const detailVisible = ref(false)
const selectedNode = ref(null)

const summary = computed(() => props.trace)

const entries = computed(() => props.trace?.entries || [])

const filteredTreeData = computed(() => {
  const all = entries.value
  if (filterType.value === 'all') return buildTree(all)
  return buildTree(all.filter(e => e.span_type === filterType.value))
})

function buildTree(entries) {
  // 构建简单的平铺树 (按时间排序)
  return entries
    .sort((a, b) => new Date(a.created_at) - new Date(b.created_at))
    .map((e, idx) => ({
      ...e,
      event_id: e.event_id || `trace_${idx}`,
      label: `[${spanTypeText(e.span_type)}] ${e.agent_role || e.node_name || 'Unknown'}`
    }))
}

const treeProps = {
  children: 'children',
  label: 'label'
}

function selectNode(data) {
  selectedNode.value = data
  detailVisible.value = true
}

function spanTypeTag(type) {
  const map = {
    llm_call: 'primary', tool_call: 'success', agent_decision: 'warning',
    agent_output: '', node_enter: 'info', node_exit: 'info', error: 'danger'
  }
  return map[type] || 'info'
}

function spanTypeText(type) {
  const map = {
    llm_call: 'LLM', tool_call: '工具', agent_decision: '决策',
    agent_output: '输出', node_enter: '进入', node_exit: '退出', error: '错误'
  }
  return map[type] || type
}

function formatDuration(ms) {
  if (!ms) return '0s'
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(1)}s`
}

function formatNumber(n) {
  return n?.toLocaleString() || '0'
}

function formatJson(data) {
  if (!data) return '-'
  if (typeof data === 'string') return data.substring(0, 5000)
  try {
    return JSON.stringify(data, null, 2).substring(0, 5000)
  } catch {
    return String(data).substring(0, 5000)
  }
}
</script>

<style scoped>
.trace-tree {
  padding: 4px 0;
}
.trace-summary {
  margin-bottom: 16px;
}
.summary-item {
  text-align: center;
  padding: 8px;
  background: #fafafa;
  border-radius: 6px;
}
.summary-value {
  font-size: 18px;
  font-weight: 700;
  color: var(--primary-color);
}
.summary-label {
  font-size: 11px;
  color: var(--text-secondary);
}
.trace-filter {
  margin-bottom: 12px;
}
.trace-node {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 4px 0;
  font-size: 13px;
  cursor: pointer;
  flex-wrap: wrap;
}
.trace-node:hover {
  background: #f0f7ff;
}
.trace-tag {
  flex-shrink: 0;
  font-size: 11px;
}
.trace-agent {
  font-weight: 600;
  min-width: 80px;
  color: var(--primary-color);
}
.trace-summary-text {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-secondary);
  font-size: 12px;
  min-width: 120px;
}
.trace-duration, .trace-tokens, .trace-cost {
  font-size: 11px;
  color: var(--text-secondary);
  flex-shrink: 0;
}
.trace-cost {
  color: #f5222d;
  font-weight: 500;
}
.trace-io {
  max-height: 300px;
  overflow: auto;
  background: #f5f5f5;
  padding: 12px;
  border-radius: 6px;
}
.trace-io pre {
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-all;
  margin: 0;
}
.trace-error {
  margin-top: 8px;
}
</style>
