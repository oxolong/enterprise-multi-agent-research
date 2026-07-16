<!--
  企业级多Agent智能深度调研系统 - 实时任务进度
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="task-progress">
    <!-- 进度条 -->
    <div class="progress-section">
      <div class="progress-header">
        <span class="progress-label">总体进度</span>
        <span class="progress-pct">{{ progress }}%</span>
      </div>
      <el-progress
        :percentage="progress"
        :status="progressStatus"
        :stroke-width="12"
        :text-inside="false"
      >
        <template #default="{ percentage }">
          <span class="progress-text">{{ statusText }}</span>
        </template>
      </el-progress>
    </div>

    <!-- 执行步骤时间线 -->
    <div class="timeline-section">
      <el-timeline>
        <el-timeline-item
          v-for="step in steps"
          :key="step.key"
          :timestamp="step.time"
          :type="step.iconType"
          :color="step.color"
          :hollow="step.pending"
          placement="top"
        >
          <div class="timeline-content">
            <div class="timeline-title">
              {{ step.title }}
              <el-tag
                v-if="step.status === 'running'"
                type="warning"
                size="small"
                :disable-transitions="false"
              >
                执行中
              </el-tag>
              <el-tag v-else-if="step.status === 'completed'" type="success" size="small">
                已完成
              </el-tag>
              <el-tag v-else-if="step.status === 'error'" type="danger" size="small">
                出错
              </el-tag>
            </div>
            <div class="timeline-desc" v-if="step.description">
              {{ step.description }}
            </div>
            <div class="timeline-stats" v-if="step.stats">
              <span v-for="(stat, sk) in step.stats" :key="sk" class="stat-item">
                {{ sk }}: {{ stat }}
              </span>
            </div>
          </div>
        </el-timeline-item>
      </el-timeline>
    </div>

    <!-- 已收集素材计数 -->
    <div class="materials-count" v-if="materialsCollected > 0">
      <el-icon><FolderOpened /></el-icon>
      已收集素材: <strong>{{ materialsCollected }}</strong> 条
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  task: { type: Object, default: null },
  progress: { type: Object, default: () => ({}) }
})

const progress = computed(() => props.progress?.progress || props.task?.progress || 0)
const statusText = computed(() => props.progress?.message || props.task?.current_node || '等待中')
const materialsCollected = computed(() => props.progress?.materials_collected || 0)

const progressStatus = computed(() => {
  if (props.progress?.status === 'failed' || props.task?.status === 'failed') return 'exception'
  if (props.progress?.status === 'completed' || props.task?.status === 'completed') return 'success'
  return undefined
})

const steps = computed(() => {
  const t = props.task || {}
  const p = props.progress || {}
  const status = p.status || t.status || 'pending'

  const order = ['planning', 'researching', 'analyzing', 'writing', 'reviewing', 'completed']
  const currentIdx = order.indexOf(status)

  return [
    {
      key: 'planner', title: 'Planner - 任务规划',
      description: '拆解调研主题，生成子任务DAG',
      status: getStepStatus(currentIdx, 0, status), color: '#1890ff',
      iconType: 'primary', pending: currentIdx < 0, time: getStepTime('planner'),
      stats: t.subtask_count ? { '子任务数': t.subtask_count } : null
    },
    {
      key: 'research', title: 'Researcher - 并行检索',
      description: '3个Agent异步并行执行网页搜索、文档解析、知识库查询',
      status: getStepStatus(currentIdx, 1, status), color: '#52c41a',
      iconType: 'success', pending: currentIdx < 1, time: getStepTime('research'),
      stats: materialsCollected ? { '已收集': materialsCollected } : null
    },
    {
      key: 'analyst', title: 'Analyst - 交叉验证',
      description: '多源信息汇总去重、事实交叉验证、可信度评分',
      status: getStepStatus(currentIdx, 2, status), color: '#faad14',
      iconType: 'warning', pending: currentIdx < 2, time: getStepTime('analyst'),
      stats: t.credibility_score ? { '可信度': `${t.credibility_score}/100` } : null
    },
    {
      key: 'writer', title: 'Writer - 报告撰写',
      description: '基于分析素材生成Markdown调研报告，绑定来源引用',
      status: getStepStatus(currentIdx, 3, status), color: '#722ed1',
      iconType: undefined, pending: currentIdx < 3, time: getStepTime('writer')
    },
    {
      key: 'reviewer', title: 'Reviewer - 质量审核',
      description: `评估报告完整度与可信度，最多${t.max_reviews || 3}轮审核闭环`,
      status: getStepStatus(currentIdx, 4, status), color: '#eb2f96',
      iconType: 'danger', pending: currentIdx < 4, time: getStepTime('reviewer'),
      stats: t.review_rounds ? { '审核轮次': `${t.review_rounds}/${t.max_reviews || 3}` } : null
    }
  ]
})

function getStepStatus(currentIdx, stepIdx, status) {
  if (status === 'failed') return stepIdx <= currentIdx ? 'error' : 'pending'
  if (status === 'completed') return 'completed'
  if (currentIdx > stepIdx) return 'completed'
  if (currentIdx === stepIdx) return 'running'
  return 'pending'
}

function getStepTime(nodeKey) {
  // 从agentStatuses获取时间戳
  return undefined
}
</script>

<style scoped>
.task-progress {
  padding: 4px 0;
}
.progress-section {
  margin-bottom: 20px;
}
.progress-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 8px;
}
.progress-label {
  font-size: 14px;
  font-weight: 500;
}
.progress-pct {
  font-size: 18px;
  font-weight: 700;
  color: var(--primary-color);
}
.progress-text {
  font-size: 12px;
  color: var(--text-secondary);
}
.timeline-content {
  padding: 4px 0;
}
.timeline-title {
  font-size: 14px;
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 8px;
}
.timeline-desc {
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 4px;
}
.timeline-stats {
  margin-top: 4px;
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
}
.stat-item {
  font-size: 12px;
  background: #f5f5f5;
  padding: 2px 8px;
  border-radius: 4px;
}
.materials-count {
  margin-top: 16px;
  padding: 8px 12px;
  background: #f0f7ff;
  border-radius: 8px;
  font-size: 13px;
  display: flex;
  align-items: center;
  gap: 6px;
}
</style>
