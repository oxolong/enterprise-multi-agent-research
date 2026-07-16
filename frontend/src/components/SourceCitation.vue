<!--
  企业级多Agent智能深度调研系统 - 来源引用详情弹窗
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="source-citation">
    <el-descriptions :column="1" border size="small">
      <el-descriptions-item label="来源标题">
        {{ citation.title || '未命名来源' }}
      </el-descriptions-item>
      <el-descriptions-item label="URL">
        <a :href="citation.url" target="_blank" rel="noopener">{{ citation.url }}</a>
      </el-descriptions-item>
      <el-descriptions-item label="来源类型">
        <el-tag size="small">{{ sourceTypeText(citation.source_type) }}</el-tag>
      </el-descriptions-item>
      <el-descriptions-item label="权威分数">
        <el-progress
          :percentage="citation.authority_score || 0"
          :color="credColor(citation.authority_score)"
          :stroke-width="8"
        />
      </el-descriptions-item>
      <el-descriptions-item label="可信度评分">
        <el-tag :type="credColorTag(citation.credibility)" size="large" effect="dark">
          {{ citation.credibility || '-' }}/100
        </el-tag>
      </el-descriptions-item>
      <el-descriptions-item label="获取时间">
        {{ formatDate(citation.fetched_at) }}
      </el-descriptions-item>
      <el-descriptions-item label="发布日期" v-if="citation.publish_date">
        {{ citation.publish_date }}
      </el-descriptions-item>
    </el-descriptions>

    <el-divider>内容摘要</el-divider>
    <div class="citation-content">
      {{ citation.snippet || citation.content || '暂无摘要' }}
    </div>
  </div>
</template>

<script setup>
defineProps({
  citation: { type: Object, default: () => ({}) }
})

function sourceTypeText(type) {
  const map = { web: '网页', document: '文档', knowledge_base: '知识库', official: '官方报告' }
  return map[type] || type || '未知'
}

function credColor(score) {
  if (!score) return '#d9d9d9'
  if (score >= 80) return '#52c41a'
  if (score >= 60) return '#faad14'
  return '#f5222d'
}

function credColorTag(score) {
  if (!score) return 'info'
  if (score >= 80) return 'success'
  if (score >= 60) return 'warning'
  return 'danger'
}

function formatDate(d) {
  if (!d) return '-'
  return new Date(d).toLocaleString('zh-CN')
}
</script>

<style scoped>
.source-citation {
  padding: 4px 0;
}
.citation-content {
  max-height: 300px;
  overflow-y: auto;
  background: #fafafa;
  padding: 12px;
  border-radius: 6px;
  font-size: 13px;
  line-height: 1.8;
  white-space: pre-wrap;
}
</style>
