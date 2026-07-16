<!--
  企业级多Agent智能深度调研系统 - 报告预览页
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <div class="report-page">
    <div class="page-header">
      <el-button text @click="$router.push(`/tasks/${taskId}`)">
        <el-icon><ArrowLeft /></el-icon> 返回任务详情
      </el-button>
      <div class="header-actions">
        <el-button type="primary" @click="downloadPdf" :loading="downloading">
          <el-icon><Download /></el-icon> 下载PDF
        </el-button>
        <el-button @click="copyMarkdown">
          <el-icon><CopyDocument /></el-icon> 复制Markdown
        </el-button>
      </div>
    </div>

    <!-- 报告元信息 -->
    <el-card shadow="hover" class="report-meta" v-if="report">
      <el-row :gutter="16">
        <el-col :span="6">
          <div class="meta-item">
            <span class="meta-label">可信度评分</span>
            <el-tag
              :type="credColor(report.credibility_summary?.average_score)"
              size="large"
              effect="dark"
            >
              {{ report.credibility_summary?.average_score || '-' }}/100
            </el-tag>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="meta-item">
            <span class="meta-label">引用来源数</span>
            <strong>{{ report.source_count || 0 }}</strong>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="meta-item">
            <span class="meta-label">审核轮次</span>
            <strong>{{ report.reviewed_count || 0 }} 轮</strong>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="meta-item">
            <span class="meta-label">字数</span>
            <strong>{{ report.word_count || 0 }}</strong>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <!-- Markdown 报告内容 -->
    <el-row :gutter="16" style="margin-top: 16px">
      <el-col :span="18">
        <el-card shadow="hover" class="report-content-card">
          <div class="markdown-body" v-html="renderedMarkdown" v-if="report"></div>
          <el-skeleton v-else :rows="20" animated />
        </el-card>
      </el-col>

      <!-- 来源引用侧栏 -->
      <el-col :span="6">
        <el-card shadow="hover" class="citation-sidebar">
          <template #header>
            <span><el-icon><Link /></el-icon> 来源引用清单</span>
          </template>
          <div v-if="citations.length === 0" class="empty-tip">加载中...</div>
          <div v-for="(cite, idx) in citations" :key="idx" class="citation-item">
            <div class="citation-index">[{{ idx + 1 }}]</div>
            <div class="citation-content">
              <div class="citation-title">{{ cite.title || '未命名来源' }}</div>
              <a :href="cite.url" target="_blank" class="citation-url">{{ cite.url }}</a>
              <div class="citation-meta">
                <el-tag size="small" :type="credColor(cite.credibility)">
                  可信度: {{ cite.credibility || '-' }}
                </el-tag>
              </div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <!-- 引用详情弹窗 -->
    <el-dialog v-model="citationDialogVisible" title="引用来源详情" width="600px">
      <SourceCitation :citation="selectedCitation" v-if="selectedCitation" />
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { useTaskStore } from '@/stores/task'
import { marked } from 'marked'
import { getCitations, downloadReportPdf } from '@/api'
import SourceCitation from '@/components/SourceCitation.vue'

const route = useRoute()
const taskStore = useTaskStore()
const taskId = computed(() => route.params.id)
const report = computed(() => taskStore.currentReport)
const citations = ref([])
const downloading = ref(false)
const citationDialogVisible = ref(false)
const selectedCitation = ref(null)

// 配置 marked
marked.setOptions({
  breaks: true,
  gfm: true,
  headerIds: true
})

const renderedMarkdown = computed(() => {
  if (!report.value?.content) return ''
  return marked(report.value.content)
})

onMounted(async () => {
  try {
    await taskStore.fetchReport(taskId.value)
    const citeResult = await getCitations(taskId.value)
    citations.value = citeResult?.citations || citeResult || []
  } catch (e) {
    console.error('加载报告失败:', e)
  }
})

async function downloadPdf() {
  downloading.value = true
  try {
    const blob = await downloadReportPdf(taskId.value)
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `调研报告_${taskId.value}.pdf`
    a.click()
    URL.revokeObjectURL(url)
  } finally {
    downloading.value = false
  }
}

function copyMarkdown() {
  if (report.value?.content) {
    navigator.clipboard.writeText(report.value.content)
    ElMessage.success('已复制到剪贴板')
  }
}

function credColor(score) {
  if (!score && score !== 0) return 'info'
  if (score >= 80) return 'success'
  if (score >= 60) return 'warning'
  return 'danger'
}
</script>

<style scoped>
.report-page {
  max-width: 1400px;
  margin: 0 auto;
}
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}
.header-actions {
  display: flex;
  gap: 8px;
}
.report-meta {
  margin-bottom: 0;
}
.meta-item {
  text-align: center;
}
.meta-label {
  display: block;
  font-size: 12px;
  color: var(--text-secondary);
  margin-bottom: 4px;
}
.report-content-card {
  min-height: 600px;
}
.citation-sidebar {
  max-height: 80vh;
  overflow-y: auto;
}
.citation-item {
  display: flex;
  gap: 8px;
  padding: 8px 0;
  border-bottom: 1px solid var(--border-color);
}
.citation-index {
  font-weight: 700;
  color: var(--primary-color);
  flex-shrink: 0;
  width: 30px;
}
.citation-title {
  font-size: 13px;
  font-weight: 500;
}
.citation-url {
  font-size: 11px;
  color: var(--text-secondary);
  word-break: break-all;
}
.citation-meta {
  margin-top: 4px;
}
.empty-tip {
  text-align: center;
  color: var(--text-secondary);
  padding: 20px;
}

/* Markdown 渲染样式 */
.markdown-body {
  line-height: 1.8;
  font-size: 15px;
  color: var(--text-primary);
}
.markdown-body :deep(h1) { font-size: 24px; margin: 24px 0 16px; border-bottom: 2px solid #eee; padding-bottom: 8px; }
.markdown-body :deep(h2) { font-size: 20px; margin: 20px 0 12px; }
.markdown-body :deep(h3) { font-size: 17px; margin: 16px 0 10px; }
.markdown-body :deep(p) { margin: 10px 0; }
.markdown-body :deep(blockquote) { border-left: 4px solid #1890ff; padding: 8px 16px; background: #f0f7ff; margin: 12px 0; }
.markdown-body :deep(code) { background: #f5f5f5; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
.markdown-body :deep(pre) { background: #282c34; color: #abb2bf; padding: 16px; border-radius: 8px; overflow-x: auto; }
.markdown-body :deep(table) { border-collapse: collapse; width: 100%; margin: 12px 0; }
.markdown-body :deep(th), .markdown-body :deep(td) { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
.markdown-body :deep(th) { background: #f5f5f5; font-weight: 600; }
.markdown-body :deep(a) { color: var(--primary-color); }
.markdown-body :deep(ul), .markdown-body :deep(ol) { padding-left: 24px; }
.markdown-body :deep(li) { margin: 4px 0; }
</style>
