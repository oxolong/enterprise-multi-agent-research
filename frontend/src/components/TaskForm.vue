<!--
  企业级多Agent智能深度调研系统 - 任务创建表单
  Enterprise Multi-Agent Intelligent Deep Research System
-->
<template>
  <el-form
    ref="formRef"
    :model="form"
    :rules="rules"
    label-width="100px"
    @submit.prevent="handleSubmit"
  >
    <!-- 调研主题 -->
    <el-form-item label="调研主题" prop="topic">
      <el-input
        v-model="form.topic"
        type="textarea"
        :rows="3"
        placeholder="请输入调研主题，例如：2026年中国新能源汽车市场竞争格局分析"
        maxlength="500"
        show-word-limit
      />
    </el-form-item>

    <!-- 调研深度 -->
    <el-form-item label="调研深度" prop="depth">
      <el-radio-group v-model="form.depth">
        <el-radio-button :value="1">快速概览 (1级)</el-radio-button>
        <el-radio-button :value="3">标准深度 (3级)</el-radio-button>
        <el-radio-button :value="5">深度研究 (5级)</el-radio-button>
      </el-radio-group>
      <div class="form-tip">
        深度越高，Agent检索和分析越详尽，报告篇幅越长，Token消耗越大
      </div>
    </el-form-item>

    <!-- 调研方向自定义 -->
    <el-form-item label="调研方向">
      <el-checkbox-group v-model="form.directions">
        <el-checkbox value="market">市场格局</el-checkbox>
        <el-checkbox value="competitor">竞品分析</el-checkbox>
        <el-checkbox value="policy">政策法规</el-checkbox>
        <el-checkbox value="technology">技术趋势</el-checkbox>
        <el-checkbox value="finance">财务数据</el-checkbox>
        <el-checkbox value="user">用户洞察</el-checkbox>
      </el-checkbox-group>
    </el-form-item>

    <!-- 参考文档上传 -->
    <el-form-item label="参考文档">
      <el-upload
        v-model:file-list="fileList"
        :auto-upload="false"
        :limit="10"
        :on-exceed="handleExceed"
        accept=".pdf,.md,.txt,.docx"
        drag
      >
        <el-icon class="el-icon--upload"><UploadFilled /></el-icon>
        <div class="upload-text">
          将文件拖到此处，或<em>点击上传</em>
        </div>
        <template #tip>
          <div class="upload-tip">
            支持 PDF / Markdown / TXT / Word 格式，单文件最大 50MB
          </div>
        </template>
      </el-upload>
    </el-form-item>

    <!-- 高级选项 -->
    <el-collapse>
      <el-collapse-item title="高级选项" name="advanced">
        <el-form-item label="模型偏好">
          <el-radio-group v-model="form.modelPreference">
            <el-radio value="auto">自动路由 (推荐)</el-radio>
            <el-radio value="economy">经济模式 (仅DeepSeek)</el-radio>
            <el-radio value="quality">质量优先 (仅GPT-4o)</el-radio>
          </el-radio-group>
        </el-form-item>
        <el-form-item label="审核轮次">
          <el-slider v-model="form.maxReviewRounds" :min="1" :max="5" show-stops :marks="reviewMarks" />
        </el-form-item>
      </el-collapse-item>
    </el-collapse>

    <!-- 提交按钮 -->
    <el-form-item style="margin-top: 24px">
      <el-button
        type="primary"
        size="large"
        :loading="loading"
        @click="handleSubmit"
        :icon="'VideoPlay'"
      >
        {{ loading ? '正在创建任务...' : '启动智能调研' }}
      </el-button>
      <el-button size="large" @click="resetForm">重置</el-button>
    </el-form-item>
  </el-form>
</template>

<script setup>
import { ref, reactive } from 'vue'

const props = defineProps({
  loading: { type: Boolean, default: false }
})

const emit = defineEmits(['submit'])

const formRef = ref(null)
const fileList = ref([])

const form = reactive({
  topic: '',
  depth: 3,
  directions: ['market', 'competitor', 'policy', 'technology'],
  modelPreference: 'auto',
  maxReviewRounds: 3
})

const reviewMarks = {
  1: '1轮',
  3: '3轮(推荐)',
  5: '5轮'
}

const rules = {
  topic: [
    { required: true, message: '请输入调研主题', trigger: 'blur' },
    { min: 5, message: '调研主题至少5个字符', trigger: 'blur' }
  ],
  depth: [
    { required: true, message: '请选择调研深度', trigger: 'change' }
  ]
}

async function handleSubmit() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return

  const params = {
    topic: form.topic,
    depth: form.depth,
    directions: form.directions,
    model_preference: form.modelPreference,
    max_review_rounds: form.maxReviewRounds,
    documents: fileList.value.map(f => f.raw).filter(Boolean)
  }

  emit('submit', params)
}

function resetForm() {
  formRef.value?.resetFields()
  fileList.value = []
}

function handleExceed() {
  ElMessage.warning('最多上传10个文件')
}
</script>

<style scoped>
.form-tip {
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 4px;
}

.upload-text {
  font-size: 14px;
  color: var(--text-secondary);
}

.upload-tip {
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 4px;
}
</style>
