# ============================================================
# 企业级多Agent智能深度调研系统 - 前端 Dockerfile
# Enterprise Multi-Agent Intelligent Deep Research System
# ============================================================
# 阶段1: 构建
FROM node:20-alpine AS builder

LABEL maintainer="Research System Team"

WORKDIR /app

# 复制依赖文件
COPY package.json package-lock.json* ./

# 安装依赖
RUN npm ci --silent

# 复制源代码
COPY . .

# 构建生产版本
RUN npm run build

# 阶段2: 生产运行 (Nginx)
FROM nginx:alpine

# 复制构建产物
COPY --from=builder /app/dist /usr/share/nginx/html

# 复制 Nginx 配置
COPY nginx.conf /etc/nginx/conf.d/default.conf

# 健康检查
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://localhost:80/health || exit 1

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
