# ============================================================
# 企业级多Agent智能深度调研系统 - 后端 Dockerfile
# Enterprise Multi-Agent Intelligent Deep Research System
# ============================================================
FROM python:3.10-slim

LABEL maintainer="Research System Team"
LABEL description="Enterprise Multi-Agent Intelligent Deep Research System - Backend"

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# 安装系统依赖 (PyMuPDF + WeasyPrint 需要的库)
RUN apt-get update && apt-get install -y --no-install-recommends \
    # PyMuPDF 依赖
    libmupdf-dev \
    # WeasyPrint 依赖 (PDF生成)
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libffi-dev \
    libcairo2 \
    libgdk-pixbuf2.0-0 \
    libpangocairo-1.0-0 \
    # 基础工具
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建数据目录
RUN mkdir -p /app/data/uploads /app/data/reports /app/data/logs

# 创建非 root 用户
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
