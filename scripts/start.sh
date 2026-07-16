#!/bin/bash
# ============================================================
# 企业级多Agent智能深度调研系统 - 一键启动脚本
# Enterprise Multi-Agent Intelligent Deep Research System
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "  企业级多Agent智能深度调研系统"
echo "  Enterprise Multi-Agent Research System"
echo "=============================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 检查 .env 文件
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo -e "${YELLOW}[WARN] .env 文件不存在，从 .env.template 复制...${NC}"
    cp "$PROJECT_DIR/.env.template" "$PROJECT_DIR/.env"
    echo -e "${YELLOW}[WARN] 请编辑 .env 文件填入实际的 API Key${NC}"
fi

# 创建必要目录
echo -e "${BLUE}[INFO] 创建数据目录...${NC}"
mkdir -p "$PROJECT_DIR/data/uploads"
mkdir -p "$PROJECT_DIR/data/reports"
mkdir -p "$PROJECT_DIR/data/logs"

# 检查 Docker
if command -v docker &> /dev/null; then
    echo -e "${GREEN}[OK] Docker 已安装${NC}"

    # Docker Compose 方式启动
    echo -e "${BLUE}[INFO] 使用 Docker Compose 启动服务...${NC}"
    cd "$PROJECT_DIR"
    docker compose up -d --build

    echo ""
    echo -e "${GREEN}=============================================="
    echo "  系统启动成功!"
    echo "  后端 API:  http://localhost:8000"
    echo "  API 文档:  http://localhost:8000/docs"
    echo "  前端页面:  http://localhost:5173"
    echo "==============================================${NC}"
else
    echo -e "${YELLOW}[WARN] Docker 未安装，尝试本地启动...${NC}"

    # 检查 Python
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}[ERROR] Python3 未安装，请先安装 Python 3.10+${NC}"
        exit 1
    fi

    # 安装后端依赖
    echo -e "${BLUE}[INFO] 安装后端依赖...${NC}"
    cd "$PROJECT_DIR/backend"
    pip install -r requirements.txt

    # 初始化数据库
    echo -e "${BLUE}[INFO] 初始化数据库...${NC}"
    python3 -c "from db.migrations import run_migrations; import asyncio; asyncio.run(run_migrations())"

    # 启动后端
    echo -e "${BLUE}[INFO] 启动后端服务...${NC}"
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload &
    BACKEND_PID=$!

    # 检查 Node.js
    if command -v npm &> /dev/null; then
        echo -e "${BLUE}[INFO] 安装前端依赖...${NC}"
        cd "$PROJECT_DIR/frontend"
        npm install

        echo -e "${BLUE}[INFO] 启动前端服务...${NC}"
        npm run dev &
        FRONTEND_PID=$!
    else
        echo -e "${YELLOW}[WARN] npm 未安装，跳过前端启动${NC}"
    fi

    echo ""
    echo -e "${GREEN}=============================================="
    echo "  系统启动成功!"
    echo "  后端 API:  http://localhost:8000"
    echo "  API 文档:  http://localhost:8000/docs"
    echo "  后端 PID:  $BACKEND_PID"
    if [ ! -z "$FRONTEND_PID" ]; then
        echo "  前端页面:  http://localhost:5173"
        echo "  前端 PID:  $FRONTEND_PID"
    fi
    echo "  停止服务:  运行 ./scripts/stop.sh"
    echo "==============================================${NC}"

    # 保存 PID
    echo "$BACKEND_PID" > /tmp/research_system_backend.pid
    if [ ! -z "$FRONTEND_PID" ]; then
        echo "$FRONTEND_PID" > /tmp/research_system_frontend.pid
    fi
fi
