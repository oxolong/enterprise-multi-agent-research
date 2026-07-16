#!/bin/bash
# ============================================================
# 企业级多Agent智能深度调研系统 - 停止脚本
# Enterprise Multi-Agent Intelligent Deep Research System
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}[INFO] 停止企业级多Agent智能深度调研系统...${NC}"

# Docker Compose 方式停止
if command -v docker &> /dev/null && [ -f "$PROJECT_DIR/docker-compose.yml" ]; then
    cd "$PROJECT_DIR"
    docker compose down 2>/dev/null
    echo -e "${GREEN}[OK] Docker 容器已停止${NC}"
fi

# 本地进程停止
if [ -f /tmp/research_system_backend.pid ]; then
    BACKEND_PID=$(cat /tmp/research_system_backend.pid)
    if kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID"
        echo -e "${GREEN}[OK] 后端进程 (PID: $BACKEND_PID) 已停止${NC}"
    fi
    rm -f /tmp/research_system_backend.pid
fi

if [ -f /tmp/research_system_frontend.pid ]; then
    FRONTEND_PID=$(cat /tmp/research_system_frontend.pid)
    if kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID"
        echo -e "${GREEN}[OK] 前端进程 (PID: $FRONTEND_PID) 已停止${NC}"
    fi
    rm -f /tmp/research_system_frontend.pid
fi

# 清理临时文件
echo -e "${BLUE}[INFO] 清理临时文件...${NC}"
rm -f /tmp/research_system_*.pid

echo -e "${GREEN}[OK] 所有服务已停止${NC}"
