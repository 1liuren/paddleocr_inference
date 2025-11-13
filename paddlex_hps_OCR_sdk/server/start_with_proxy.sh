#!/usr/bin/env bash

set -e

export LANG='C.UTF-8'
export PADDLEX_HPS_LOGGING_LEVEL='INFO'

export PADDLEX_HPS_PIPELINE_CONFIG_PATH="${PADDLEX_HPS_PIPELINE_CONFIG_PATH:-$(realpath pipeline_config.yaml)}"

readonly MODEL_REPO_DIR=/paddlex/var/paddlex_model_repo

rm -rf "${MODEL_REPO_DIR}"

cp -r model_repo "${MODEL_REPO_DIR}"

find "${MODEL_REPO_DIR}" -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' dir_; do
    if [ -f "${dir_}/config_${PADDLEX_HPS_DEVICE_TYPE}.pbtxt" ]; then
        cp -f "${dir_}/config_${PADDLEX_HPS_DEVICE_TYPE}.pbtxt" "${dir_}/config.pbtxt"
    fi
done

if [ -d shared_mods ]; then
    export PYTHONPATH="$(realpath shared_mods):${PYTHONPATH}"
fi

# Triton Server 内部端口（不对外暴露）
TRITON_INTERNAL_HTTP_PORT="${TRITON_INTERNAL_HTTP_PORT:-18000}"
TRITON_INTERNAL_GRPC_PORT="${TRITON_INTERNAL_GRPC_PORT:-18001}"
TRITON_INTERNAL_METRICS_PORT="${TRITON_INTERNAL_METRICS_PORT:-18002}"

# 代理服务端口（客户端使用的端口）
PROXY_HTTP_PORT="${PROXY_HTTP_PORT:-8000}"
PROXY_GRPC_PORT="${PROXY_GRPC_PORT:-8001}"

# 启动 Triton Server（后台运行，使用内部端口）
echo "启动 Triton Server（内部端口: ${TRITON_INTERNAL_HTTP_PORT}）..."
tritonserver \
    --model-repository="${MODEL_REPO_DIR}" \
    --backend-config=python,shm-default-byte-size=104857600,shm-growth-byte-size=10485760 \
    --log-info=1 \
    --log-warning=1 \
    --log-error=1 \
    --model-control-mode=explicit \
    --http-port=${TRITON_INTERNAL_HTTP_PORT} \
    --grpc-port=${TRITON_INTERNAL_GRPC_PORT} \
    --metrics-port=${TRITON_INTERNAL_METRICS_PORT} &

TRITON_PID=$!

# 等待 Triton Server 启动
echo "等待 Triton Server 启动..."
for i in {1..30}; do
    if curl -s http://localhost:${TRITON_INTERNAL_HTTP_PORT}/v2/health/ready > /dev/null 2>&1; then
        echo "Triton Server 已就绪（内部端口: ${TRITON_INTERNAL_HTTP_PORT}）"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "警告: Triton Server 启动超时"
    fi
    sleep 1
done

# 安装代理服务依赖（如果需要）
if [ -f requirements_proxy.txt ]; then
    echo "安装代理服务依赖..."
    pip install -q -r requirements_proxy.txt || echo "警告: 依赖安装失败，可能已存在"
fi

# 启动代理服务（前台运行，作为主进程，监听客户端端口）
echo "启动模型代理服务（监听端口: ${PROXY_HTTP_PORT}）..."
export TRITON_HTTP_URL="http://localhost:${TRITON_INTERNAL_HTTP_PORT}"
export TRITON_GRPC_URL="localhost:${TRITON_INTERNAL_GRPC_PORT}"
export MODEL_NAME="${MODEL_NAME:-ocr}"
# 确保代理服务监听在客户端使用的端口（8000）
export PROXY_PORT="${PROXY_HTTP_PORT}"
export IDLE_TIMEOUT="${IDLE_TIMEOUT:-300}"

# 确保代理脚本可执行
chmod +x model_proxy.py

# 运行代理服务（作为主进程）
exec python3 model_proxy.py

