#!/usr/bin/env bash
# 检查服务状态脚本

echo "=== 检查服务状态 ==="
echo ""

# 检查端口是否被占用
echo "1. 检查端口占用情况："
if command -v netstat &> /dev/null; then
    echo "   端口 8000 (代理服务):"
    netstat -tuln | grep :8000 || echo "   未监听"
    echo "   端口 18000 (Triton 内部):"
    netstat -tuln | grep :18000 || echo "   未监听"
elif command -v ss &> /dev/null; then
    echo "   端口 8000 (代理服务):"
    ss -tuln | grep :8000 || echo "   未监听"
    echo "   端口 18000 (Triton 内部):"
    ss -tuln | grep :18000 || echo "   未监听"
else
    echo "   无法检查端口（需要 netstat 或 ss 命令）"
fi

echo ""
echo "2. 检查服务健康状态："
echo "   代理服务健康检查:"
if curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "   ✅ 代理服务运行正常"
    curl -s http://localhost:8000/health | python3 -m json.tool 2>/dev/null || curl -s http://localhost:8000/health
else
    echo "   ❌ 代理服务未响应"
fi

echo ""
echo "   Triton Server 健康检查:"
if curl -s http://localhost:18000/v2/health/ready > /dev/null 2>&1; then
    echo "   ✅ Triton Server 运行正常"
else
    echo "   ❌ Triton Server 未响应"
fi

echo ""
echo "3. 检查模型状态:"
if curl -s http://localhost:8000/model/status > /dev/null 2>&1; then
    echo "   模型状态:"
    curl -s http://localhost:8000/model/status | python3 -m json.tool 2>/dev/null || curl -s http://localhost:8000/model/status
else
    echo "   ❌ 无法获取模型状态"
fi

echo ""
echo "4. 检查 Docker 容器:"
if command -v docker &> /dev/null; then
    docker ps | grep paddleocr || echo "   未找到 paddleocr 容器"
    echo ""
    echo "   容器日志（最后20行）:"
    docker logs --tail 20 paddleocr-server 2>&1 || echo "   无法获取日志"
else
    echo "   Docker 未安装或不可用"
fi

echo ""
echo "=== 检查完成 ==="

