#!/usr/bin/env python3
"""
模型代理服务：实现动态显存占用
- 在没有请求时不加载模型，不占用显存
- 当请求到来时自动加载模型
- 支持模型自动卸载（可选）
"""

import os
import sys
import time
import json
import logging
import requests
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import signal

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Triton Server 配置
TRITON_HTTP_URL = os.getenv('TRITON_HTTP_URL', 'http://localhost:8000')
TRITON_GRPC_URL = os.getenv('TRITON_GRPC_URL', 'localhost:8001')
MODEL_NAME = os.getenv('MODEL_NAME', 'ocr')
PROXY_PORT = int(os.getenv('PROXY_PORT', '8003'))
IDLE_TIMEOUT = int(os.getenv('IDLE_TIMEOUT', '300'))  # 5分钟无请求后卸载模型（0表示不卸载）

# 全局状态
model_loaded = False
model_loading_lock = threading.Lock()
last_request_time = None
unload_timer = None


def check_model_status():
    """检查模型是否已加载"""
    try:
        response = requests.get(f"{TRITON_HTTP_URL}/v2/models/{MODEL_NAME}", timeout=5)
        if response.status_code == 200:
            model_info = response.json()
            # 检查模型状态
            if 'versions' in model_info:
                return True
        return False
    except Exception as e:
        logger.debug(f"检查模型状态失败: {e}")
        return False


def load_model():
    """加载模型"""
    global model_loaded
    try:
        logger.info(f"正在加载模型: {MODEL_NAME}")
        response = requests.post(
            f"{TRITON_HTTP_URL}/v2/repository/models/{MODEL_NAME}/load",
            timeout=300  # 5分钟超时
        )
        if response.status_code == 200:
            model_loaded = True
            logger.info(f"模型 {MODEL_NAME} 加载成功")
            return True
        else:
            logger.error(f"加载模型失败: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        logger.error(f"加载模型异常: {e}")
        return False


def unload_model():
    """卸载模型"""
    global model_loaded
    try:
        logger.info(f"正在卸载模型: {MODEL_NAME}")
        response = requests.post(
            f"{TRITON_HTTP_URL}/v2/repository/models/{MODEL_NAME}/unload",
            timeout=60
        )
        if response.status_code == 200:
            model_loaded = False
            logger.info(f"模型 {MODEL_NAME} 卸载成功")
            return True
        else:
            logger.warning(f"卸载模型失败: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        logger.warning(f"卸载模型异常: {e}")
        return False


def ensure_model_loaded():
    """确保模型已加载（如果未加载则加载）"""
    global model_loaded, last_request_time, unload_timer
    
    with model_loading_lock:
        if not model_loaded:
            if not check_model_status():
                if not load_model():
                    return False
            else:
                model_loaded = True
        
        # 更新最后请求时间
        last_request_time = time.time()
        
        # 取消之前的卸载定时器
        if unload_timer is not None:
            unload_timer.cancel()
        
        # 如果设置了空闲超时，启动新的卸载定时器
        if IDLE_TIMEOUT > 0:
            def schedule_unload():
                global unload_timer
                time.sleep(IDLE_TIMEOUT)
                # 再次检查是否仍然空闲
                if last_request_time and (time.time() - last_request_time) >= IDLE_TIMEOUT:
                    logger.info(f"模型空闲超过 {IDLE_TIMEOUT} 秒，准备卸载")
                    unload_model()
            
            unload_timer = threading.Timer(IDLE_TIMEOUT, schedule_unload)
            unload_timer.daemon = True
            unload_timer.start()
        
        return True


class ModelProxyHandler(BaseHTTPRequestHandler):
    """HTTP 请求处理器"""
    
    def log_message(self, format, *args):
        """自定义日志格式"""
        logger.info(f"{self.address_string()} - {format % args}")
    
    def do_GET(self):
        """处理 GET 请求（健康检查、模型状态等）"""
        parsed_path = urlparse(self.path)
        
        # 健康检查
        if parsed_path.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                'status': 'healthy',
                'model_loaded': model_loaded,
                'model_name': MODEL_NAME
            }
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
            return
        
        # 模型状态
        if parsed_path.path == '/model/status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            is_loaded = check_model_status()
            response = {
                'model_name': MODEL_NAME,
                'loaded': is_loaded,
                'triton_url': TRITON_HTTP_URL
            }
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
            return
        
        # 加载模型
        if parsed_path.path == '/model/load':
            if ensure_model_loaded():
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                response = {'status': 'success', 'message': f'模型 {MODEL_NAME} 已加载'}
            else:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                response = {'status': 'error', 'message': '模型加载失败'}
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
            return
        
        # 卸载模型
        if parsed_path.path == '/model/unload':
            if unload_model():
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                response = {'status': 'success', 'message': f'模型 {MODEL_NAME} 已卸载'}
            else:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                response = {'status': 'error', 'message': '模型卸载失败'}
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
            return
        
        # 其他请求转发到 Triton
        self._forward_request()
    
    def do_POST(self):
        """处理 POST 请求（推理请求）"""
        # 确保模型已加载
        if not ensure_model_loaded():
            self.send_response(503)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                'error': '模型加载失败，请稍后重试',
                'error_code': 'MODEL_LOAD_FAILED'
            }
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
            return
        
        # 转发请求到 Triton
        self._forward_request()
    
    def _forward_request(self):
        """转发请求到 Triton Server"""
        try:
            # 读取请求体
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length) if content_length > 0 else None
            
            # 构建转发 URL
            target_url = f"{TRITON_HTTP_URL}{self.path}"
            if self.path.startswith('/v2/models/'):
                # 直接转发到 Triton
                pass
            else:
                # 如果不是标准 Triton API，可能需要转换路径
                # 这里假设客户端直接调用 Triton API
                pass
            
            # 转发请求
            headers = dict(self.headers)
            headers.pop('Host', None)
            headers.pop('Connection', None)
            
            response = requests.request(
                method=self.command,
                url=target_url,
                headers=headers,
                data=body,
                timeout=300,
                stream=False
            )
            
            # 返回响应
            self.send_response(response.status_code)
            for key, value in response.headers.items():
                if key.lower() not in ['connection', 'transfer-encoding']:
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(response.content)
            
        except requests.exceptions.ConnectionError:
            self.send_response(503)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                'error': '无法连接到 Triton Server',
                'error_code': 'TRITON_CONNECTION_ERROR'
            }
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))
        except Exception as e:
            logger.error(f"转发请求失败: {e}")
            self.send_response(500)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            response = {
                'error': f'请求处理失败: {str(e)}',
                'error_code': 'PROXY_ERROR'
            }
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))


def signal_handler(sig, frame):
    """处理退出信号"""
    logger.info("收到退出信号，正在关闭代理服务...")
    if IDLE_TIMEOUT > 0 and model_loaded:
        logger.info("卸载模型...")
        unload_model()
    sys.exit(0)


def main():
    """主函数"""
    global model_loaded
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("=" * 60)
    logger.info("模型代理服务启动")
    logger.info(f"Triton HTTP URL: {TRITON_HTTP_URL}")
    logger.info(f"模型名称: {MODEL_NAME}")
    logger.info(f"代理端口: {PROXY_PORT}")
    logger.info(f"空闲超时: {IDLE_TIMEOUT} 秒 ({'启用' if IDLE_TIMEOUT > 0 else '禁用'}自动卸载)")
    logger.info("=" * 60)
    
    # 检查 Triton Server 是否可用
    try:
        response = requests.get(f"{TRITON_HTTP_URL}/v2/health/ready", timeout=5)
        if response.status_code == 200:
            logger.info("Triton Server 已就绪")
        else:
            logger.warning(f"Triton Server 未就绪: {response.status_code}")
    except Exception as e:
        logger.warning(f"无法连接到 Triton Server: {e}")
        logger.warning("请确保 Triton Server 已启动")
    
    # 启动 HTTP 服务器
    server = HTTPServer(('0.0.0.0', PROXY_PORT), ModelProxyHandler)
    logger.info(f"代理服务监听在端口 {PROXY_PORT}")
    logger.info(f"健康检查: http://localhost:{PROXY_PORT}/health")
    logger.info(f"模型状态: http://localhost:{PROXY_PORT}/model/status")
    logger.info(f"手动加载: http://localhost:{PROXY_PORT}/model/load")
    logger.info(f"手动卸载: http://localhost:{PROXY_PORT}/model/unload")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在关闭...")
    finally:
        server.shutdown()
        if model_loaded:
            unload_model()


if __name__ == '__main__':
    main()

