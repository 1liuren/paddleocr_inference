#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 MinerU OCR 优化 PaddleOCR 识别结果
读取 ocr_shenyu_1120.json，提取识别框，使用 MinerU 重新识别，保存为新的 JSON
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from loguru import logger
from PIL import Image

from mineru_vl_utils import MinerUClient, MinerUSamplingParams


def format_ocr_result(data):
    """将OCR结果格式化为紧凑的单行JSON格式"""
    formatted_items = []
    for item in data:
        # 使用json.dumps将数组转为紧凑的单行格式
        rec_boxes_str = json.dumps(item["rec_boxes"], ensure_ascii=False)
        rec_texts_str = json.dumps(item["rec_texts"], ensure_ascii=False)
        rec_scores_str = json.dumps(item["rec_scores"], ensure_ascii=False)
        rec_polys_str = json.dumps(item["rec_polys"], ensure_ascii=False)

        # 路径也需要用json.dumps处理以正确转义反斜杠
        image_path_str = json.dumps(item['image_path'], ensure_ascii=False)
        category_str = json.dumps(item['category'], ensure_ascii=False)
        ocr_image_path_str = json.dumps(item.get('ocr_image_path'), ensure_ascii=False)

        formatted_item = f'''  {{
    "image_path": {image_path_str},
    "category": {category_str},
    "ocr_image_path": {ocr_image_path_str},
    "process_time": {item['process_time']:.4f},
    "rec_boxes": {rec_boxes_str},
    "rec_texts": {rec_texts_str},
    "rec_scores": {rec_scores_str},
    "rec_polys": {rec_polys_str}
  }}'''
        formatted_items.append(formatted_item)

    return "[\n" + ",\n".join(formatted_items) + "\n]"


class OCROptimizer:
    """使用 MinerU OCR 优化识别结果"""
    
    def __init__(
        self,
        server_url: str = "http://10.10.50.55:30000",
        max_workers: int = 4,
        presence_penalty: float = 1.0,
        frequency_penalty: float = 0.05
    ):
        """
        初始化 OCR 优化器
        
        Args:
            server_url: MinerU OCR 服务器地址
            max_workers: 最大并发线程数
            presence_penalty: presence_penalty 参数
            frequency_penalty: frequency_penalty 参数
        """
        self.server_url = server_url
        self.max_workers = max_workers
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        
        logger.info(f"初始化 OCR 优化器")
        logger.info(f"服务器地址: {self.server_url}")
        logger.info(f"最大线程数: {self.max_workers}")
    
    def create_client(self) -> MinerUClient:
        """创建 MinerU 客户端"""
        client = MinerUClient(
            backend="http-client",
            server_url=self.server_url,
            http_timeout=600,
        )
        return client
    
    def create_sampling_params(self) -> MinerUSamplingParams:
        """创建采样参数"""
        return MinerUSamplingParams(
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty
        )
    
    def extract_box(self, image: np.ndarray, box: List[int]) -> np.ndarray:
        """
        从图片中提取识别框区域
        
        Args:
            image: 原始图片 (OpenCV格式)
            box: 识别框 [x1, y1, x2, y2]
            
        Returns:
            裁剪后的图片
        """
        x1, y1, x2, y2 = box
        # 确保坐标在图片范围内
        h, w = image.shape[:2]
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(w, int(x2))
        y2 = min(h, int(y2))
        
        if x2 <= x1 or y2 <= y1:
            logger.warning(f"无效的识别框: {box}")
            return None
        
        cropped = image[y1:y2, x1:x2]
        return cropped
    
    def ocr_with_image(self, image: np.ndarray, client: MinerUClient = None) -> str:
        """
        使用图片进行 OCR
        
        Args:
            image: OpenCV 图片 (numpy array)
            client: MinerU 客户端（可选）
            
        Returns:
            识别的文本内容，如果失败返回空字符串
        """
        try:
            # 创建客户端（如果未提供）
            if client is None:
                client = self.create_client()
            
            # 将 OpenCV 图片转换为 PIL Image
            # OpenCV 使用 BGR，PIL 使用 RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            # 设置参数
            prompt = "\nText Recognition:"
            sampling_params = self.create_sampling_params()
            
            # 调用 OCR
            ocr_result = client.client.predict(
                image=pil_image,
                prompt=prompt,
                sampling_params=sampling_params,
            )
            
            return ocr_result if ocr_result else ""
            
        except Exception as e:
            logger.error(f"OCR 识别异常: {str(e)}")
            return ""
    
    def process_single_item(self, item: Dict, client: MinerUClient = None) -> Dict:
        """
        处理单个 JSON 条目
        
        Args:
            item: JSON 条目
            client: MinerU 客户端（可选）
            
        Returns:
            处理后的条目（保持所有原始字段，只更新 rec_texts）
        """
        # 深拷贝，确保不修改原始数据
        result = json.loads(json.dumps(item))
        
        try:
            image_path = Path(item["image_path"])
            
            # 检查图片是否存在
            if not image_path.exists():
                logger.warning(f"图片不存在: {image_path}")
                return result
            
            # 读取图片（支持中文路径）
            try:
                with open(image_path, 'rb') as f:
                    image_data = f.read()
                image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                logger.error(f"读取图片失败: {image_path}, 错误: {str(e)}")
                return result
            
            if image is None:
                logger.error(f"无法解码图片: {image_path}")
                return result
            
            # 创建客户端（如果未提供）
            if client is None:
                client = self.create_client()
            
            # 处理每个识别框
            rec_boxes = item.get("rec_boxes", [])
            original_texts = item.get("rec_texts", [])
            rec_texts = []
            
            logger.info(f"处理图片: {image_path.name}, 识别框数量: {len(rec_boxes)}")
            
            for i, box in enumerate(rec_boxes):
                # 提取识别框区域
                cropped_img = self.extract_box(image, box)
                
                if cropped_img is None or cropped_img.size == 0:
                    # 如果裁剪失败，保留原始文本
                    original_text = original_texts[i] if i < len(original_texts) else ""
                    rec_texts.append(original_text)
                    logger.warning(f"识别框 {i} 裁剪失败，保留原始文本")
                    continue
                
                # 使用 MinerU 进行 OCR
                ocr_text = self.ocr_with_image(cropped_img, client)
                
                if ocr_text:
                    rec_texts.append(ocr_text)
                else:
                    # 如果 OCR 失败，保留原始文本
                    original_text = original_texts[i] if i < len(original_texts) else ""
                    rec_texts.append(original_text)
                    logger.warning(f"识别框 {i} OCR 失败，保留原始文本")
            
            # 更新结果（只更新 rec_texts，其他字段保持不变）
            result["rec_texts"] = rec_texts
            
            # 确保 rec_texts 的数量与 rec_boxes 一致
            if len(rec_texts) != len(rec_boxes):
                logger.warning(f"识别文本数量 ({len(rec_texts)}) 与识别框数量 ({len(rec_boxes)}) 不一致")
                # 补齐或截断
                while len(rec_texts) < len(rec_boxes):
                    rec_texts.append("")
                result["rec_texts"] = rec_texts[:len(rec_boxes)]
            
        except Exception as e:
            logger.error(f"处理条目异常: {str(e)}")
            # 发生异常时返回原始条目
            return item
        
        return result
    
    def process_json_file(
        self,
        input_json_path: str,
        output_json_path: str
    ):
        """
        处理整个 JSON 文件
        
        Args:
            input_json_path: 输入 JSON 文件路径
            output_json_path: 输出 JSON 文件路径
        """
        logger.info(f"读取输入文件: {input_json_path}")
        
        # 读取输入 JSON
        with open(input_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            logger.error("输入 JSON 格式错误：应该是数组格式")
            return
        
        logger.info(f"共 {len(data)} 个条目需要处理")
        
        # 创建输出目录
        output_path = Path(output_json_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 使用线程池并发处理
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 为每个线程创建一个客户端（线程内复用）
            import threading
            clients = {}
            
            def get_client():
                thread_id = threading.current_thread().ident
                if thread_id not in clients:
                    clients[thread_id] = self.create_client()
                return clients[thread_id]
            
            # 提交所有任务
            future_to_item = {
                executor.submit(self.process_single_item, item, get_client()): (i, item)
                for i, item in enumerate(data)
            }
            
            # 使用tqdm显示进度
            with tqdm(total=len(data), desc="处理进度") as pbar:
                for future in as_completed(future_to_item):
                    idx, item = future_to_item[future]
                    try:
                        result = future.result()
                        results.append((idx, result))
                    except Exception as e:
                        logger.error(f"处理条目 {idx} 时发生异常: {str(e)}")
                        results.append((idx, item))  # 发生异常时保留原始条目
                    finally:
                        pbar.update(1)
        
        # 按原始顺序排序
        results.sort(key=lambda x: x[0])
        output_data = [result for _, result in results]
        
        # 保存结果
        logger.info(f"保存结果到: {output_json_path}")
        formatted_content = format_ocr_result(output_data)
        with open(output_json_path, 'w', encoding='utf-8') as f:
            f.write(formatted_content)
        
        logger.info(f"处理完成！共处理 {len(output_data)} 个条目")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="使用 MinerU OCR 优化 PaddleOCR 识别结果",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python optimize_ocr_with_mineru.py \\
    --input ocr_shenyu_1120.json \\
    --output ocr_shenyu_1120_mineru.json \\
    --server_url http://10.10.50.55:30000 \\
    --max_workers 4
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="输入 JSON 文件路径"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="输出 JSON 文件路径"
    )
    
    parser.add_argument(
        "--server_url",
        type=str,
        default="http://10.10.50.53:30000",
        help="MinerU OCR 服务器地址（默认: http://10.10.50.55:30000）"
    )
    
    parser.add_argument(
        "--max_workers",
        type=int,
        default=4,
        help="最大并发线程数（默认: 4）"
    )
    
    parser.add_argument(
        "--presence_penalty",
        type=float,
        default=1.0,
        help="presence_penalty 参数（默认: 1.0）"
    )
    
    parser.add_argument(
        "--frequency_penalty",
        type=float,
        default=0.05,
        help="frequency_penalty 参数（默认: 0.05）"
    )
    
    args = parser.parse_args()
    
    # 创建优化器
    optimizer = OCROptimizer(
        server_url=args.server_url,
        max_workers=args.max_workers,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty
    )
    
    # 处理 JSON 文件
    optimizer.process_json_file(
        input_json_path=args.input,
        output_json_path=args.output
    )


if __name__ == "__main__":
    main()

