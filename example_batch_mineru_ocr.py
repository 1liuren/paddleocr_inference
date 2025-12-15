#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MinerU OCR 批量处理使用示例
"""

from batch_mineru_ocr_processor import MinerUOCRProcessor
from loguru import logger

if __name__ == "__main__":
    # ========== 示例 1: 基本使用 ==========
    logger.info("示例 1: 批量处理单个目录中的所有图片")
    
    processor = MinerUOCRProcessor(
        server_url="http://10.10.50.55:30000",
        input_dir=r"E:\gitlab_open\paddleocr\crop_visualization",  # 你的图片目录
        output_file=r"E:\gitlab_open\paddleocr\ocr_results.json",  # 输出结果文件
        max_workers=4,  # 并发线程数
        batch_size=1,   # 每批处理1张图片（使用单图处理模式）
    )
    
    # 开始批量处理（递归搜索子目录）
    results = processor.process_all(recursive=True)
    
    # ========== 示例 2: 高级使用 - 批量处理模式 ==========
    # logger.info("示例 2: 使用批量处理模式")
    # 
    # processor = MinerUOCRProcessor(
    #     server_url="http://10.10.50.55:30000",
    #     input_dir=r"E:\gitlab_open\paddleocr\test_images",
    #     output_file=r"E:\gitlab_open\paddleocr\batch_ocr_results.json",
    #     max_workers=2,      # 2个线程
    #     batch_size=10,      # 每批处理10张图片（使用批量处理模式）
    #     presence_penalty=1.0,
    #     frequency_penalty=0.05
    # )
    # 
    # results = processor.process_all(recursive=False)  # 不递归搜索
    
    # ========== 处理结果 ==========
    # 可以直接访问 results 进行后续处理
    # for result in results:
    #     if result["success"]:
    #         logger.info(f"{result['image_name']}: {result['ocr_text']}")
    #     else:
    #         logger.error(f"{result['image_name']}: {result['error']}")

