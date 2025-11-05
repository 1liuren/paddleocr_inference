#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量 MinerU OCR 处理程序
支持多线程并发处理带旋转角度的文本框
使用 MinerU OCR 引擎进行文本识别
"""

import json
import time
import os
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple
import argparse
from tqdm import tqdm
import traceback
from loguru import logger
from PIL import Image

from mineru_vl_utils import MinerUClient, MinerUSamplingParams


class MinerUOCRProcessor:
    """MinerU OCR 批量处理器"""
    
    def __init__(
        self, 
        server_url: str,
        image_root: str,
        json_root: str,
        output_root: str,
        max_workers: int = 4,
        presence_penalty: float = 1.0,
        frequency_penalty: float = 0.05
    ):
        """
        初始化 MinerU OCR 处理器
        
        Args:
            server_url: MinerU OCR 服务器地址
            image_root: 图片根目录
            json_root: JSON文件根目录
            output_root: 输出结果根目录
            max_workers: 最大线程数
            presence_penalty: presence_penalty 参数
            frequency_penalty: frequency_penalty 参数
        """
        self.server_url = server_url
        self.image_root = Path(image_root)
        self.json_root = Path(json_root)
        self.output_root = Path(output_root)
        self.max_workers = max_workers
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        
        # 创建输出目录
        self.output_root.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"初始化 MinerU OCR 处理器")
        logger.info(f"服务器地址: {self.server_url}")
        logger.info(f"图片根目录: {self.image_root}")
        logger.info(f"JSON根目录: {self.json_root}")
        logger.info(f"输出根目录: {self.output_root}")
        logger.info(f"最大线程数: {self.max_workers}")
    
    def create_client(self) -> MinerUClient:
        """
        创建 MinerU 客户端
        
        Returns:
            MinerUClient 实例
        """
        client = MinerUClient(
            backend="http-client",
            server_url=self.server_url,
            http_timeout=600,
        )
        return client
    
    def create_sampling_params(self) -> MinerUSamplingParams:
        """
        创建采样参数
        
        Returns:
            MinerUSamplingParams 实例
        """
        return MinerUSamplingParams(
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty
        )
    
    def ocr_with_image(self, image: np.ndarray, client: MinerUClient = None) -> Dict:
        """
        使用图片进行 OCR
        
        Args:
            image: OpenCV 图片 (numpy array)
            client: MinerU 客户端（可选）
            
        Returns:
            OCR 结果字典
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
            
            # 返回识别的文本
            return {"rec_texts": [ocr_result] if ocr_result else []}
            
        except Exception as e:
            logger.error(f"OCR 识别异常: {str(e)}")
            return {"error": f"OCR 识别异常: {str(e)}"}
    
    def extract_standard_rect(self, image: np.ndarray, x: float, y: float, width: float, height: float) -> Tuple[np.ndarray, bool]:
        """
        从图片中提取标准矩形区域（无旋转）
        
        Args:
            image: 原始图片
            x: 左上角x坐标
            y: 左上角y坐标
            width: 矩形宽度
            height: 矩形高度
            
        Returns:
            (裁剪后的图片, 是否成功)
        """
        try:
            # 数据验证
            if width <= 0 or height <= 0:
                logger.warning(f"提取标准矩形失败: 矩形尺寸无效 width={width}, height={height}")
                return None, False
            
            # 获取图片尺寸
            h, w = image.shape[:2]
            
            # 转换为整数坐标
            x1 = int(max(0, x))
            y1 = int(max(0, y))
            x2 = int(min(w, x + width))
            y2 = int(min(h, y + height))
            
            # 验证坐标有效性
            if x2 <= x1 or y2 <= y1:
                logger.warning(f"提取标准矩形失败: 坐标无效 x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                return None, False
            
            # 裁剪图片
            cropped = image[y1:y2, x1:x2]
            
            if cropped.size == 0:
                logger.warning(f"提取标准矩形失败: 裁剪区域为空")
                return None, False
            
            return cropped, True
            
        except Exception as e:
            logger.error(f"提取标准矩形失败: {str(e)}")
            return None, False
    
    def extract_rotated_rect(self, image: np.ndarray, center: Dict, size: Dict, angle: float) -> Tuple[np.ndarray, bool]:
        """
        从图片中提取旋转矩形区域
        
        Args:
            image: 原始图片
            center: 中心点坐标 {'x': float, 'y': float}
            size: 矩形大小 {'width': float, 'height': float}
            angle: 旋转角度（弧度制）
            
        Returns:
            (裁剪后的图片, 是否成功)
        """
        try:
            import math
            
            # 数据验证
            if not isinstance(center, dict) or 'x' not in center or 'y' not in center:
                logger.warning(f"提取旋转矩形失败: center数据不完整 {center}")
                return None, False
            
            if not isinstance(size, dict) or 'width' not in size or 'height' not in size:
                logger.warning(f"提取旋转矩形失败: size数据不完整 {size}")
                return None, False
            
            # 中心点坐标
            cx, cy = center['x'], center['y']
            rect_w, rect_h = size['width'], size['height']
            
            # 验证数值有效性
            if rect_w <= 0 or rect_h <= 0:
                logger.warning(f"提取旋转矩形失败: 矩形尺寸无效 width={rect_w}, height={rect_h}")
                return None, False
            
            # 步骤1: 计算旋转矩形的四个顶点
            # 注意：angle 是弧度制
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            
            # 定义矩形四个角相对于中心的位置（未旋转时）
            pt_tl = np.array([-rect_w/2, -rect_h/2])  # 左上角
            pt_tr = np.array([rect_w/2, -rect_h/2])   # 右上角
            pt_br = np.array([rect_w/2, rect_h/2])    # 右下角
            pt_bl = np.array([-rect_w/2, rect_h/2])   # 左下角
            
            # 旋转矩阵
            rot_matrix = np.array([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])
            
            # 旋转每个点并平移到中心位置
            tl = rot_matrix @ pt_tl + np.array([cx, cy])
            tr = rot_matrix @ pt_tr + np.array([cx, cy])
            br = rot_matrix @ pt_br + np.array([cx, cy])
            bl = rot_matrix @ pt_bl + np.array([cx, cy])
            
            # 步骤2: 根据坐标大小关系分出四个点的位置
            # 逻辑：
            # 1. x最小的两个点为左边的点，x最大的两个点为右边的点
            # 2. 在四个点中，y小的为上面的点（左上、右上），y大的为下面的点（左下、右下）
            
            points = [tl, tr, br, bl]
            
            # 按x坐标排序
            points_sorted_x = sorted(points, key=lambda p: p[0])
            
            # 左边两个点（x值较小）
            left_two = points_sorted_x[:2]
            # 右边两个点（x值较大）
            right_two = points_sorted_x[2:]
            
            # 在左边两个点中，按y排序
            left_sorted = sorted(left_two, key=lambda p: p[1])
            actual_tl = left_sorted[0]  # 左上（在左边且y小）
            actual_bl = left_sorted[1]  # 左下（在左边且y大）
            
            # 在右边两个点中，按y排序
            right_sorted = sorted(right_two, key=lambda p: p[1])
            actual_tr = right_sorted[0]  # 右上（在右边且y小）
            actual_br = right_sorted[1]  # 右下（在右边且y大）
            
            # 步骤3: 透视变换
            # 源点：实际的四个角点（顺序：左上、右上、右下、左下）
            src_pts = np.array([
                actual_tl,
                actual_tr,
                actual_br,
                actual_bl
            ], dtype="float32")
            
            # 目标点：标准矩形的四个角（顺序：左上、右上、右下、左下）
            dst_pts = np.array([
                [0, 0],
                [rect_w - 1, 0],
                [rect_w - 1, rect_h - 1],
                [0, rect_h - 1]
            ], dtype="float32")
            
            # 获取透视变换矩阵
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            
            # 应用透视变换
            warped = cv2.warpPerspective(image, M, (int(rect_w), int(rect_h)))
            
            return warped, True
            
        except Exception as e:
            logger.error(f"提取旋转矩形失败: {str(e)}")
            return None, False
    
    def process_single_annotation(self, image_path: Path, annotation: Dict, anno_idx: int, client: MinerUClient = None) -> Dict:
        """
        处理单个标注框
        
        Args:
            image_path: 图片路径
            annotation: 标注信息
            anno_idx: 标注索引
            client: MinerU 客户端（可选）
            
        Returns:
            处理结果
        """
        result = {
            "annotation_index": anno_idx,
            "unique_id": annotation.get("unique_id", ""),
            "track_id": annotation.get("track_id", ""),
            "image_path": str(image_path),
            "box_type": None,  # 框类型: "rotated" 或 "standard"
            "box_info": None,  # 框的详细信息
            "ground_truth": annotation.get("attrs", {}).get("文本框", []),
            "ocr_result": None,
            "error": None
        }
        
        try:
            # 读取图片（支持中文路径）
            if not image_path.exists():
                result["error"] = f"图片不存在: {image_path}"
                return result
            
            # 使用cv2.imdecode支持中文路径
            try:
                with open(image_path, 'rb') as f:
                    image_data = f.read()
                image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                result["error"] = f"读取图片失败: {image_path}, 错误: {str(e)}"
                return result
            
            if image is None:
                result["error"] = f"无法解码图片: {image_path}"
                return result
            
            # 提取文本框区域（支持两种格式）
            shape_data = annotation.get("shape_data", {})
            if not shape_data:
                result["error"] = "shape_data为空"
                return result
            
            # 判断是标准矩形还是旋转矩形
            shape_type = annotation.get("shape", "")
            
            if "center" in shape_data and "size" in shape_data:
                # 旋转矩形格式
                center = shape_data.get("center", {})
                size = shape_data.get("size", {})
                angle = shape_data.get("angle", 0)
                
                if not center or not size:
                    result["error"] = f"shape_data不完整: center={center}, size={size}"
                    return result
                
                # 保存框类型和信息
                result["box_type"] = "rotated"
                result["box_info"] = {
                    "center": {"x": center.get("x"), "y": center.get("y")},
                    "size": {"width": size.get("width"), "height": size.get("height")},
                    "angle": angle  # 角度（度数）
                }
                
                cropped_img, success = self.extract_rotated_rect(image, center, size, angle)
                
                if not success or cropped_img is None:
                    result["error"] = f"提取旋转矩形失败 (unique_id={annotation.get('unique_id')})"
                    return result
                    
            elif "x" in shape_data and "y" in shape_data and "width" in shape_data and "height" in shape_data:
                # 标准矩形格式
                x = shape_data.get("x", 0)
                y = shape_data.get("y", 0)
                width = shape_data.get("width", 0)
                height = shape_data.get("height", 0)
                
                # 保存框类型和信息
                result["box_type"] = "standard"
                result["box_info"] = {
                    "x": x,  # 左上角x坐标
                    "y": y,  # 左上角y坐标
                    "width": width,
                    "height": height
                }
                
                cropped_img, success = self.extract_standard_rect(image, x, y, width, height)
                
                if not success or cropped_img is None:
                    result["error"] = f"提取标准矩形失败 (unique_id={annotation.get('unique_id')})"
                    return result
            else:
                result["error"] = f"shape_data格式不支持: {list(shape_data.keys())}, shape={shape_type}"
                return result
            
            # 调用 MinerU OCR
            ocr_result = self.ocr_with_image(cropped_img, client)
            
            if "error" in ocr_result:
                result["error"] = ocr_result["error"]
            else:
                result["ocr_result"] = ocr_result
            
        except Exception as e:
            result["error"] = f"处理异常: {str(e)}\n{traceback.format_exc()}"
            logger.error(f"处理标注框异常: {str(e)}")
        
        return result
    
    def process_single_json(self, json_path: Path) -> Dict:
        """
        处理单个JSON文件
        
        Args:
            json_path: JSON文件路径
            
        Returns:
            处理结果统计
        """
        stats = {
            "json_path": str(json_path),
            "total_annotations": 0,
            "success": 0,
            "failed": 0,
            "results": []
        }
        
        try:
            # 读取JSON文件
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 获取相对路径（用于保存结果）
            rel_path = json_path.relative_to(self.json_root)
            output_path = self.output_root / rel_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 为这个JSON文件创建一个客户端（线程内复用）
            client = self.create_client()
            
            # 处理每个frame
            for frame in data.get("frames", []):
                frame_name = frame.get("frame_name", "")
                
                # 提取图片相对路径（去掉前缀 "cvapi/annotation/"）
                if "/" in frame_name:
                    parts = frame_name.split("/")
                    # 找到数字开头的部分（如 "2987"）
                    img_rel_path = None
                    for i, part in enumerate(parts):
                        if part.isdigit():
                            img_rel_path = "/".join(parts[i:])
                            break
                    
                    if img_rel_path is None:
                        img_rel_path = frame_name
                else:
                    img_rel_path = frame_name
                
                # 构造完整图片路径
                image_path = self.image_root / img_rel_path
                
                # 获取所有2D标注
                annotations = frame.get("data", {}).get("2D", [])
                
                # 处理每个标注
                for idx, annotation in enumerate(annotations):
                    # 只处理文本框类型的标注
                    if annotation.get("label") == "文本框":
                        stats["total_annotations"] += 1
                        result = self.process_single_annotation(image_path, annotation, idx, client)
                        
                        # 添加原始frame_name信息
                        result["frame_name"] = frame_name
                        
                        stats["results"].append(result)
                        
                        if result["error"] is None:
                            stats["success"] += 1
                        else:
                            stats["failed"] += 1
            
            # 保存结果
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ 完成: {json_path.name} - 成功:{stats['success']}, 失败:{stats['failed']}")
            
        except Exception as e:
            stats["error"] = f"处理JSON文件异常: {str(e)}\n{traceback.format_exc()}"
            logger.error(f"✗ 失败: {json_path.name} - {str(e)}")
        
        return stats
    
    def find_all_json_files(self) -> List[Path]:
        """
        查找所有JSON文件
        
        Returns:
            JSON文件路径列表
        """
        json_files = []
        for json_path in self.json_root.rglob("*.json"):
            json_files.append(json_path)
        return sorted(json_files)
    
    def process_all(self):
        """批量处理所有JSON文件"""
        # 查找所有JSON文件
        json_files = self.find_all_json_files()
        logger.info(f"找到 {len(json_files)} 个JSON文件")
        logger.info(f"并发线程数: {self.max_workers}")
        
        if not json_files:
            logger.warning("未找到JSON文件！")
            return
        
        # 使用线程池并发处理
        total_stats = {
            "total_files": len(json_files),
            "processed_files": 0,
            "total_annotations": 0,
            "total_success": 0,
            "total_failed": 0
        }
        
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_json = {
                executor.submit(self.process_single_json, json_path): json_path
                for json_path in json_files
            }
            
            # 使用tqdm显示进度
            with tqdm(total=len(json_files), desc="处理进度") as pbar:
                for future in as_completed(future_to_json):
                    json_path = future_to_json[future]
                    try:
                        stats = future.result()
                        total_stats["processed_files"] += 1
                        total_stats["total_annotations"] += stats["total_annotations"]
                        total_stats["total_success"] += stats["success"]
                        total_stats["total_failed"] += stats["failed"]
                    except Exception as e:
                        logger.error(f"处理 {json_path} 时发生异常: {str(e)}")
                    finally:
                        pbar.update(1)
        
        elapsed_time = time.time() - start_time
        
        # 打印总结
        print("\n" + "="*60)
        print("批量处理完成！")
        print("="*60)
        print(f"总文件数: {total_stats['total_files']}")
        print(f"处理文件数: {total_stats['processed_files']}")
        print(f"总标注数: {total_stats['total_annotations']}")
        print(f"成功: {total_stats['total_success']}")
        print(f"失败: {total_stats['total_failed']}")
        print(f"总耗时: {elapsed_time:.2f}秒")
        if total_stats['processed_files'] > 0:
            print(f"平均每个文件: {elapsed_time/total_stats['processed_files']:.2f}秒")
        print("="*60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="批量 MinerU OCR 处理程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python batch_mineru_ocr_processor.py \\
    --server_url http://10.10.50.55:30000 \\
    --image_root ./images \\
    --json_root ./annotations \\
    --output_root ./results \\
    --max_workers 4
        """
    )
    
    parser.add_argument(
        "--server_url", 
        type=str, 
        required=True,
        help="MinerU OCR 服务器地址，例如: http://10.10.50.55:30000"
    )
    
    parser.add_argument(
        "--image_root", 
        type=str, 
        required=True,
        help="图片根目录，包含如 2987/高端出境场景采集第1批_20240103/img/ 等子目录"
    )
    
    parser.add_argument(
        "--json_root", 
        type=str, 
        required=True,
        help="JSON文件根目录，例如: 24593文件中文结果"
    )
    
    parser.add_argument(
        "--output_root", 
        type=str, 
        required=True,
        help="输出结果根目录"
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
    
    # 创建处理器
    processor = MinerUOCRProcessor(
        server_url=args.server_url,
        image_root=args.image_root,
        json_root=args.json_root,
        output_root=args.output_root,
        max_workers=args.max_workers,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty
    )
    
    # 执行批量处理
    processor.process_all()


if __name__ == "__main__":
    main()
