#!/usr/bin/env python
"""
批量OCR处理程序 - 阿里云OCR版本
支持异步并发处理带旋转角度的文本框
"""

import json
import time
import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
from tqdm import tqdm
import traceback
import sys
import asyncio
import warnings
import logging

# 忽略阿里云SDK的调度器警告（退出时的线程池关闭警告）
warnings.filterwarnings("ignore", message=".*cannot schedule new futures after shutdown.*")
logging.getLogger('apscheduler').setLevel(logging.ERROR)

# 导入阿里云OCR
sys.path.append(str(Path(__file__).parent / 'ali_ocr'))
from ali_ocr import Sample


class AliyunOCRProcessor:
    """阿里云OCR处理器"""
    
    def __init__(self, image_root: str, json_root: str, output_root: str, max_workers: int = 10, file_workers: int = 3, lang: str = "ch", verbose: bool = True):
        """
        初始化阿里云OCR处理器
        
        Args:
            image_root: 图片根目录
            json_root: JSON文件根目录
            output_root: 输出结果根目录
            max_workers: OCR请求最大异步并发数
            file_workers: 文件级最大并发数
            lang: OCR识别语言（阿里云OCR会自动识别）
            verbose: 是否显示详细日志
        """
        self.image_root = Path(image_root)
        self.json_root = Path(json_root)
        self.output_root = Path(output_root)
        self.max_workers = max_workers
        self.file_workers = file_workers
        self.lang = lang
        self.verbose = verbose
        
        # 创建输出目录
        self.output_root.mkdir(parents=True, exist_ok=True)
    
    async def ocr_with_aliyun_async(self, image_bytes: bytes) -> Dict:
        """
        使用阿里云OCR进行识别（异步版本）
        
        Args:
            image_bytes: 图片字节数据
            
        Returns:
            OCR结果字典
        """
        try:
            # 直接使用字节数据调用异步API
            result = await Sample.recognize_image_async(image_bytes, verbose=False)
            
            # 提取content字段
            if result and 'content' in result:
                return {
                    'success': True,
                    'content': result['content']
                }
            else:
                return {"error": "阿里云OCR未返回content字段"}
                
        except Exception as e:
            # 获取详细的错误信息
            error_msg = f"阿里云OCR请求异常: {str(e)}"
            
            # 如果是阿里云SDK的异常，尝试获取更多细节
            if hasattr(e, 'message'):
                error_msg += f"\n错误信息: {e.message}"
            if hasattr(e, 'code'):
                error_msg += f"\n错误代码: {e.code}"
            if hasattr(e, 'data') and e.data:
                if isinstance(e.data, dict):
                    recommend = e.data.get('Recommend', '')
                    if recommend:
                        error_msg += f"\n诊断建议: {recommend}"
                    request_id = e.data.get('RequestId', '')
                    if request_id:
                        error_msg += f"\nRequestId: {request_id}"
            
            return {"error": error_msg}
    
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
            if width <= 0 or height <= 0:
                return None, False
            
            h, w = image.shape[:2]
            x1 = int(max(0, x))
            y1 = int(max(0, y))
            x2 = int(min(w, x + width))
            y2 = int(min(h, y + height))
            
            if x2 <= x1 or y2 <= y1:
                return None, False
            
            cropped = image[y1:y2, x1:x2]
            
            if cropped.size == 0:
                return None, False
            
            return cropped, True
            
        except Exception as e:
            print(f"提取标准矩形失败: {str(e)}")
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
            
            if not isinstance(center, dict) or 'x' not in center or 'y' not in center:
                return None, False
            
            if not isinstance(size, dict) or 'width' not in size or 'height' not in size:
                return None, False
            
            cx, cy = center['x'], center['y']
            rect_w, rect_h = size['width'], size['height']
            
            if rect_w <= 0 or rect_h <= 0:
                return None, False
            
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            
            pt_tl = np.array([-rect_w/2, -rect_h/2])
            pt_tr = np.array([rect_w/2, -rect_h/2])
            pt_br = np.array([rect_w/2, rect_h/2])
            pt_bl = np.array([-rect_w/2, rect_h/2])
            
            rot_matrix = np.array([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])
            
            tl = rot_matrix @ pt_tl + np.array([cx, cy])
            tr = rot_matrix @ pt_tr + np.array([cx, cy])
            br = rot_matrix @ pt_br + np.array([cx, cy])
            bl = rot_matrix @ pt_bl + np.array([cx, cy])
            
            points = [tl, tr, br, bl]
            points_sorted_x = sorted(points, key=lambda p: p[0])
            
            left_two = points_sorted_x[:2]
            right_two = points_sorted_x[2:]
            
            left_sorted = sorted(left_two, key=lambda p: p[1])
            actual_tl = left_sorted[0]
            actual_bl = left_sorted[1]
            
            right_sorted = sorted(right_two, key=lambda p: p[1])
            actual_tr = right_sorted[0]
            actual_br = right_sorted[1]
            
            src_pts = np.array([
                actual_tl,
                actual_tr,
                actual_br,
                actual_bl
            ], dtype="float32")
            
            dst_pts = np.array([
                [0, 0],
                [rect_w - 1, 0],
                [rect_w - 1, rect_h - 1],
                [0, rect_h - 1]
            ], dtype="float32")
            
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(image, M, (int(rect_w), int(rect_h)))
            
            return warped, True
            
        except Exception as e:
            print(f"提取旋转矩形失败: {str(e)}")
            return None, False
    
    def _extract_annotation_image(self, image_path: Path, annotation: Dict, result: Dict) -> bytes:
        """
        提取标注框图片（同步操作）
        
        Args:
            image_path: 图片路径
            annotation: 标注信息
            result: 结果字典（会被修改以填充错误信息）
            
        Returns:
            图片字节数据，失败返回None
        """
        try:
            if not image_path.exists():
                result["error"] = f"图片不存在: {image_path}"
                return None
            
            with open(image_path, 'rb') as f:
                image_data = f.read()
            image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
            
            if image is None:
                result["error"] = f"无法解码图片: {image_path}"
                return None
            
            shape_data = annotation.get("shape_data", {})
            if not shape_data:
                result["error"] = "shape_data为空"
                return None
            
            if "center" in shape_data and "size" in shape_data:
                center = shape_data.get("center", {})
                size = shape_data.get("size", {})
                angle = shape_data.get("angle", 0)
                
                if not center or not size:
                    result["error"] = f"shape_data不完整"
                    return None
                
                result["box_type"] = "rotated"
                result["box_info"] = {
                    "center": {"x": center.get("x"), "y": center.get("y")},
                    "size": {"width": size.get("width"), "height": size.get("height")},
                    "angle": angle
                }
                
                cropped_img, success = self.extract_rotated_rect(image, center, size, angle)
                
                if not success or cropped_img is None:
                    result["error"] = f"提取旋转矩形失败"
                    return None
                    
            elif "x" in shape_data and "y" in shape_data and "width" in shape_data and "height" in shape_data:
                x = shape_data.get("x", 0)
                y = shape_data.get("y", 0)
                width = shape_data.get("width", 0)
                height = shape_data.get("height", 0)
                
                result["box_type"] = "standard"
                result["box_info"] = {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height
                }
                
                cropped_img, success = self.extract_standard_rect(image, x, y, width, height)
                
                if not success or cropped_img is None:
                    result["error"] = f"提取标准矩形失败"
                    return None
            else:
                result["error"] = f"shape_data格式不支持"
                return None
            
            _, img_encoded = cv2.imencode('.jpg', cropped_img)
            return img_encoded.tobytes()
            
        except Exception as e:
            result["error"] = f"提取图片异常: {str(e)}"
            return None
    
    async def process_single_json_async(self, json_path: Path, ocr_semaphore: asyncio.Semaphore) -> Dict:
        """
        异步处理单个JSON文件
        
        Args:
            json_path: JSON文件路径
            ocr_semaphore: OCR并发控制信号量
            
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
            if self.verbose:
                print(f"📂 开始处理: {json_path.name}")
            
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            rel_path = json_path.relative_to(self.json_root)
            output_path = self.output_root / rel_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 定义带信号量的OCR包装函数
            async def ocr_with_semaphore(img_bytes_data, anno_id):
                async with ocr_semaphore:
                    if self.verbose:
                        print(f"  🔍 [{json_path.name}] OCR: {anno_id}")
                    result = await self.ocr_with_aliyun_async(img_bytes_data)
                    return result
            
            ocr_tasks = []
            annotations_info = []
            
            if self.verbose:
                print(f"  📊 [{json_path.name}] 开始提取标注框...")
            
            for frame in data.get("frames", []):
                frame_name = frame.get("frame_name", "")
                
                if "/" in frame_name:
                    parts = frame_name.split("/")
                    img_rel_path = None
                    for i, part in enumerate(parts):
                        if part.isdigit():
                            img_rel_path = "/".join(parts[i:])
                            break
                    if img_rel_path is None:
                        img_rel_path = frame_name
                else:
                    img_rel_path = frame_name
                image_path = self.image_root / img_rel_path
                # image_path = img_rel_path
                annotations = frame.get("data", {}).get("2D", [])
                
                for idx, annotation in enumerate(annotations):
                    if annotation.get("label") == "文本框":
                        stats["total_annotations"] += 1
                        unique_id = annotation.get("unique_id", f"idx_{idx}")
                        
                        result = {
                            "annotation_index": idx,
                            "unique_id": unique_id,
                            "track_id": annotation.get("track_id", ""),
                            "image_path": str(image_path),
                            "box_type": None,
                            "box_info": None,
                            "ground_truth": annotation.get("attrs", {}).get("文本框", []),
                            "ocr_result": None,
                            "error": None,
                            "frame_name": frame_name
                        }
                        
                        # 提取图片
                        img_bytes = self._extract_annotation_image(image_path, annotation, result)
                        
                        if result["error"] is None and img_bytes is not None:
                            ocr_tasks.append(ocr_with_semaphore(img_bytes, unique_id))
                            annotations_info.append(result)
                        else:
                            stats["results"].append(result)
                            stats["failed"] += 1
                            if result["error"] and self.verbose:
                                print(f"  ⚠️  [{json_path.name}] 提取失败: 标注 {unique_id} - {result['error']}")
            
            if self.verbose:
                print(f"  ✓ [{json_path.name}] 提取完成，共 {len(ocr_tasks)} 个标注框")
            
            # 异步并发执行所有OCR任务
            if ocr_tasks:
                if self.verbose:
                    print(f"  🚀 [{json_path.name}] 开始OCR识别 (共 {len(ocr_tasks)} 个)...")
                ocr_results = await asyncio.gather(*ocr_tasks, return_exceptions=True)
                
                for result, ocr_result in zip(annotations_info, ocr_results):
                    unique_id = result.get("unique_id", "未知ID")
                    
                    if isinstance(ocr_result, Exception):
                        result["error"] = f"OCR异常: {str(ocr_result)}"
                        stats["failed"] += 1
                        print(f"  ❌ [{json_path.name}] OCR异常 {unique_id}: {str(ocr_result)}")
                    elif "error" in ocr_result:
                        result["error"] = ocr_result["error"]
                        stats["failed"] += 1
                        # 打印错误信息（简化版，避免过长）
                        error_msg = ocr_result["error"]
                        print(f"  ❌ [{json_path.name}] OCR失败 {unique_id}: {error_msg}")
                    else:
                        content = ocr_result.get('content', '')
                        result["ocr_result"] = {
                            "rec_texts": [content] if content else []
                        }
                        stats["success"] += 1
                    
                    stats["results"].append(result)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            
            # 总是显示完成信息（不管verbose设置）
            if stats['failed'] > 0:
                print(f"⚠️  完成: {json_path.name} - ✓{stats['success']} ✗{stats['failed']}")
            else:
                print(f"✅ 完成: {json_path.name} - ✓{stats['success']}")
            
        except Exception as e:
            stats["error"] = f"处理JSON文件异常: {str(e)}\n{traceback.format_exc()}"
            print(f"❌ 失败: {json_path.name} - {str(e)}")
        
        return stats
    
    def find_all_json_files(self) -> List[Path]:
        """查找所有JSON文件"""
        json_files = []
        for json_path in self.json_root.rglob("*.json"):
            json_files.append(json_path)
        return sorted(json_files)
    
    async def process_all_async(self):
        """异步批量处理所有JSON文件"""
        json_files = self.find_all_json_files()
        print(f"\n{'='*60}")
        print(f"📋 找到 {len(json_files)} 个JSON文件")
        print(f"🔧 OCR类型: 阿里云OCR")
        print(f"⚡ 处理模式: 异步并发")
        print(f"🚀 OCR并发数: {self.max_workers} (同时进行的OCR请求)")
        print(f"📂 文件并发数: {self.file_workers} (同时处理的JSON文件)")
        print(f"💡 详细日志: {'开启' if self.verbose else '关闭'}")
        print(f"{'='*60}\n")
        
        if not json_files:
            print("未找到JSON文件！")
            return
        
        total_stats = {
            "total_files": len(json_files),
            "processed_files": 0,
            "total_annotations": 0,
            "total_success": 0,
            "total_failed": 0
        }
        
        start_time = time.time()
        
        # 使用信号量控制OCR请求级别的并发
        ocr_semaphore = asyncio.Semaphore(self.max_workers)
        
        # 使用信号量控制文件级别的并发
        file_semaphore = asyncio.Semaphore(self.file_workers)
        
        async def process_json_with_semaphore(json_path):
            async with file_semaphore:
                return await self.process_single_json_async(json_path, ocr_semaphore)
        
        tasks = [process_json_with_semaphore(json_path) for json_path in json_files]
        
        print(f"🎯 开始批量处理...\n")
        
        with tqdm(total=len(json_files), desc="总进度", position=0) as pbar:
            for coro in asyncio.as_completed(tasks):
                try:
                    stats = await coro
                    total_stats["processed_files"] += 1
                    total_stats["total_annotations"] += stats["total_annotations"]
                    total_stats["total_success"] += stats["success"]
                    total_stats["total_failed"] += stats["failed"]
                    
                    # 更新进度条描述
                    pbar.set_postfix({
                        '已处理': f"{total_stats['processed_files']}/{total_stats['total_files']}",
                        '成功': total_stats['total_success'],
                        '失败': total_stats['total_failed']
                    })
                except Exception as e:
                    print(f"\n❌ 处理时发生异常: {str(e)}\n")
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
        
        if total_stats['total_annotations'] > 0:
            success_rate = (total_stats['total_success'] / total_stats['total_annotations']) * 100
            print(f"成功率: {success_rate:.2f}%")
        
        print(f"总耗时: {elapsed_time:.2f}秒")
        if total_stats['processed_files'] > 0:
            print(f"平均每个文件: {elapsed_time/total_stats['processed_files']:.2f}秒")
        
        if total_stats['total_failed'] > 0:
            print("\n⚠️  提示: 有标注处理失败，请检查上面的错误信息")
            print("   常见问题:")
            print("   1. 网络连接问题（阿里云API调用）")
            print("   2. API密钥配置错误（检查ali_ocr.py中的配置）")
            print("   3. 图片文件损坏或无法读取")
            print("   4. 标注框坐标超出图片范围")
            print("   5. 阿里云API限流或配额不足")
            print("\n   💡 建议: 检查已保存的JSON文件中的error字段查看详细错误信息")
        
        print("="*60)
    
    def process_all(self):
        """批量处理入口"""
        try:
            asyncio.run(self.process_all_async())
        except RuntimeError as e:
            # 忽略退出时的线程池关闭错误（阿里云SDK的定时任务问题）
            if "cannot schedule new futures after shutdown" not in str(e):
                raise


def main():
    parser = argparse.ArgumentParser(description="批量OCR处理程序 - 阿里云OCR版本")
    parser.add_argument("--image_root", type=str, required=True,
                        help="图片根目录")
    parser.add_argument("--json_root", type=str, required=True,
                        help="JSON文件根目录")
    parser.add_argument("--output_root", type=str, required=True,
                        help="输出结果根目录")
    parser.add_argument("--max_workers", type=int, default=20,
                        help="OCR请求最大异步并发数，默认为20（建议10-30）")
    parser.add_argument("--file_workers", type=int, default=3,
                        help="文件级最大并发数，默认为3（建议2-5，避免同时处理过多文件）")
    parser.add_argument("--lang", type=str, default="ch",
                        help='OCR识别语言（阿里云会自动识别），默认为"ch"')
    parser.add_argument("--verbose", action="store_true",
                        help="显示详细日志（包括每个OCR请求的详细信息）")
    
    args = parser.parse_args()
    
    # 创建处理器并运行
    processor = AliyunOCRProcessor(
        image_root=args.image_root,
        json_root=args.json_root,
        output_root=args.output_root,
        max_workers=args.max_workers,
        file_workers=args.file_workers,
        lang=args.lang,
        verbose=args.verbose
    )
    
    try:
        processor.process_all()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断程序")
        print("   已处理的结果已保存到输出目录")
    except Exception as e:
        # 捕获其他异常，但忽略退出时的线程池错误
        if "cannot schedule new futures after shutdown" in str(e):
            # 这是正常的退出清理过程，忽略
            pass
        else:
            print(f"\n❌ 程序异常: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

