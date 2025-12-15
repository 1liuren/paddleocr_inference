#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量OCR处理程序 - 多边形标注版本（MinerU）
支持处理多边形框标注的数据格式，使用MinerU进行识别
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
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

from mineru_vl_utils import MinerUClient, MinerUSamplingParams


class PolygonMinerUOCRProcessor:
    """多边形标注OCR处理器（MinerU版本）"""
    
    def __init__(self, server_url: str, image_root: str, json_root: str, output_root: str, 
                 max_workers: int = 10, verbose: bool = True, 
                 crop_image_root: str = None, 
                 presence_penalty: float = 1.0,
                 frequency_penalty: float = 0.05):
        """
        初始化多边形OCR处理器
        
        Args:
            server_url: OCR服务器地址
            image_root: 图片根目录（本地）
            json_root: JSON文件根目录
            output_root: 输出结果根目录
            max_workers: 最大并发线程数
            verbose: 是否显示详细日志
            crop_image_root: 截取图片保存根目录（可选，如果指定则保存截取的图片）
            presence_penalty: MinerU参数
            frequency_penalty: MinerU参数
        """
        self.server_url = server_url
        self.image_root = Path(image_root)
        self.json_root = Path(json_root)
        self.output_root = Path(output_root)
        self.max_workers = max_workers
        self.verbose = verbose
        self.crop_image_root = Path(crop_image_root) if crop_image_root else None
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        
        # 创建输出目录
        self.output_root.mkdir(parents=True, exist_ok=True)
        
        # 如果指定了截取图片保存目录，创建该目录
        if self.crop_image_root:
            self.crop_image_root.mkdir(parents=True, exist_ok=True)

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
    
    def ocr_with_mineru(self, image_bytes: bytes, client: MinerUClient) -> Dict:
        """
        使用MinerU进行识别
        
        Args:
            image_bytes: 图片字节数据
            client: MinerU客户端实例
            
        Returns:
            OCR结果字典
        """
        try:
            # 将bytes转换为PIL Image
            image = Image.open(io.BytesIO(image_bytes))
            
            # 设置参数
            prompt = "\nText Recognition:"
            sampling_params = self.create_sampling_params()
            
            # 调用 OCR
            ocr_text = client.client.predict(
                image=image,
                prompt=prompt,
                sampling_params=sampling_params,
            )
            
            # 构造返回结果，保持与Paddle版本一致的结构
            # MinerU直接返回文本字符串
            content = ocr_text if ocr_text else ''
            rec_texts = [content] if content else []
            
            return {
                'success': True,
                'content': content,
                'rec_texts': rec_texts
            }
                        
        except Exception as e:
            error_msg = f"MinerU请求异常: {str(e)}"
            return {"error": error_msg}
    
    def extract_polygon_region(self, image: np.ndarray, vertices: List[Dict]) -> Tuple[np.ndarray, bool]:
        """
        从图片中提取多边形区域（支持任意数量的顶点）
        
        统一使用最小外接矩形的方式，直接裁剪矩形区域，避免透视变换导致的畸变。
        
        Args:
            image: 原始图片
            vertices: 多边形顶点列表，每个顶点包含 x, y 坐标（至少3个顶点）
            
        Returns:
            (裁剪后的图片, 是否成功)
        """
        try:
            if not vertices or len(vertices) < 3:
                return None, False
            
            # 提取顶点坐标（支持任意数量的顶点）
            points = np.array([[v['x'], v['y']] for v in vertices], dtype=np.int32)
            
            if self.verbose:
                # print(f"      处理多边形：{len(vertices)} 个顶点")
                pass
            
            # 获取图片尺寸
            img_height, img_width = image.shape[:2]
            
            # 方法1: 使用轴对齐的边界矩形（最简单，无畸变）
            # 获取多边形的轴对齐边界矩形
            x, y, w, h = cv2.boundingRect(points)
            
            # 确保坐标在图片范围内
            x = max(0, x)
            y = max(0, y)
            w = min(w, img_width - x)
            h = min(h, img_height - y)
            
            if w <= 0 or h <= 0:
                return None, False
            
            # 直接裁剪矩形区域（无畸变）
            cropped = image[y:y+h, x:x+w]
            
            return cropped, True
            
        except Exception as e:
            print(f"提取多边形区域失败: {str(e)}")
            if self.verbose:
                print(traceback.format_exc())
            return None, False
    
    def _extract_annotation_image(self, image_path: Path, annotation: Dict, result: Dict, track_id: str = None) -> bytes:
        """
        提取标注框图片（同步操作）
        
        Args:
            image_path: 图片路径
            annotation: 标注信息
            result: 结果字典（会被修改以填充错误信息）
            track_id: 标注ID，用于保存截取图片时的文件名
            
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
            
            vertices = shape_data.get("vertices", [])
            if not vertices:
                result["error"] = "vertices为空"
                return None
            
            # 保存多边形信息
            result["box_type"] = "polygon"
            result["box_info"] = {
                "vertices": [{"x": v.get("x"), "y": v.get("y")} for v in vertices]
            }
            
            # 提取多边形区域
            cropped_img, success = self.extract_polygon_region(image, vertices)
            
            if not success or cropped_img is None:
                result["error"] = f"提取多边形区域失败"
                return None
            
            # 如果指定了截取图片保存目录，保存截取的图片
            if self.crop_image_root and cropped_img is not None:
                try:
                    # 获取图片名（不含扩展名）
                    image_name = image_path.stem
                    # 创建以图片名命名的文件夹
                    crop_dir = self.crop_image_root / image_name
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    
                    # 使用track_id作为文件名，如果没有则使用annotation_index
                    if track_id:
                        crop_filename = f"{track_id}.jpg"
                    else:
                        crop_filename = f"crop_{result.get('annotation_index', 'unknown')}.jpg"
                    
                    crop_file_path = crop_dir / crop_filename
                    # 使用绝对路径，确保路径正确
                    crop_file_path_abs = crop_file_path.resolve()
                    
                    # 检查图片数据是否有效
                    if cropped_img.size == 0:
                        raise ValueError("图片尺寸为0")
                    
                    # 确保图片是BGR格式（3通道）或灰度图（1通道）
                    img_shape = cropped_img.shape
                    
                    # 保存图片
                    cv2.imwrite(str(crop_file_path_abs), cropped_img)
                    
                except Exception as save_error:
                    if self.verbose:
                        print(f"      ⚠️  保存截取图片失败: {str(save_error)}")
            
            # 编码为JPEG
            _, img_encoded = cv2.imencode('.jpg', cropped_img)
            return img_encoded.tobytes()
            
        except Exception as e:
            result["error"] = f"提取图片异常: {str(e)}"
            return None
    
    def parse_image_path(self, main_entry: str) -> str:
        """
        从main_entry中提取图片相对路径（最后两个部分）
        """
        parts = main_entry.replace('\\', '/').split('/')
        if len(parts) >= 2:
            return '/'.join(parts[-2:])
        return main_entry
    
    def process_single_annotation(self, img_bytes: bytes, result: Dict, json_name: str, track_id: str, client: MinerUClient) -> Dict:
        """
        处理单个标注的OCR识别
        """
        if self.verbose:
            print(f"  🔍 [{json_name}] OCR: {track_id}")
        
        ocr_result = self.ocr_with_mineru(img_bytes, client)
        
        if "error" in ocr_result:
            result["error"] = ocr_result["error"]
        else:
            # 提取content字段
            content = ocr_result.get('content', '')
            rec_texts = ocr_result.get('rec_texts', [])
            result["ocr_result"] = {
                "rec_texts": rec_texts if rec_texts else ([content] if content else [])
            }
        
        return result
    
    def process_single_json(self, json_path: Path) -> Dict:
        """
        处理单个JSON文件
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
            
            ocr_tasks = []
            annotations_info = []
            
            if self.verbose:
                print(f"  📊 [{json_path.name}] 开始提取标注框...")
            
            # 处理每个entry
            for entry_idx, entry in enumerate(data.get("entries", [])):
                main_entry = entry.get("main_entry", "")
                if not main_entry:
                    continue
                
                # 提取相对路径（最后两个部分）
                img_rel_path = self.parse_image_path(main_entry)
                image_path = self.image_root / img_rel_path
                
                # 处理每个标注
                instance_anns = entry.get("instance_anns", [])
                for idx, annotation in enumerate(instance_anns):
                    stats["total_annotations"] += 1
                    track_id = annotation.get("track_id", f"idx_{idx}")
                    
                    # 提取文本值
                    ground_truth = []
                    attrs = annotation.get("attrs", [])
                    for attr in attrs:
                        values = attr.get("values", [])
                        ground_truth.extend(values)
                    
                    result = {
                        "entry_index": entry_idx,
                        "annotation_index": idx,
                        "track_id": track_id,
                        "image_path": str(image_path),
                        "main_entry": main_entry,
                        "box_type": None,
                        "box_info": None,
                        "ground_truth": ground_truth,
                        "ocr_result": None,
                        "error": None
                    }
                    
                    # 提取图片
                    img_bytes = self._extract_annotation_image(image_path, annotation, result, track_id)
                    
                    if result["error"] is None and img_bytes is not None:
                        ocr_tasks.append((img_bytes, result, json_path.name, track_id))
                        annotations_info.append(result)
                    else:
                        stats["results"].append(result)
                        stats["failed"] += 1
                        if result["error"] and self.verbose:
                            print(f"  ⚠️  [{json_path.name}] 提取失败: 标注 {track_id} - {result['error']}")
            
            if self.verbose:
                print(f"  ✓ [{json_path.name}] 提取完成，共 {len(ocr_tasks)} 个标注框")
            
            # 执行OCR任务
            if ocr_tasks:
                if self.verbose:
                    print(f"  🚀 [{json_path.name}] 开始OCR识别 (共 {len(ocr_tasks)} 个)...")
                
                # 为当前JSON文件创建客户端
                client = self.create_client()
                
                # 顺序执行OCR任务（MinerU客户端可能不支持多线程共享）
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    future_to_task = {
                        executor.submit(self.process_single_annotation, img_bytes, result.copy(), json_name, track_id, client): 
                        (result, track_id)
                        for img_bytes, result, json_name, track_id in ocr_tasks
                    }
                    
                    # 使用tqdm显示当前文件进度
                    with tqdm(total=len(ocr_tasks), desc=f"  Processing {json_path.name}", leave=False) as pbar:
                        for future in as_completed(future_to_task):
                            original_result, track_id = future_to_task[future]
                            try:
                                processed_result = future.result()
                                
                                # 更新原始结果
                                original_result.update(processed_result)
                                
                                if processed_result.get("error"):
                                    stats["failed"] += 1
                                    error_msg = processed_result["error"]
                                    print(f"  ❌ [{json_path.name}] OCR失败 {track_id}: {error_msg}")
                                else:
                                    stats["success"] += 1
                                
                                stats["results"].append(original_result)
                            except Exception as e:
                                original_result["error"] = f"OCR异常: {str(e)}"
                                stats["failed"] += 1
                                stats["results"].append(original_result)
                                print(f"  ❌ [{json_path.name}] OCR异常 {track_id}: {str(e)}")
                            finally:
                                pbar.update(1)
            
            # 保存结果
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            
            # 总是显示完成信息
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
    
    def process_all(self):
        """批量处理所有JSON文件"""
        json_files = self.find_all_json_files()
        print(f"\n{'='*60}")
        print(f"📋 找到 {len(json_files)} 个JSON文件")
        print(f"🔧 OCR类型: MinerU")
        print(f"🌐 OCR服务器: {self.server_url}")
        print(f"⚡ 处理模式: 多线程并发文件，单文件内顺序处理")
        print(f"🚀 并发线程数: {self.max_workers}")
        print(f"💡 详细日志: {'开启' if self.verbose else '关闭'}")
        if self.crop_image_root:
            print(f"💾 截取图片保存: {self.crop_image_root}")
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
        
        # 使用线程池并发处理文件
        # 提交所有任务
        # future_to_json = {
        #    executor.submit(self.process_single_json, json_path): json_path
        #    for json_path in json_files
        # }
            
        # 使用tqdm显示进度
        with tqdm(total=len(json_files), desc="总进度") as pbar:
            for json_path in json_files:
                try:
                    stats = self.process_single_json(json_path)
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
                    print(f"\n❌ 处理 {json_path} 时发生异常: {str(e)}\n")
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
        
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="批量OCR处理程序 - 多边形标注版本（MinerU）")
    parser.add_argument("--server_url", type=str, default="http://10.10.50.53:30000",
                        help="OCR服务器地址，例如: http://10.10.50.55:30000")
    parser.add_argument("--image_root", type=str, required=True,
                        help="图片根目录")
    parser.add_argument("--json_root", type=str, required=True,
                        help="JSON文件根目录")
    parser.add_argument("--output_root", type=str, required=True,
                        help="输出结果根目录")
    parser.add_argument("--max_workers", type=int, default=4,
                        help="最大并发线程数，默认为4")
    parser.add_argument("--verbose", action="store_true",
                        help="显示详细日志")
    parser.add_argument("--crop_image_root", type=str, default=None,
                        help="截取图片保存根目录")
    parser.add_argument("--presence_penalty", type=float, default=1.0,
                        help="presence_penalty 参数")
    parser.add_argument("--frequency_penalty", type=float, default=0.05,
                        help="frequency_penalty 参数")
    
    args = parser.parse_args()
    
    # 创建处理器并运行
    processor = PolygonMinerUOCRProcessor(
        server_url=args.server_url,
        image_root=args.image_root,
        json_root=args.json_root,
        output_root=args.output_root,
        max_workers=args.max_workers,
        verbose=args.verbose,
        crop_image_root=args.crop_image_root,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty
    )
    
    try:
        processor.process_all()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断程序")
    except Exception as e:
        print(f"\n❌ 程序异常: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

