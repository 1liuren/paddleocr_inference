#!/usr/bin/env python
"""
JSON数据检查脚本
用于检查JSON标注数据的完整性
"""

import json
import sys
from pathlib import Path

def check_single_json(json_path: Path):
    """检查单个JSON文件的数据完整性"""
    
    print(f"正在检查: {json_path}")
    print("="*60)
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        total_annotations = 0
        text_box_annotations = 0
        incomplete_data = []
        
        for frame_idx, frame in enumerate(data.get("frames", [])):
            frame_name = frame.get("frame_name", "")
            annotations = frame.get("data", {}).get("2D", [])
            
            for anno_idx, annotation in enumerate(annotations):
                total_annotations += 1
                
                # 只检查文本框类型
                if annotation.get("label") == "文本框":
                    text_box_annotations += 1
                    
                    # 检查必要字段
                    issues = []
                    
                    shape_data = annotation.get("shape_data")
                    shape_type = annotation.get("shape", "")
                    
                    if not shape_data:
                        issues.append("shape_data为空")
                    else:
                        # 检查两种格式：标准矩形或旋转矩形
                        has_center_size = "center" in shape_data and "size" in shape_data
                        has_x_y_wh = "x" in shape_data and "y" in shape_data and "width" in shape_data and "height" in shape_data
                        
                        if has_center_size:
                            # 旋转矩形格式
                            center = shape_data.get("center")
                            size = shape_data.get("size")
                            angle = shape_data.get("angle")
                            
                            if not center or not isinstance(center, dict):
                                issues.append(f"center数据异常: {center}")
                            elif 'x' not in center or 'y' not in center:
                                issues.append(f"center缺少x或y: {center}")
                            
                            if not size or not isinstance(size, dict):
                                issues.append(f"size数据异常: {size}")
                            elif 'width' not in size or 'height' not in size:
                                issues.append(f"size缺少width或height: {size}")
                            
                            if angle is None:
                                issues.append("angle为空")
                                
                        elif has_x_y_wh:
                            # 标准矩形格式
                            x = shape_data.get("x")
                            y = shape_data.get("y")
                            width = shape_data.get("width")
                            height = shape_data.get("height")
                            
                            if x is None or y is None:
                                issues.append(f"x或y为空: x={x}, y={y}")
                            
                            if width is None or height is None:
                                issues.append(f"width或height为空: width={width}, height={height}")
                            elif width <= 0 or height <= 0:
                                issues.append(f"width或height无效: width={width}, height={height}")
                        else:
                            issues.append(f"shape_data格式不支持 (shape={shape_type})")
                    
                    attrs = annotation.get("attrs", {})
                    text_content = attrs.get("文本框", [])
                    if not text_content:
                        issues.append("文本框内容为空")
                    
                    if issues:
                        incomplete_data.append({
                            "frame_idx": frame_idx,
                            "frame_name": frame_name,
                            "anno_idx": anno_idx,
                            "unique_id": annotation.get("unique_id", ""),
                            "track_id": annotation.get("track_id", ""),
                            "issues": issues
                        })
        
        # 打印统计信息
        print(f"总标注数: {total_annotations}")
        print(f"文本框标注数: {text_box_annotations}")
        print(f"数据不完整的标注数: {len(incomplete_data)}")
        
        if incomplete_data:
            print("\n数据不完整的标注详情（最多显示10个）:")
            print("-"*60)
            for item in incomplete_data[:10]:
                print(f"\nFrame {item['frame_idx']}: {item['frame_name']}")
                print(f"  标注索引: {item['anno_idx']}")
                print(f"  unique_id: {item['unique_id']}")
                print(f"  track_id: {item['track_id']}")
                print(f"  问题: {', '.join(item['issues'])}")
            
            if len(incomplete_data) > 10:
                print(f"\n... 还有 {len(incomplete_data) - 10} 个数据不完整的标注")
        else:
            print("\n✅ 所有文本框标注数据完整！")
        
        print("="*60)
        
        return {
            "total": total_annotations,
            "text_box": text_box_annotations,
            "incomplete": len(incomplete_data),
            "incomplete_details": incomplete_data
        }
        
    except Exception as e:
        print(f"❌ 检查失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def check_all_json_files(json_root: str, output_file: str = None):
    """检查所有JSON文件"""
    
    json_root = Path(json_root)
    json_files = list(json_root.rglob("*.json"))
    
    if not json_files:
        print(f"❌ 在 {json_root} 中未找到JSON文件")
        return
    
    print(f"找到 {len(json_files)} 个JSON文件\n")
    
    all_stats = {
        "total_files": len(json_files),
        "total_annotations": 0,
        "total_text_box": 0,
        "total_incomplete": 0,
        "files_with_issues": [],  # 有问题的文件列表
        "file_details": []  # 所有文件的详细信息
    }
    
    for json_path in json_files:
        stats = check_single_json(json_path)
        if stats:
            all_stats["total_annotations"] += stats["total"]
            all_stats["total_text_box"] += stats["text_box"]
            all_stats["total_incomplete"] += stats["incomplete"]
            
            # 记录文件详细信息
            file_detail = {
                "file_name": json_path.name,
                "file_path": str(json_path.relative_to(json_root)),
                "total_annotations": stats["total"],
                "text_box_annotations": stats["text_box"],
                "incomplete_count": stats["incomplete"]
            }
            all_stats["file_details"].append(file_detail)
            
            # 如果有问题，加入有问题文件列表
            if stats["incomplete"] > 0:
                all_stats["files_with_issues"].append({
                    "file_name": json_path.name,
                    "file_path": str(json_path.relative_to(json_root)),
                    "incomplete_count": stats["incomplete"],
                    "incomplete_details": stats["incomplete_details"][:5]  # 只保留前5个详细信息
                })
        print()
    
    # 打印总体统计
    print("="*60)
    print("总体统计:")
    print("="*60)
    print(f"总文件数: {all_stats['total_files']}")
    print(f"总标注数: {all_stats['total_annotations']}")
    print(f"文本框标注数: {all_stats['total_text_box']}")
    print(f"数据不完整的标注数: {all_stats['total_incomplete']}")
    print(f"有问题的文件数: {len(all_stats['files_with_issues'])}")
    
    if all_stats['total_incomplete'] > 0:
        incomplete_rate = all_stats['total_incomplete'] / all_stats['total_text_box'] * 100
        print(f"数据不完整率: {incomplete_rate:.2f}%")
        print("\n有问题的文件列表:")
        for file_info in all_stats['files_with_issues']:
            print(f"  - {file_info['file_path']} (不完整标注: {file_info['incomplete_count']})")
        print("\n⚠️  建议检查并修复不完整的标注数据")
    else:
        print("\n✅ 所有文件的数据都完整！")
    
    print("="*60)
    
    # 保存到JSON文件
    if output_file:
        output_path = Path(output_file)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_stats, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 检查结果已保存到: {output_path}")
        print(f"   - 有问题的文件数: {len(all_stats['files_with_issues'])}")
        print(f"   - 文件详情数: {len(all_stats['file_details'])}")
    
    return all_stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="检查JSON标注数据完整性")
    parser.add_argument("--json_path", type=str, 
                        help="单个JSON文件路径（可选）")
    parser.add_argument("--json_root", type=str, default="24593文件中文结果",
                        help="JSON文件根目录，默认为: 24593文件中文结果")
    parser.add_argument("--output_file", type=str, default="JSON数据检查结果.json",
                        help="输出结果的JSON文件路径，默认为: JSON数据检查结果.json")
    
    args = parser.parse_args()
    
    if args.json_path:
        # 检查单个文件
        result = check_single_json(Path(args.json_path))
        
        # 单个文件也可以保存结果
        if args.output_file and result:
            output_path = Path(args.output_file)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\n✅ 检查结果已保存到: {output_path}")
    else:
        # 检查所有文件
        check_all_json_files(args.json_root, args.output_file)

