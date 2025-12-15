#!/usr/bin/env python
"""
文本框截取可视化脚本
用于调试和查看文本框截取效果
参考: 旋转矩形/main.py
"""

import cv2
import numpy as np
from pathlib import Path


def extract_standard_rect(image, x, y, width, height):
    """提取标准矩形"""
    h, w = image.shape[:2]
    x1 = int(max(0, x))
    y1 = int(max(0, y))
    x2 = int(min(w, x + width))
    y2 = int(min(h, y + height))
    return image[y1:y2, x1:x2]


def extract_rotated_rect(image, center_x, center_y, width, height, angle_rad, debug=False, debug_label=""):
    """
    提取旋转矩形区域（矫正为水平方向）
    方法：
    1. 根据旋转角度计算bbox的四个顶点坐标
    2. 通过坐标大小关系分出四个点的位置
    3. 使用透视变换提取并矫正区域
    """
    import math
    
    # 步骤1: 计算旋转矩形的四个顶点
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    
    # 定义矩形四个角相对于中心的位置（未旋转时）
    # 左上角
    pt_tl = np.array([-width/2, -height/2])
    # 右上角
    pt_tr = np.array([width/2, -height/2])
    # 右下角
    pt_br = np.array([width/2, height/2])
    # 左下角
    pt_bl = np.array([-width/2, height/2])
    
    # 旋转矩阵
    rot_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    # 旋转每个点并平移到中心位置
    tl = rot_matrix @ pt_tl + np.array([center_x, center_y])
    tr = rot_matrix @ pt_tr + np.array([center_x, center_y])
    br = rot_matrix @ pt_br + np.array([center_x, center_y])
    bl = rot_matrix @ pt_bl + np.array([center_x, center_y])
    
    # 步骤2: 根据坐标大小关系分出四个点的位置
    # 逻辑：
    # 1. x最小的两个点为左边的点，x最大的两个点为右边的点
    # 2. 在四个点中，y小的为上面的点（左上、右上），y大的为下面的点（左下、右下）
    
    # 将四个点放入列表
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
    
    # 调试输出
    print(f"排序结果:")
    print(f"  左上(左+y小): {actual_tl}")
    print(f"  左下(左+y大): {actual_bl}")
    print(f"  右上(右+y小): {actual_tr}")
    print(f"  右下(右+y大): {actual_br}")
    
    # 调试：在原图上画出四个点
    if debug:
        debug_img = image.copy()
        points_with_labels = [
            (actual_tl, "0-TL", (0, 255, 0)),      # 左上 - 绿色
            (actual_tr, "1-TR", (255, 0, 0)),      # 右上 - 蓝色
            (actual_br, "2-BR", (0, 0, 255)),      # 右下 - 红色
            (actual_bl, "3-BL", (255, 255, 0))     # 左下 - 青色
        ]
        
        for pt, label, color in points_with_labels:
            x, y = int(pt[0]), int(pt[1])
            # 画圆点
            cv2.circle(debug_img, (x, y), 8, color, -1)
            # 画标签
            cv2.putText(debug_img, label, (x+10, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # 画矩形轮廓
        pts_array = np.array([actual_tl, actual_tr, actual_br, actual_bl], dtype=np.int32)
        cv2.polylines(debug_img, [pts_array], True, (255, 255, 255), 2)
        
        # 保存调试图
        debug_path = Path(OUTPUT_DIR) / Path(IMAGE_PATH).stem / f"debug_{debug_label}.jpg"
        cv2.imwrite(str(debug_path), debug_img)
        print(f"      [调试] 保存标注图: {debug_path.name}")
    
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
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")
    
    # 透视变换
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (int(width), int(height)))
    
    return warped


# ============= 配置区域 =============

# 输入图片路径
IMAGE_PATH = "sjj_2002.jpg"

# 输出目录
OUTPUT_DIR = "crop_visualization"

# 调试模式：在原图上标注四个顶点的位置和顺序
DEBUG_MODE = True

# 文本框配置列表（从JSON中复制过来，angle是弧度制，直接复制即可）
# 每个框可以是标准矩形或旋转矩形
TEXT_BOXES = [
    # 示例1: 标准矩形格式
    # {
    #     "type": "standard",  # 标准矩形
    #     "x": 467.96103473853697,
    #     "y": 1290.2078851414435,
    #     "width": 415.9400910429968,
    #     "height": 85.17138353914243,
    #     "label": "test"
    # },
    
    # 示例2: 旋转矩形格式
    # {
    #     "type": "rotated",  # 旋转矩形
    #     "center_x": 1776.9648123897923,
    #     "center_y": 143.84592373335764,
    #     "width": 1690.2402252952418,
    #     "height": 108.79622758994022,
    #     "angle": 3.0675234584420292,  # 角度（弧度制，从JSON直接复制）
    #     "label": "rotated"
    # },
    {
        "type": "rotated",  # 旋转矩形
        "center_x": 801.373859977656,
        "center_y": 280.68125901708436,
        "width": 864.3618331445817,
        "height": 61.50634770055737,
        "angle": 6.2641601188066085 ,  # 角度（弧度制，从JSON直接复制）
        "label": "rotated_zh"
    },
        {
        "type": "rotated",  # 旋转矩形
        "center_x": 801.373859977656,
        "center_y": 280.68125901708436,
        "width": 864.3618331445817,
        "height": 61.50634770055737,
        "angle": 0,  # 角度（弧度制，从JSON直接复制）
        "label": "rotated_zh_0"
    },
    {
        "type": "rotated",  # 旋转矩形
        "center_x": 590.0072320002408,
        "center_y": 108.80677319838642,
        "width": 287.1795285825997,
        "height": 62.59621444999916,
        "angle": 6.232917680248303,  # 角度（弧度制，从JSON直接复制）
        "label": "rotated_zn"
    },
    # # 注：6.2641601188066085 弧度 ≈ 358.9°, 6.232917680248303 弧度 ≈ 357.1°2.7902723693284814,
    {
        "type": "rotated",  # 旋转矩形
        "center_x": 590.0072320002408,
        "center_y": 108.80677319838642,
        "width": 287.1795285825997,
        "height": 62.59621444999916,
        "angle": 0,  # 角度（弧度制，从JSON直接复制）
        "label": "rotated_zn_0"
    },
    # {
    #     "type": "rotated",  # 旋转矩形
    #     "center_x": 854.8439773583304,
    #     "center_y": 638.546601446438,
    #     "width": 433.3015994899223,
    #     "height": 65.80367005880231,
    #     "angle": 2.7902723693284814,  # 角度（弧度制，从JSON直接复制）
    #     "label": "rotated_zn_0"
    # },

]

# ============= 主程序 =============

def main():
    # 读取图片
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print(f"❌ 无法读取图片: {IMAGE_PATH}")
        return
    
    image_name = Path(IMAGE_PATH).stem
    h, w = image.shape[:2]
    print(f"✅ 读取图片: {IMAGE_PATH} ({w}x{h})")
    
    # 创建输出目录
    output_dir = Path(OUTPUT_DIR) / image_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存原图
    original_path = output_dir / f"000_{image_name}_original.jpg"
    cv2.imwrite(str(original_path), image)
    print(f"✅ 保存原图: {original_path}\n")
    
    # 处理每个文本框
    print(f"开始处理 {len(TEXT_BOXES)} 个文本框...")
    print("="*70)
    
    for idx, box in enumerate(TEXT_BOXES, 1):
        try:
            label = box.get("label", f"box_{idx}")
            box_type = box["type"]
            
            # 提取文本框
            if box_type == "standard":
                cropped = extract_standard_rect(
                    image, box["x"], box["y"], box["width"], box["height"]
                )
                info = f"位置:({box['x']:.0f},{box['y']:.0f}) 尺寸:{box['width']:.0f}x{box['height']:.0f}"
                
            elif box_type == "rotated":
                cropped = extract_rotated_rect(
                    image, box["center_x"], box["center_y"], 
                    box["width"], box["height"], box["angle"],
                    debug=DEBUG_MODE, debug_label=f"{idx:03d}_{label}"
                )
                angle_deg = (box["angle"] * 180 / np.pi) % 360
                info = f"中心:({box['center_x']:.0f},{box['center_y']:.0f}) 尺寸:{box['width']:.0f}x{box['height']:.0f} 角度:{angle_deg:.1f}°"
            
            else:
                print(f"[{idx:02d}] ❌ 未知类型: {box_type}")
                continue
            
            # 保存截取的图片
            safe_label = label.replace("/", "_").replace("\\", "_").replace(":", "_")
            output_path = output_dir / f"{idx:03d}_{image_name}_{safe_label}.jpg"
            cv2.imwrite(str(output_path), cropped)
            
            crop_h, crop_w = cropped.shape[:2]
            print(f"[{idx:02d}] {box_type:8s} | {label:15s} | {info}")
            print(f"      ✅ 截取: {crop_w}x{crop_h} -> {output_path.name}")
            
        except Exception as e:
            print(f"[{idx:02d}] ❌ 处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("="*70)
    print(f"✅ 完成！所有图片保存在: {output_dir.absolute()}")
    print("="*70)


if __name__ == "__main__":
    main()

