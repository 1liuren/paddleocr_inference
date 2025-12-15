#!/usr/bin/env python
"""
PaddleX Triton Server HTTP 客户端示例
演示如何通过 HTTP 方式调用 OCR 服务
"""

import json
import base64
import requests
import time
import pathlib
import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def compact_json_dumps(obj, indent=4, level=0):
    """
    递归格式化JSON，列表内容在一行显示
    适用于任何JSON数据结构
    """
    indent_str = ' ' * (indent * level)
    next_indent_str = ' ' * (indent * (level + 1))
    
    if isinstance(obj, dict):
        if not obj:
            return '{}'
        items = []
        for key, value in obj.items():
            key_str = json.dumps(key, ensure_ascii=False)
            value_str = compact_json_dumps(value, indent, level + 1)
            items.append(f'{next_indent_str}{key_str}: {value_str}')
        return '{\n' + ',\n'.join(items) + f'\n{indent_str}}}'
    
    elif isinstance(obj, list):
        if not obj:
            return '[]'
        # 检查是否为简单列表（数字、字符串等基本类型）
        if all(isinstance(item, (int, float, str, bool, type(None))) for item in obj):
            # 简单列表在一行显示
            items_str = ', '.join(json.dumps(item, ensure_ascii=False) for item in obj)
            return f'[{items_str}]'
        else:
            # 复杂列表（包含字典或列表）分行显示
            items = []
            for item in obj:
                item_str = compact_json_dumps(item, indent, level + 1)
                items.append(f'{next_indent_str}{item_str}')
            return '[\n' + ',\n'.join(items) + f'\n{indent_str}]'
    
    else:
        # 基本类型直接序列化
        return json.dumps(obj, ensure_ascii=False)


def ocr_with_local_file(server_url, image_path, visualize=False):
    """使用本地图片文件进行 OCR"""
    
    # 读取并编码图片
    with open(image_path, "rb") as f:
        image_bytes = f.read()
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
    
    # 构造请求体
    request_body = {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": [
                    json.dumps({
                        "file": image_base64,
                        "fileType": 1,  # 1 表示图片，0 表示 PDF
                        "visualize": visualize
                    })
                ]
            }
        ],
        "outputs": [
            {
                "name": "output"
            }
        ]
    }
    
    # 发送请求
    start_time = time.time()
    response = requests.post(
        f"{server_url}/v2/models/ocr/infer",
        headers={"Content-Type": "application/json"},
        json=request_body
    )
    elapsed = time.time() - start_time
    
    # 解析响应
    if response.status_code == 200:
        result = response.json()
        output_data = json.loads(result["outputs"][0]["data"][0])
        
        print(f"✅ 请求成功！耗时: {elapsed:.3f}秒")
        print(f"错误码: {output_data['errorCode']}")
        
        if output_data['errorCode'] == 0:
            return output_data
        else:
            print(f"❌ OCR 错误: {output_data['errorMsg']}")
            return None
    else:
        print(f"❌ HTTP 错误: {response.status_code}")
        print(response.text)
        return None


def remove_poly_overlap(rec_polys, margin=2, debug=False):
    """
    消除多边形框之间的重叠
    
    Args:
        rec_polys: 多边形坐标列表，格式为 [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ...]
        margin: 调整后框之间的最小间距（像素）
        debug: 是否打印调试信息
    
    Returns:
        调整后的多边形列表
    """
    if not rec_polys or len(rec_polys) <= 1:
        return rec_polys
    
    # 将多边形转换为 Shapely Polygon 对象
    polys = []
    for poly_points in rec_polys:
        try:
            poly = Polygon([(p[0], p[1]) for p in poly_points])
            if not poly.is_valid:
                poly = poly.buffer(0)  # 修复无效的多边形
            polys.append(poly)
        except:
            polys.append(None)
    
    # 调整后的多边形列表
    adjusted_polys = [list(p) for p in rec_polys]  # 深拷贝
    
    # 遍历所有多边形对，检测并处理重叠
    for i in range(len(polys)):
        if polys[i] is None:
            continue
            
        for j in range(i + 1, len(polys)):
            if polys[j] is None:
                continue
            
            # 检测是否有交集
            if not polys[i].intersects(polys[j]):
                continue
            
            # 计算交集面积
            intersection = polys[i].intersection(polys[j])
            if intersection.area < 1:  # 交集太小，忽略
                continue
            
            if debug:
                print(f"\n🔍 检测到重叠：框{i} 与 框{j}")
            
            # 获取两个框的边界
            bounds_i = polys[i].bounds  # (minx, miny, maxx, maxy)
            bounds_j = polys[j].bounds
            
            # 计算中心点
            center_i = polys[i].centroid
            center_j = polys[j].centroid
            
            # 改进的方向判断：使用交集区域的形状和边界重叠程度
            # 计算交集区域的边界框
            inter_bounds = intersection.bounds  # (minx, miny, maxx, maxy)
            inter_width = inter_bounds[2] - inter_bounds[0]
            inter_height = inter_bounds[3] - inter_bounds[1]
            
            # 计算两个框在垂直和水平方向的重叠程度
            # 垂直重叠：看上下边界的重叠
            vertical_overlap_i = bounds_i[3] - bounds_j[1]  # i的底部超出j的顶部多少
            vertical_overlap_j = bounds_j[3] - bounds_i[1]  # j的底部超出i的顶部多少
            max_vertical_overlap = max(vertical_overlap_i, vertical_overlap_j) if vertical_overlap_i > 0 and vertical_overlap_j > 0 else 0
            
            # 水平重叠：看左右边界的重叠
            horizontal_overlap_i = bounds_i[2] - bounds_j[0]  # i的右边超出j的左边多少
            horizontal_overlap_j = bounds_j[2] - bounds_i[0]  # j的右边超出i的左边多少
            max_horizontal_overlap = max(horizontal_overlap_i, horizontal_overlap_j) if horizontal_overlap_i > 0 and horizontal_overlap_j > 0 else 0
            
            # 判断方向：优先使用交集形状，辅以重叠程度
            # 如果交集更高（长条形），说明是水平排列（左右重叠）
            # 如果交集更宽（扁平形），说明是垂直排列（上下重叠）
            is_vertical_arrangement = False
            
            # 方法1：交集形状判断
            if inter_height > 0 and inter_width > 0:
                aspect_ratio = inter_width / inter_height
                # 如果交集是扁平的（宽>高），说明是上下排列
                # 如果交集是瘦长的（高>宽），说明是左右排列
                if aspect_ratio > 1.5:  # 交集很宽，上下排列
                    is_vertical_arrangement = True
                    if debug:
                        print(f"  📐 交集宽高比: {aspect_ratio:.2f} (宽>高) → 判断为上下排列")
                elif aspect_ratio < 0.67:  # 交集很高，左右排列
                    is_vertical_arrangement = False
                    if debug:
                        print(f"  📐 交集宽高比: {aspect_ratio:.2f} (高>宽) → 判断为左右排列")
                else:
                    # 方法2：使用重叠程度判断
                    # 垂直重叠程度小，说明是上下排列
                    # 水平重叠程度小，说明是左右排列
                    is_vertical_arrangement = max_vertical_overlap < max_horizontal_overlap
                    if debug:
                        print(f"  📐 交集宽高比: {aspect_ratio:.2f} (中间值)")
                        print(f"  📏 垂直重叠: {max_vertical_overlap:.1f}, 水平重叠: {max_horizontal_overlap:.1f}")
                        print(f"  → 判断为{'上下' if is_vertical_arrangement else '左右'}排列")
            else:
                # 如果交集形状判断失败，使用原来的中心点方法
                dy = abs(center_i.y - center_j.y)
                dx = abs(center_i.x - center_j.x)
                is_vertical_arrangement = dy > dx
                if debug:
                    print(f"  ⚠️ 交集形状异常，使用中心点方法")
                    print(f"  📍 中心距离 dx={dx:.1f}, dy={dy:.1f} → {'上下' if is_vertical_arrangement else '左右'}排列")
            
            # 获取原始四个点
            points_i = adjusted_polys[i]
            points_j = adjusted_polys[j]
            
            if is_vertical_arrangement:
                # 垂直方向重叠更多，调整上下边界
                # 判断谁在上谁在下
                if center_i.y < center_j.y:
                    # i 在上，j 在下
                    # 找到交界位置（i的下边界和j的上边界的中点）
                    split_y = (bounds_i[3] + bounds_j[1]) / 2
                    
                    # 调整 i 的下边界（点2和点3通常是下边界）
                    for idx in [2, 3]:
                        if points_i[idx][1] > split_y - margin:
                            points_i[idx][1] = split_y - margin
                    
                    # 调整 j 的上边界（点0和点1通常是上边界）
                    for idx in [0, 1]:
                        if points_j[idx][1] < split_y + margin:
                            points_j[idx][1] = split_y + margin
                else:
                    # j 在上，i 在下
                    split_y = (bounds_j[3] + bounds_i[1]) / 2
                    
                    # 调整 j 的下边界
                    for idx in [2, 3]:
                        if points_j[idx][1] > split_y - margin:
                            points_j[idx][1] = split_y - margin
                    
                    # 调整 i 的上边界
                    for idx in [0, 1]:
                        if points_i[idx][1] < split_y + margin:
                            points_i[idx][1] = split_y + margin
            else:
                # 水平方向重叠更多，调整左右边界
                # 判断谁在左谁在右
                if center_i.x < center_j.x:
                    # i 在左，j 在右
                    split_x = (bounds_i[2] + bounds_j[0]) / 2
                    
                    # 调整 i 的右边界（通常是点1和点2）
                    for idx in [1, 2]:
                        if points_i[idx][0] > split_x - margin:
                            points_i[idx][0] = split_x - margin
                    
                    # 调整 j 的左边界（通常是点0和点3）
                    for idx in [0, 3]:
                        if points_j[idx][0] < split_x + margin:
                            points_j[idx][0] = split_x + margin
                else:
                    # j 在左，i 在右
                    split_x = (bounds_j[2] + bounds_i[0]) / 2
                    
                    # 调整 j 的右边界
                    for idx in [1, 2]:
                        if points_j[idx][0] > split_x - margin:
                            points_j[idx][0] = split_x - margin
                    
                    # 调整 i 的左边界
                    for idx in [0, 3]:
                        if points_i[idx][0] < split_x + margin:
                            points_i[idx][0] = split_x + margin
            
            # 更新调整后的点
            adjusted_polys[i] = points_i
            adjusted_polys[j] = points_j
            
            # 重新创建 Shapely 对象以便后续检测
            try:
                polys[i] = Polygon([(p[0], p[1]) for p in points_i])
                polys[j] = Polygon([(p[0], p[1]) for p in points_j])
            except:
                pass
    
    return adjusted_polys


def draw_ocr_boxes(image_path, rec_polys, rec_texts=None, output_path=None):
    """
    在图片上绘制OCR识别框
    
    Args:
        image_path: 原始图片路径
        rec_polys: 多边形坐标列表，格式为 [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ...]
        rec_texts: 识别的文字列表（可选）
        output_path: 输出图片路径，默认为原图名_boxes.jpg
    """
    try:
        # 打开图片
        image = Image.open(image_path)
        draw = ImageDraw.Draw(image)
        
        # 尝试加载中文字体，如果失败使用默认字体
        try:
            font = ImageFont.truetype("simsun.ttc", 20)  # Windows 宋体
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
        
        # 绘制每个多边形框
        for idx, poly in enumerate(rec_polys):
            # poly 格式: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            # 转换为 PIL 需要的格式: [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
            points = [(int(point[0]), int(point[1])) for point in poly]
            
            # 绘制多边形框（红色，线宽2）
            draw.polygon(points, outline='red', width=2)
            
            # 如果提供了文字，在框的左上角绘制
            if rec_texts and idx < len(rec_texts):
                text = rec_texts[idx]
                # 在框的左上角位置绘制文字（绿色背景）
                text_pos = (points[0][0], points[0][1] - 25)
                
                # 绘制文字背景
                try:
                    bbox = draw.textbbox(text_pos, text, font=font)
                    draw.rectangle(bbox, fill='green')
                    draw.text(text_pos, text, fill='white', font=font)
                except:
                    # 如果文字太复杂或超出边界，只画序号
                    draw.text(text_pos, f"{idx}", fill='green', font=font)
        
        # 保存图片
        if output_path is None:
            base = pathlib.Path(image_path).stem
            output_path = f"{base}_boxes.jpg"
        
        image.save(output_path)
        print(f"✅ 标注图片已保存: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"❌ 绘制标注框失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_ocr_image(result, image_name):
    """保存OCR响应中的可视化图片"""
    if not result:
        return None
    
    # 获取 ocrImage 字段
    ocr_results = result.get("result", {}).get("ocrResults", [])
    if not ocr_results:
        print("⚠️ 未找到 OCR 结果")
        return None
    
    ocr_image_base64 = ocr_results[0].get("ocrImage")
    if not ocr_image_base64:
        print("⚠️ 未找到可视化图片（可能visualize=False）")
        return None
    
    # 解码并保存图片
    try:
        image_bytes = base64.b64decode(ocr_image_base64)
        output_path = f"{image_name}"
        
        with open(output_path, "wb") as f:
            f.write(image_bytes)
        
        print(f"✅ 可视化图片已保存: {output_path}")
        return output_path
    except Exception as e:
        print(f"❌ 保存图片失败: {e}")
        return None


def print_ocr_result(result):
    """打印 OCR 结果"""
    if not result:
        return
    
    print("\n" + "="*60)
    print("OCR 识别结果:")
    print("="*60)
    
    for i, ocr_result in enumerate(result.get("ocrResults", [])):
        print(f"\n📄 页面 {i+1}:")
        pruned_result = ocr_result.get("prunedResult", [])
        
        # 处理两种可能的数据格式
        for item in pruned_result:
            if isinstance(item, dict):
                # 字典格式：包含 text 和 score 等字段
                text = item.get("text", "")
                score = item.get("score", 0)
                print(f"  - {text} (置信度: {score:.3f})")
            elif isinstance(item, str):
                # 字符串格式：直接是文本
                print(f"  - {item}")
            else:
                print(f"  - {item}")


if __name__ == "__main__":
    # 配置
    SERVER_URL = "http://10.10.50.55:8000"
    
    
    # 示例2: 使用本地图片
    print("\n\n示例2: 使用本地图片")
    LOCAL_IMAGE = r"polygon_image\票据_快递面单_00005\192.jpg"
    result = ocr_with_local_file(
        SERVER_URL,
        LOCAL_IMAGE,
        visualize=True
    )
    image_name = pathlib.Path(LOCAL_IMAGE).stem
    json_path = pathlib.Path(f"paddleocr_{image_name}.json")
    
    # 只保存关键数据
    if result and "ocrResults" in result.get("result", {}):
        pruned = result["result"]["ocrResults"][0].get("prunedResult", {})
        key_data = {
            "rec_texts": pruned.get("rec_texts", []),
            "rec_scores": pruned.get("rec_scores", []),
            "rec_polys": pruned.get("rec_polys", [])
        }
        json_path.write_text(compact_json_dumps(key_data))
    
    # 保存可视化图片
    image_path = rf"paddlex_hps_OCR_sdk\client\ocr_{image_name}.jpg"
    save_ocr_image(result, image_path)
    
    # 在原图上绘制识别框
    if result and "ocrResults" in result.get("result", {}):
        pruned = result["result"]["ocrResults"][0].get("prunedResult", {})
        rec_polys = pruned.get("rec_polys", [])
        rec_texts = pruned.get("rec_texts", [])
        
        # 先画原始的框（用于对比）
        output_boxes_path_original = rf"paddlex_hps_OCR_sdk\client\{image_name}_original_boxes.jpg"
        draw_ocr_boxes(LOCAL_IMAGE, rec_polys, rec_texts, output_boxes_path_original)
        
        # 消除重叠后再画框
        print("\n🔧 开始处理重叠框...")
        rec_polys_no_overlap = remove_poly_overlap(rec_polys, margin=2, debug=True)
        output_boxes_path = rf"paddlex_hps_OCR_sdk\client\{image_name}_no_overlap_boxes.jpg"
        draw_ocr_boxes(LOCAL_IMAGE, rec_polys_no_overlap, rec_texts, output_boxes_path)
        print("✅ 重叠处理完成！")
    
    print(key_data)
    
    '''
    {'logId': 'e53ab64a-8994-45c0-8dfa-f8e8cc7d0f48', 'result': {'ocrResults': [{'prunedResult': {'model_settings': {'use_doc_preprocessor': False, 'use_textline_orientation': False}, 'dt_polys': [[[68, 65], [154, 65], [154, 86], [68, 86]], [[72, 94], [266, 94], [266, 120], [72, 120]], [[71, 131], [185, 131], [185, 167], [71, 167]], [[67, 184], [137, 184], [137, 205], [67, 205]], [[230, 185], [388, 186], [388, 204], [230, 203]], [[68, 209], [131, 209], [131, 239], [68, 239]], [[229, 214], [349, 214], [349, 235], [229, 235]], [[68, 252], [184, 252], [184, 272], [68, 272]], [[69, 278], [214, 278], [214, 305], [69, 305]], [[68, 321], [253, 321], [253, 341], [68, 341]], [[70, 347], [341, 347], [341, 369], [70, 369]], [[68, 396], [184, 396], [184, 416], [68, 416]], [[213, 391], [539, 391], [539, 418], [213, 418]]], 'text_det_params': {'limit_side_len': 64, 'limit_type': 'min', 'thresh': 0.3, 'max_side_limit': 4000, 'box_thresh': 0.6, 'unclip_ratio': 1.5}, 'text_type': 'general', 'textline_orientation_angles': [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], 'text_rec_score_thresh': 0.0, 'return_word_box': False, 'rec_texts': ['姓名/Name', 'XIAOGUANG,DU', '读小光', '性别/Sex', '出生日期/DateofBirth', '女/F', '1981.08.03', '国籍/Nationality', '加拿大/CAN', '有效期限/PeriodofValidity', '2023.09.15-2033.09.14', '证件号码/IDNo', '911234198108031234'], 'rec_scores': [0.9819508194923401, 0.9747141003608704, 0.998356282711029, 0.9668206572532654, 0.9611992835998535, 0.9448502063751221, 0.9914430379867554, 0.989348292350769, 0.9802778363227844, 0.951673686504364, 0.9908086061477661, 0.9739513397216797, 0.9980806708335876], 'rec_polys': [[[68, 65], [154, 65], [154, 86], [68, 86]], [[72, 94], [266, 94], [266, 120], [72, 120]], [[71, 131], [185, 131], [185, 167], [71, 167]], [[67, 184], [137, 184], [137, 205], [67, 205]], [[230, 185], [388, 186], [388, 204], [230, 203]], [[68, 209], [131, 209], [131, 239], [68, 239]], [[229, 214], [349, 214], [349, 235], [229, 235]], [[68, 252], [184, 252], [184, 272], [68, 272]], [[69, 278], [214, 278], [214, 305], [69, 305]], [[68, 321], [253, 321], [253, 341], [68, 341]], [[70, 347], [341, 347], [341, 369], [70, 369]], [[68, 396], [184, 396], [184, 416], [68, 416]], [[213, 391], [539, 391], [539, 418], [213, 418]]], 'rec_boxes': [[68, 65, 154, 86], [72, 94, 266, 120], [71, 131, 185, 167], [67, 184, 137, 205], [230, 185, 388, 204], [68, 209, 131, 239], [229, 214, 349, 235], [68, 252, 184, 272], [69, 278, 214, 305], [68, 321, 253, 341], [70, 347, 341, 369], [68, 396, 184, 416], [213, 391, 539, 418]]}}], 'dataInfo': {'width': 754, 'height': 478, 'type': 'image'}}, 'errorCode': 0, 'errorMsg': 'Success'}
    '''
    

