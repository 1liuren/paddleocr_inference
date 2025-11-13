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
    LOCAL_IMAGE = r"paddleocrvl\中文手写_00001.jpg"
    result = ocr_with_local_file(
        SERVER_URL,
        LOCAL_IMAGE,
        visualize=False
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
    print(result)
    
    '''
    {'logId': 'e53ab64a-8994-45c0-8dfa-f8e8cc7d0f48', 'result': {'ocrResults': [{'prunedResult': {'model_settings': {'use_doc_preprocessor': False, 'use_textline_orientation': False}, 'dt_polys': [[[68, 65], [154, 65], [154, 86], [68, 86]], [[72, 94], [266, 94], [266, 120], [72, 120]], [[71, 131], [185, 131], [185, 167], [71, 167]], [[67, 184], [137, 184], [137, 205], [67, 205]], [[230, 185], [388, 186], [388, 204], [230, 203]], [[68, 209], [131, 209], [131, 239], [68, 239]], [[229, 214], [349, 214], [349, 235], [229, 235]], [[68, 252], [184, 252], [184, 272], [68, 272]], [[69, 278], [214, 278], [214, 305], [69, 305]], [[68, 321], [253, 321], [253, 341], [68, 341]], [[70, 347], [341, 347], [341, 369], [70, 369]], [[68, 396], [184, 396], [184, 416], [68, 416]], [[213, 391], [539, 391], [539, 418], [213, 418]]], 'text_det_params': {'limit_side_len': 64, 'limit_type': 'min', 'thresh': 0.3, 'max_side_limit': 4000, 'box_thresh': 0.6, 'unclip_ratio': 1.5}, 'text_type': 'general', 'textline_orientation_angles': [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], 'text_rec_score_thresh': 0.0, 'return_word_box': False, 'rec_texts': ['姓名/Name', 'XIAOGUANG,DU', '读小光', '性别/Sex', '出生日期/DateofBirth', '女/F', '1981.08.03', '国籍/Nationality', '加拿大/CAN', '有效期限/PeriodofValidity', '2023.09.15-2033.09.14', '证件号码/IDNo', '911234198108031234'], 'rec_scores': [0.9819508194923401, 0.9747141003608704, 0.998356282711029, 0.9668206572532654, 0.9611992835998535, 0.9448502063751221, 0.9914430379867554, 0.989348292350769, 0.9802778363227844, 0.951673686504364, 0.9908086061477661, 0.9739513397216797, 0.9980806708335876], 'rec_polys': [[[68, 65], [154, 65], [154, 86], [68, 86]], [[72, 94], [266, 94], [266, 120], [72, 120]], [[71, 131], [185, 131], [185, 167], [71, 167]], [[67, 184], [137, 184], [137, 205], [67, 205]], [[230, 185], [388, 186], [388, 204], [230, 203]], [[68, 209], [131, 209], [131, 239], [68, 239]], [[229, 214], [349, 214], [349, 235], [229, 235]], [[68, 252], [184, 252], [184, 272], [68, 272]], [[69, 278], [214, 278], [214, 305], [69, 305]], [[68, 321], [253, 321], [253, 341], [68, 341]], [[70, 347], [341, 347], [341, 369], [70, 369]], [[68, 396], [184, 396], [184, 416], [68, 416]], [[213, 391], [539, 391], [539, 418], [213, 418]]], 'rec_boxes': [[68, 65, 154, 86], [72, 94, 266, 120], [71, 131, 185, 167], [67, 184, 137, 205], [230, 185, 388, 204], [68, 209, 131, 239], [229, 214, 349, 235], [68, 252, 184, 272], [69, 278, 214, 305], [68, 321, 253, 341], [70, 347, 341, 369], [68, 396, 184, 416], [213, 391, 539, 418]]}}], 'dataInfo': {'width': 754, 'height': 478, 'type': 'image'}}, 'errorCode': 0, 'errorMsg': 'Success'}
    '''
    

