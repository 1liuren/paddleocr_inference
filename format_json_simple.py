import json
import re

def format_ocr_result(data):
    """将OCR结果格式化为紧凑的单行JSON格式，参考batch_ocr.py的方法"""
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

def main():
    input_file = 'ocr_251126_mineru.json'
    output_file = 'ocr_251126_mineru_formatted.json'

    # 读取JSON文件
    print(f"正在读取文件 {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 格式化内容
    print("正在格式化内容...")
    formatted_content = format_ocr_result(data)

    # 写入新文件
    print(f"正在保存到新文件 {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(formatted_content)

    print("格式化完成！新文件已保存为：" + output_file)

if __name__ == "__main__":
    main()
