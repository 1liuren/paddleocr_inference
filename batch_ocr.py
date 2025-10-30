import base64
import requests
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

API_URL = "http://10.10.50.55:8080/ocr"
INPUT_DIR = Path("OCR需求样例")
MAX_WORKERS = 8  # 并发线程数，可根据服务器性能调整

# 用于线程安全的结果收集
results_lock = Lock()
all_results = []


def process_single_image(image_path):
    """处理单张图片的OCR任务"""
    try:
        start_time = time.time()
        
        # 读取图片并编码
        with open(image_path, "rb") as file:
            file_bytes = file.read()
            file_data = base64.b64encode(file_bytes).decode("ascii")
        
        # 调用API
        payload = {"file": file_data, "fileType": 1}
        response = requests.post(API_URL, json=payload, timeout=60)
        
        if response.status_code != 200:
            print(f"❌ {image_path}: HTTP {response.status_code}")
            return None
        
        result = response.json()["result"]
        process_time = time.time() - start_time
        
        # 处理每个OCR结果
        image_results = []
        for i, res in enumerate(result["ocrResults"]):
            # 保存ocr图片到原图同级目录
            ocr_img_name = f"ocr_{image_path.stem}.jpg" if i == 0 else f"ocr_{image_path.stem}_{i}.jpg"
            ocr_img_path = image_path.parent / ocr_img_name
            
            with open(ocr_img_path, "wb") as f:
                f.write(base64.b64decode(res["ocrImage"]))
            
            # 收集关键信息
            ocr_data = {
                "image_path": str(image_path),
                "ocr_image_path": str(ocr_img_path),
                "rec_boxes": res["prunedResult"].get("rec_boxes", []),
                "rec_texts": res["prunedResult"].get("rec_texts", []),
                "rec_scores": res["prunedResult"].get("rec_scores", []),
                "rec_polys": res["prunedResult"].get("rec_polys", []),
                "process_time": process_time
            }
            image_results.append(ocr_data)
        
        print(f"✅ {image_path.name} - {len(image_results)} 个结果, 耗时 {process_time:.2f}s")
        return image_results
        
    except Exception as e:
        print(f"❌ {image_path}: {str(e)}")
        return None


def collect_image_files(root_dir):
    """递归收集所有图片文件"""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = []
    
    for path in Path(root_dir).rglob("*"):
        if path.is_file() and path.suffix.lower() in image_extensions:
            image_files.append(path)
    
    return image_files


def main():
    print(f"🔍 正在扫描目录: {INPUT_DIR}")
    image_files = collect_image_files(INPUT_DIR)
    print(f"📊 找到 {len(image_files)} 张图片")
    
    if not image_files:
        print("⚠️  没有找到图片文件")
        return
    
    print(f"🚀 开始处理，使用 {MAX_WORKERS} 个线程...")
    
    # 使用线程池并发处理
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_image = {executor.submit(process_single_image, img): img for img in image_files}
        
        # 收集结果
        completed = 0
        for future in as_completed(future_to_image):
            completed += 1
            result = future.result()
            if result:
                with results_lock:
                    all_results.extend(result)
            print(f"进度: {completed}/{len(image_files)}")
    
    # 保存汇总结果（优化格式）
    output_json = Path("ocr_results.json")
    
    # 自定义JSON格式化，让数组保持紧凑
    def format_ocr_result(data):
        """将OCR结果格式化为更易读的JSON"""
        formatted_items = []
        for item in data:
            # 将数组转为紧凑的单行格式
            rec_boxes_str = json.dumps(item["rec_boxes"], ensure_ascii=False)
            rec_texts_str = json.dumps(item["rec_texts"], ensure_ascii=False)
            rec_scores_str = json.dumps(item["rec_scores"], ensure_ascii=False)
            rec_polys_str = json.dumps(item["rec_polys"], ensure_ascii=False)
            
            # 路径也需要用json.dumps处理以正确转义反斜杠
            image_path_str = json.dumps(item['image_path'], ensure_ascii=False)
            ocr_image_path_str = json.dumps(item['ocr_image_path'], ensure_ascii=False)
            
            formatted_item = f'''  {{
    "image_path": {image_path_str},
    "ocr_image_path": {ocr_image_path_str},
    "process_time": {item['process_time']:.4f},
    "rec_boxes": {rec_boxes_str},
    "rec_texts": {rec_texts_str},
    "rec_scores": {rec_scores_str},
    "rec_polys": {rec_polys_str}
  }}'''
            formatted_items.append(formatted_item)
        
        return "[\n" + ",\n".join(formatted_items) + "\n]"
    
    with open(output_json, "w", encoding="utf-8") as f:
        f.write(format_ocr_result(all_results))
    
    print(f"\n✨ 处理完成!")
    print(f"📁 共处理 {len(all_results)} 个OCR结果")
    print(f"💾 结果已保存到: {output_json}")


if __name__ == "__main__":
    main()

