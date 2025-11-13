import base64
import requests
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

# 默认配置
DEFAULT_API_URL = "http://10.10.50.55:8080/ocr"  # 原有方式
DEFAULT_TRITON_URL = "http://10.10.50.55:8000"   # Triton Server方式
INPUT_DIR = Path("OCR需求样例")
MAX_WORKERS = 8  # 并发线程数，可根据服务器性能调整

# 用于线程安全的结果收集
results_lock = Lock()
all_results = []

# 全局变量存储调用方式
API_MODE = "direct"  # direct 或 triton
API_URL = DEFAULT_API_URL
VERBOSE = False  # 是否显示详细日志


def call_ocr_direct(file_data):
    """原有的直接调用方式"""
    payload = {"file": file_data, "fileType": 1}
    response = requests.post(API_URL, json=payload, timeout=60)
    
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    
    return response.json()["result"], None


def call_ocr_triton(file_data):
    """Triton Server调用方式"""
    request_body = {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": [
                    json.dumps({
                        "file": file_data,
                        "fileType": 1,
                        "visualize": False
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
    
    response = requests.post(
        f"{API_URL}/v2/models/ocr/infer",
        headers={"Content-Type": "application/json"},
        json=request_body,
        timeout=60
    )
    
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    
    result = response.json()
    output_data = json.loads(result["outputs"][0]["data"][0])
    
    if output_data.get("errorCode") != 0:
        return None, output_data.get("errorMsg", "Unknown error")
    
    return output_data["result"], None


def get_image_category(image_path):
    """获取图片的类别（上一级目录名）"""
    return image_path.parent.name


def process_single_image(image_path):
    """处理单张图片的OCR任务"""
    try:
        start_time = time.time()
        
        # 读取图片并编码
        with open(image_path, "rb") as file:
            file_bytes = file.read()
            file_data = base64.b64encode(file_bytes).decode("ascii")
        
        # 根据模式调用不同的API
        if API_MODE == "triton":
            result, error = call_ocr_triton(file_data)
        else:
            result, error = call_ocr_direct(file_data)
        
        if error:
            tqdm.write(f"❌ {image_path.name}: {error}")
            return None
        
        process_time = time.time() - start_time
        
        # 获取图片类别
        category = get_image_category(image_path)
        
        # 处理每个OCR结果
        image_results = []
        for i, res in enumerate(result["ocrResults"]):
            # 保存ocr图片到原图同级目录（如果有）
            ocr_img_path = None
            if "ocrImage" in res:
                ocr_img_name = f"ocr_{image_path.stem}.jpg" if i == 0 else f"ocr_{image_path.stem}_{i}.jpg"
                ocr_img_path = image_path.parent / ocr_img_name
                
                with open(ocr_img_path, "wb") as f:
                    f.write(base64.b64decode(res["ocrImage"]))
            
            # 收集关键信息
            ocr_data = {
                "image_path": str(image_path),
                "category": category,
                "ocr_image_path": str(ocr_img_path) if ocr_img_path else None,
                "rec_boxes": res["prunedResult"].get("rec_boxes", []),
                "rec_texts": res["prunedResult"].get("rec_texts", []),
                "rec_scores": res["prunedResult"].get("rec_scores", []),
                "rec_polys": res["prunedResult"].get("rec_polys", []),
                "process_time": process_time
            }
            image_results.append(ocr_data)
        
        # 使用 tqdm.write 避免破坏进度条显示（仅在详细模式下输出）
        if VERBOSE:
            tqdm.write(f"✅ {image_path.name} [{category}] - {len(image_results)} 个结果, 耗时 {process_time:.2f}s")
        return image_results
        
    except Exception as e:
        tqdm.write(f"❌ {image_path.name}: {str(e)}")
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
    global API_MODE, API_URL, VERBOSE
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="批量OCR处理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用默认的直接调用方式
  python batch_ocr.py
  
  # 使用Triton Server调用方式
  python batch_ocr.py --mode triton
  
  # 自定义服务器地址
  python batch_ocr.py --mode triton --url http://10.10.50.55:8000
  python batch_ocr.py --mode direct --url http://10.10.50.55:8080/ocr
  
  # 指定输入目录和并发数
  python batch_ocr.py --input "图片目录" --workers 16
  
  # 显示详细处理日志
  python batch_ocr.py --verbose
  python batch_ocr.py -v
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["direct", "triton"],
        default="triton",
        help="OCR调用方式: direct=直接调用(默认), triton=Triton Server调用"
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="服务器地址 (默认: direct模式使用8080端口, triton模式使用8000端口)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(INPUT_DIR),
        help=f"输入图片目录 (默认: {INPUT_DIR})"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"并发线程数 (默认: {MAX_WORKERS})"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ocr_results.json",
        help="输出JSON文件名 (默认: ocr_results.json)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细的处理日志"
    )
    
    args = parser.parse_args()
    
    # 设置全局变量
    API_MODE = args.mode
    VERBOSE = args.verbose
    
    # 设置API地址
    if args.url:
        API_URL = args.url
    else:
        API_URL = DEFAULT_TRITON_URL if API_MODE == "triton" else DEFAULT_API_URL
    
    input_dir = Path(args.input)
    workers = args.workers
    output_json = Path(args.output)
    
    # 显示配置信息
    print(f"📋 配置信息:")
    print(f"  - 调用方式: {API_MODE}")
    print(f"  - 服务器地址: {API_URL}")
    print(f"  - 并发线程数: {workers}")
    print(f"  - 输入目录: {input_dir}")
    print(f"  - 输出文件: {output_json}")
    print()
    
    print(f"🔍 正在扫描目录: {input_dir}")
    image_files = collect_image_files(input_dir)
    print(f"📊 找到 {len(image_files)} 张图片")
    
    if not image_files:
        print("⚠️  没有找到图片文件")
        return
    
    print(f"🚀 开始处理...\n")
    
    # 统计信息
    success_count = 0
    fail_count = 0
    start_time = time.time()
    
    # 使用线程池并发处理
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 提交所有任务
        future_to_image = {executor.submit(process_single_image, img): img for img in image_files}
        
        # 使用tqdm显示进度条
        with tqdm(
            total=len(image_files), 
            desc="OCR处理", 
            unit="张",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        ) as pbar:
            for future in as_completed(future_to_image):
                result = future.result()
                if result:
                    with results_lock:
                        all_results.extend(result)
                    success_count += 1
                else:
                    fail_count += 1
                
                # 更新进度条的后缀信息
                pbar.set_postfix({"成功": success_count, "失败": fail_count})
                pbar.update(1)
    
    total_time = time.time() - start_time
    
    # 保存汇总结果（优化格式）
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
    
    with open(output_json, "w", encoding="utf-8") as f:
        f.write(format_ocr_result(all_results))
    
    # 显示汇总信息
    print(f"\n{'='*60}")
    print(f"✨ 处理完成!")
    print(f"{'='*60}")
    print(f"📊 统计信息:")
    print(f"  - 总图片数: {len(image_files)} 张")
    print(f"  - 成功处理: {success_count} 张")
    print(f"  - 失败数量: {fail_count} 张")
    print(f"  - OCR结果: {len(all_results)} 个")
    print(f"  - 总耗时: {total_time:.2f} 秒")
    print(f"  - 平均速度: {len(image_files)/total_time:.2f} 张/秒")
    print(f"💾 结果已保存到: {output_json}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

