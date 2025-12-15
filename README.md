# paddleocr-databaker

一组**面向后端 OCR 服务的批量推理/评测脚本**，用于对图片目录或标注 JSON（矩形/旋转矩形/多边形）进行批量识别，并生成结果、统计、交叉验证报表。

## 支持的后端服务

- **PaddleOCR 服务**
  - **直连 HTTP**：默认示例为 `POST http://<host>:8080/ocr`
  - **Triton HTTP**：默认示例为 `POST http://<host>:8000/v2/models/ocr/infer`
- **AliOCR（阿里云通用文字识别）**
  - 通过 `ali_ocr/ali_ocr.py` 内的阿里云 SDK 调用（异步接口）
- **MinerU OCR**
  - 通过 `mineru_vl_utils` 提供的 `MinerUClient`（HTTP client）调用
  - 说明：本仓库未包含 `mineru_vl_utils`，需要你在运行环境中提前安装/提供该模块

## 环境准备

建议 Python 3.8+。

常用依赖（按脚本不同会用到其中一部分）：

- **基础**：`requests`、`tqdm`
- **图像处理**：`opencv-python`、`numpy`、`Pillow`
- **评测/报表**：`jiwer`、`pandas`
- **几何计算**（IOU/多边形）：`shapely`
- **日志**：`loguru`
- **AliOCR SDK**：`alibabacloud-ocr-api20210707` 等（见 `ali_ocr/ali_ocr.py` imports）

> 仓库目前没有根目录 `requirements.txt`；如果你需要，我也可以帮你补一份“可运行的依赖清单”。

## 配置说明

### PaddleOCR（直连 / Triton）

- `batch_ocr.py` 通过 `--mode direct|triton` 控制调用方式，并用 `--url` 指定服务地址。

### AliOCR（阿里云 AK/SK）

`ali_ocr/ali_ocr.py` **已改为从环境变量读取**（避免硬编码密钥）：

- Windows PowerShell 示例：

```bash
$env:ALIYUN_ACCESS_KEY_ID="你的AK"
$env:ALIYUN_ACCESS_KEY_SECRET="你的SK"
```

也支持：

- `ALIBABA_CLOUD_ACCESS_KEY_ID`
- `ALIBABA_CLOUD_ACCESS_KEY_SECRET`

## 目录与脚本构成（按用途）

### 1) 图片目录批量推理（PaddleOCR）

#### `batch_ocr.py`

递归扫描目录图片，批量调用 PaddleOCR（直连或 Triton），输出汇总 JSON（默认 `ocr_results.json`），并支持断点续跑/跳过已处理。

```bash
# Triton（默认）
python batch_ocr.py --mode triton --url http://10.10.50.55:8000 --input "OCR需求样例" --workers 16 --output ocr_results.json

# 直连
python batch_ocr.py --mode direct --url http://10.10.50.55:8080/ocr --input "OCR需求样例"

# 强制重跑 + 打印详细日志
python batch_ocr.py --force --verbose
```

输出每条记录大致包含：

- `image_path` / `category`
- `rec_boxes` / `rec_texts` / `rec_scores` / `rec_polys`
- `process_time`

#### `paddleocr_server.py`

单张图片调用 PaddleOCR **的请求示例脚本**（便于快速验证服务可用性、观察返回结构）。

> 注意：文件名叫 `paddleocr_server.py`，但实际内容是“客户端调用示例”，不是服务端启动脚本。

### 2) 标注 JSON 批量推理（旋转矩形/标准矩形，frames 格式）

这类脚本用于处理类似如下结构的标注数据：

- 顶层：`frames`
- 每个 frame：`frame_name`、`data.2D[]`
- 只处理 `label == "文本框"` 的标注
- `shape_data` 支持两类：
  - 标准矩形：`x/y/width/height`
  - 旋转矩形：`center/size/angle`
- Ground truth 一般来自：`attrs.文本框`

对应脚本：

- **PaddleOCR**：`batch_ocr_processor.py`
- **AliOCR**：`batch_ocr_aliyun.py`（异步并发）
- **MinerU**：`batch_mineru_ocr_processor.py`

示例：

```bash
# PaddleOCR（Triton HTTP）
python batch_ocr_processor.py --server_url http://10.10.50.55:8000 --image_root <图片根目录> --json_root <frames标注json根目录> --output_root <输出目录> --max_workers 4 --lang ch

# AliOCR（异步并发：OCR请求并发 + 文件并发）
python batch_ocr_aliyun.py --image_root <图片根目录> --json_root <frames标注json根目录> --output_root <输出目录> --max_workers 20 --file_workers 3 --verbose

# MinerU
python batch_mineru_ocr_processor.py --server_url http://10.10.50.55:30000 --image_root <图片根目录> --json_root <frames标注json根目录> --output_root <输出目录> --max_workers 4
```

输出：会在 `output_root` 下按相对路径写回 JSON（每个输入 JSON 对应一个输出 JSON），主要字段：

- `total_annotations / success / failed`
- `results[]`：包含 `track_id / ground_truth / ocr_result.rec_texts / box_type / box_info / error` 等

### 3) 标注 JSON 批量推理（多边形 polygon，entries 格式）

这类脚本用于处理类似如下结构的标注数据：

- 顶层：`entries`
- 每个 entry：`main_entry`（图片路径）、`instance_anns[]`
- `instance_anns[].shape_data.vertices`：多边形顶点
- Ground truth 来自：`attrs[].values[]`

对应脚本：

- **PaddleOCR**：`batch_ocr_polygon_paddle.py`
- **AliOCR**：`batch_ocr_polygon_aliocr.py`
- **MinerU**：`batch_ocr_polygon_mineru.py`

示例：

```bash
# PaddleOCR polygon
python batch_ocr_polygon_paddle.py --server_url http://10.10.50.55:8000 --image_root <图片根目录> --json_root <entries标注json根目录> --output_root <输出目录> --max_workers 8 --crop_image_root <可选_保存裁剪图> --verbose

# AliOCR polygon
python batch_ocr_polygon_aliocr.py --image_root <图片根目录> --json_root <entries标注json根目录> --output_root <输出目录> --max_workers 20 --file_workers 1 --crop_image_root <可选_保存裁剪图> --verbose

# MinerU polygon
python batch_ocr_polygon_mineru.py --server_url http://10.10.50.55:30000 --image_root <图片根目录> --json_root <entries标注json根目录> --output_root <输出目录> --max_workers 4 --crop_image_root <可选_保存裁剪图>
```

> 多边形裁剪：当前实现统一用 `cv2.boundingRect` 取轴对齐外接矩形，避免透视变换造成畸变（更稳定但不“严格贴合多边形”）。

## 评测/对比脚本

### `calculate_accuracy_v2.py`（CA 字符准确率）

对“批量推理输出 JSON”（包含 `results[]/ground_truth/ocr_result.rec_texts`）计算 CA（Character Accuracy），并按框类型统计（`rotated` / `standard`）。

```bash
python calculate_accuracy_v2.py --result_root <输出目录或单个json> --output_file accuracy_report.json

# 输出更详细的逐条记录
python calculate_accuracy_v2.py --result_root <输出目录> --detail
```

### `cross_validate_ocr.py`（AliOCR vs MinerU 交叉验证）

比较两套结果（通常来自 polygon 脚本输出目录），按 `track_id` 对齐，计算模型一致性与在一致集上的 GT Batch CA，并输出 `.json` + `.xlsx`。

```bash
python cross_validate_ocr.py --ali_dir polygon_ocr_results_2 --mineru_dir polygon_ocr_mineru --threshold 0.9 --output_file cross_validation_report.json
```

### `cross_validate_paddle_ali.py`（PaddleOCR vs AliOCR + 人工标注对齐）

将 PaddleOCR 的整图输出（`batch_ocr.py` 产生的 `ocr_results.json` 类格式）与人工标注 polygon、AliOCR 结果进行 IOU 匹配与一致性分析，输出 `.json` + `.xlsx`。

```bash
python cross_validate_paddle_ali.py --paddle_file ocr_liantong.json --manual_dir 6500第一批ocr_驾驶证抽取 --aliocr_dir 6500第一批_驾驶证_ocr_aliocr --threshold 0.9 --output_file paddle_ali_cross_validation.json
```

### `calculate_box_modification.py`

统计“模型识别框（多边形）”相对“人工标注框”的修改情况（完全一致/位置修改/新增/删除）。当前为**一次性分析脚本**，路径写在文件内部，使用前需要改 `model_file / manual_dir`。

## 数据检查/工具脚本

### `check_json_data.py`

检查 frames 格式标注 JSON 的关键字段是否完整（`shape_data`、`attrs.文本框` 等），支持单文件或目录递归。

```bash
# 检查目录
python check_json_data.py --json_root 24593文件中文结果 --output_file JSON数据检查结果.json

# 检查单文件
python check_json_data.py --json_path path/to/xxx.json --output_file check_one.json
```

### `format_json_simple.py`

把某些 OCR 结果 JSON 重新排版成“更紧凑、便于 diff 的单行数组风格”。当前输入/输出文件名写在脚本里，按需修改。

### `optimize_ocr_with_mineru.py`

读取 `batch_ocr.py` 的输出（整图 PaddleOCR 结果列表），对每个 `rec_boxes` 进行裁剪后用 MinerU 重新识别并替换 `rec_texts`，输出新的 JSON。

```bash
python optimize_ocr_with_mineru.py --input ocr_shenyu_1120.json --output ocr_shenyu_1120_mineru.json --server_url http://10.10.50.55:30000 --max_workers 4
```

### `visualize_crop.py`

旋转矩形/标准矩形裁剪的**可视化调试脚本**（通过修改脚本顶部的 `IMAGE_PATH / TEXT_BOXES` 等配置运行），用于验证裁剪与角点排序是否正确。

### `analyze_boxes.py`

当前文件内容为空（占位/未实现）。

## 常见问题（FAQ）

- **跑 MinerU 脚本提示找不到 `mineru_vl_utils`**：说明该依赖不在当前环境里，需要先安装/拷贝对应模块到 `PYTHONPATH`。
- **AliOCR 报错缺少 AK/SK**：请先设置环境变量 `ALIYUN_ACCESS_KEY_ID` / `ALIYUN_ACCESS_KEY_SECRET`。
- **OpenCV 读中文路径失败**：部分脚本已使用 `open(...,'rb') + cv2.imdecode` 规避；如果你新写脚本建议也用这种方式。
- **Shapely 安装失败**：Windows 上建议使用与 Python 版本匹配的 wheel；或改用 `conda` 安装。

---

如果你希望 README 更“项目化”（比如加：一键运行示例、统一配置文件、统一输出 schema、补一个根目录 `requirements.txt`），告诉我你当前实际在用的三类数据路径/服务地址，我可以顺手把脚本和文档都规范化一遍。


