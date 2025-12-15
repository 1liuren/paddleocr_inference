import json
import os
import argparse
from pathlib import Path
import jiwer
from typing import Dict, List, Tuple
import pandas as pd


class PaddleAliCrossValidator:
    def __init__(self, paddle_file, manual_dir, aliocr_dir, high_threshold=0.8):
        self.paddle_file = Path(paddle_file)
        self.manual_dir = Path(manual_dir)
        self.aliocr_dir = Path(aliocr_dir)
        self.high_threshold = high_threshold

    def extract_text(self, ocr_result):
        """从ocr_result字典中提取文本"""
        if not ocr_result:
            return ""
        try:
            rec_texts = ocr_result.get('rec_texts', [])
            if isinstance(rec_texts, list):
                return "".join(rec_texts)
            return str(rec_texts)
        except Exception:
            return ""

    def calculate_metrics(self, reference: str, hypothesis: str) -> Dict:
        """计算准确率指标"""
        ref_norm = reference if reference else ""
        hyp_norm = hypothesis if hypothesis else ""

        total_chars = len(ref_norm)

        if total_chars == 0:
            if len(hyp_norm) == 0:
                return {"ca": 1.0, "edit_distance": 0, "ref_len": 0}
            return {"ca": 0.0, "edit_distance": len(hyp_norm), "ref_len": 0}

        # Space out characters for jiwer
        ref_sentence = " ".join(list(ref_norm))
        hyp_sentence = " ".join(list(hyp_norm))

        if not ref_sentence and not hyp_sentence:
             return {"ca": 1.0, "edit_distance": 0, "ref_len": total_chars}

        if not ref_sentence:
             return {"ca": 0.0, "edit_distance": len(hyp_norm), "ref_len": total_chars}

        if not hyp_sentence:
             return {"ca": 0.0, "edit_distance": total_chars, "ref_len": total_chars}

        try:
            out = jiwer.process_words(ref_sentence, hyp_sentence)
            edit_distance = out.substitutions + out.deletions + out.insertions

            cer = edit_distance / total_chars
            ca = max(0.0, 1.0 - cer)
            return {"ca": ca, "edit_distance": edit_distance, "ref_len": total_chars}
        except Exception as e:
            print(f"Error calculating CA: {e}")
            return {"ca": 0.0, "edit_distance": total_chars, "ref_len": total_chars}

    def calculate_ca(self, reference: str, hypothesis: str) -> float:
        """计算准确率"""
        return self.calculate_metrics(reference, hypothesis)["ca"]

    def load_paddle_results(self):
        """加载paddleocr结果"""
        try:
            with open(self.paddle_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载paddle结果失败: {e}")
            return []

    def load_manual_annotations(self):
        """加载人工标注结果"""
        all_annotations = {}

        # 遍历目录中的所有json文件
        for filename in os.listdir(self.manual_dir):
            if filename.endswith('.json'):
                file_path = self.manual_dir / filename

                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # 处理每个entry
                    entries = data.get('entries', [])
                    for entry in entries:
                        main_entry = entry.get('main_entry', '')
                        if main_entry:
                            # 提取图片文件名
                            image_filename = os.path.basename(main_entry)

                            # 提取标注框
                            annotations = entry.get('instance_anns', [])
                            for ann in annotations:
                                track_id = ann.get('track_id')
                                if track_id:
                                    # 提取ground truth
                                    gt_list = []
                                    attrs = ann.get('attrs', [])
                                    for attr in attrs:
                                        values = attr.get('values', [])
                                        gt_list.extend(values)

                                    ground_truth = "".join(gt_list) if gt_list else ""

                                    # 提取shape data
                                    shape_data = ann.get('shape_data', {})
                                    vertices = shape_data.get('vertices', [])

                                    # 转换为多边形格式
                                    if vertices:
                                        poly = [[v['x'], v['y']] for v in vertices]
                                    else:
                                        poly = []

                                    # 存储结果
                                    if image_filename not in all_annotations:
                                        all_annotations[image_filename] = {}

                                    all_annotations[image_filename][track_id] = {
                                        'ground_truth': ground_truth,
                                        'manual_poly': poly
                                    }

                except Exception as e:
                    print(f"处理文件 {filename} 时出错: {e}")
                    continue

        return all_annotations

    def load_aliocr_results(self):
        """加载aliocr结果"""
        all_results = {}

        # 遍历目录中的所有json文件
        for filename in os.listdir(self.aliocr_dir):
            if filename.endswith('.json'):
                file_path = self.aliocr_dir / filename

                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # 处理results
                    results = data.get('results', [])
                    for result in results:
                        track_id = result.get('track_id')
                        image_path = result.get('image_path')
                        if track_id and image_path:
                            image_filename = os.path.basename(image_path)

                            # 存储结果
                            if image_filename not in all_results:
                                all_results[image_filename] = {}

                            all_results[image_filename][track_id] = {
                                'ground_truth': result.get('ground_truth', []),
                                'ocr_result': result.get('ocr_result'),
                                'box_info': result.get('box_info')
                            }

                except Exception as e:
                    print(f"处理aliocr文件 {filename} 时出错: {e}")
                    continue

        return all_results

    def find_matching_paddle_data(self, manual_poly, paddle_items):
        """在paddle结果中找到匹配的识别框"""
        best_match = None
        best_iou = 0

        for item in paddle_items:
            # 计算与人工框的IOU
            polys = item.get('rec_polys', [])
            for i, poly in enumerate(polys):
                iou = self.calculate_iou(manual_poly, poly)
                if iou > best_iou:
                    best_iou = iou
                    best_match = {
                        'paddle_item': item,
                        'poly_index': i,
                        'iou': iou,
                        'paddle_text': item.get('rec_texts', [])[i] if i < len(item.get('rec_texts', [])) else "",
                        'paddle_score': item.get('rec_scores', [])[i] if i < len(item.get('rec_scores', [])) else 0
                    }

        return best_match

    def calculate_iou(self, poly1, poly2):
        """计算两个多边形的IOU"""
        try:
            from shapely.geometry import Polygon

            if not poly1 or not poly2:
                return 0.0

            p1 = Polygon(poly1)
            p2 = Polygon(poly2)

            if not p1.is_valid or not p2.is_valid:
                return 0.0

            intersection = p1.intersection(p2).area
            union = p1.union(p2).area

            if union == 0:
                return 0.0

            return intersection / union
        except:
            return 0.0

    def validate(self):
        """执行交叉验证"""
        results = []

        # 加载数据
        print("加载paddleocr结果...")
        paddle_results = self.load_paddle_results()

        print("加载人工标注结果...")
        manual_annotations = self.load_manual_annotations()

        print("加载aliocr结果...")
        aliocr_results = self.load_aliocr_results()

        print(f"paddle结果: {len(paddle_results)} 项")
        print(f"人工标注图片: {len(manual_annotations)} 张")
        print(f"aliocr结果图片: {len(aliocr_results)} 张")

        # 只处理人工标注中存在的图片
        manual_image_filenames = set(manual_annotations.keys())
        print(f"筛选paddle结果，只保留人工标注的图片...")

        # 创建paddle结果的索引，按图片文件名分组
        paddle_by_image = {}
        filtered_paddle_count = 0

        for item in paddle_results:
            item_image_path = item.get('image_path', '')
            item_image_filename = os.path.basename(item_image_path)

            if item_image_filename in manual_image_filenames:
                if item_image_filename not in paddle_by_image:
                    paddle_by_image[item_image_filename] = []
                paddle_by_image[item_image_filename].append(item)
                filtered_paddle_count += 1

        print(f"筛选后paddle结果: {filtered_paddle_count} 项，来自 {len(paddle_by_image)} 张图片")

        # 交叉验证
        processed_count = 0
        for image_filename, manual_data in manual_annotations.items():
            if image_filename not in aliocr_results:
                continue

            if image_filename not in paddle_by_image:
                continue

            aliocr_data = aliocr_results[image_filename]
            paddle_items = paddle_by_image[image_filename]

            for track_id, manual_item in manual_data.items():
                if track_id not in aliocr_data:
                    continue

                aliocr_item = aliocr_data[track_id]

                # 获取人工标注的ground truth
                manual_gt = manual_item.get('ground_truth', '')
                if isinstance(manual_gt, list):
                    manual_gt = "".join(manual_gt)

                # 获取aliocr识别结果
                aliocr_text = self.extract_text(aliocr_item.get('ocr_result'))

                # 在paddle结果中找到匹配的识别框
                manual_poly = manual_item.get('manual_poly', [])
                paddle_match = self.find_matching_paddle_data(manual_poly, paddle_items)

                if not paddle_match:
                    continue

                paddle_text = paddle_match['paddle_text']
                paddle_iou = paddle_match['iou']

                # 计算aliocr和paddleocr的一致性
                ca_ali_paddle = self.calculate_ca(aliocr_text, paddle_text)

                record = {
                    "image_filename": image_filename,
                    "track_id": track_id,
                    "ground_truth": manual_gt,
                    "aliocr_text": aliocr_text,
                    "paddle_text": paddle_text,
                    "ca_ali_paddle": ca_ali_paddle,
                    "paddle_iou": paddle_iou,
                    "paddle_score": paddle_match.get('paddle_score', 0)
                }

                # 计算与ground truth的准确率
                if manual_gt:
                    ca_ali_gt = self.calculate_ca(manual_gt, aliocr_text)
                    ca_paddle_gt = self.calculate_ca(manual_gt, paddle_text)

                    record["ca_ali_gt"] = ca_ali_gt
                    record["ca_paddle_gt"] = ca_paddle_gt

                    # 判断paddle框是否被修改（IOU接近1.0表示几乎没有修改）
                    record["paddle_box_unchanged"] = paddle_iou >= 0.95

                # 判断模型是否一致
                if ca_ali_paddle >= self.high_threshold:
                    record["models_agree"] = True
                    record["status"] = "models_agree"

                    # 统计编辑距离用于批量CA计算
                    if manual_gt:
                        metrics_gt_ali = self.calculate_metrics(manual_gt, aliocr_text)
                        record["gt_edit_distance"] = metrics_gt_ali["edit_distance"]
                        record["gt_length"] = metrics_gt_ali["ref_len"]
                else:
                    record["models_agree"] = False
                    record["status"] = "models_disagree"

                results.append(record)
                processed_count += 1

                # 每处理100个项目显示一次进度
                if processed_count % 100 == 0:
                    print(f"已处理: {processed_count} 个项目")

        print(f"总共处理: {processed_count} 个项目")

        # 计算统计信息
        total = len(results)
        models_agree = [r for r in results if r.get('models_agree')]
        paddle_unchanged = [r for r in results if r.get('paddle_box_unchanged')]
        agree_and_unchanged = [r for r in results if r.get('models_agree') and r.get('paddle_box_unchanged')]

        # 在模型一致的情况下，计算paddleocr与人工标注的总体准确率
        overall_batch_ca = 0.0
        if models_agree:
            total_agreed_edit_distance = 0
            total_agreed_length = 0

            for r in models_agree:
                if 'ca_paddle_gt' in r:
                    # 从已有的编辑距离计算中获取数据
                    edit_distance = r.get('gt_edit_distance', 0)
                    ref_len = r.get('gt_length', 0)
                    total_agreed_edit_distance += edit_distance
                    total_agreed_length += ref_len

            if total_agreed_length > 0:
                overall_batch_ca = max(0.0, 1.0 - (total_agreed_edit_distance / total_agreed_length))

        # 计算模型一致但框被修改的数据的平均IOU
        agreed_modified_items = [r for r in models_agree if not r.get('paddle_box_unchanged')]
        avg_iou_modified = 0.0
        if agreed_modified_items:
            total_iou = sum(r.get('paddle_iou', 0) for r in agreed_modified_items)
            avg_iou_modified = total_iou / len(agreed_modified_items)

        # 返回结果和统计信息
        stats = {
            'models_agree': models_agree,
            'paddle_unchanged': paddle_unchanged,
            'agree_and_unchanged': agree_and_unchanged,
            'agreed_modified_items': agreed_modified_items,
            'avg_iou_modified': avg_iou_modified,
            'overall_batch_ca': overall_batch_ca
        }

        return results, stats


def main():
    parser = argparse.ArgumentParser(description="PaddleOCR vs AliOCR 交叉验证工具")
    parser.add_argument("--paddle_file", default="ocr_liantong.json", help="PaddleOCR结果文件")
    parser.add_argument("--manual_dir", default="6500第一批ocr_驾驶证抽取", help="人工标注目录")
    parser.add_argument("--aliocr_dir", default="6500第一批_驾驶证_ocr_aliocr", help="AliOCR结果目录")
    parser.add_argument("--output_file", default="paddle_ali_cross_validation.json", help="输出JSON报告文件")
    parser.add_argument("--threshold", type=float, default=0.9, help="模型一致性阈值 (默认: 0.9)")

    args = parser.parse_args()

    print(f"开始PaddleOCR vs AliOCR交叉验证")
    print(f"一致性阈值: {args.threshold}")
    print(f"PaddleOCR文件: {args.paddle_file}")
    print(f"人工标注目录: {args.manual_dir}")
    print(f"AliOCR目录: {args.aliocr_dir}")

    validator = PaddleAliCrossValidator(
        args.paddle_file,
        args.manual_dir,
        args.aliocr_dir,
        high_threshold=args.threshold
    )

    results, stats = validator.validate()

    # 从返回的统计信息中获取数据
    total = len(results)
    models_agree = stats['models_agree']
    paddle_unchanged = stats['paddle_unchanged']
    agree_and_unchanged = stats['agree_and_unchanged']
    agreed_modified_items = stats['agreed_modified_items']
    avg_iou_modified = stats['avg_iou_modified']
    overall_batch_ca = stats['overall_batch_ca']

    print(f"\n分析总结：")
    print(f"总处理项目数: {total}")
    if total > 0:
        print(f"模型一致（CA >= {args.threshold}）: {len(models_agree)} ({len(models_agree)/total*100:.1f}%)")
        if models_agree:
            print(f"模型一致时PaddleOCR与人工标注的总体CA: {overall_batch_ca:.4f}")
        print(f"PaddleOCR框未修改: {len(paddle_unchanged)} ({len(paddle_unchanged)/total*100:.1f}%)")
        print(f"模型一致且框未修改: {len(agree_and_unchanged)} ({len(agree_and_unchanged)/total*100:.1f}%)")
        if models_agree:
            print(f"模型一致的结果中，框被修改: {len(models_agree) - len(agree_and_unchanged)} ({(len(models_agree) - len(agree_and_unchanged))/len(models_agree)*100:.1f}%)")
            if agreed_modified_items:
                print(f"模型一致但框被修改数据的平均IOU: {avg_iou_modified:.4f}")

        # 计算模型一致数据的GT准确率
        total_agreed_ed = 0
        total_agreed_len = 0
        for r in models_agree:
            total_agreed_ed += r.get("gt_edit_distance", 0)
            total_agreed_len += r.get("gt_length", 0)

        if total_agreed_len > 0:
            batch_ca = max(0.0, 1.0 - (total_agreed_ed / total_agreed_len))
            print(f"模型一致数据的GT准确率 (Batch CA): {batch_ca:.4f}")

    # 计算模型一致情况下的统计
    agreed_modified_count = len(models_agree) - len(agree_and_unchanged)
    agreed_modified_ratio = agreed_modified_count / len(models_agree) if models_agree else 0.0

    # 准备输出数据
    output_data = {
        "summary": {
            "total_items": total,
            "threshold": args.threshold,
            "stats": {
                "models_agree_count": len(models_agree),
                "models_agree_ratio": len(models_agree) / total if total > 0 else 0.0,
                "models_agree_overall_ca_with_gt": overall_batch_ca if models_agree else 0.0,
                "paddle_unchanged_count": len(paddle_unchanged),
                "paddle_unchanged_ratio": len(paddle_unchanged) / total if total > 0 else 0.0,
                "agree_and_unchanged_count": len(agree_and_unchanged),
                "agree_and_unchanged_ratio": len(agree_and_unchanged) / total if total > 0 else 0.0,
                "agreed_modified_count": agreed_modified_count,
                "agreed_modified_ratio": agreed_modified_ratio,
                "agreed_modified_avg_iou": avg_iou_modified
            }
        },
        "results": results
    }

    # 保存JSON
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {args.output_file}")

    # 保存Excel
    xlsx_file = args.output_file.replace('.json', '.xlsx')
    df = pd.DataFrame(results)

    # 选择要导出的列
    columns = [
        "image_filename", "track_id", "ground_truth", "aliocr_text", "paddle_text",
        "ca_ali_paddle", "paddle_iou", "models_agree", "paddle_box_unchanged",
        "ca_ali_gt", "ca_paddle_gt", "both_models_qualified"
    ]

    # 只保留存在的列
    existing_columns = [col for col in columns if col in df.columns]
    df = df[existing_columns]

    df.to_excel(xlsx_file, index=False)
    print(f"Excel报告已保存到: {xlsx_file}")


if __name__ == "__main__":
    main()
