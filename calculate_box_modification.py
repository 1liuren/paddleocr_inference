import json
import numpy as np
from shapely.geometry import Polygon
import os


def load_model_results(file_path):
    """加载模型识别结果"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = {}
    for item in data:
        image_path = item['image_path']
        filename = os.path.basename(image_path)
        results[filename] = {
            'polys': item['rec_polys'],
            'full_path': image_path
        }
    return results


def load_manual_annotations_from_dir(dir_path):
    """从目录加载所有人工标注结果"""
    all_annotations = {}

    # 遍历目录中的所有json文件
    for filename in os.listdir(dir_path):
        if filename.endswith('.json'):
            file_path = os.path.join(dir_path, filename)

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

                        # 提取图片尺寸（从extra字段）
                        image_size = None
                        entry_items = entry.get('entry_items', [])
                        for item in entry_items:
                            if item.get('type') == 'image' and 'extra' in item:
                                extra = item['extra']
                                if ',' in extra:
                                    try:
                                        width, height = map(int, extra.split(','))
                                        image_size = (width, height)
                                    except:
                                        pass
                                break

                        # 提取标注框
                        annotations = entry.get('instance_anns', [])
                        polys = []
                        for ann in annotations:
                            if 'shape_data' in ann and 'vertices' in ann['shape_data']:
                                vertices = ann['shape_data']['vertices']
                                poly = [[v['x'], v['y']] for v in vertices]
                                polys.append(poly)

                        # 存储结果
                        all_annotations[image_filename] = {
                            'polys': polys,
                            'full_path': main_entry,
                            'size': image_size
                        }

            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                continue

    return all_annotations


def calculate_iou(poly1, poly2):
    """计算两个多边形的IOU"""
    try:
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


def match_boxes(model_polys, manual_polys, iou_threshold=0.5):
    """通过IOU匹配框"""
    matched_pairs = []
    unmatched_model = set(range(len(model_polys)))
    unmatched_manual = set(range(len(manual_polys)))

    # 计算所有可能的IOU
    iou_matrix = np.zeros((len(model_polys), len(manual_polys)))

    for i, model_poly in enumerate(model_polys):
        for j, manual_poly in enumerate(manual_polys):
            iou_matrix[i, j] = calculate_iou(model_poly, manual_poly)

    # 贪婪匹配：每次匹配IOU最大的对
    while len(unmatched_model) > 0 and len(unmatched_manual) > 0:
        # 找到最大IOU
        max_iou = 0
        best_pair = None

        for i in unmatched_model:
            for j in unmatched_manual:
                if iou_matrix[i, j] > max_iou:
                    max_iou = iou_matrix[i, j]
                    best_pair = (i, j)

        if max_iou >= iou_threshold:
            i, j = best_pair
            matched_pairs.append((i, j, max_iou))
            unmatched_model.remove(i)
            unmatched_manual.remove(j)
        else:
            break

    return matched_pairs, list(unmatched_model), list(unmatched_manual)


def find_corresponding_model_filename(manual_filename, model_filenames):
    """根据人工标注文件名找到对应的模型结果文件名"""
    # 直接查找文件名一致的情况
    if manual_filename in model_filenames:
        return manual_filename
    return None


def main():
    # 文件路径
    model_file = 'ocr_liantong.json'
    manual_dir = '6500第一批ocr'

    # 加载数据
    print("加载模型结果...")
    model_results = load_model_results(model_file)
    model_filenames = set(model_results.keys())
    print(f"模型结果包含 {len(model_filenames)} 个图片")

    print("加载人工标注...")
    manual_annotations = load_manual_annotations_from_dir(manual_dir)
    print(f"人工标注包含 {len(manual_annotations)} 个图片")

    # 统计变量
    total_stats = {
        'total_images': 0,
        'matched_images': 0,
        'total_model_boxes': 0,
        'total_manual_boxes': 0,
        'identical_boxes': 0,
        'modified_boxes': 0,
        'added_boxes': 0,
        'removed_boxes': 0
    }

    # 处理每个人工标注的图片
    for manual_filename, manual_data in manual_annotations.items():
        total_stats['total_images'] += 1

        print(f"\n处理图片: {manual_filename}")

        # 找到对应的模型结果
        model_filename = find_corresponding_model_filename(manual_filename, model_filenames)

        if not model_filename:
            print(f"  未找到对应的模型结果")
            continue

        if model_filename not in model_results:
            print(f"  模型结果中不存在: {model_filename}")
            continue

        total_stats['matched_images'] += 1

        model_data = model_results[model_filename]
        model_polys = model_data['polys']
        manual_polys = manual_data['polys']

        print(f"  对应模型文件: {model_filename}")
        print(f"  模型框数量: {len(model_polys)}, 人工框数量: {len(manual_polys)}")

        # 匹配框
        matched_pairs, unmatched_model, unmatched_manual = match_boxes(model_polys, manual_polys, iou_threshold=0.5)

        # 更新统计
        total_stats['total_model_boxes'] += len(model_polys)
        total_stats['total_manual_boxes'] += len(manual_polys)
        total_stats['added_boxes'] += len(unmatched_manual)
        total_stats['removed_boxes'] += len(unmatched_model)

        # 计算修改的框
        for _, _, iou in matched_pairs:
            if iou == 1.0:
                total_stats['identical_boxes'] += 1
            else:
                total_stats['modified_boxes'] += 1

        if matched_pairs:
            print(f"  匹配框对: {len(matched_pairs)}")
        else:
            print("  无匹配框对")

    # 输出总体统计结果
    print("\n" + "="*50)
    print("总体统计结果")
    print("="*50)

    print(f"总图片数: {total_stats['total_images']}")
    print(f"成功匹配图片数: {total_stats['matched_images']}")
    print(f"匹配率: {total_stats['matched_images']/total_stats['total_images']:.2%}")

    if total_stats['total_model_boxes'] > 0 and total_stats['total_manual_boxes'] > 0:
        print(f"\n框统计:")
        print(f"模型识别框总数: {total_stats['total_model_boxes']}")
        print(f"人工标注框总数: {total_stats['total_manual_boxes']}")
        print(f"完全相同的框: {total_stats['identical_boxes']}")
        print(f"位置修改的框: {total_stats['modified_boxes']}")
        print(f"新增的框: {total_stats['added_boxes']}")
        print(f"删除的框: {total_stats['removed_boxes']}")

        # 计算修改比例
        total_changes = total_stats['modified_boxes'] + total_stats['added_boxes'] + total_stats['removed_boxes']
        total_boxes = max(total_stats['total_model_boxes'], total_stats['total_manual_boxes'])
        if total_boxes > 0:
            modification_rate = total_changes / total_boxes
            print(f"\n修改比例: {modification_rate:.2%}")

            # 详细分析
            print("\n修改详情:")
            print(f"  位置调整: {total_stats['modified_boxes']/total_boxes:.2%}")
            print(f"  新增框: {total_stats['added_boxes']/total_boxes:.2%}")
            print(f"  删除框: {total_stats['removed_boxes']/total_boxes:.2%}")


if __name__ == "__main__":
    main()
