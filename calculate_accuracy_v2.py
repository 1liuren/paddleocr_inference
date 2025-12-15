#!/usr/bin/env python
"""
OCR准确率计算脚本 V2
使用CA准确率（Character Accuracy）计算方式
基于编辑距离（Levenshtein Distance）计算：CA = (总字符数 - 编辑距离) / 总字符数
输出格式优化，按框类型和准确率排序
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import jiwer
import statistics


class AccuracyCalculatorV2:
    """准确率计算器 V2"""
    
    def __init__(self, result_root: str):
        """
        初始化计算器
        
        Args:
            result_root: OCR结果根目录或单个JSON文件路径
        """
        self.result_root = Path(result_root)
        self.is_single_file = self.result_root.is_file() and self.result_root.suffix.lower() == '.json'
        
    def calculate_char_accuracy(self, ground_truth: str, prediction: str) -> Dict:
        """
        计算字符级别的准确率（CA - Character Accuracy）
        基于编辑距离（Levenshtein Distance）计算CA准确率
        
        CA准确率公式：CA = (总字符数 - 编辑距离) / 总字符数
        其中编辑距离 = 替换数 + 插入数 + 删除数
        
        Args:
            ground_truth: 真实标注（人工标注）
            prediction: 预测结果（模型输出）
            
        Returns:
            准确率指标字典
        """
        # 归一化处理
        normalized_human = ground_truth
        normalized_model = prediction
        
        # 统计字符数
        total_model_chars = len(normalized_model)
        total_human_chars = len(normalized_human)
        
        # 如果两个字符串都为空，返回100%准确率
        if total_human_chars == 0 and total_model_chars == 0:
            return {
                "exact_match": 1,
                "similarity": 1.0,
                "accuracy": 1.0,
                "ca_accuracy": 1.0,
                "correct_chars": 0,
                "substitute_chars": 0,
                "insert_chars": 0,
                "delete_chars": 0,
                "edit_distance": 0,
                "model_chars": 0,
                "human_chars": 0
            }
        
        # 使用jiwer计算字符级错误率
        # 构造空格分隔的字符序列，让jiwer将其视为"单词"
        # 例如 "你好" -> "你 好"
        ref_sentence = " ".join(list(normalized_human))
        hyp_sentence = " ".join(list(normalized_model))
        
        # 如果其中一个为空，jiwer可能会处理异常，手动处理空情况
        if not ref_sentence:
            # Ground Truth为空，所有的Prediction都是插入（Insertion）
            # 注意：这里反直觉，prediction有的但GT没有，通常在jiwer中算Insertion
            # 但在CER计算中，如果GT为空，CER = I / 0 = inf，所以我们这里特殊处理
            # 为了统计一致性：
            return {
                "exact_match": 0,
                "similarity": 0.0,
                "accuracy": 0.0,
                "ca_accuracy": 0.0,
                "correct_chars": 0,
                "substitute_chars": 0,
                "insert_chars": total_model_chars, # 全部视为插入
                "delete_chars": 0,
                "edit_distance": total_model_chars,
                "model_chars": total_model_chars,
                "human_chars": 0
            }
            
        if not hyp_sentence:
            # Prediction为空，所有的GT都是删除（Deletion）
            return {
                "exact_match": 0,
                "similarity": 0.0,
                "accuracy": 0.0,
                "ca_accuracy": 0.0,
                "correct_chars": 0,
                "substitute_chars": 0,
                "insert_chars": 0,
                "delete_chars": total_human_chars, # 全部视为删除
                "edit_distance": total_human_chars,
                "model_chars": 0,
                "human_chars": total_human_chars
            }

        # 调用jiwer处理
        out = jiwer.process_words(ref_sentence, hyp_sentence)
        
        correct_chars = out.hits
        substitute_chars = out.substitutions
        delete_chars = out.deletions
        insertions_chars = out.insertions
        
        # 计算编辑距离（总错误数）
        # Jiwer: distance = S + D + I
        edit_distance = substitute_chars + delete_chars + insertions_chars
        
        # 计算CA准确率
        # CA = 1 - CER = 1 - (S + D + I) / N
        if total_human_chars > 0:
            cer = edit_distance / total_human_chars
            ca_accuracy = max(0.0, 1.0 - cer)
        else:
            ca_accuracy = 0.0
        
        # 传统准确率（基于正确字符数）
        accuracy = correct_chars / total_human_chars if total_human_chars > 0 else 0.0
        
        # 完全匹配
        exact_match = 1 if normalized_human == normalized_model else 0
        
        # 相似度 (Jiwer没有直接提供类似difflib的ratio，用CA近似或保留edit_distance)
        # 这里为了保持接口一致，可以用 1 - CER 作为相似度参考
        similarity = ca_accuracy
        
        return {
            "exact_match": exact_match,
            "similarity": similarity,
            "accuracy": accuracy,
            "ca_accuracy": ca_accuracy,
            "correct_chars": correct_chars,
            "substitute_chars": substitute_chars,
            "insert_chars": insertions_chars,
            "delete_chars": delete_chars,
            "edit_distance": edit_distance,
            "model_chars": total_model_chars,
            "human_chars": total_human_chars
        }
    
    def extract_text_from_ocr_result(self, ocr_result: Dict) -> str:
        """
        从OCR结果中提取识别的文本
        
        Args:
            ocr_result: OCR结果字典（简化格式：{"rec_texts": [...]}）
            
        Returns:
            识别的文本字符串
        """
        if not ocr_result:
            return ""
        
        try:
            # 新的简化格式：直接从rec_texts获取
            rec_texts = ocr_result.get('rec_texts', [])
            
            # 拼接所有识别的文本
            return "".join(rec_texts)
        except Exception:
            return ""
    
    def calculate_single_file_accuracy(self, json_path: Path) -> Dict:
        """
        计算单个结果文件的准确率
        
        Args:
            json_path: 结果JSON文件路径
            
        Returns:
            准确率统计
        """
        stats = {
            "file": str(json_path.name),
            "file_path": str(json_path),
            "total": 0,
            "exact_matches": 0,
            "total_accuracy": 0.0,
            "total_correct_chars": 0,
            "total_substitute_chars": 0,
            "total_insert_chars": 0,
            "total_delete_chars": 0,
            "total_edit_distance": 0,
            "total_model_chars": 0,
            "total_human_chars": 0,
            "errors": 0,
            # 按框类型统计
            "rotated": {
                "total": 0,
                "exact_matches": 0,
                "total_correct_chars": 0,
                "total_substitute_chars": 0,
                "total_insert_chars": 0,
                "total_delete_chars": 0,
                "total_edit_distance": 0,
                "total_model_chars": 0,
                "total_human_chars": 0,
                "errors": 0,
                "items": []  # 存储每个标注的详细信息
            },
            "standard": {
                "total": 0,
                "exact_matches": 0,
                "total_correct_chars": 0,
                "total_substitute_chars": 0,
                "total_insert_chars": 0,
                "total_delete_chars": 0,
                "total_edit_distance": 0,
                "total_model_chars": 0,
                "total_human_chars": 0,
                "errors": 0,
                "items": []  # 存储每个标注的详细信息
            }
        }
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            results = data.get('results', [])
            
            for result in results:
                stats['total'] += 1
                
                # 获取框类型
                box_type = result.get('box_type', 'unknown')
                
                # 如果有错误，跳过
                if result.get('error'):
                    stats['errors'] += 1
                    if box_type in ['rotated', 'standard']:
                        stats[box_type]['errors'] += 1
                        stats[box_type]['total'] += 1
                    continue
                
                # 获取ground truth和OCR结果
                ground_truth_list = result.get('ground_truth', [])
                ground_truth = "".join(ground_truth_list) if ground_truth_list else ""
                
                ocr_result = result.get('ocr_result', {})
                prediction = self.extract_text_from_ocr_result(ocr_result)
                
                # 计算准确率
                metrics = self.calculate_char_accuracy(ground_truth, prediction)
                
                # 总体统计
                stats['exact_matches'] += metrics['exact_match']
                stats['total_correct_chars'] += metrics['correct_chars']
                stats['total_substitute_chars'] += metrics['substitute_chars']
                stats['total_insert_chars'] += metrics['insert_chars']
                stats['total_delete_chars'] += metrics['delete_chars']
                stats['total_edit_distance'] += metrics['edit_distance']
                stats['total_model_chars'] += metrics['model_chars']
                stats['total_human_chars'] += metrics['human_chars']
                
                # 按框类型统计
                if box_type in ['rotated', 'standard']:
                    box_stats = stats[box_type]
                    box_stats['total'] += 1
                    box_stats['exact_matches'] += metrics['exact_match']
                    box_stats['total_correct_chars'] += metrics['correct_chars']
                    box_stats['total_substitute_chars'] += metrics['substitute_chars']
                    box_stats['total_insert_chars'] += metrics['insert_chars']
                    box_stats['total_delete_chars'] += metrics['delete_chars']
                    box_stats['total_edit_distance'] += metrics['edit_distance']
                    box_stats['total_model_chars'] += metrics['model_chars']
                    box_stats['total_human_chars'] += metrics['human_chars']
                    
                    # 存储单个标注的详细信息
                    box_stats['items'].append({
                        'unique_id': result.get('unique_id', ''),
                        'ground_truth': ground_truth,
                        'prediction': prediction,
                        'accuracy': metrics['accuracy'],  # 保留传统准确率
                        'ca_accuracy': metrics['ca_accuracy'],  # CA准确率
                        'exact_match': metrics['exact_match'],
                        'correct_chars': metrics['correct_chars'],
                        'substitute_chars': metrics['substitute_chars'],
                        'insert_chars': metrics['insert_chars'],
                        'delete_chars': metrics['delete_chars'],
                        'edit_distance': metrics['edit_distance'],
                        'model_chars': metrics['model_chars'],
                        'human_chars': metrics['human_chars']
                    })
            
            # 计算平均准确率（使用CA准确率）
            if stats['total_human_chars'] > 0:
                # CA准确率 = (总字符数 - 总编辑距离) / 总字符数
                stats['total_accuracy'] = (stats['total_human_chars'] - stats['total_edit_distance']) / stats['total_human_chars']
                stats['total_accuracy'] = max(0.0, min(1.0, stats['total_accuracy']))
            else:
                stats['total_accuracy'] = 0.0
            
            for box_type in ['rotated', 'standard']:
                if stats[box_type]['total_human_chars'] > 0:
                    # CA准确率 = (总字符数 - 总编辑距离) / 总字符数
                    stats[box_type]['accuracy'] = (stats[box_type]['total_human_chars'] - stats[box_type]['total_edit_distance']) / stats[box_type]['total_human_chars']
                    stats[box_type]['accuracy'] = max(0.0, min(1.0, stats[box_type]['accuracy']))
                else:
                    stats[box_type]['accuracy'] = 0.0
        
        except Exception as e:
            stats['error'] = f"处理文件异常: {str(e)}"
        
        return stats
    
    def calculate_all_accuracy(self, output_detail: bool = False) -> Dict:
        """
        计算所有结果文件的准确率
        
        Args:
            output_detail: 是否输出详细信息（每个标注的准确率）
            
        Returns:
            总体准确率统计
        """
        # 判断是单个文件还是目录
        if self.is_single_file:
            json_files = [self.result_root]
            if not self.result_root.exists():
                print(f"❌ 文件不存在: {self.result_root}")
                return {}
        else:
            # 查找所有结果JSON文件
            json_files = list(self.result_root.rglob("*.json"))
            
            if not json_files:
                print(f"❌ 在 {self.result_root} 中未找到结果文件")
                return {}
        
        print(f"找到 {len(json_files)} 个结果文件")
        print("正在计算准确率...")
        print("="*80)
        
        # 总体统计
        total_stats = {
            "total_files": len(json_files),
            "total_annotations": 0,
            "total_exact_matches": 0,
            "total_correct_chars": 0,
            "total_substitute_chars": 0,
            "total_insert_chars": 0,
            "total_delete_chars": 0,
            "total_edit_distance": 0,
            "total_model_chars": 0,
            "total_human_chars": 0,
            "total_errors": 0,
            "rotated": {
                "total": 0,
                "exact_matches": 0,
                "total_correct_chars": 0,
                "total_substitute_chars": 0,
                "total_insert_chars": 0,
                "total_delete_chars": 0,
                "total_edit_distance": 0,
                "total_model_chars": 0,
                "total_human_chars": 0,
                "errors": 0,
                "files": []  # 按准确率排序的文件列表
            },
            "standard": {
                "total": 0,
                "exact_matches": 0,
                "total_correct_chars": 0,
                "total_substitute_chars": 0,
                "total_insert_chars": 0,
                "total_delete_chars": 0,
                "total_edit_distance": 0,
                "total_model_chars": 0,
                "total_human_chars": 0,
                "errors": 0,
                "files": []  # 按准确率排序的文件列表
            }
        }
        
        # 处理每个文件
        for json_path in json_files:
            file_stats = self.calculate_single_file_accuracy(json_path)
            
            total_stats['total_annotations'] += file_stats['total']
            total_stats['total_exact_matches'] += file_stats['exact_matches']
            total_stats['total_correct_chars'] += file_stats['total_correct_chars']
            total_stats['total_substitute_chars'] += file_stats['total_substitute_chars']
            total_stats['total_insert_chars'] += file_stats['total_insert_chars']
            total_stats['total_delete_chars'] += file_stats['total_delete_chars']
            total_stats['total_edit_distance'] += file_stats['total_edit_distance']
            total_stats['total_model_chars'] += file_stats['total_model_chars']
            total_stats['total_human_chars'] += file_stats['total_human_chars']
            total_stats['total_errors'] += file_stats['errors']
            
            # 按框类型累加统计
            for box_type in ['rotated', 'standard']:
                box_file_stats = file_stats[box_type]
                total_stats[box_type]['total'] += box_file_stats['total']
                total_stats[box_type]['exact_matches'] += box_file_stats['exact_matches']
                total_stats[box_type]['total_correct_chars'] += box_file_stats['total_correct_chars']
                total_stats[box_type]['total_substitute_chars'] += box_file_stats['total_substitute_chars']
                total_stats[box_type]['total_insert_chars'] += box_file_stats['total_insert_chars']
                total_stats[box_type]['total_delete_chars'] += box_file_stats['total_delete_chars']
                total_stats[box_type]['total_edit_distance'] += box_file_stats['total_edit_distance']
                total_stats[box_type]['total_model_chars'] += box_file_stats['total_model_chars']
                total_stats[box_type]['total_human_chars'] += box_file_stats['total_human_chars']
                total_stats[box_type]['errors'] += box_file_stats['errors']
                
                # 存储文件级别的统计信息
                if box_file_stats['total'] > 0:
                    file_summary = {
                        'file': file_stats['file_path'],  # 使用完整路径
                        'total': box_file_stats['total'],
                        'exact_matches': box_file_stats['exact_matches'],
                        'accuracy': box_file_stats.get('accuracy', 0.0),
                        'correct_chars': box_file_stats['total_correct_chars'],
                        'substitute_chars': box_file_stats['total_substitute_chars'],
                        'insert_chars': box_file_stats['total_insert_chars'],
                        'delete_chars': box_file_stats['total_delete_chars'],
                        'edit_distance': box_file_stats['total_edit_distance'],
                        'model_chars': box_file_stats['total_model_chars'],
                        'human_chars': box_file_stats['total_human_chars'],
                        'errors': box_file_stats['errors']
                    }
                    
                    # 如果需要详细信息，添加items
                    if output_detail:
                        file_summary['items'] = box_file_stats['items']
                    
                    total_stats[box_type]['files'].append(file_summary)
        
        # 按准确率排序（升序，最差的在前面）
        for box_type in ['rotated', 'standard']:
            all_files = total_stats[box_type]['files']
            all_files.sort(key=lambda x: x['accuracy'])
            
            # 只保留最差的5个文件
            total_stats[box_type]['worst_files'] = all_files[:5]
            
            # 如果只有一个文件，不显示best_files（避免重复）
            if len(all_files) > 1:
                total_stats[box_type]['best_files'] = all_files[-5:][::-1]  # 最好的5个（倒序）
            else:
                total_stats[box_type]['best_files'] = []
            
            # 删除完整文件列表，节省空间
            del total_stats[box_type]['files']
            
            # 计算总体准确率（使用CA准确率）
            if total_stats[box_type]['total_human_chars'] > 0:
                # CA准确率 = (总字符数 - 总编辑距离) / 总字符数
                total_stats[box_type]['accuracy'] = (
                    (total_stats[box_type]['total_human_chars'] - total_stats[box_type]['total_edit_distance']) /
                    total_stats[box_type]['total_human_chars']
                )
                total_stats[box_type]['accuracy'] = max(0.0, min(1.0, total_stats[box_type]['accuracy']))
            else:
                total_stats[box_type]['accuracy'] = 0.0
        
        # 计算总体准确率（使用CA准确率）
        if total_stats['total_human_chars'] > 0:
            # CA准确率 = (总字符数 - 总编辑距离) / 总字符数
            total_stats['overall_accuracy'] = (
                (total_stats['total_human_chars'] - total_stats['total_edit_distance']) /
                total_stats['total_human_chars']
            )
            total_stats['overall_accuracy'] = max(0.0, min(1.0, total_stats['overall_accuracy']))
        else:
            total_stats['overall_accuracy'] = 0.0
        
        # 打印总结
        self.print_summary(total_stats)
        
        return total_stats
    
    def print_summary(self, stats: Dict):
        """打印统计摘要"""
        print("\n" + "="*80)
        print("准确率统计报告")
        print("="*80)
        
        print(f"\n总文件数: {stats['total_files']}")
        print(f"总标注数: {stats['total_annotations']}")
        print(f"错误数: {stats['total_errors']}")
        
        print(f"\n【总体准确率】")
        print(f"  完全匹配数: {stats['total_exact_matches']}/{stats['total_annotations']}")
        if stats['total_annotations'] > 0:
            print(f"  完全匹配率: {stats['total_exact_matches']/stats['total_annotations']*100:.2f}%")
        print(f"  CA准确率 (Character Accuracy): {stats['overall_accuracy']*100:.2f}%")
        print(f"  正确字符数: {stats['total_correct_chars']}")
        print(f"  替换字符数: {stats['total_substitute_chars']}")
        print(f"  插入字符数: {stats['total_insert_chars']}")
        print(f"  删除字符数: {stats['total_delete_chars']}")
        print(f"  编辑距离: {stats['total_edit_distance']}")
        print(f"  总字符数: {stats['total_human_chars']}")
        
        # 按框类型输出
        for box_type, box_name in [('rotated', '旋转框'), ('standard', '标准框')]:
            box_stats = stats[box_type]
            valid = box_stats['total'] - box_stats['errors']
            
            print(f"\n{'='*80}")
            print(f"【{box_name}统计】")
            print(f"{'='*80}")
            print(f"  总数: {box_stats['total']}")
            print(f"  有效数: {valid}")
            print(f"  错误数: {box_stats['errors']}")
            print(f"  完全匹配数: {box_stats['exact_matches']}/{valid}")
            print(f"  完全匹配率: {box_stats['exact_matches']/valid*100:.2f}%" if valid > 0 else "  完全匹配率: N/A")
            print(f"  CA准确率 (Character Accuracy): {box_stats['accuracy']*100:.2f}%")
            print(f"  正确字符数: {box_stats['total_correct_chars']}")
            print(f"  替换字符数: {box_stats['total_substitute_chars']}")
            print(f"  插入字符数: {box_stats['total_insert_chars']}")
            print(f"  删除字符数: {box_stats['total_delete_chars']}")
            print(f"  编辑距离: {box_stats['total_edit_distance']}")
            print(f"  总字符数: {box_stats['total_human_chars']}")
            
            # 显示准确率最低的5个文件
            print(f"\n  ⚠️  准确率最低的文件（需要改进）:")
            for i, file_info in enumerate(box_stats.get('worst_files', []), 1):
                print(f"    {i}. {file_info['file']}")
                print(f"       CA准确率: {file_info['accuracy']*100:.2f}% | 完全匹配: {file_info['exact_matches']}/{file_info['total']} | 正确字符: {file_info['correct_chars']}/{file_info['human_chars']} | 编辑距离: {file_info.get('edit_distance', 0)}")
            
            # 显示准确率最高的5个文件
            if box_stats.get('best_files'):
                print(f"\n  ✅ 准确率最高的文件（表现优秀）:")
                for i, file_info in enumerate(box_stats.get('best_files', []), 1):
                    print(f"    {i}. {file_info['file']}")
                    print(f"       CA准确率: {file_info['accuracy']*100:.2f}% | 完全匹配: {file_info['exact_matches']}/{file_info['total']} | 正确字符: {file_info['correct_chars']}/{file_info['human_chars']} | 编辑距离: {file_info.get('edit_distance', 0)}")
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="OCR准确率计算程序 V2")
    parser.add_argument("--result_root", type=str, required=True,
                        help="OCR结果根目录或单个JSON文件路径")
    parser.add_argument("--output_file", type=str, default=None,
                        help="输出统计结果到JSON文件（可选）")
    parser.add_argument("--detail", action="store_true",
                        help="输出详细信息（每个标注的准确率）")
    
    args = parser.parse_args()
    
    # 创建计算器并运行
    calculator = AccuracyCalculatorV2(result_root=args.result_root)
    stats = calculator.calculate_all_accuracy(output_detail=args.detail)
    
    # 保存到文件
    if args.output_file and stats:
        # 如果不需要详细信息，清理items
        if not args.detail:
            for box_type in ['rotated', 'standard']:
                for file_list_key in ['worst_files', 'best_files']:
                    if file_list_key in stats[box_type]:
                        for file_info in stats[box_type][file_list_key]:
                            if 'items' in file_info:
                                del file_info['items']
        
        # 重新组织JSON结构，将总体信息放在前面
        organized_stats = {
            "summary": {
                "total_files": stats['total_files'],
                "total_annotations": stats['total_annotations'],
                "total_errors": stats['total_errors'],
                "overall_accuracy": stats['overall_accuracy'],
                "accuracy_type": "CA (Character Accuracy)",
                "total_exact_matches": stats['total_exact_matches'],
                "exact_match_rate": stats['total_exact_matches'] / stats['total_annotations'] if stats['total_annotations'] > 0 else 0.0,
                "total_correct_chars": stats['total_correct_chars'],
                "total_substitute_chars": stats['total_substitute_chars'],
                "total_insert_chars": stats['total_insert_chars'],
                "total_delete_chars": stats['total_delete_chars'],
                "total_edit_distance": stats['total_edit_distance'],
                "total_model_chars": stats['total_model_chars'],
                "total_human_chars": stats['total_human_chars']
            },
            "by_box_type": {
                "rotated": {
                    "summary": {
                        "total": stats['rotated']['total'],
                        "valid": stats['rotated']['total'] - stats['rotated']['errors'],
                        "errors": stats['rotated']['errors'],
                        "accuracy": stats['rotated']['accuracy'],
                        "accuracy_type": "CA (Character Accuracy)",
                        "exact_matches": stats['rotated']['exact_matches'],
                        "exact_match_rate": stats['rotated']['exact_matches'] / (stats['rotated']['total'] - stats['rotated']['errors']) if (stats['rotated']['total'] - stats['rotated']['errors']) > 0 else 0.0,
                        "total_correct_chars": stats['rotated']['total_correct_chars'],
                        "total_substitute_chars": stats['rotated']['total_substitute_chars'],
                        "total_insert_chars": stats['rotated']['total_insert_chars'],
                        "total_delete_chars": stats['rotated']['total_delete_chars'],
                        "total_edit_distance": stats['rotated']['total_edit_distance'],
                        "total_model_chars": stats['rotated']['total_model_chars'],
                        "total_human_chars": stats['rotated']['total_human_chars']
                    },
                    "worst_files": stats['rotated'].get('worst_files', []),
                    "best_files": stats['rotated'].get('best_files', [])
                },
                "standard": {
                    "summary": {
                        "total": stats['standard']['total'],
                        "valid": stats['standard']['total'] - stats['standard']['errors'],
                        "errors": stats['standard']['errors'],
                        "accuracy": stats['standard']['accuracy'],
                        "accuracy_type": "CA (Character Accuracy)",
                        "exact_matches": stats['standard']['exact_matches'],
                        "exact_match_rate": stats['standard']['exact_matches'] / (stats['standard']['total'] - stats['standard']['errors']) if (stats['standard']['total'] - stats['standard']['errors']) > 0 else 0.0,
                        "total_correct_chars": stats['standard']['total_correct_chars'],
                        "total_substitute_chars": stats['standard']['total_substitute_chars'],
                        "total_insert_chars": stats['standard']['total_insert_chars'],
                        "total_delete_chars": stats['standard']['total_delete_chars'],
                        "total_edit_distance": stats['standard']['total_edit_distance'],
                        "total_model_chars": stats['standard']['total_model_chars'],
                        "total_human_chars": stats['standard']['total_human_chars']
                    },
                    "worst_files": stats['standard'].get('worst_files', []),
                    "best_files": stats['standard'].get('best_files', [])
                }
            }
        }
        
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(organized_stats, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 统计结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()

