import json
import os
import argparse
from pathlib import Path
import jiwer
from typing import Dict, List, Tuple
import glob
import pandas as pd

class CrossValidator:
    def __init__(self, ali_path, mineru_path, high_threshold=0.8, gt_threshold=0.99):
        self.ali_path = Path(ali_path)
        self.mineru_path = Path(mineru_path)
        self.high_threshold = high_threshold
        self.gt_threshold = gt_threshold
        
    def extract_text(self, ocr_result):
        """Extract text from ocr_result dictionary"""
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
        """
        Returns dictionary with CA, edit_distance, and ref_len
        """
        # Normalize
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
             # All insertions
             return {"ca": 0.0, "edit_distance": len(hyp_norm), "ref_len": total_chars}
            
        if not hyp_sentence:
             # All deletions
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
        """Wrapper for backward compatibility"""
        return self.calculate_metrics(reference, hypothesis)["ca"]
            
    def get_file_pairs(self) -> List[Tuple[Path, Path]]:
        """
        Generate pairs of (ali_file, mineru_file) based on input paths
        """
        pairs = []
        
        # Case 1: Both are files
        if self.ali_path.is_file():
            if self.mineru_path.is_dir():
                 # ali is file, mineru is dir -> find corresponding file in mineru dir
                 mineru_file = self.mineru_path / self.ali_path.name
                 pairs.append((self.ali_path, mineru_file))
            else:
                 # both are files
                 pairs.append((self.ali_path, self.mineru_path))
        
        # Case 2: Ali is directory
        elif self.ali_path.is_dir():
            if not self.mineru_path.is_dir():
                print(f"Error: Ali path is directory but MinerU path is file: {self.mineru_path}")
                return []
                
            # Iterate over json files
            ali_files = list(self.ali_path.glob("*.json"))
            print(f"Found {len(ali_files)} files in {self.ali_path}")
            
            for ali_file in ali_files:
                mineru_file = self.mineru_path / ali_file.name
                pairs.append((ali_file, mineru_file))
        else:
             print(f"Error: Ali path does not exist: {self.ali_path}")
             
        return pairs

    def validate(self):
        results = []
        
        file_pairs = self.get_file_pairs()
        
        for ali_file, mineru_file in file_pairs:
            if not mineru_file.exists():
                print(f"Warning: Corresponding file not found in MinerU: {mineru_file.name}")
                continue
                
            try:
                with open(ali_file, 'r', encoding='utf-8') as f:
                    ali_data = json.load(f)
                with open(mineru_file, 'r', encoding='utf-8') as f:
                    mineru_data = json.load(f)
                    
                # Index MinerU results by track_id
                mineru_map = {}
                for item in mineru_data.get('results', []):
                    track_id = item.get('track_id')
                    if track_id:
                        mineru_map[track_id] = item
                
                # Compare
                for ali_item in ali_data.get('results', []):
                    track_id = ali_item.get('track_id')
                    if not track_id or track_id not in mineru_map:
                        continue
                        
                    mineru_item = mineru_map[track_id]
                    
                    # Get texts
                    ali_text = self.extract_text(ali_item.get('ocr_result'))
                    mineru_text = self.extract_text(mineru_item.get('ocr_result'))
                    
                    # Ground Truth (from Ali file as requested)
                    gt_list = ali_item.get('ground_truth', [])
                    ground_truth = "".join(gt_list) if isinstance(gt_list, list) else str(gt_list)
                    
                    # 1. Calculate CA (Ali vs MinerU)
                    ca_ali_mineru = self.calculate_ca(ali_text, mineru_text)
                    
                    record = {
                        "file": ali_file.name,
                        "track_id": track_id,
                        "ground_truth": ground_truth,
                        "ali_text": ali_text,
                        "mineru_text": mineru_text,
                        "ca_ali_mineru": ca_ali_mineru
                    }
                    
                    # Logic:
                    # 1. Check if models agree (CA >= threshold)
                    # 2. If they agree, calculate ED and RefLen for GT comparison
                    
                    if ca_ali_mineru >= self.high_threshold:
                        metrics_gt_ali = self.calculate_metrics(ground_truth, ali_text)
                        metrics_gt_mineru = self.calculate_metrics(ground_truth, mineru_text)
                        
                        record["ca_gt_ali"] = metrics_gt_ali["ca"]
                        record["ca_gt_mineru"] = metrics_gt_mineru["ca"]
                        
                        # Store metrics for batch calculation
                        record["gt_edit_distance"] = metrics_gt_ali["edit_distance"]
                        record["gt_length"] = metrics_gt_ali["ref_len"]
                        
                        record["models_agree"] = True
                        
                        # Check if qualified (Match GT >= threshold)
                        # Note: The qualification check here is per-item, but user also wants batch CA check.
                        # Keeping individual qualification for reporting details.
                        if metrics_gt_ali["ca"] >= self.gt_threshold and metrics_gt_mineru["ca"] >= self.gt_threshold:
                             record["is_qualified"] = True
                             record["status"] = "qualified" # High model agreement & Matches GT
                             record["both_models_qualified"] = True  # 两个模型都达到GT阈值
                        elif metrics_gt_ali["ca"] >= self.gt_threshold or metrics_gt_mineru["ca"] >= self.gt_threshold:
                             record["is_qualified"] = False
                             record["status"] = "high_agreement_but_wrong" # Models agree with each other but disagree with GT
                             record["both_models_qualified"] = False
                        else:
                             record["is_qualified"] = False
                             record["status"] = "high_agreement_but_wrong" # Models agree with each other but disagree with GT
                             record["both_models_qualified"] = False
                    else:
                        record["models_agree"] = False
                        record["is_qualified"] = False
                        record["status"] = "models_disagree"
                    
                    results.append(record)
                    
            except Exception as e:
                print(f"Error processing {ali_file.name}: {e}")
                
        return results

def main():
    parser = argparse.ArgumentParser(description="OCR Cross Validation Tool")
    parser.add_argument("--ali_dir", default="polygon_ocr_results_2", help="Directory or file path for AliOCR results")
    parser.add_argument("--mineru_dir", default="polygon_ocr_mineru", help="Directory or file path for MinerU OCR results")
    parser.add_argument("--output_file", default="cross_validation_report.json", help="Output JSON report file")
    parser.add_argument("--threshold", type=float, default=0.9, help="Threshold for high agreement (default: 0.9)")
    
    args = parser.parse_args()
    
    print(f"Starting Cross Validation with threshold: {args.threshold}")
    print(f"AliOCR Path: {args.ali_dir}")
    print(f"MinerU Path: {args.mineru_dir}")
    
    validator = CrossValidator(args.ali_dir, args.mineru_dir, high_threshold=args.threshold, gt_threshold=0.99)
    results = validator.validate()
    
    # Statistics
    total = len(results)
    models_agree = [r for r in results if r.get('models_agree')]
    qualified = [r for r in results if r.get('is_qualified')]
    high_agreement_wrong = [r for r in results if r.get('status') == 'high_agreement_but_wrong']
    models_disagree = [r for r in results if r.get('status') == 'models_disagree']

    # Overall statistics for fully qualified images (both models >= GT threshold)
    total_both_qualified = sum(1 for r in results if r.get('both_models_qualified'))
    
    print(f"\n分析总结：")
    print(f"处理总项目数: {total}")
    if total > 0:
        print(f"模型一致（CA >= {args.threshold}）: {len(models_agree)} ({len(models_agree)/total*100:.1f}%)")
        print(f"完全无需人工质检（两个模型都与GT CA >= {0.99}）: {total_both_qualified} ({total_both_qualified/total*100:.1f}%)")
    else:
        print("没有找到匹配的文件对进行处理")
    # print(f"  -> 合格（与标注匹配）: {len(qualified)} ({len(qualified)/total*100:.1f}%)")
    # print(f"  -> 一致但与标注不符: {len(high_agreement_wrong)} ({len(high_agreement_wrong)/total*100:.1f}%)")
    # print(f"模型不一致: {len(models_disagree)} ({len(models_disagree)/total*100:.1f}%)")
    
    # Calculate per-file statistics
    file_stats = {}

    # For batch CA calculation
    total_agreed_ed = 0
    total_agreed_len = 0

    for r in results:
        fname = r['file']
        if fname not in file_stats:
            file_stats[fname] = {
                "total": 0,
                "models_agree": 0,
                "qualified": 0,
                "high_agreement_wrong": 0,
                "models_disagree": 0,
                "agreed_ed": 0,
                "agreed_len": 0,
                "both_models_qualified": 0
            }
        
        stats = file_stats[fname]
        stats["total"] += 1
        if r.get('models_agree'):
            stats["models_agree"] += 1
            # Accumulate for batch CA
            ed = r.get("gt_edit_distance", 0)
            ref_len = r.get("gt_length", 0)
            stats["agreed_ed"] += ed
            stats["agreed_len"] += ref_len
            
            total_agreed_ed += ed
            total_agreed_len += ref_len
        
        if r.get('is_qualified'):
            stats["qualified"] += 1
        
        if r.get('status') == 'high_agreement_but_wrong':
            stats["high_agreement_wrong"] += 1
            
        if r.get('status') == 'models_disagree':
            stats["models_disagree"] += 1

        if r.get('both_models_qualified'):
            stats["both_models_qualified"] += 1

    # Calculate overall Batch CA for Agreed Items
    overall_batch_ca = 0.0
    if total_agreed_len > 0:
        overall_batch_ca = max(0.0, 1.0 - (total_agreed_ed / total_agreed_len))

    print(f"模型一致数据的GT准确率 (Batch CA): {overall_batch_ca:.4f}")

    # Create list for report
    per_file_report = []
    for fname, stats in file_stats.items():
        file_total = stats["total"]

        # Calculate file-level batch CA for agreed items
        file_batch_ca = 0.0
        if stats["agreed_len"] > 0:
            file_batch_ca = max(0.0, 1.0 - (stats["agreed_ed"] / stats["agreed_len"]))

        row = {
            "文件名": fname,
            "处理总项目数": file_total,
            "模型一致数量": stats["models_agree"],
            "模型一致比例": stats["models_agree"] / file_total if file_total > 0 else 0.0,
            "模型一致数据的GT准确率": file_batch_ca,
            "合格（与标注匹配）数量": stats["qualified"],
            "合格（与标注匹配）比例": stats["qualified"] / file_total if file_total > 0 else 0.0,
            "一致但与标注不符数量": stats["high_agreement_wrong"],
            "一致但与标注不符比例": stats["high_agreement_wrong"] / file_total if file_total > 0 else 0.0,
            "模型不一致数量": stats["models_disagree"],
            "模型不一致比例": stats["models_disagree"] / file_total if file_total > 0 else 0.0,
            "完全无需人工质检数量": stats["both_models_qualified"],
            "完全无需人工质检比例": stats["both_models_qualified"] / file_total if file_total > 0 else 0.0
        }
        per_file_report.append(row)

    output_data = {
        "summary": {
            "total_items": total,
            "threshold": args.threshold,
            "batch_ca_for_agreed": overall_batch_ca,
            "stats": {
                "qualified_count": len(qualified),
                "high_agreement_wrong_count": len(high_agreement_wrong),
                "models_disagree_count": len(models_disagree),
                "both_models_qualified_count": total_both_qualified,
                "both_models_qualified_ratio": total_both_qualified / total if total > 0 else 0.0
            }
        },
        "per_file_stats": per_file_report,
        "high_agreement_but_wrong": high_agreement_wrong,
    }
    
    # Save JSON
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {args.output_file}")
    
    # Save Excel
    xlsx_file = args.output_file.replace('.json', '.xlsx')
    df = pd.DataFrame(per_file_report)
    
    # Reorder columns to match user request roughly
    columns = [
        "文件名", "处理总项目数",
        "模型一致数量", "模型一致比例",
        "模型一致数据的GT准确率",
        "完全无需人工质检数量", "完全无需人工质检比例"
    ]
    df = df[columns]
    
    df.to_excel(xlsx_file, index=False)
    print(f"Excel report saved to {xlsx_file}")

if __name__ == "__main__":
    main()
