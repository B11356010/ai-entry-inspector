#!/usr/bin/env python3
"""
量化評估計分器（純標準函式庫，不載入任何模型、不 import 專案的模型模組）

用法（在專案根目錄執行）：
    # 1) 影像辨識：比對 predictions.json 與 ground_truth.csv
    python tests/quantitative_evaluation/evaluate.py detection \
        --ground-truth tests/quantitative_evaluation/ground_truth.csv \
        --predictions tests/quantitative_evaluation/predictions.json \
        --iou-threshold 0.5

    # 2) OCR：比對 ocr_predictions.csv 與 ocr_ground_truth.csv
    python tests/quantitative_evaluation/evaluate.py ocr \
        --ground-truth tests/quantitative_evaluation/ocr_ground_truth.csv \
        --predictions tests/quantitative_evaluation/ocr_predictions.csv

    # 3) 法規查核：比對 regulation_results.csv（見 regulation_cases.csv 的格式說明）
    python tests/quantitative_evaluation/evaluate.py regulation \
        --predictions tests/quantitative_evaluation/regulation_results.csv

每個子命令都可加 --out <路徑> 把結果寫成 JSON，預設只印到終端機。

判定規則（與專案現況對齊，見同目錄 README.md）：
- 影像：IoU >= 門檻（預設 0.5）且正規化後標籤相同才算命中（TP）。
  標籤正規化沿用 image_model.py 的 normalize_label 別名。
- OCR：CER = 編輯距離 / 參考文字字元數；另算完全正確率與平均信心分數。
- 法規：現行 regulation_checker.py 只回 needs_review / insufficient_info，
  不做「允許 / 禁止」判定，所以這裡算的是「命中正確規則 id 的比率」，
  不是允許/禁止的正確率。
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# 沿用 image_model.py 的 normalize_label 別名（2026-12-10 讀到的版本）。
LABEL_ALIASES = {
    "water bottle": "bottle",
    "plastic water bottle": "bottle",
    "usb-c charger": "charger",
    "charging adapter": "charger",
    "baseball cap": "cap",
    # 測試紀錄 T02 / T05 出現過的中英文對照，僅作正規化，不代表模型一定輸出這些詞。
    "柳橙": "orange",
    "橘子": "orange",
    "手錶": "watch",
    "玩偶": "plush toy",
    "大耳狗泡澡球": "cinnamoroll bath ball",
}


def normalize_label(label):
    label = str(label or "").strip().lower()
    return LABEL_ALIASES.get(label, label)


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def levenshtein(a, b):
    """字元級編輯距離（標準函式庫實作，供 CER 使用）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cmd_detection(args):
    gt_by_image = defaultdict(list)
    with open(args.ground_truth, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row.get("image_file") or not row.get("gt_label"):
                continue
            gt_by_image[row["image_file"]].append({
                "label": normalize_label(row["gt_label"]),
                "box": [float(row[k]) for k in ("x1", "y1", "x2", "y2")],
            })
    with open(args.predictions, encoding="utf-8") as f:
        predictions = json.load(f)
    pred_by_image = defaultdict(list)
    for p in predictions if isinstance(predictions, list) else predictions.get("predictions", []):
        pred_by_image[p["image_file"]].append({
            "label": normalize_label(p.get("label")),
            "score": float(p.get("score", 0) or 0),
            "box": [float(v) for v in p["box"]],
        })

    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    total_tp = total_fp = total_fn = 0
    missed, false_positives = [], []
    times = []
    for p in predictions if isinstance(predictions, list) else []:
        if p.get("seconds") is not None:
            times.append(float(p["seconds"]))

    for image, gts in gt_by_image.items():
        preds = pred_by_image.get(image, [])
        # 貪婪配對：IoU 大的先配，每個 GT / 預測最多配一次。
        pairs = []
        for gi, gt in enumerate(gts):
            for pi, pred in enumerate(preds):
                if gt["label"] == pred["label"]:
                    pairs.append((iou(gt["box"], pred["box"]), gi, pi))
        pairs.sort(reverse=True)
        used_gt, used_pred = set(), set()
        for score, gi, pi in pairs:
            if score < args.iou_threshold or gi in used_gt or pi in used_pred:
                continue
            used_gt.add(gi)
            used_pred.add(pi)
            per_class[gts[gi]["label"]]["tp"] += 1
            total_tp += 1
        for gi, gt in enumerate(gts):
            if gi not in used_gt:
                per_class[gt["label"]]["fn"] += 1
                total_fn += 1
                missed.append({"image_file": image, "label": gt["label"]})
        for pi, pred in enumerate(preds):
            if pi not in used_pred:
                per_class[pred["label"]]["fp"] += 1
                total_fp += 1
                false_positives.append({"image_file": image, "label": pred["label"],
                                        "score": pred["score"]})
    # 只有預測、沒有 GT 的圖片，其預測全算 FP。
    for image, preds in pred_by_image.items():
        if image not in gt_by_image:
            for pred in preds:
                per_class[pred["label"]]["fp"] += 1
                total_fp += 1

    result = {
        "images_evaluated": len(gt_by_image),
        "iou_threshold": args.iou_threshold,
        "overall": prf(total_tp, total_fp, total_fn),
        "per_class": {k: prf(**v) for k, v in sorted(per_class.items())},
        "missed_gt": missed,
        "false_positives": false_positives,
    }
    if times:
        result["mean_seconds_per_image"] = round(sum(times) / len(times), 3)
        result["images_timed"] = len(times)
    return result


def cmd_ocr(args):
    refs = {}
    with open(args.ground_truth, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            refs[row["image_file"]] = row.get("reference_text", "") or ""
    rows = []
    with open(args.predictions, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cers, exact, confidences = [], 0, []
    per_item = []
    for row in rows:
        ref = refs.get(row["image_file"], "")
        pred = row.get("predicted_text", "") or ""
        cer = levenshtein(ref, pred) / len(ref) if ref else (0.0 if not pred else 1.0)
        cers.append(cer)
        exact += int(ref == pred)
        if row.get("mean_confidence"):
            confidences.append(float(row["mean_confidence"]))
        per_item.append({"image_file": row["image_file"], "cer": round(cer, 4),
                         "exact": ref == pred, "ref_chars": len(ref)})
    return {
        "items": len(rows),
        "mean_cer": round(sum(cers) / len(cers), 4) if cers else None,
        "exact_match_rate": round(exact / len(rows), 4) if rows else None,
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "per_item": per_item,
    }


def cmd_regulation(args):
    rows = []
    with open(args.predictions, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    hits, total = 0, 0
    per_rule = defaultdict(lambda: {"hit": 0, "total": 0})
    misses = []
    for row in rows:
        expected = (row.get("expected_rule_id") or "").strip()
        predicted = {s.strip() for s in (row.get("predicted_rule_ids") or "").split(";") if s.strip()}
        # expected 為空代表預期「查無規則」：預測也為空才算命中。
        hit = (expected in predicted) if expected else (not predicted)
        total += 1
        hits += int(hit)
        per_rule[expected or "(no_rule_expected)"]["total"] += 1
        per_rule[expected or "(no_rule_expected)"]["hit"] += int(hit)
        if not hit:
            misses.append({"case_id": row.get("case_id"), "expected_rule_id": expected,
                           "predicted_rule_ids": sorted(predicted),
                           "status": row.get("status")})
    return {
        "cases": total,
        "rule_hit_accuracy": round(hits / total, 4) if total else None,
        "per_rule": {k: {"accuracy": round(v["hit"] / v["total"], 4), **v}
                     for k, v in sorted(per_rule.items())},
        "misses": misses,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="AI 入境檢查系統量化評估計分器")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("detection", help="影像辨識 Precision/Recall/F1")
    p.add_argument("--ground-truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--out")
    p = sub.add_parser("ocr", help="OCR CER / 完全正確率")
    p.add_argument("--ground-truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out")
    p = sub.add_parser("regulation", help="法規規則命中率")
    p.add_argument("--predictions", required=True)
    p.add_argument("--out")
    args = parser.parse_args(argv)
    result = {"detection": cmd_detection, "ocr": cmd_ocr, "regulation": cmd_regulation}[args.command](args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if getattr(args, "out", None):
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已寫入 {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
