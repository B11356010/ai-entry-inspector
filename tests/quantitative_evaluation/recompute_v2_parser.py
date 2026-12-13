#!/usr/bin/env python3
"""v2.1 離線重算：以修正後 parser 重讀同一批 VLM 原始輸出（raw）。

背景（2026-12-10 Colab 消融實測）：
    whole 60 筆、whole-ocr 55 筆 error，多數不是模型答錯，而是
    category 寫同義詞（fruit/vegetable/cosmetics/medicine/shampoo）
    被舊 parser 拒絕。classification.raw 存有完整 VLM 原文，
    因此修正 parser 後可離線重算，不必重跑 GPU。

口徑（報告引用時務必註明）：
    * 「parser 修正後以同一批 VLM 原始輸出重算，未重跑模型」；
      模型輸出、耗時皆為 Colab 原始紀錄，僅解析/融合規則更新。
    * whole：parse_vlm_output(raw)；解析失敗 -> unknown + error。
    * whole-ocr：parse_vlm_output(raw) 後，與既有
      results/ocr_predictions_real.csv 的 OCR 文字分類以
      fuse_predictions 重演融合（原 raw 的 prompt 已含 OCR 文字，
      此點與原跑相同）；解析失敗時 fallback OCR 分類、再 unknown。
    * detector-only / coarse 不涉及 VLM parser，原 cache 直接彙總，
      另算 A-E 框級 F1（IoU>=0.5）。
    * 退化輸出（整段 !!!! 等）parser 判失敗，計入 degenerate 數；
      須重跑模型才可能救回，本腳本不硬猜。

輸出：results/v2_summary_parser_fixed.json（含修正前對照），
終端印四模式對照表。

用法（專案根目錄，無 GPU 可跑）：
  python tests/quantitative_evaluation/recompute_v2_parser.py
"""
import collections
import copy
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))

import run_v2_evaluation as rv2  # noqa: E402
from vlm_classifier import (  # noqa: E402
    _is_degenerate_text,
    classify_from_ocr_text,
    fuse_predictions,
    parse_vlm_output,
)

MODES = ("detector-only", "coarse", "whole", "whole-ocr")


def load_cache(mode):
    path = RESULTS / f"v2_{mode}.json"
    if not path.exists():
        raise SystemExit(f"找不到 {path}，請先把 Colab 的 quant_results_v2 "
                         "解壓、v2_*.json 放到 results/ 後再跑。")
    return json.loads(path.read_text(encoding="utf-8"))


def load_ocr_texts():
    path = RESULTS / "ocr_predictions_real.csv"
    return {r["image"]: r.get("ocr_text", "")
            for r in csv.DictReader(path.open(encoding="utf-8"))}


def _unknown_classification(raw, reason):
    return {
        "category": "unknown", "item": "unknown",
        "confidence": 0.0, "score": 0.0,
        "top3": [{"category": "unknown", "item": "unknown",
                  "confidence": 0.0}],
        "source": "unknown", "ocr_category": None,
        "fusion_reason": reason,
        "label": "unknown", "label_en": "unknown", "label_zh": "未知",
        "raw": raw, "error": reason,
    }


def recompute_whole_entry(image, entry, mode, ocr_texts):
    """以修正後 parser 重算單筆 whole / whole-ocr entry。"""
    entry = copy.deepcopy(entry)
    raw = (entry.get("classification") or {}).get("raw", "") or ""
    degenerate = _is_degenerate_text(raw)
    parsed = None if degenerate else parse_vlm_output(raw)

    ocr_result = None
    if mode == "whole-ocr":
        text = ocr_texts.get(image, "")
        if text and text.strip():
            ocr_result = classify_from_ocr_text(text)

    if parsed is not None:
        if ocr_result is not None:
            result = fuse_predictions(parsed, ocr_result)
        else:
            result = {**parsed, "score": parsed["confidence"],
                      "source": "vlm", "ocr_category": None,
                      "fusion_reason": "只有 vlm 結果"}
        result = {**result, "label": result["item"],
                  "label_en": result["item"], "raw": raw}
        entry["classification"] = result
        entry["error"] = None
        entry.pop("classification_error", None)
        return entry, "parsed"

    # 解析失敗：whole-ocr 先 fallback OCR、再 unknown（同 classify_whole_image）
    reason = ("VLM 退化輸出（!!!! 等無資訊文字），須重跑模型才可能救回"
              if degenerate else "VLM 輸出無法解析或 category 未知")
    if ocr_result is not None:
        result = fuse_predictions(None, ocr_result)
        result = {**result, "label": result["item"],
                  "label_en": result["item"], "raw": raw,
                  "error": f"VLM 解析失敗，改用 OCR 分類：{reason}"}
        entry["classification"] = result
        entry["error"] = None
        entry["classification_error"] = result["error"]
        return entry, "degenerate_ocr_fallback" if degenerate else "ocr_fallback"

    entry["classification"] = _unknown_classification(raw, reason)
    entry["error"] = f"classification_error: {reason}"
    return entry, "degenerate" if degenerate else "parse_failed"


def main():
    gt_by = rv2.load_gt()
    images = rv2.select_images(gt_by)
    ocr_texts = load_ocr_texts()

    summary = {
        "notes": [
            "parser 修正後以同一批 VLM 原始輸出（classification.raw）"
            "離線重算，未重跑模型；耗時為 Colab 原始紀錄。",
            "whole-ocr 融合以既有 ocr_predictions_real.csv 重演；"
            "原 raw 的 prompt 已含 OCR 文字。",
            "退化輸出（!!!!）判解析失敗，須重跑模型才可能救回。",
            "圖片級 top1/top3 與框級 F1 為不同口徑，不可混稱。",
        ],
        "before_parser_fix": {},
        "modes": {},
        "parser_recompute": {},
    }

    for mode in MODES:
        cache = load_cache(mode)
        summary["before_parser_fix"][mode] = rv2.evaluate_mode(
            mode, cache, images, gt_by)

        if mode in ("whole", "whole-ocr"):
            new_cache = {}
            outcomes = collections.Counter()
            outcomes_by_group = collections.defaultdict(collections.Counter)
            for image, entry in cache.items():
                new_entry, outcome = recompute_whole_entry(
                    image, entry, mode, ocr_texts)
                new_cache[image] = new_entry
                outcomes[outcome] += 1
                outcomes_by_group[entry.get("group", "?")][outcome] += 1
            summary["parser_recompute"][mode] = {
                "outcomes": dict(outcomes),
                "outcomes_by_group": {
                    g: dict(c) for g, c in sorted(outcomes_by_group.items())},
            }
            cache = new_cache

        summary["modes"][mode] = rv2.evaluate_mode(mode, cache, images, gt_by)

    out = RESULTS / "v2_summary_parser_fixed.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print("=== v2 消融（parser 修正後離線重算，未重跑模型）===")
    print(f"{'mode':<14}{'top1':>14}{'top3':>14}{'plant':>8}{'non_food':>10}"
          f"{'ham':>7}{'sausage':>9}{'multi':>8}{'boxF1':>8}{'err':>5}{'sec':>8}")
    for mode in MODES:
        r = summary["modes"][mode]
        il = r["image_level_AE_food"]
        pc = il["per_category"]
        food = il["food_ham_sausage"]
        box = r.get("box_level_AE")
        print(f"{mode:<14}"
              f"{il['top1_hits']:>4}/143={il['top1_accuracy']:<6.3f}"
              f"{il['top3_hits']:>4}/143={il['top3_accuracy']:<6.3f}"
              f"{pc['plant']['top1_hits']:>4}/20"
              f"{pc['non_food']['top1_hits']:>6}/20"
              f"{food['ham']['item_top1']:>4}/15"
              f"{food['sausage']['item_top1']:>6}/15"
              f"{r['multi']['any_hit']:>4}/22"
              f"{(box['overall']['f1'] if box else float('nan')):>8.4f}"
              f"{r['n_errors']:>5}"
              f"{(r['mean_seconds'] or float('nan')):>8.3f}")
        b = summary["before_parser_fix"][mode]
        bil = b["image_level_AE_food"]
        print(f"  修正前 top1 {bil['top1_hits']}/143={bil['top1_accuracy']:.3f}"
              f" top3 {bil['top3_hits']}/143={bil['top3_accuracy']:.3f}"
              f" errors {b['n_errors']}")
        if mode in summary["parser_recompute"]:
            print(f"  重算結果分布：{summary['parser_recompute'][mode]['outcomes']}")
    print(f"\n彙總已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
