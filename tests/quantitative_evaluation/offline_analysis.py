#!/usr/bin/env python3
"""離線分析舊快取（不需 GPU / torch）：診斷舊方法並支撐 v2 設計。

輸入（皆為既有 Colab 實跑快取，不重跑模型）：
  results/predictions_thr0.15.json / thr0.25 / thr0.35（165 張偵測結果）
  results/ocr_predictions_real.csv（165 張 OCR 文字）
  ground_truth_real.csv（GT；分類由組別定義，food=meat_seafood）

計算內容：
  1. 圖片級 top1/top3/any 分類命中（三門檻；A-E 113 張與 A-E+food 143 張；
     top1/top3 = 依 score 前 1/3 個偵測框的分類，含 unknown）
     與每類別 top1 accuracy。
  2. Score 掃描框級 F1（以 thr0.15 快取依 score 過濾 0.35/0.40/0.45，
     A-E、IoU>=0.5；0.35 應與 thr0.35 快取重算的 0.1494 一致）。
  3. Top-k 框級 F1（每張只留 score 前 k 個偵測，k=1/2/3/5/全部）。
  4. IoU 敏感度（thr0.35，IoU 0.1/0.3/0.5）：分清「分類找對」與
     「框定位準」是兩件事。
  5. 後處理模擬（drop unknown / drop medicine bottle / cap 5）：
     直接在快取上模擬，不必重跑 GPU；注意模擬是在同一測試集上看的，
     只能作設計依據、不可當獨立驗證成績。
  6. OCR 關鍵字分類圖片級 accuracy：優先 import
     vlm_classifier.classify_from_ocr_text（若 v2 程式已存在且可 import），
     否則用本檔內建的通用關鍵字版（一般食品/非食品詞彙，中英文常見詞，
     未使用本資料集 GT 標籤或品牌詞彙調參）。JSON 會註明實際來源。
  7. 標籤統計：unknown / medicine bottle 數量、detector 串接標籤、
     VLM 改標保留率（label == detector_label 比例）。

輸出 results/offline_analysis.json 並印摘要。本腳本不 import torch，
模型模組 import 失敗時自動退回通用關鍵字版，不影響其餘分析。

用法：python tests/quantitative_evaluation/offline_analysis.py
"""
import collections
import csv
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from run_v2_evaluation import (  # noqa: E402  純標準庫模組，不 import 模型
    CATEGORIES, GROUP_CATEGORY, box_score, det_category, gt_category,
    gt_items, load_gt, normalize_item,
)

THRESHOLDS = ("0.15", "0.25", "0.35")
AE_GROUPS = [g for g in GROUP_CATEGORY if g != "food_ham_sausage"]


def load_predictions(thr):
    path = RESULTS / f"predictions_thr{thr}.json"
    if not path.exists():
        raise SystemExit(f"找不到 {path}，請先確認舊 Colab 快取已放入 results/")
    return json.loads(path.read_text(encoding="utf-8"))


def sorted_dets(preds, image):
    return sorted(preds.get(image, {}).get("detections", []),
                  key=lambda d: -(d.get("score") or 0))


def rate(hits, n):
    return round(hits / n, 4) if n else 0.0


def image_level(preds, images, gt_by):
    top1 = top3 = any_hit = 0
    per_cat = {c: dict(n=0, top1=0, top3=0, any=0) for c in CATEGORIES}
    for img in images:
        gt_cat = gt_category(gt_by, img)
        cats = [det_category(d) for d in sorted_dets(preds, img)]
        h1 = bool(cats and cats[0] == gt_cat)
        h3 = gt_cat in cats[:3]
        ha = gt_cat in cats
        top1 += h1
        top3 += h3
        any_hit += ha
        pc = per_cat[gt_cat]
        pc["n"] += 1
        pc["top1"] += h1
        pc["top3"] += h3
        pc["any"] += ha
    n = len(images)
    return dict(
        n_images=n,
        top1_hits=top1, top1_accuracy=rate(top1, n),
        top3_hits=top3, top3_accuracy=rate(top3, n),
        any_hits=any_hit, any_accuracy=rate(any_hit, n),
        per_category={c: dict(n=v["n"], top1_hits=v["top1"],
                              top1_accuracy=rate(v["top1"], v["n"]),
                              top3_hits=v["top3"],
                              top3_accuracy=rate(v["top3"], v["n"]),
                              any_hits=v["any"],
                              any_accuracy=rate(v["any"], v["n"]))
                      for c, v in per_cat.items() if v["n"]},
    )


def filtered_preds(preds, keep):
    return {img: [d for d in sorted_dets(preds, img) if keep(d)]
            for img in preds}


def label_stats(preds):
    dets = [d for img in preds for d in preds[img].get("detections", [])]
    labels = collections.Counter(d.get("label", "") for d in dets)
    det_labels = collections.Counter(d.get("detector_label", "") for d in dets)
    retained = sum(1 for d in dets
                   if d.get("detector_label") and d.get("label") == d.get("detector_label"))
    with_det = sum(1 for d in dets if d.get("detector_label"))
    seconds = [v["seconds"] for v in preds.values()
               if isinstance(v.get("seconds"), (int, float))]
    return dict(
        n_images=len(preds), n_detections=len(dets),
        detections_per_image=round(len(dets) / len(preds), 2) if preds else 0,
        mean_seconds=round(sum(seconds) / len(seconds), 3) if seconds else None,
        unknown_label_detections=labels.get("unknown", 0),
        unknown_category_detections=sum(1 for d in dets
                                        if det_category(d) == "unknown"),
        medicine_bottle_detections=labels.get("medicine bottle", 0),
        top_labels=labels.most_common(8),
        top_detector_labels=[(k, v) for k, v in det_labels.most_common(6) if k],
        empty_detector_label=det_labels.get("", 0),
        vlm_retained_detector_label=retained,
        vlm_retained_rate=rate(retained, with_det),
        vlm_note=("detector_label 為偵測器原始（常為多詞串接）標籤，label 為 "
                  "VLM 改標後結果；保留率低表示 VLM 幾乎每框都改標。"),
    )


# ---------------------------------------------------------- OCR 關鍵字分類
# 通用詞彙：一般食品/日用品常見中英文詞，未依本資料集 GT 標籤、品牌或
# 包裝外文詞彙調參（例如不收 saumon/jamon 等資料集特有外文寫法）。
GENERIC_KEYWORDS = {
    "plant": ["apple", "banana", "orange", "lemon", "pear", "peach", "grape",
              "melon", "tomato", "carrot", "cucumber", "onion", "potato",
              "vegetable", "fruit", "salad",
              "蔬菜", "水果", "蘋果", "香蕉", "柳橙", "番茄", "胡蘿蔔",
              "小黃瓜", "洋蔥", "馬鈴薯"],
    "meat_seafood": ["ham", "sausage", "sausages", "bacon", "salami", "beef",
                     "pork", "chicken", "turkey", "meat", "salmon", "tuna",
                     "sardine", "sardines", "mackerel", "fish", "shrimp",
                     "seafood", "jerky",
                     "火腿", "香腸", "培根", "牛肉", "豬肉", "雞肉", "鮭魚",
                     "鮪魚", "沙丁魚", "海鮮", "肉乾"],
    "seeds_nuts": ["rice", "grain", "grains", "whole grain", "nuts", "nut",
                   "almond", "almonds", "cashew", "cashews", "pistachio",
                   "pistachios", "pecan", "pecans", "seed", "seeds", "chia",
                   "sunflower", "oat", "oats", "quinoa",
                   "米", "穀物", "堅果", "杏仁", "腰果", "開心果", "種子",
                   "奇亞籽", "葵花籽", "燕麥"],
    "processed": ["chips", "crisps", "cookies", "cookie", "cracker",
                  "crackers", "chocolate", "candy", "gummies", "gummy",
                  "juice", "jam", "jelly", "sauce", "ketchup", "mustard",
                  "dressing", "noodles", "ramen", "snack", "popcorn",
                  "cereal", "cheese", "milk", "yogurt", "butter", "coffee",
                  "餅乾", "巧克力", "糖果", "果汁", "果醬", "醬料", "泡麵",
                  "零食", "起司", "牛奶"],
    "non_food": ["shampoo", "lotion", "hand cream", "body wash",
                 "moisturising", "moisturizing", "sunscreen", "toothpaste",
                 "soap", "wipes", "tissue", "tissues", "pad", "pads",
                 "diaper", "detergent", "perfume", "cosmetics", "makeup",
                 "pain relief", "earplugs",
                 "護手霜", "洗髮精", "乳液", "防曬", "牙膏", "肥皂",
                 "濕紙巾", "面紙"],
}


def generic_ocr_category(text):
    """通用關鍵字版：各分類命中不同關鍵字數最高者勝；平手或零命中回 unknown。"""
    lowered = f" {(text or '').lower()} "
    scores = {}
    for cat, keywords in GENERIC_KEYWORDS.items():
        hits = 0
        for kw in keywords:
            if kw.isascii():
                if re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", lowered):
                    hits += 1
            elif kw in lowered:
                hits += 1
        scores[cat] = hits
    best = max(scores.values())
    winners = [c for c, s in scores.items() if s == best]
    if best == 0 or len(winners) != 1:
        return "unknown"
    return winners[0]


def load_ocr_classifier():
    """優先用 v2 的 classify_from_ocr_text；不存在/import 失敗用通用版。"""
    try:
        from vlm_classifier import classify_from_ocr_text
    except Exception as exc:
        return (generic_ocr_category,
                "generic_keywords_in_offline_analysis",
                f"vlm_classifier 不可用（{type(exc).__name__}: {exc}），"
                "改用本檔通用關鍵字版，未用 GT 詞彙調參。")

    def classify(text):
        result = classify_from_ocr_text(text or "")
        if isinstance(result, dict):
            return result.get("category") or "unknown"
        return str(result or "unknown")

    return classify, "vlm_classifier.classify_from_ocr_text", \
        "使用 v2 vlm_classifier.classify_from_ocr_text。"


def ocr_evaluation(gt_by, classify):
    path = RESULTS / "ocr_predictions_real.csv"
    rows = {r["image"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    images = [i for i, rs in gt_by.items() if rs[0]["group"] in GROUP_CATEGORY]
    per_cat = {c: dict(n=0, hits=0, covered=0) for c in CATEGORIES}
    confusion = {c: {col: 0 for col in CATEGORIES + ["unknown"]}
                 for c in CATEGORIES}
    hits = covered = 0
    food = {label: dict(n=0, item_keyword_hits=0, category_hits=0)
            for label in ("ham", "sausage")}
    for img in images:
        gt_cat = gt_category(gt_by, img)
        text = rows.get(img, {}).get("ocr_text", "")
        pred = classify(text)
        if pred not in CATEGORIES:
            pred = "unknown"
        confusion[gt_cat][pred] += 1
        hit = pred == gt_cat
        hits += hit
        covered += pred != "unknown"
        pc = per_cat[gt_cat]
        pc["n"] += 1
        pc["hits"] += hit
        pc["covered"] += pred != "unknown"
        if gt_by[img][0]["group"] == "food_ham_sausage":
            label = gt_by[img][0]["label_en"].strip().lower()
            if label in food:
                food[label]["n"] += 1
                food[label]["category_hits"] += hit
                if re.search(rf"(?<![a-z]){label}s?(?![a-z])", text.lower()):
                    food[label]["item_keyword_hits"] += 1
    n = len(images)
    return dict(
        n_images=n, hits=hits, accuracy=rate(hits, n),
        covered=covered, coverage=rate(covered, n),
        accuracy_when_covered=rate(hits, covered),
        per_category={c: dict(n=v["n"], hits=v["hits"],
                              accuracy=rate(v["hits"], v["n"]),
                              covered=v["covered"],
                              coverage=rate(v["covered"], v["n"]))
                      for c, v in per_cat.items() if v["n"]},
        confusion_gt_x_pred=confusion,
        food_ham_sausage=food,
        note=("OCR 單獨分類：無文字圖片（尤其 A 蔬果）必然 unknown 計錯；"
              "accuracy 須與 coverage 一起看，不可只報 covered 子集。"),
    )


# ---------------------------------------------------------------- 主分析
def main():
    gt_by = load_gt()
    ae_images = [i for i, rs in gt_by.items() if rs[0]["group"] in AE_GROUPS]
    main_images = [i for i, rs in gt_by.items() if rs[0]["group"] in GROUP_CATEGORY]
    food_images = [i for i, rs in gt_by.items()
                   if rs[0]["group"] == "food_ham_sausage"]
    e_images = [i for i, rs in gt_by.items() if rs[0]["group"] == "E_nonfood"]
    preds = {thr: load_predictions(thr) for thr in THRESHOLDS}

    out = dict(
        inputs=dict(predictions=[f"predictions_thr{t}.json" for t in THRESHOLDS],
                    ocr="ocr_predictions_real.csv",
                    ground_truth="ground_truth_real.csv",
                    n_images_total=len(gt_by),
                    n_AE=len(ae_images), n_AE_food=len(main_images)),
        definitions=dict(
            image_level=("top1/top3 = 依 score 前 1/3 個偵測框分類（含 unknown）"
                         "是否等於 GT 組別分類；any = 任一偵測框分類命中。"
                         "圖片級只量分類、不量框位置。"),
            box_level=("A-E 框級分類 F1：IoU>=門檻且分類相同算 TP，"
                       "貪婪配對，邏輯同 rescore_predictions。"),
        ),
        image_level={}, label_stats={}, food_and_E={},
    )
    for thr in THRESHOLDS:
        out["image_level"][thr] = dict(
            AE=image_level(preds[thr], ae_images, gt_by),
            AE_food=image_level(preds[thr], main_images, gt_by),
        )
        out["label_stats"][thr] = label_stats(preds[thr])
        exact = sum(1 for img in food_images
                    if gt_items(gt_by, img) & {normalize_item(d.get("label", ""))
                                                for d in sorted_dets(preds[thr], img)})
        meat = sum(1 for img in food_images
                   if any(det_category(d) == "meat_seafood"
                          for d in sorted_dets(preds[thr], img)))
        e_false = sum(1 for img in e_images
                      if any(det_category(d) in CATEGORIES[:-1]
                             for d in sorted_dets(preds[thr], img)))
        out["food_and_E"][thr] = dict(
            food_exact_hits=exact, food_n=len(food_images),
            food_meat_category_hits=meat,
            E_false_alarm_images=e_false, E_n=len(e_images))

    # Score 掃描：以 thr0.15 快取過濾（同一批偵測，純後處理模擬）
    out["score_sweep_box_f1_AE"] = {}
    for thr in (0.35, 0.40, 0.45):
        kept = filtered_preds(preds["0.15"], lambda d, t=thr: (d.get("score") or 0) >= t)
        out["score_sweep_box_f1_AE"][f"{thr:.2f}"] = \
            box_score(gt_by, kept, ae_images, 0.5)["overall"]

    # Top-k 框級 F1（三種門檻快取各算，k=1/2/3/5/全部）
    out["topk_box_f1_AE"] = {}
    for thr in THRESHOLDS:
        out["topk_box_f1_AE"][thr] = {}
        for k in (1, 2, 3, 5, None):
            kept = {img: sorted_dets(preds[thr], img)[:k] for img in preds[thr]}
            out["topk_box_f1_AE"][thr][str(k) if k else "all"] = \
                box_score(gt_by, kept, ae_images, 0.5)["overall"]

    # IoU 敏感度（thr0.35）
    kept35 = {img: sorted_dets(preds["0.35"], img) for img in preds["0.35"]}
    out["iou_sensitivity_box_f1_AE_thr0.35"] = {
        f"{iou_thr:.1f}": box_score(gt_by, kept35, ae_images, iou_thr)["overall"]
        for iou_thr in (0.1, 0.3, 0.5)
    }

    # 後處理模擬（thr0.35 基礎，除 cap5 用 thr0.15 顯示上限效果）
    sims = {
        "thr0.35_baseline": kept35,
        "thr0.35_drop_unknown": filtered_preds(
            preds["0.35"], lambda d: det_category(d) != "unknown"),
        "thr0.35_drop_medicine_bottle": filtered_preds(
            preds["0.35"], lambda d: normalize_item(d.get("label", "")) != "medicine bottle"),
        "thr0.15_cap5_per_image": {img: sorted_dets(preds["0.15"], img)[:5]
                                   for img in preds["0.15"]},
        "thr0.15_cap1_per_image": {img: sorted_dets(preds["0.15"], img)[:1]
                                   for img in preds["0.15"]},
    }
    out["postprocess_simulation_box_f1_AE"] = {
        name: box_score(gt_by, kept, ae_images, 0.5)["overall"]
        for name, kept in sims.items()
    }
    out["postprocess_note"] = ("後處理模擬在同一測試集快取上計算，僅作 v2 設計依據；"
                               "drop medicine bottle 會連帶刪掉 E 組 non_food 的 TP，"
                               "故 v2 採門控而非直接刪除。正式成績須以 v2 全量重跑為準。")

    classify, source, source_note = load_ocr_classifier()
    out["ocr_keyword_classification"] = dict(
        source=source, source_note=source_note,
        **ocr_evaluation(gt_by, classify))
    if source != "generic_keywords_in_offline_analysis":
        out["ocr_keyword_classification_generic_reference"] = \
            ocr_evaluation(gt_by, generic_ocr_category)

    # 與已知重算值的對照檢查（防口徑漂移）
    ae15 = out["image_level"]["0.15"]["AE"]
    out["checks_vs_known"] = dict(
        AE_thr0_15_top1=dict(expected="63/113=0.5575",
                             got=f"{ae15['top1_hits']}/{ae15['n_images']}={ae15['top1_accuracy']}"),
        AE_thr0_15_top3=dict(expected="86/113=0.7611",
                             got=f"{ae15['top3_hits']}/{ae15['n_images']}={ae15['top3_accuracy']}"),
        AE_thr0_15_any=dict(expected="95/113=0.8407",
                            got=f"{ae15['any_hits']}/{ae15['n_images']}={ae15['any_accuracy']}"),
        box_f1_thr0_35=dict(expected=0.1494,
                            got=out["score_sweep_box_f1_AE"]["0.35"]["f1"]),
    )

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "offline_analysis.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 離線分析：圖片級分類命中（舊快取）===")
    for thr in THRESHOLDS:
        ae = out["image_level"][thr]["AE"]
        af = out["image_level"][thr]["AE_food"]
        print(f"thr {thr}: A-E({ae['n_images']}) top1 {ae['top1_hits']} "
              f"({ae['top1_accuracy']:.1%}) top3 {ae['top3_hits']} "
              f"({ae['top3_accuracy']:.1%}) any {ae['any_hits']} "
              f"({ae['any_accuracy']:.1%}) | A-E+food({af['n_images']}) "
              f"top1 {af['top1_accuracy']:.1%} top3 {af['top3_accuracy']:.1%} "
              f"any {af['any_accuracy']:.1%}")
    print("\n=== 框級 F1（A-E, IoU>=0.5）score 掃描 / top-k / IoU 敏感度 ===")
    for thr, v in out["score_sweep_box_f1_AE"].items():
        print(f"score>={thr}: P={v['precision']} R={v['recall']} F1={v['f1']} "
              f"TP/FP/FN={v['tp']}/{v['fp']}/{v['fn']}")
    for thr in THRESHOLDS:
        row = " ".join(f"k={k}:F1={v['f1']}" for k, v in out["topk_box_f1_AE"][thr].items())
        print(f"top-k (thr{thr} 快取): {row}")
    for iou_thr, v in out["iou_sensitivity_box_f1_AE_thr0.35"].items():
        print(f"IoU>={iou_thr} (thr0.35): F1={v['f1']} TP/FP/FN={v['tp']}/{v['fp']}/{v['fn']}")
    print("\n=== 後處理模擬（同測試集，僅設計依據）===")
    for name, v in out["postprocess_simulation_box_f1_AE"].items():
        print(f"{name}: P={v['precision']} R={v['recall']} F1={v['f1']}")
    ocr = out["ocr_keyword_classification"]
    print(f"\n=== OCR 關鍵字分類（來源：{ocr['source']}）===")
    print(f"A-E+food {ocr['hits']}/{ocr['n_images']} = {ocr['accuracy']:.1%}；"
          f"coverage {ocr['covered']}/{ocr['n_images']} = {ocr['coverage']:.1%}；"
          f"covered 子集 accuracy {ocr['accuracy_when_covered']:.1%}")
    for cat, v in ocr["per_category"].items():
        print(f"  {cat}: {v['hits']}/{v['n']} = {v['accuracy']:.1%}"
              f"（coverage {v['covered']}/{v['n']}）")
    print(f"\n已寫入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
