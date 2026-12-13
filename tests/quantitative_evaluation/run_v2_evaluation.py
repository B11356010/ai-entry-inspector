#!/usr/bin/env python3
"""v2 改進方法量化評估：detector-only / coarse / whole / whole-ocr 消融。

為什麼有這支：舊方法（Grounding DINO 細標籤偵測 + VLM 逐框改標）在
A-E 框級 F1（thr 0.35）僅 0.1494，但圖片級「正確分類有沒有出現」
在 thr 0.15 達 any 84.1% / top3 76.1% / top1 55.8%（113 張，離線分析
見 offline_analysis.py）。v2 因此同時量兩種口徑、並比較四種方法，
不可把圖片級數字冒充框級 F1：

  detector-only  detect_objects(use_vlm=False, thr=0.35, label_mode="fine")
                 純偵測器細標籤，量 VLM 改標到底幫忙還是幫倒忙。
  coarse         detect_objects(use_vlm=False, thr=0.35, label_mode="coarse")
                 偵測器直接用粗分類詞彙提示，量「少而準的候選詞」效果。
  whole          vlm_classifier.classify_whole_image(image)
                 整圖一次分類（回傳 top3 分類），不做框定位。
  whole-ocr      classify_whole_image(image, ocr_text=..., use_ocr=True)
                 OCR 文字取自既有 results/ocr_predictions_real.csv 快取，
                 **不重跑 OCR**；量 OCR 融合增益時須註明此口徑。

評估口徑（與 rescore_predictions.py 一致）：
  * GT 分類由組別定義：A=plant、B=meat_seafood、C=seeds_nuts、
    D=processed、E=non_food、food_ham_sausage=meat_seafood。
  * A-E + food（143 張）圖片級 top1/top3/any 分類命中、每類別 accuracy、
    混淆表（GT 分類 x top1 預測分類）、item 精確命中、平均耗時。
    detector/coarse 的 top1/top3 = 依 score 排序前 1/3 個偵測框的分類
    （含 unknown，與離線分析舊快取口徑相同）；whole/whole-ocr 的
    top1/top3 = classify_whole_image 回傳的 top3 分類清單。
  * food 組 ham/sausage 分開報 item 命中（any 與 top1）。
  * multi（22 張）分開報：只量「預測分類是否命中任一 GT 分類」
    （GT 分類由 label_map.category_of 對各框標籤推得，unknown 框不計），
    不與 A-E+food 合併，也不宣稱為多物品完整辨識率。
  * detector-only/coarse 另算 A-E 框級分類 F1（IoU>=0.5、貪婪配對，
    邏輯同 rescore_predictions.box_score）；whole 模式無框，不算框級。

Cache/resume：每種模式寫 results/v2_<mode>.json（逐圖寫入、中斷可續跑，
已完成圖片跳過；error 條目下次重試；--force 重跑所選圖片）。
彙總寫 results/v2_summary.json 並印終端摘要表。注意 --limit/--groups
小樣本跑出的 summary 只涵蓋所選範圍（summary 內有 scope 欄位），
全量結論須以全量跑完的 summary 為準。

本機無 torch / 無 GPU 時：真正跑模型才 import image_model /
vlm_classifier，import 失敗會印清楚錯誤並以 exit code 2 結束；
--offline 只重算既有 v2_*.json 快取的彙總，完全不 import 模型模組。

用法（專案根目錄，Colab GPU）：
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode detector-only
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode coarse
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode whole
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode whole-ocr
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode all --limit 5   # 小樣本測通
  python tests/quantitative_evaluation/run_v2_evaluation.py --mode all --offline   # 只重算彙總
"""
import argparse
import collections
import csv
import inspect
import io
import json
import pathlib
import sys
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"

MODES = ("detector-only", "coarse", "whole", "whole-ocr")
GROUP_CATEGORY = {
    "A_plant": "plant",
    "B_meat_seafood": "meat_seafood",
    "C_seeds_nuts": "seeds_nuts",
    "D_processed": "processed",
    "E_nonfood": "non_food",
    "food_ham_sausage": "meat_seafood",
}
GROUP_ORDER = ["A_plant", "B_meat_seafood", "C_seeds_nuts", "D_processed",
               "E_nonfood", "food_ham_sausage", "multi"]
CATEGORIES = ["plant", "meat_seafood", "seeds_nuts", "processed", "non_food"]
DETECTION_THRESHOLD = 0.35

_label_map = None
_label_map_tried = False


def _get_label_map():
    """label_map 為純 Python（無 torch），可安全 import；失敗時回 None。"""
    global _label_map, _label_map_tried
    if not _label_map_tried:
        _label_map_tried = True
        try:
            import label_map
            _label_map = label_map
        except Exception:
            _label_map = None
    return _label_map


def normalize_item(label):
    lm = _get_label_map()
    if lm is not None:
        try:
            return lm.normalize_label(str(label or ""))
        except Exception:
            pass
    return str(label or "").strip().lower()


def category_of_label(label):
    lm = _get_label_map()
    if lm is not None:
        try:
            return lm.category_of(str(label or ""))
        except Exception:
            pass
    return "unknown"


# ---------------------------------------------------------------- GT 載入
def load_gt():
    rows = list(csv.DictReader((HERE / "ground_truth_real.csv").open(encoding="utf-8")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    return by


def select_images(gt_by, groups=None, limit=0):
    """依組別輪流取圖（round-robin），讓 --limit 小樣本涵蓋各組而非只有 A 組。"""
    wanted = groups or GROUP_ORDER
    per_group = {g: sorted(i for i, rs in gt_by.items() if rs[0]["group"] == g)
                 for g in wanted}
    images = []
    while any(per_group.values()):
        for g in wanted:
            if per_group[g]:
                images.append(per_group[g].pop(0))
    if limit:
        images = images[:limit]
    return images


def gt_category(gt_by, image):
    return GROUP_CATEGORY.get(gt_by[image][0]["group"])


def gt_items(gt_by, image):
    return {r["label_en"].strip().lower() for r in gt_by[image] if r["label_en"].strip()}


def gt_multi_categories(gt_by, image):
    """multi 組 GT 分類集合：由各框標籤經 label_map 推得，unknown 不計。"""
    cats = {category_of_label(r["label_en"]) for r in gt_by[image]}
    return {c for c in cats if c in CATEGORIES}


# ------------------------------------------------------------ 預測條目解讀
def sorted_detections(entry):
    dets = entry.get("detections") or []
    return sorted(dets, key=lambda d: -(d.get("score") or 0))


def det_category(det):
    return det.get("category") or category_of_label(det.get("label", ""))


def entry_top_categories(entry):
    """回傳依序的預測分類清單（top1 = [0]，top3 = [:3]，any = 全部）。

    whole 模式用分類結果的 top3（主分類置首）；detector 模式用
    依 score 排序的偵測框分類（含 unknown，與舊快取離線口徑一致）。
    """
    cls = entry.get("classification")
    if cls:
        cats = []
        if cls.get("category"):
            cats.append(cls["category"])
        for t in cls.get("top3") or []:
            c = t.get("category") if isinstance(t, dict) else None
            if c and c not in cats:
                cats.append(c)
        return cats
    return [det_category(d) for d in sorted_detections(entry)]


def entry_top_items(entry):
    cls = entry.get("classification")
    if cls:
        items = []
        primary = cls.get("item") or cls.get("label_en") or cls.get("label")
        if primary:
            items.append(normalize_item(primary))
        for t in cls.get("top3") or []:
            if isinstance(t, dict):
                it = t.get("item") or t.get("label_en") or t.get("label")
                if it:
                    items.append(normalize_item(it))
        return items
    return [normalize_item(d.get("label_en") or d.get("label", ""))
            for d in sorted_detections(entry)]


# ---------------------------------------------------------------- 框級計分
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4),
                recall=round(r, 4), f1=round(f1, 4))


def box_score(gt_by, preds_by_image, images, iou_threshold=0.5):
    """A-E 框級分類 P/R/F1：IoU>=門檻且預測分類==GT 組別分類算 TP。

    配對邏輯同 rescore_predictions.box_score（每 GT 框貪婪取 IoU 最高
    的未用預測框）。preds_by_image: image -> detections list（需 box_norm）。
    """
    tp = fp = fn = 0
    per = collections.defaultdict(lambda: [0, 0, 0])
    n_gt_boxes = 0
    for img in images:
        gt_cat = gt_category(gt_by, img)
        gts = [g for g in gt_by[img] if g["x1"] != ""]
        n_gt_boxes += len(gts)
        ps = preds_by_image.get(img, [])
        used = [False] * len(ps)
        for g in gts:
            gb = [float(g[k]) for k in ("x1", "y1", "x2", "y2")]
            best, best_iou = -1, iou_threshold
            for i, p in enumerate(ps):
                if used[i] or det_category(p) != gt_cat or not p.get("box_norm"):
                    continue
                v = iou(gb, p["box_norm"])
                if v >= best_iou:
                    best, best_iou = i, v
            if best >= 0:
                used[best] = True
                tp += 1
                per[gt_cat][0] += 1
            else:
                fn += 1
                per[gt_cat][2] += 1
        for i, p in enumerate(ps):
            if not used[i]:
                fp += 1
                per[det_category(p)][1] += 1
    return dict(n_images=len(images), n_gt_boxes=n_gt_boxes,
                iou_threshold=iou_threshold, overall=prf(tp, fp, fn),
                per_category={k: prf(*v) for k, v in sorted(per.items())})


# ---------------------------------------------------------------- 彙總評估
def _rate(hits, n):
    return round(hits / n, 4) if n else 0.0


def evaluate_mode(mode, cache, images, gt_by):
    done = [i for i in images if i in cache]
    errors = [i for i in done if cache[i].get("error")]
    main_images = [i for i in done if gt_by[i][0]["group"] in GROUP_CATEGORY]
    multi_images = [i for i in done if gt_by[i][0]["group"] == "multi"]

    top1 = top3 = any_hit = 0
    per_cat = {c: dict(n=0, top1=0, top3=0, any=0) for c in CATEGORIES}
    confusion_cols = CATEGORIES + ["unknown", "none"]
    confusion = {c: {col: 0 for col in confusion_cols} for c in CATEGORIES}
    item_any = item_top1 = 0
    food = {label: dict(n=0, item_any=0, item_top1=0, category_top1=0)
            for label in ("ham", "sausage")}
    for img in main_images:
        entry = cache[img]
        gt_cat = gt_category(gt_by, img)
        cats = entry_top_categories(entry)
        pred_top1 = cats[0] if cats else "none"
        if pred_top1 not in confusion_cols:
            pred_top1 = "unknown"
        confusion[gt_cat][pred_top1] += 1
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
        items = entry_top_items(entry)
        gt_it = gt_items(gt_by, img)
        ia = bool(gt_it & set(items))
        i1 = bool(items and items[0] in gt_it)
        item_any += ia
        item_top1 += i1
        if gt_by[img][0]["group"] == "food_ham_sausage":
            label = gt_by[img][0]["label_en"].strip().lower()
            if label in food:
                f = food[label]
                f["n"] += 1
                f["item_any"] += ia
                f["item_top1"] += i1
                f["category_top1"] += h1

    multi = dict(n_images=len(multi_images), top1_any_hit=0, top3_any_hit=0,
                 any_hit=0, n_without_known_gt_category=0)
    for img in multi_images:
        gt_cats = gt_multi_categories(gt_by, img)
        if not gt_cats:
            multi["n_without_known_gt_category"] += 1
            continue
        cats = entry_top_categories(cache[img])
        multi["top1_any_hit"] += bool(cats and cats[0] in gt_cats)
        multi["top3_any_hit"] += bool(gt_cats & set(cats[:3]))
        multi["any_hit"] += bool(gt_cats & set(cats))
    multi_n = multi["n_images"] - multi["n_without_known_gt_category"]
    multi["top1_any_rate"] = _rate(multi["top1_any_hit"], multi_n)
    multi["top3_any_rate"] = _rate(multi["top3_any_hit"], multi_n)
    multi["any_rate"] = _rate(multi["any_hit"], multi_n)
    multi["note"] = ("multi 只報預測分類是否命中任一 GT 分類（GT 分類由 "
                     "label_map.category_of 推得、unknown 框不計），"
                     "不代表多物品逐一辨識正確率，不與 A-E+food 合併。")

    seconds = [cache[i]["seconds"] for i in done
               if isinstance(cache[i].get("seconds"), (int, float))]
    result = dict(
        mode=mode,
        n_selected=len(images),
        n_completed=len(done),
        n_errors=len(errors),
        error_images=errors[:10],
        mean_seconds=round(sum(seconds) / len(seconds), 3) if seconds else None,
        image_level_AE_food=dict(
            n_images=len(main_images),
            top1_hits=top1, top1_accuracy=_rate(top1, len(main_images)),
            top3_hits=top3, top3_accuracy=_rate(top3, len(main_images)),
            any_hits=any_hit, any_accuracy=_rate(any_hit, len(main_images)),
            per_category={c: dict(n=v["n"], top1_hits=v["top1"],
                                  top1_accuracy=_rate(v["top1"], v["n"]),
                                  top3_hits=v["top3"],
                                  top3_accuracy=_rate(v["top3"], v["n"]),
                                  any_hits=v["any"],
                                  any_accuracy=_rate(v["any"], v["n"]))
                          for c, v in per_cat.items() if v["n"]},
            confusion_gt_x_pred_top1=confusion,
            item_exact_any_hits=item_any,
            item_exact_any_rate=_rate(item_any, len(main_images)),
            item_exact_top1_hits=item_top1,
            item_exact_top1_rate=_rate(item_top1, len(main_images)),
            item_note=("item 精確命中以 GT label_en 為準；B/C/E 組 GT 標籤為 "
                       "processed fish / dry grains / non-food 等組別詞，"
                       "模型幾乎不可能精確命中，解讀時以 food 組為主。"),
            food_ham_sausage={k: dict(v, item_any_rate=_rate(v["item_any"], v["n"]),
                                      item_top1_rate=_rate(v["item_top1"], v["n"]),
                                      category_top1_rate=_rate(v["category_top1"], v["n"]))
                              for k, v in food.items()},
        ),
        multi=multi,
    )
    if mode in ("detector-only", "coarse"):
        ae_images = [i for i in done
                     if gt_by[i][0]["group"] in GROUP_CATEGORY
                     and gt_by[i][0]["group"] != "food_ham_sausage"]
        preds = {i: sorted_detections(cache[i]) for i in ae_images}
        result["box_level_AE"] = box_score(gt_by, preds, ae_images, 0.5)
    else:
        result["box_level_AE"] = None
        result["box_level_note"] = "whole 模式為整圖分類、無框定位，不計算框級 F1。"
    if mode == "whole-ocr":
        result["ocr_note"] = ("OCR 文字取自 results/ocr_predictions_real.csv 既有快取，"
                              "未重跑 OCR；耗時不含 OCR。")
    return result


# ---------------------------------------------------------------- 執行模型
def open_image(ref):
    from PIL import Image
    zip_name, _, name = ref.partition(":")
    with zipfile.ZipFile(ROOT / "data" / zip_name) as z:
        data = z.read(name)
    return Image.open(io.BytesIO(data)).convert("RGB")


def load_ocr_texts():
    path = RESULTS / "ocr_predictions_real.csv"
    if not path.exists():
        raise SystemExit(
            f"找不到 {path}：whole-ocr 模式需要既有 OCR 快取，"
            "請先跑 run_batch_evaluation.py --ocr，或把舊 results 一併上傳。")
    return {r["image"]: r.get("ocr_text", "")
            for r in csv.DictReader(path.open(encoding="utf-8"))}


def _import_model_module(name, mode):
    try:
        return __import__(name)
    except Exception as exc:  # ImportError / torch 缺失 / 檔案不存在
        print(f"[錯誤] 模式 {mode} 需要 import {name}，但失敗："
              f"{type(exc).__name__}: {exc}\n"
              "可能原因：(1) 本機無 torch/transformers 或無 GPU——請改在 Colab "
              "GPU 環境執行，並先 pip install -r requirements.txt；"
              "(2) v2 程式（vlm_classifier.py / 新版 image_model.py）尚未覆蓋到 "
              "repo——請先上傳並解壓 v2 交付包。\n"
              "若只想重算既有快取彙總，請加 --offline（不 import 模型）。",
              file=sys.stderr)
        raise SystemExit(2)


def _check_signature(fn, required, mode, fn_name):
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    missing = [r for r in required if r not in params]
    if missing:
        print(f"[錯誤] 模式 {mode} 需要 {fn_name} 支援參數 {missing}，"
              f"但目前簽名為 {inspect.signature(fn)}。\n"
              "這表示 repo 內的程式還不是 v2 版，請先上傳並解壓 v2 交付包覆蓋後再跑。",
              file=sys.stderr)
        raise SystemExit(2)


def cache_path(mode):
    return RESULTS / f"v2_{mode}.json"


def load_cache(mode):
    path = cache_path(mode)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[警告] {path.name} 不是有效 JSON（可能中斷寫入），改從空 cache 重跑；"
                  "原檔保留未刪，請自行確認。", file=sys.stderr)
            return {}
    return {}


def save_cache(mode, cache):
    RESULTS.mkdir(exist_ok=True)
    path = cache_path(mode)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def entry_config(mode, detector_model):
    if mode in ("detector-only", "coarse"):
        return dict(threshold=DETECTION_THRESHOLD, use_vlm=False,
                    label_mode="coarse" if mode == "coarse" else "fine",
                    detector_model=detector_model)
    return dict(use_ocr=(mode == "whole-ocr"))


def run_mode(mode, images, gt_by, force=False, detector_model="tiny"):
    cache = load_cache(mode)
    config = entry_config(mode, detector_model)
    todo = [i for i in images
            if force or i not in cache or cache[i].get("error")
            or cache[i].get("config") != config]
    if not todo:
        print(f"[{mode}] {len(images)} 張全部已在 cache，跳過（--force 可重跑）")
        return cache

    ocr_texts = load_ocr_texts() if mode == "whole-ocr" else {}
    if mode in ("detector-only", "coarse"):
        image_model = _import_model_module("image_model", mode)
        detect = image_model.detect_objects
        _check_signature(detect, ["detection_threshold", "use_vlm", "label_mode"],
                         mode, "image_model.detect_objects")
        if detector_model != "tiny":
            _check_signature(detect, ["detector_model"], mode,
                             "image_model.detect_objects")
    else:
        vlm = _import_model_module("vlm_classifier", mode)
        classify = vlm.classify_whole_image
        _check_signature(classify, ["ocr_text", "use_ocr"], mode,
                         "vlm_classifier.classify_whole_image")

    for idx, ref in enumerate(todo, 1):
        group = gt_by[ref][0]["group"]
        start = time.time()
        try:
            image = open_image(ref)
            if mode in ("detector-only", "coarse"):
                kwargs = dict(detection_threshold=DETECTION_THRESHOLD,
                              use_vlm=False, label_mode=config["label_mode"])
                if detector_model != "tiny":
                    kwargs["detector_model"] = detector_model
                dets, _annotated = detect(image, **kwargs)
                dets = [dict(d) for d in dets]
                for d in dets:
                    box = d.get("box")
                    if box and not d.get("box_norm"):
                        d["box_norm"] = [box[0] / image.width, box[1] / image.height,
                                         box[2] / image.width, box[3] / image.height]
                    d.setdefault("category", det_category(d))
                entry = dict(group=group, mode=mode, config=config,
                             detections=dets, classification=None)
            else:
                if mode == "whole-ocr":
                    result = classify(image, ocr_text=ocr_texts.get(ref, ""),
                                      use_ocr=True)
                else:
                    result = classify(image)
                if not isinstance(result, dict):
                    raise TypeError(f"classify_whole_image 應回傳 dict，得到 {type(result)}")
                entry = dict(group=group, mode=mode, config=config,
                             detections=[], classification=result)
                if mode == "whole-ocr":
                    entry["ocr_text_found"] = ref in ocr_texts
                    entry["ocr_text_chars"] = len(ocr_texts.get(ref, ""))
            entry["seconds"] = round(time.time() - start, 3)
            entry["error"] = None
            cls = entry.get("classification") or {}
            if cls.get("error") and cls.get("category") in (None, "unknown"):
                # VLM 失敗且無 OCR fallback 的 unknown 不算完成，
                # 標記 error 讓 resume 重試，避免把暫時性失敗（OOM 等）寫死。
                entry["error"] = f"classification_error: {cls['error']}"
            elif cls.get("error"):
                entry["classification_error"] = cls["error"]
        except SystemExit:
            raise
        except ImportError as exc:
            # torch/transformers 等套件缺失是環境問題、不是單圖失敗：
            # 立即停下給清楚錯誤，不逐圖記錄 error 假裝跑完。
            print(f"[錯誤] 模式 {mode} 執行時缺少套件："
                  f"{type(exc).__name__}: {exc}\n"
                  "本機無 torch/transformers 時無法跑模型，請改在 Colab GPU "
                  "環境執行並先 pip install -r requirements.txt；"
                  "只重算既有快取請加 --offline。",
                  file=sys.stderr)
            raise SystemExit(2)
        except Exception as exc:
            entry = dict(group=group, mode=mode, config=config, detections=[],
                         classification=None,
                         seconds=round(time.time() - start, 3),
                         error=f"{type(exc).__name__}: {exc}")
            print(f"[{mode}] {idx}/{len(todo)} {ref} 失敗：{entry['error']}"
                  "（已記錄，下次重跑會重試此圖）", file=sys.stderr)
        cache[ref] = entry
        save_cache(mode, cache)  # 逐圖寫入，中斷可 resume
        cats = entry_top_categories(entry)
        print(f"[{mode}] {idx}/{len(todo)} {group} top1={cats[0] if cats else 'none'} "
              f"{entry['seconds']}s {ref}")
    return cache


# ---------------------------------------------------------------- 主程式
def print_summary(summary):
    print("\n=== v2 消融摘要（圖片級 A-E+food；框級僅 detector/coarse A-E）===")
    header = (f"{'mode':<14}{'n':>5}{'top1':>9}{'top3':>9}{'any':>9}"
              f"{'item_any':>10}{'ham':>8}{'sausage':>9}{'multi_any':>11}"
              f"{'boxF1':>8}{'sec/img':>9}")
    print(header)
    print("-" * len(header))
    for mode, r in summary["modes"].items():
        il = r["image_level_AE_food"]
        food = il["food_ham_sausage"]
        box = r.get("box_level_AE")
        print(f"{mode:<14}{il['n_images']:>5}"
              f"{il['top1_accuracy']:>9.3f}{il['top3_accuracy']:>9.3f}"
              f"{il['any_accuracy']:>9.3f}{il['item_exact_any_rate']:>10.3f}"
              f"{food['ham']['item_any']:>4}/{food['ham']['n']:<3}"
              f"{food['sausage']['item_any']:>5}/{food['sausage']['n']:<3}"
              f"{r['multi']['any_rate']:>11.3f}"
              f"{(box['overall']['f1'] if box else float('nan')):>8.3f}"
              f"{(r['mean_seconds'] or float('nan')):>9.3f}")
        if r["n_errors"]:
            print(f"  [警告] {mode} 有 {r['n_errors']} 張 error，見 v2_summary.json")
    print("口徑提醒：top1/top3/any 為圖片級分類命中，不可與框級 F1 混稱；"
          "whole-ocr 的 OCR 文字來自既有快取、未重跑 OCR。")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="all",
                    choices=list(MODES) + ["all"],
                    help="要跑/彙總的模式（預設 all）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 張（各組輪流取，小樣本測通）")
    ap.add_argument("--groups", nargs="*", default=None,
                    help=f"只跑指定組別，可用：{' '.join(GROUP_ORDER)}")
    ap.add_argument("--force", action="store_true", help="忽略 cache 重跑所選圖片")
    ap.add_argument("--offline", action="store_true",
                    help="不 import 模型，只用既有 v2_*.json 快取重算彙總")
    ap.add_argument("--detector-model", default="tiny", choices=["tiny", "base"],
                    help="detector/coarse 的偵測模型（預設 tiny；改 base 會使舊 cache 失效重跑）")
    args = ap.parse_args(argv)

    groups = None
    if args.groups:
        groups = [g for chunk in args.groups for g in chunk.split(",") if g]
        bad = [g for g in groups if g not in GROUP_ORDER]
        if bad:
            ap.error(f"未知組別 {bad}，可用：{' '.join(GROUP_ORDER)}")
    modes = list(MODES) if args.mode == "all" else [args.mode]
    gt_by = load_gt()
    images = select_images(gt_by, groups, args.limit)
    RESULTS.mkdir(exist_ok=True)

    summary = dict(
        scope=dict(groups=groups or GROUP_ORDER, limit=args.limit,
                   n_selected=len(images), offline=args.offline,
                   detector_model=args.detector_model,
                   threshold=DETECTION_THRESHOLD),
        notes=[
            "GT 分類由組別定義（food=meat_seafood）；A-E+food 共 143 張、multi 22 張分開報。",
            "圖片級 top1/top3/any 與框級 F1 為不同口徑，不可混稱。",
            "whole-ocr 使用 results/ocr_predictions_real.csv 既有 OCR 文字，未重跑 OCR，耗時不含 OCR。",
            "accuracy 分母為已完成圖片數（n_completed）；小樣本 summary 不可當全量結論。",
        ],
        modes={},
    )
    for mode in modes:
        if args.offline:
            if not cache_path(mode).exists():
                print(f"[{mode}] --offline 但找不到 {cache_path(mode)}，跳過此模式"
                      "（需先在 Colab 跑該模式產生 cache）", file=sys.stderr)
                continue
            cache = load_cache(mode)
        else:
            cache = run_mode(mode, images, gt_by, force=args.force,
                             detector_model=args.detector_model)
        summary["modes"][mode] = evaluate_mode(mode, cache, images, gt_by)

    if not summary["modes"]:
        print("[錯誤] 沒有任何模式可彙總。", file=sys.stderr)
        return 1
    out = RESULTS / "v2_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\n彙總已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
