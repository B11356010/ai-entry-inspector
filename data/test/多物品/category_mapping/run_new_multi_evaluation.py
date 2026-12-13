#!/usr/bin/env python3
"""只跑補交多物品新圖（20 張）的量化：detector-only + OCR + whole-ocr。

不重跑舊 165 張。Cache/resume：results_new_multi/<mode>.json 逐圖寫入，
中斷重跑自動跳過已完成（error 會重試）。原始輸出全存，之後改 parser/
計分可離線重算（--score-only，不 import 模型）。

用法（Colab，專案根目錄已解壓 v2.1 交付包、新圖包解壓為 new_multi/）：
  python new_multi/run_new_multi_evaluation.py --mode detector-only
  python new_multi/run_new_multi_evaluation.py --mode ocr
  python new_multi/run_new_multi_evaluation.py --mode whole-ocr
  python new_multi/run_new_multi_evaluation.py --score-only
"""
import argparse, collections, csv, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results_new_multi"
CATEGORIES = ["plant", "meat_seafood", "seeds_nuts", "processed", "non_food"]


def load_gt():
    rows = list(csv.DictReader((HERE / "ground_truth_new_multi.csv").open(encoding="utf-8")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    return by


def load_cache(mode):
    p = RESULTS / f"{mode}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[警告] {p.name} 損壞，改從空 cache 重跑", file=sys.stderr)
    return {}


def save_cache(mode, cache):
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"{mode}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def run_mode(mode, images, gt_by, force=False):
    from PIL import Image
    cache = load_cache(mode)
    todo = [i for i in images if force or i not in cache or cache[i].get("error")]
    if not todo:
        print(f"[{mode}] 全部已在 cache，跳過")
        return cache
    ocr_texts = {}
    if mode == "whole-ocr":
        ocr_cache = load_cache("ocr")
        missing = [i for i in todo if i not in ocr_cache or ocr_cache[i].get("error")]
        if missing:
            print(f"[錯誤] whole-ocr 需要先跑 --mode ocr，還缺 {len(missing)} 張", file=sys.stderr)
            raise SystemExit(2)
        ocr_texts = {i: ocr_cache[i].get("ocr_text", "") for i in todo}
    if mode == "detector-only":
        from image_model import detect_objects
    elif mode == "ocr":
        from ocr_model import recognize_text, get_full_text
    else:
        from vlm_classifier import classify_whole_image
    for idx, ref in enumerate(todo, 1):
        start = time.time()
        entry = dict(image=ref, source=gt_by[ref][0]["source"], mode=mode)
        try:
            image = Image.open(HERE / ref).convert("RGB")
            if mode == "detector-only":
                dets, _ = detect_objects(image, detection_threshold=0.35,
                                         use_vlm=False, label_mode="fine")
                dets = [dict(d) for d in dets]
                for d in dets:
                    box = d.get("box")
                    if box and not d.get("box_norm"):
                        d["box_norm"] = [box[0]/image.width, box[1]/image.height,
                                         box[2]/image.width, box[3]/image.height]
                entry["detections"] = dets
            elif mode == "ocr":
                results, _ = recognize_text(image)
                entry["ocr_text"] = get_full_text(results)
                entry["ocr_lines"] = len(results)
            else:
                entry["classification"] = classify_whole_image(
                    image, ocr_text=ocr_texts.get(ref, ""), use_ocr=True)
                entry["ocr_text_chars"] = len(ocr_texts.get(ref, ""))
            entry["error"] = None
            cls = entry.get("classification") or {}
            if cls.get("error") and cls.get("category") in (None, "unknown"):
                entry["error"] = f"classification_error: {cls['error']}"
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{mode}] {ref} 失敗：{entry['error']}", file=sys.stderr)
        entry["seconds"] = round(time.time() - start, 3)
        cache[ref] = entry
        save_cache(mode, cache)
        print(f"[{mode}] {idx}/{len(todo)} {ref} {entry['seconds']}s")
    return cache


def pred_categories(entry):
    cls = entry.get("classification")
    if cls:
        cats = [cls["category"]] if cls.get("category") else []
        for t in cls.get("top3") or []:
            c = t.get("category") if isinstance(t, dict) else None
            if c and c not in cats:
                cats.append(c)
        return cats
    dets = sorted(entry.get("detections") or [], key=lambda d: -(d.get("score") or 0))
    return [d.get("category") or "unknown" for d in dets]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0.0


def score_mode(mode, cache, gt_by):
    """多物品口徑：任一命中率、每圖分類 recall、detector 框級 P/R/F1。
    依 source 分開報（huixin 為 AI 生成圖，不與真實照片混報而不註明）。"""
    groups = collections.defaultdict(list)
    for img in gt_by:
        if img in cache:
            groups[gt_by[img][0]["source"]].append(img)
            groups["ALL_NEW"].append(img)
    out = {}
    for gname, images in sorted(groups.items()):
        any_hit = top1_hit = 0
        cat_recall_sum = 0.0
        tp = fp = fn = 0
        for img in images:
            gt_cats = {r["category"] for r in gt_by[img] if r["category"] in CATEGORIES}
            cats = pred_categories(cache[img])
            any_hit += bool(gt_cats & set(cats))
            top1_hit += bool(cats and cats[0] in gt_cats)
            cat_recall_sum += len(gt_cats & set(cats)) / len(gt_cats) if gt_cats else 0
            if mode == "detector-only":
                dets = sorted(cache[img].get("detections") or [],
                              key=lambda d: -(d.get("score") or 0))
                used = [False]*len(dets)
                for r in gt_by[img]:
                    if r["category"] not in CATEGORIES:
                        continue
                    gb = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                    best, bv = -1, 0.5
                    for i, d in enumerate(dets):
                        if used[i] or d.get("category") != r["category"] or not d.get("box_norm"):
                            continue
                        v = iou(gb, d["box_norm"])
                        if v >= bv:
                            best, bv = i, v
                    if best >= 0:
                        used[best] = True; tp += 1
                    else:
                        fn += 1
                fp += sum(1 for u in used if not u)
        n = len(images)
        rec = dict(n_images=n, any_hit=any_hit, any_rate=round(any_hit/n, 4) if n else 0,
                   top1_any_hit=top1_hit, top1_any_rate=round(top1_hit/n, 4) if n else 0,
                   mean_category_recall=round(cat_recall_sum/n, 4) if n else 0)
        if mode == "detector-only":
            p = tp/(tp+fp) if tp+fp else 0; r_ = tp/(tp+fn) if tp+fn else 0
            rec["box_level"] = dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4),
                                    recall=round(r_, 4),
                                    f1=round(2*p*r_/(p+r_), 4) if p+r_ else 0.0,
                                    iou_threshold=0.5)
        out[gname] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["detector-only", "ocr", "whole-ocr", "all"], default="all")
    ap.add_argument("--score-only", action="store_true", help="只用 cache 計分，不跑模型")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    gt_by = load_gt()
    images = sorted(gt_by)
    modes = ["detector-only", "ocr", "whole-ocr"] if args.mode == "all" else [args.mode]
    summary = {"n_new_images": len(images),
               "note": "新多物品分開報，不併入 A-E+food 87.4%；huixin 為 AI 生成寫實圖，source 分開列。"}
    for mode in modes:
        cache = load_cache(mode) if args.score_only else run_mode(mode, images, gt_by, args.force)
        if mode != "ocr":
            summary[mode] = score_mode(mode, cache, gt_by)
        summary[f"{mode}_errors"] = sum(1 for i in images if cache.get(i, {}).get("error"))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "new_multi_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
