#!/usr/bin/env python3
"""不用重跑 GPU，從 predictions_thr*.json 重新計分（修正版）。

為什麼需要這支：run_batch_evaluation.py 原本的 category_level 用
label_map.category_of(GT標籤) 推 GT 分類，但 GT 裡 'non-food'(E組20框)、
'dry grains'(C組10框) 與多物品組多數標籤（can/mug/toy...，174/230框）
在 label_map 裡沒有對應分類，會變成 'unknown'；預測標籤卻幾乎都有分類，
於是這些框幾乎不可能算 TP，category F1 被系統性低估、門檻比較也失真。
另外 food_dataset 30 張只有圖片級標籤（無框），原本計分整批跳過，
ham/sausage 偵測好壞完全沒被量到。

修正版分開報四件事，口徑寫清楚、不混在一起：
1. category_level_AE：只用 A-E 有框圖片（114框），GT 分類由組別定義
   （A=plant, B=meat_seafood, C=seeds_nuts, D=processed, E=non_food），
   IoU>=0.5 且預測分類相同算 TP。注意 B 組有 1 框 chicken instant noodles
   依組別算 meat_seafood（與原計分 processed 不同，報告需註明）。
2. exact_label_all_boxed：全部有框圖片（344框）精確標籤 P/R/F1，
   預測標籤先經 label_map.normalize_label 正規化。
3. food_image_level：ham/sausage 30 張圖片級命中率（精確標籤命中、
   肉類分類命中），無框故不算 IoU、不與框級分數合併。
4. E_false_alarm：E 非食品 20 張中，被偵測出食品分類的張數（誤報率）。

用法（專案根目錄）：
  python tests/quantitative_evaluation/rescore_predictions.py \
      tests/quantitative_evaluation/results/predictions_thr0.25.json [...]
不給參數時自動找 results/predictions_thr*.json。
輸出 results/rescore_thr*.json 並印出摘要。
"""
import collections, csv, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
GROUP_CATEGORY = {
    "A_plant": "plant", "B_meat_seafood": "meat_seafood",
    "C_seeds_nuts": "seeds_nuts", "D_processed": "processed",
    "E_nonfood": "non_food",
}
FOOD_CATEGORIES = {"plant", "meat_seafood", "seeds_nuts", "processed"}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def prf(t, f, n):
    p = t / (t + f) if t + f else 0
    r = t / (t + n) if t + n else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return dict(tp=t, fp=f, fn=n, precision=round(p, 4),
                recall=round(r, 4), f1=round(f1, 4))


def load_gt():
    rows = list(csv.DictReader((HERE / "ground_truth_real.csv").open(encoding="utf-8")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    return by


def box_score(gt_by, preds, images, gt_label_fn, pred_label_fn):
    tp = fp = fn = 0
    per = collections.defaultdict(lambda: [0, 0, 0])
    for img in images:
        gts = [g for g in gt_by[img] if g["x1"] != ""]
        ps = preds.get(img, {}).get("detections", [])
        used = [False] * len(ps)
        for g in gts:
            gb = [float(g[k]) for k in ("x1", "y1", "x2", "y2")]
            gl = gt_label_fn(g)
            best, bestiou = -1, 0.5
            for i, p in enumerate(ps):
                if used[i] or pred_label_fn(p) != gl:
                    continue
                v = iou(gb, p["box_norm"])
                if v >= bestiou:
                    best, bestiou = i, v
            if best >= 0:
                used[best] = True; tp += 1; per[gl][0] += 1
            else:
                fn += 1; per[gl][2] += 1
        for i, p in enumerate(ps):
            if not used[i]:
                fp += 1; per[pred_label_fn(p)][1] += 1
    return dict(overall=prf(tp, fp, fn),
                per_label={k: prf(*v) for k, v in sorted(per.items())})


def rescore(preds, gt_by):
    from label_map import category_of, normalize_label

    def pred_cat(p):
        return p.get("category") or category_of(p.get("label", ""))

    ae_images = [i for i, rs in gt_by.items() if rs[0]["group"] in GROUP_CATEGORY]
    boxed_images = [i for i, rs in gt_by.items() if any(r["x1"] != "" for r in rs)]
    food_images = [i for i, rs in gt_by.items() if rs[0]["group"] == "food_ham_sausage"]
    e_images = [i for i, rs in gt_by.items() if rs[0]["group"] == "E_nonfood"]

    exact_hits = meat_hits = 0
    for img in food_images:
        gt_label = gt_by[img][0]["label_en"].lower()
        dets = preds.get(img, {}).get("detections", [])
        if any(normalize_label(d.get("label", "")) == gt_label for d in dets):
            exact_hits += 1
        if any(pred_cat(d) == "meat_seafood" for d in dets):
            meat_hits += 1
    e_false = sum(
        1 for img in e_images
        if any(pred_cat(d) in FOOD_CATEGORIES
               for d in preds.get(img, {}).get("detections", [])))

    return dict(
        n_prediction_images=len(preds),
        category_level_AE=dict(
            n_images=len(ae_images),
            n_gt_boxes=sum(1 for i in ae_images for r in gt_by[i] if r["x1"] != ""),
            **box_score(gt_by, preds, ae_images,
                        lambda g: GROUP_CATEGORY[g["group"]], pred_cat)),
        exact_label_all_boxed=dict(
            n_images=len(boxed_images),
            n_gt_boxes=sum(1 for i in boxed_images for r in gt_by[i] if r["x1"] != ""),
            **box_score(gt_by, preds, boxed_images,
                        lambda g: g["label_en"].lower(),
                        lambda p: normalize_label(p.get("label", "")))),
        food_image_level=dict(
            n_images=len(food_images), exact_label_hits=exact_hits,
            exact_hit_rate=round(exact_hits / len(food_images), 4) if food_images else 0,
            meat_category_hits=meat_hits,
            meat_hit_rate=round(meat_hits / len(food_images), 4) if food_images else 0),
        E_false_alarm=dict(n_images=len(e_images), images_with_food_detection=e_false,
                           rate=round(e_false / len(e_images), 4) if e_images else 0),
    )


def main(argv):
    paths = [pathlib.Path(a) for a in argv] or sorted(RESULTS.glob("predictions_thr*.json"))
    if not paths:
        print("找不到 predictions_thr*.json，先跑 run_batch_evaluation.py 或指定路徑")
        return 1
    gt_by = load_gt()
    for path in paths:
        preds = json.loads(path.read_text(encoding="utf-8"))
        out = rescore(preds, gt_by)
        out_path = RESULTS / ("rescore_" + path.name.removeprefix("predictions_"))
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        ae = out["category_level_AE"]["overall"]
        ex = out["exact_label_all_boxed"]["overall"]
        print(f"{path.name}: 預測 {out['n_prediction_images']} 張 | "
              f"A-E分類 P={ae['precision']} R={ae['recall']} F1={ae['f1']} | "
              f"精確標籤 F1={ex['f1']} | ham/sausage 精確命中 "
              f"{out['food_image_level']['exact_label_hits']}/{out['food_image_level']['n_images']} | "
              f"E誤報 {out['E_false_alarm']['images_with_food_detection']}/{out['E_false_alarm']['n_images']} "
              f"-> {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
