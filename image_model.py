"""
image_model.py
行李物品辨識模組

流程：
    1. Grounding DINO（detector）依 CANDIDATE_LABELS 找候選框；
    2. 跨標籤 NMS 去除同一個物品被多個標籤重複框選的結果；
    3. Qwen2.5-VL（VLM）看每個候選框的裁切圖確認標籤：
       食品類走 classify_food_crop、藥瓶走 classify_medicine_crop、
       其餘走 classify_crop；VLM 不確定或失敗時保留 detector 標籤。

正確性設計：
    - CANDIDATE_LABELS 去重並涵蓋資料集 A~E 五類，避免同一物品
      被十幾個近義標籤（medicine bottle / pill bottle / ...）
      重複偵測；寫法統一交給 label_map.normalize_label。
    - VLM 載入失敗（記憶體不足、權重下載失敗等）只停用 VLM，
      退回 detector-only 結果，不讓整體辨識失敗。
    - torch / transformers 延遲載入：import 本模組不需要 torch，
      純邏輯函式（normalize_label、remove_duplicate_boxes、
      calculate_iou）可在沒有 GPU 套件的環境測試。

v2 修繕（2026-12-10 量化錯誤分析後，舊路徑保留作消融對照）：
    - 預設門檻 0.35、最多 5 筆：量化顯示 thr 0.35 的框級 F1
      （0.1494）優於 0.15 / 0.25，過度偵測是主要誤報來源。
    - split_detector_label 拆解 detector 黏連標籤
      （medicine bottle vitamin bottle 曾出現 66 次）。
    - gate_vlm_label 門控 VLM 改標：舊版 675 筆只保留 128 筆
      detector 原標籤、許多改標是錯的；現在跨類別改標與
      無瓶身證據的 medicine / vitamin bottle 一律不接受。
    - 粗類別模式（label_mode="coarse"，5 個粗標籤）與
      grounding-dino-base 切換（detector_model="base"），
      供量化消融比較「粗類別 / 大模型」是否優於 54 細標籤。
    - 最終標籤 unknown 的 detection 不回傳。
    - 新方法（整圖 VLM 分類）見 vlm_classifier.py。
"""

import re

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - Pillow 為 requirements 既有套件
    Image = None
    ImageDraw = None

from label_map import (
    FOOD_CATEGORIES,
    FOOD_LABELS,
    LABEL_CATEGORY,
    category_of,
    normalize_label,
    to_zh,
)

__all__ = [
    "CANDIDATE_LABELS",
    "COARSE_LABELS",
    "COARSE_LABEL_CATEGORY",
    "COARSE_LABEL_REPRESENTATIVE",
    "DETECTOR_ID",
    "DETECTOR_IDS",
    "VLM_ID",
    "calculate_iou",
    "category_of",
    "classify_crop",
    "classify_food_crop",
    "classify_medicine_crop",
    "detect_objects",
    "gate_vlm_label",
    "get_device",
    "load_detector",
    "load_models",
    "load_vlm",
    "normalize_label",
    "remove_duplicate_boxes",
    "run_vlm_raw",
    "split_detector_label",
    "to_zh",
]


# =========================
# 1. 模型設定
# =========================

DETECTOR_ID = "IDEA-Research/grounding-dino-tiny"
# detector_model 參數對照：tiny 為預設，base 供量化消融比較
DETECTOR_IDS = {
    "tiny": DETECTOR_ID,
    "base": "IDEA-Research/grounding-dino-base",
}
VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# DEVICE 延遲判斷：import 時不碰 torch，第一次 get_device() 才決定。
# 預設值僅供外部讀取，實際載入模型時以 get_device() 回傳為準。
DEVICE = "cpu"
_device_resolved = False

# 2026-12-10 量化：thr 0.35 框級 F1 0.1494 優於 0.15 / 0.25；
# 過度偵測是主要誤報來源，最多回傳 5 筆（同時限制 VLM 呼叫數）。
DETECTION_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.20
MAX_DETECTIONS = 5

# Grounding DINO 會根據這些文字尋找候選物品。
# 原則：每個物品只留一個最具代表性的標籤（不重複、不堆近義詞），
# 涵蓋資料集 A 蔬果 / B 加工肉海鮮 / C 種子堅果穀物 /
# D 一般加工食品 / E 非食品對照組；另加少數泛用詞
# （fruit、vegetable、meat、seafood、snack）作為具體標籤漏檢時的保險，
# 重複框由跨標籤 NMS 處理。
CANDIDATE_LABELS = [
    # A 蔬果
    "apple", "banana", "orange", "kiwi", "pear",
    "carrot", "cucumber", "eggplant", "onion", "bell pepper",
    "fruit", "vegetable", "dried fruit",
    # B 加工肉 / 海鮮
    "beef jerky", "pork jerky", "sausage", "salami", "bacon", "ham",
    "canned tuna", "canned salmon", "smoked salmon", "sardines",
    "meat", "seafood",
    # C 種子堅果穀物
    "seeds", "nuts", "cashew", "pistachio", "almond",
    "rice", "chia seeds", "sunflower seeds",
    # D 一般加工食品
    "cookies", "chocolate", "candy", "chips",
    "juice", "jam", "sauce", "instant noodles", "snack",
    # E 非食品對照組
    "lotion", "shampoo", "sunscreen", "toothpaste", "wet wipes",
    "medicine bottle", "vitamin bottle", "cosmetics",
    "clothing", "charger", "bottle", "suitcase",
]

# 粗類別模式（label_mode="coarse"）：只用 5 個粗標籤偵測，
# 假設是「類別層級」比 54 個細標籤更容易對齊、誤報更少；
# 量化消融用來驗證此假設。category 直接由粗標籤對照，
# label 用代表名（粗標籤本身），label_zh 用中文類別名，
# 不經 VLM 改標（改標會把粗類別又變回細標籤，失去消融意義）。
COARSE_LABELS = [
    "fresh fruit and vegetables",
    "processed meat and seafood package",
    "seeds nuts and grains package",
    "processed food package",
    "non-food product",
]

COARSE_LABEL_CATEGORY = {
    "fresh fruit and vegetables": "plant",
    "processed meat and seafood package": "meat_seafood",
    "seeds nuts and grains package": "seeds_nuts",
    "processed food package": "processed",
    "non-food product": "non_food",
}

# 粗標籤 -> (代表 label, 中文顯示名)
COARSE_LABEL_REPRESENTATIVE = {
    "fresh fruit and vegetables": ("fresh fruit and vegetables", "蔬果類"),
    "processed meat and seafood package": (
        "processed meat and seafood package", "加工肉／海鮮類"),
    "seeds nuts and grains package": (
        "seeds nuts and grains package", "種子堅果穀物類"),
    "processed food package": ("processed food package", "一般加工食品類"),
    "non-food product": ("non-food product", "非食品類"),
}


def get_device():
    """延遲判斷運算裝置；沒有 torch 時回傳 "cpu"（僅供純邏輯使用）。"""
    global DEVICE, _device_resolved
    if not _device_resolved:
        try:
            import torch

            DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            DEVICE = "cpu"
        _device_resolved = True
    return DEVICE


# =========================
# 1b. 標籤拆解與 VLM 改標門控（純邏輯，不需 torch）
# =========================

# 已知標籤集合：候選細標籤 + label_map 標準標籤 + 粗標籤。
# 黏連拆解時長詞優先掃描，讓 medicine bottle 勝過 bottle。
_KNOWN_LABELS = sorted(
    set(CANDIDATE_LABELS) | set(LABEL_CATEGORY) | set(COARSE_LABELS),
    key=len, reverse=True,
)


def split_detector_label(label):
    """拆解 detector 黏連標籤，回傳第一個已知標籤（正規化後）。

    Grounding DINO 有時把 query 中相鄰標籤黏在一起回傳，
    例如 "medicine bottle vitamin bottle"（量化中出現 66 次），
    直接 normalize 雖能猜中第一個，但 "vitamin bottle medicine
    bottle" 之類順序會猜錯、且無法追溯。本函式以已知標籤
    長詞優先掃描：優先取起始位置最早的已知標籤，同位置取最長者
    （medicine bottle 勝過 bottle）。detector_label 欄位仍保留原文。

    例： "medicine bottle vitamin bottle" -> "medicine bottle"
         "ham sausage" -> "ham"
         "blue lotion tube" -> "lotion"（無黏連，走 normalize）
         對照不到的原文 -> normalize_label 結果（不硬猜）。
    """
    if label is None:
        return "unknown"
    text = re.sub(r"\s+", " ",
                  str(label).strip().lower().replace(".", " ")
                  .replace(",", " ")).strip()
    if not text:
        return "unknown"
    if text in COARSE_LABEL_CATEGORY:
        return text

    best = None  # (start, -len, known_label)
    for known in _KNOWN_LABELS:
        match = re.search(r"\b" + re.escape(known) + r"\b", text)
        if match:
            candidate = (match.start(), -len(known), known)
            if best is None or candidate < best:
                best = candidate
    if best is not None:
        known = best[2]
        return known if known in COARSE_LABEL_CATEGORY \
            else normalize_label(known)
    return normalize_label(text)


# detector 泛用標籤：VLM 可將其細分（snack -> sausage、
# bottle -> lotion、fruit -> apple 等），不受同類別限制。
_GENERIC_DETECTOR_LABELS = {
    "fruit", "vegetable", "meat", "seafood", "snack", "bottle",
}

# 藥瓶類標籤的接受條件：detector 原文須含瓶身 / 藥品證據詞。
# 舊版 medicine bottle 是主要誤報來源（675 筆改標只保留 128 筆），
# 沒有瓶身證據時 VLM 說是藥瓶一律不接受。
_BOTTLE_EVIDENCE_WORDS = {"bottle", "medicine", "vitamin", "pill"}


def gate_vlm_label(detector_label, vlm_label):
    """門控 VLM 改標：不合規則時回傳 detector 正規化標籤。

    接受 VLM 標籤的條件（全部須成立）：
        1. vlm_label 正規化後是 label_map 已知標籤，且不是
           unknown / uncertain / other food（這三者直接丟棄）。
        2. 若 vlm 是 medicine bottle / vitamin bottle：
           detector 原文（拆解前）須含 bottle / medicine /
           vitamin / pill 任一詞，否則不接受。
        3. 類別相容：vlm 與 detector 同 category；或 detector
           為 unknown（無類別可衝突）；或 detector 為泛用標籤
           （fruit / vegetable / meat / seafood / snack / bottle）
           可被細分。粗標籤 detector 以其對照 category 判斷，
           同類別的細標籤可接受。
    不合時回傳 detector 的正規化標籤（粗標籤回傳粗標籤本身）。
    """
    detector_split = split_detector_label(detector_label)
    if detector_split in COARSE_LABEL_CATEGORY:
        detector_category = COARSE_LABEL_CATEGORY[detector_split]
        detector_fallback = detector_split
    else:
        detector_category = category_of(detector_split)
        detector_fallback = detector_split

    vlm_normalized = normalize_label(vlm_label)
    if vlm_normalized in {"unknown", "uncertain", "other food"}:
        return detector_fallback
    if vlm_normalized not in LABEL_CATEGORY:
        return detector_fallback

    if vlm_normalized in {"medicine bottle", "vitamin bottle"}:
        detector_words = set(re.findall(
            r"[a-z]+", str(detector_label or "").lower()))
        if not detector_words & _BOTTLE_EVIDENCE_WORDS:
            return detector_fallback
        return vlm_normalized

    if detector_category == "unknown":
        return vlm_normalized
    if detector_split in _GENERIC_DETECTOR_LABELS:
        return vlm_normalized
    if category_of(vlm_normalized) == detector_category:
        return vlm_normalized
    return detector_fallback


# =========================
# 2. 延遲載入模型
#    detector 與 VLM 分開載入：detector 失敗是致命錯誤（無候選框），
#    VLM 失敗只設旗標停用，detect_objects 退回 detector 標籤。
# =========================

_detector = None
_detector_processor = None
_detector_model_name = None  # 目前載入的是 "tiny" 還是 "base"
_vlm = None
_vlm_processor = None
_vlm_available = False
_vlm_error = None


def load_detector(detector_model="tiny"):
    """載入 Grounding DINO；失敗時拋出例外（沒有 detector 無法辨識）。

    detector_model："tiny"（預設）或 "base"
    （IDEA-Research/grounding-dino-base，量化消融用）。
    與目前已載入模型不同時會重新載入（舊模型直接釋放參照）。
    非法值拋 ValueError。
    """
    global _detector, _detector_processor, _detector_model_name

    if detector_model not in DETECTOR_IDS:
        raise ValueError(
            f"detector_model 必須是 {sorted(DETECTOR_IDS)} 之一，"
            f"收到 {detector_model!r}")

    if _detector is None or _detector_model_name != detector_model:
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        model_id = DETECTOR_IDS[detector_model]
        _detector_processor = AutoProcessor.from_pretrained(model_id)
        _detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id
        ).to(get_device())
        _detector.eval()
        _detector_model_name = detector_model

    return _detector


def load_vlm():
    """載入 Qwen2.5-VL；成功回傳 True，失敗回傳 False 並記錄原因。

    失敗不拋例外：呼叫端應改用 detector 標籤完成辨識。
    """
    global _vlm, _vlm_processor, _vlm_available, _vlm_error

    if _vlm is not None:
        _vlm_available = True
        return True

    try:
        import torch
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
        )

        _vlm_processor = AutoProcessor.from_pretrained(VLM_ID)
        dtype = torch.float16 if get_device() == "cuda" else torch.float32
        _vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VLM_ID,
            torch_dtype=dtype,
            device_map="auto",
        )
        _vlm.eval()
        _vlm_available = True
        _vlm_error = None
    except Exception as exc:  # 載入失敗不拖垮整體辨識
        _vlm = None
        _vlm_processor = None
        _vlm_available = False
        _vlm_error = exc
        print(f"VLM 載入失敗，改用 detector 標籤：{exc}")

    return _vlm_available


def load_models(use_vlm=True, detector_model="tiny"):
    """載入 detector（必要）與 VLM（可選）。

    回傳 {"detector": True, "vlm": bool}；VLM 失敗時 vlm=False，
    不拋例外。舊呼叫端忽略回傳值亦相容。
    """
    load_detector(detector_model)
    vlm_ok = load_vlm() if use_vlm else False
    return {"detector": True, "vlm": vlm_ok}


# =========================
# 3. 使用 Qwen 分析候選物品
# =========================

def run_vlm_raw(image, prompt, max_new_tokens=256):
    """共用 VLM 推論，回傳完整原文（不取第一行、不轉小寫）。

    vlm_classifier 整圖分類需要多行 JSON，故暴露此函式；
    舊的 _run_vlm 改用它並保持原行為（第一行、小寫、去引號）。
    VLM 不可用時拋 RuntimeError，由呼叫端 fallback。
    """
    crop = image
    if _vlm is None and not load_vlm():
        raise RuntimeError(f"VLM 不可用：{_vlm_error}")

    import torch
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": crop},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = _vlm_processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = _vlm_processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(_vlm.device)

    with torch.inference_mode():
        generated = _vlm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # 只取新生成的文字，不包含輸入提示
    generated_trimmed = [
        output[len(input_ids):]
        for input_ids, output in zip(inputs.input_ids, generated)
    ]
    answer = _vlm_processor.batch_decode(
        generated_trimmed,
        skip_special_tokens=True,
    )[0].strip()

    return answer


def _run_vlm(crop, prompt, max_new_tokens):
    """舊版 VLM 推論：只取第一行、去引號標點、轉小寫（行為不變）。"""
    answer = run_vlm_raw(crop, prompt, max_new_tokens)
    label = answer.splitlines()[0].strip() if answer else ""
    label = re.sub(r"""^[\s"'`]+|[\s"'`.,:;]+$""", "", label)
    label = re.sub(r"^(the|a|an)\s+", "", label, flags=re.I)
    return label.lower()


def classify_crop(crop):
    """一般物品：回傳簡短英文名詞片語，不確定回傳 "unknown"。"""
    label = _run_vlm(
        crop,
        "Identify the visible physical object in this "
        "image crop. Return only one short English noun "
        "phrase. If the object cannot be identified "
        "reliably, return unknown. Do not guess hidden "
        "contents. Do not infer whether an item is legal "
        "or prohibited.",
        max_new_tokens=32,
    )
    if not label or len(label) > 80:
        return "unknown"
    return label


def classify_food_crop(crop):
    """針對食品區域進行較具體的分類。

    候選類別涵蓋資料集 A~D 的食品標籤（FOOD_LABELS），
    而非只限肉乾類，避免蘋果被迫選成 dried fruit 之類的錯誤類別。
    證據不足回傳 "uncertain"，不屬於清單回傳 "other food"，
    兩者都由呼叫端 fallback 到 detector / crop 標籤。
    """
    categories = ", ".join(FOOD_LABELS)
    answer = _run_vlm(
        crop,
        "Classify the visible food in this image. "
        f"Choose the best matching category from: {categories}, "
        "other food, uncertain. "
        "Beef jerky usually appears as irregular, flat, dried meat "
        "strips; salami usually resembles processed sausage or slices; "
        "canned tuna and canned salmon are metal cans of fish. "
        "Use visible appearance only. Do not assume the contents "
        "from the bag or packaging. If the image does not provide "
        "enough evidence, answer uncertain. Return only the category.",
        max_new_tokens=20,
    )

    answer = normalize_label(answer)
    if answer in FOOD_LABELS or answer in {"other food", "uncertain"}:
        return answer
    return "uncertain"


def classify_medicine_crop(crop):
    """藥瓶專用分類；只回傳 medicine bottle / vitamin bottle / unknown，
    不猜藥名或成分。"""
    answer = _run_vlm(
        crop,
        "Describe the visible object in this image. "
        "If it is a bottle containing or intended for "
        "medicine, return exactly: medicine bottle. "
        "If it is a vitamin bottle, return exactly: "
        "vitamin bottle. If it is clearly a different "
        "object, return its short English object name. "
        "Do not guess the medicine name or ingredients.",
        max_new_tokens=24,
    )

    if "vitamin bottle" in answer:
        return "vitamin bottle"
    if "medicine bottle" in answer:
        return "medicine bottle"
    return "unknown"


# =========================
# 4. 去重（跨標籤 NMS）
# =========================

def calculate_iou(box1, box2):
    """計算兩個框的 IoU（交並比）。"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def _candidate_parts(candidate):
    """相容 (box, score, label) tuple 與 {"box","score","label"} dict。"""
    if isinstance(candidate, dict):
        return candidate["box"], float(candidate["score"]), str(candidate["label"])
    box, score, label = candidate
    return box, float(score), str(label)


def remove_duplicate_boxes(candidates, iou_threshold=0.70,
                           same_label_iou_threshold=None):
    """跨標籤 NMS：依分數由高到低保留，壓掉重複框。

    參數：
        iou_threshold（預設 0.70）：跨標籤門檻。不同標籤的框
            IoU >= 0.70 視為同一物品被兩個標籤重複框選
            （例如 beef jerky 與 meat 框到同一包肉乾），只留高分者。
            門檻刻意比同標籤高：行李中不同物品本來就會互相重疊
            （蘋果壓在香蕉上），IoU 0.5 左右仍可能是兩個真物品。
        same_label_iou_threshold（預設 None -> min(0.50, iou_threshold)）：
            同標籤（正規化後相同）門檻，採一般 NMS 常用的 0.50，
            同類物品高度重疊多半是同一物品的兩個框。

    簽名與舊版相容：remove_duplicate_boxes(candidates) 或
    remove_duplicate_boxes(candidates, 0.6) 皆可，差別只在
    現在也跨標籤去重。回傳格式與輸入相同（tuple 或 dict），
    依分數由高到低排序。
    """
    if same_label_iou_threshold is None:
        same_label_iou_threshold = min(0.50, iou_threshold)

    ordered = sorted(
        candidates,
        key=lambda item: _candidate_parts(item)[1],
        reverse=True,
    )

    kept = []
    kept_parts = []
    for candidate in ordered:
        box, _score, label = _candidate_parts(candidate)
        # 黏連標籤先拆再比對，避免 medicine bottle vitamin bottle
        # 與 medicine bottle 被當成不同標籤而重複保留
        normalized = split_detector_label(label)

        duplicate = False
        for kept_box, _kept_score, kept_label in kept_parts:
            iou = calculate_iou(box, kept_box)
            if iou >= iou_threshold:
                duplicate = True
                break
            if (normalized == split_detector_label(kept_label)
                    and iou >= same_label_iou_threshold):
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)
            kept_parts.append((box, _score, label))

    return kept


# =========================
# 5. 主要辨識函式
# =========================

def _resolve_label_with_vlm(crop, detector_label):
    """用 VLM 確認單一候選框的標籤，回傳正規化後的最終標籤。

    路由：
        - 藥瓶 / 維他命瓶 -> classify_medicine_crop
        - detector 標籤屬食品類 -> classify_food_crop
        - 其他 -> classify_crop；若 crop 判定為食品，
          再用 classify_food_crop 細分
    任一步回傳 unknown / uncertain / other food 或拋例外，
    都 fallback 到上一個可信標籤（最終是 detector 標籤），
    不讓單一框的 VLM 失敗影響其他框。

    v2：所有 VLM 改標結果都經 gate_vlm_label 門控
    （跨類別、無瓶身證據的藥瓶、清單外標籤一律不接受，
    回 detector 標籤）；detector 黏連標籤先拆解再判斷路由，
    但門控的瓶身證據檢查用原文。
    """
    fallback = split_detector_label(detector_label)

    try:
        if fallback in {"medicine bottle", "vitamin bottle"}:
            vlm_label = classify_medicine_crop(crop)
            return gate_vlm_label(detector_label, vlm_label)

        if category_of(fallback) in FOOD_CATEGORIES:
            food_label = classify_food_crop(crop)
            return gate_vlm_label(detector_label, food_label)

        crop_label = normalize_label(classify_crop(crop))
        if crop_label in {"unknown", "uncertain", "other food"}:
            return fallback

        if category_of(crop_label) in FOOD_CATEGORIES:
            food_label = classify_food_crop(crop)
            gated_food = gate_vlm_label(detector_label, food_label)
            if gated_food != fallback:
                return gated_food
            # food 細分被門控擋下時，退回 crop 標籤再門控一次
            return gate_vlm_label(detector_label, crop_label)

        return gate_vlm_label(detector_label, crop_label)
    except Exception as exc:
        print(f"Qwen 分析失敗，保留 detector 標籤 {fallback}：{exc}")
        return fallback


def detect_objects(image, detection_threshold=DETECTION_THRESHOLD,
                   text_threshold=TEXT_THRESHOLD,
                   max_detections=MAX_DETECTIONS, use_vlm=True,
                   label_mode="fine", detector_model="tiny"):
    """
    輸入：
        image: PIL.Image
        detection_threshold: Grounding DINO 偵測門檻（0~1，預設 0.35）
        text_threshold: Grounding DINO 文字對齊門檻（0~1，預設 0.20）
        max_detections: 最多回傳幾筆（預設 5），同時限制 VLM 呼叫數
        use_vlm: 是否用 Qwen 確認標籤；False 或 VLM 載入失敗時
            直接使用 detector 標籤（量化評估可比較兩種模式）。
            label_mode="coarse" 時不使用 VLM 改標（見下）。
        label_mode: "fine"（預設，54 個細標籤）或 "coarse"
            （5 個粗標籤 COARSE_LABELS，category 直接由粗標籤
            對照、label 為粗標籤代表名，不經 VLM 改標，
            供量化消融）。
        detector_model: "tiny"（預設）或 "base"
            （grounding-dino-base，切換時重載，供量化消融）。

    detector 黏連標籤先以 split_detector_label 拆解再使用，
    detector_label 欄位保留原文；最終標籤為 unknown /
    uncertain / other food 的 detection 不回傳。

    回傳：
        detections: [
            {
                "label": str,          正規化英文標籤（相容舊欄位）
                "label_en": str,       英文標籤（同 label）
                "label_zh": str,       中文顯示名稱
                "category": str,       粗分類（見 label_map）
                "detector_label": str, detector 原始標籤（追溯用）
                "score": float,
                "box": [x1, y1, x2, y2]
            }
        ]
        annotated_image: PIL.Image
    """
    if Image is None:
        raise ImportError("需要 Pillow 才能辨識圖片")
    if not isinstance(image, Image.Image):
        raise TypeError("image 必須是 PIL.Image.Image")
    for name, value in (("detection_threshold", detection_threshold),
                        ("text_threshold", text_threshold)):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} 必須在 0~1 之間，收到 {value}")
    if int(max_detections) < 1:
        raise ValueError(f"max_detections 必須 >= 1，收到 {max_detections}")
    if label_mode not in {"fine", "coarse"}:
        raise ValueError(
            f"label_mode 必須是 'fine' 或 'coarse'，收到 {label_mode!r}")
    if detector_model not in DETECTOR_IDS:
        raise ValueError(
            f"detector_model 必須是 {sorted(DETECTOR_IDS)} 之一，"
            f"收到 {detector_model!r}")

    image = image.convert("RGB")
    annotated_image = image.copy()

    load_detector(detector_model)
    # 粗類別模式不經 VLM 改標：改標會把粗類別變回細標籤，
    # 失去「粗標籤 vs 細標籤」消融的意義。
    vlm_ok = load_vlm() if (use_vlm and label_mode == "fine") else False

    import torch

    # Grounding DINO 先找出候選物品
    query_labels = COARSE_LABELS if label_mode == "coarse" \
        else CANDIDATE_LABELS
    query = ". ".join(query_labels) + "."
    inputs = _detector_processor(
        images=image,
        text=query,
        return_tensors="pt",
    ).to(get_device())

    with torch.inference_mode():
        outputs = _detector(**inputs)

    results = _detector_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=float(detection_threshold),
        text_threshold=float(text_threshold),
        target_sizes=[(image.height, image.width)],
    )
    result = results[0]

    # 使用文字標籤，避免新版 Transformers 回傳整數類別 ID
    labels = result.get("text_labels", result.get("labels", []))
    image_area = image.width * image.height

    candidates = []
    for box, score, label in zip(result["boxes"], result["scores"], labels):
        box = box.tolist()
        x1, y1, x2, y2 = box
        box_area = max(0, x2 - x1) * max(0, y2 - y1)

        # 排除覆蓋超過整張圖片 60% 的候選框
        if image_area and box_area / image_area > 0.60:
            continue

        candidates.append((box, float(score.item()), str(label)))

    # 跨標籤 NMS 後依分數排序，限制 VLM 呼叫數量
    candidates = remove_duplicate_boxes(candidates)
    candidates = candidates[:int(max_detections)]

    detections = []
    for box, score, detector_label in candidates:
        x1, y1, x2, y2 = box

        # 防止座標超出圖片範圍
        x1 = max(0, min(int(x1), image.width - 1))
        y1 = max(0, min(int(y1), image.height - 1))
        x2 = max(x1 + 1, min(int(x2), image.width))
        y2 = max(y1 + 1, min(int(y2), image.height))

        # 黏連標籤先拆解再用；detector_label 保留原文追溯
        split_label = split_detector_label(detector_label)

        if label_mode == "coarse":
            if split_label not in COARSE_LABEL_CATEGORY:
                continue  # 粗模式下對照不到粗標籤的結果不回傳
            final_label, label_zh = COARSE_LABEL_REPRESENTATIVE[split_label]
            category = COARSE_LABEL_CATEGORY[split_label]
        elif vlm_ok:
            # 適度擴大裁切區域，保留部分包裝與上下文
            margin_x = int((x2 - x1) * 0.08)
            margin_y = int((y2 - y1) * 0.08)
            crop = image.crop((
                max(0, x1 - margin_x),
                max(0, y1 - margin_y),
                min(image.width, x2 + margin_x),
                min(image.height, y2 + margin_y),
            ))
            final_label = _resolve_label_with_vlm(crop, detector_label)
            label_zh = to_zh(final_label)
            category = category_of(final_label)
        else:
            final_label = split_label
            label_zh = to_zh(final_label)
            category = category_of(final_label)

        # 最終標籤無法判定者不回傳（舊版 unknown 也會進清單，
        # 是誤報與法規查核噪音來源）
        if final_label in {"unknown", "uncertain", "other food"}:
            continue

        detections.append({
            "label": final_label,
            "label_en": final_label,
            "label_zh": label_zh,
            "category": category,
            "detector_label": detector_label,
            "score": round(score, 4),
            "box": [x1, y1, x2, y2],
        })

    # VLM 改標後可能出現新的同標籤重複框（原跨標籤 IoU 介於
    # 0.50~0.70 而保留、改標後變成同類），再做一次 NMS。
    # detections 已依分數排序，remove_duplicate_boxes 保持此順序。
    detections = remove_duplicate_boxes(detections)

    draw = ImageDraw.Draw(annotated_image)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        # 預設字型不支援中文，框上標英文，中文由 UI 另外顯示
        draw.text(
            (x1, max(0, y1 - 18)),
            f"{detection['label_en']} {detection['score']:.2f}",
            fill="red",
        )

    return detections, annotated_image
