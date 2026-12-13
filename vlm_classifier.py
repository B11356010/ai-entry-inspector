"""
vlm_classifier.py
v2 新辨識方法：Qwen2.5-VL 整圖分類 + OCR 文字證據融合。

為什麼換方法（2026-12-10 量化結果）：
    舊方法 Grounding DINO tiny 54 標籤 + VLM 裁切改標，A–E 框級
    F1（thr 0.35）只有 0.1494，但圖片級「正確類別有被找到」的
    命中率（thr 0.15）top-1 55.8%、top-3 76.1%、any 84.1%。
    也就是模型多半知道圖裡是什麼類別，輸在框定位差、過度偵測、
    detector 標籤黏連（medicine bottle vitamin bottle 出現 66 次）
    與 VLM 改標太自由（675 筆只保留 128 筆 detector 原標籤）。
    本模組改讓 VLM 直接看整張圖、只能從固定清單選類別與物品，
    輸出結構化 JSON 並嚴格驗證；再與 OCR 包裝文字證據融合。
    整圖分類不產生物件框，detections_from_classification 以整圖框
    相容既有 app / 量化腳本的 detections 格式。

介面（量化腳本依此約定，勿任意更改）：
    CATEGORIES、ITEMS_BY_CATEGORY
    parse_vlm_output(text) -> dict | None
    classify_from_ocr_text(text) -> dict | None
    fuse_predictions(vlm_result, ocr_result) -> dict
    classify_whole_image(image, ocr_text=None, use_ocr=False) -> dict
    detections_from_classification(result, image_size) -> list[dict]

torch / transformers 不在本模組 import：VLM 推論經
image_model.run_vlm_raw 延遲載入，純邏輯函式可在無 torch 環境測試。
"""

import json
import re

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

from label_map import category_of, normalize_label, to_zh

__all__ = [
    "CATEGORIES",
    "CATEGORY_SYNONYMS",
    "ITEMS_BY_CATEGORY",
    "classify_from_ocr_text",
    "classify_whole_image",
    "detections_from_classification",
    "fuse_predictions",
    "parse_vlm_output",
]

CATEGORIES = [
    "plant",
    "meat_seafood",
    "seeds_nuts",
    "processed",
    "non_food",
    "unknown",
]

# 物品清單取自 label_map 既有標準標籤（每類合理子集）；
# VLM 只能從這份清單選，parse_vlm_output 會嚴格驗證，
# 避免舊方法 VLM 自由改標產生的清單外標籤。
ITEMS_BY_CATEGORY = {
    "plant": [
        "apple", "banana", "orange", "kiwi", "pear",
        "carrot", "cucumber", "eggplant", "onion", "bell pepper",
        "tomato", "dried fruit", "fruit", "vegetable",
    ],
    "meat_seafood": [
        "beef jerky", "pork jerky", "jerky", "sausage", "salami",
        "bacon", "ham", "beef", "pork", "chicken", "turkey", "meat",
        "canned tuna", "canned salmon", "smoked salmon", "canned fish",
        "sardines", "mackerel", "tuna", "salmon", "shrimp",
        "fish", "seafood",
    ],
    "seeds_nuts": [
        "chia seeds", "sunflower seeds", "cashew", "pistachio",
        "almond", "seeds", "nuts", "rice",
    ],
    "processed": [
        "instant noodles", "cookies", "chocolate", "candy", "chips",
        "juice", "jam", "sauce", "snack", "cheese", "milk", "egg",
    ],
    "non_food": [
        "lotion", "shampoo", "sunscreen", "toothpaste", "wet wipes",
        "medicine bottle", "vitamin bottle", "cosmetics", "clothing",
        "charger", "toothbrush", "toiletry bag", "bottle", "suitcase",
    ],
    "unknown": ["unknown"],
}

# 泛用物品名：本身證據較弱，OCR 融合時不算「品名詞強命中」，
# 同類別融合時也優先採用另一方的具體品名。
_GENERIC_ITEMS = {
    "fruit", "vegetable", "meat", "seafood", "snack",
    "seeds", "nuts", "bottle", "sauce", "fish",
}

# ---------------------------------------------------------------------------
# category 同義詞映射（v2.1，2026-12-10 Colab 消融實測後修正）
#
# 實測發現 Qwen 整圖分類其實多半答對，但 category 欄位常寫子類別詞
# 而非六個精確名稱：A 組 20 張中 19 張寫 fruit（9）/ vegetable（10），
# E 組大量寫 cosmetics（12）/ medicine / shampoo，舊 parser 一律拒絕，
# 把答對的結果誤判為 unknown（whole 60 筆 error、whole-ocr 55 筆）。
# 因此 parser 接受下列同義詞並映射回六個精確 category；清單以
# 實際 raw 出現詞彙為主、加上同族通用詞，未知詞仍拒絕（回 None），
# 不硬猜。category 寫成已知 item 名（如 shampoo、toiletry bag）時，
# 亦以該 item 在 label_map 的分類映射。
# ---------------------------------------------------------------------------
CATEGORY_SYNONYMS = {
    # plant
    "fruit": "plant", "fruits": "plant", "fresh fruit": "plant",
    "vegetable": "plant", "vegetables": "plant",
    "fresh vegetable": "plant", "fresh vegetables": "plant",
    "produce": "plant", "fresh produce": "plant",
    "plant product": "plant", "plant products": "plant",
    "蔬果": "plant", "水果": "plant", "蔬菜": "plant",
    # meat_seafood
    "meat": "meat_seafood", "seafood": "meat_seafood",
    "meat and seafood": "meat_seafood",
    "processed meat": "meat_seafood", "canned fish": "meat_seafood",
    "animal product": "meat_seafood", "animal products": "meat_seafood",
    "肉類": "meat_seafood", "海鮮": "meat_seafood",
    # seeds_nuts
    "seeds": "seeds_nuts", "seed": "seeds_nuts",
    "nuts": "seeds_nuts", "nut": "seeds_nuts",
    "seeds and nuts": "seeds_nuts", "grains": "seeds_nuts",
    "grain": "seeds_nuts", "dry grains": "seeds_nuts",
    "rice": "seeds_nuts", "legumes": "seeds_nuts",
    "種子": "seeds_nuts", "堅果": "seeds_nuts", "穀物": "seeds_nuts",
    # processed
    "processed food": "processed", "processed foods": "processed",
    "packaged food": "processed", "snack": "processed",
    "snacks": "processed", "dairy": "processed",
    "加工食品": "processed", "零食": "processed",
    # non_food
    "cosmetics": "non_food", "cosmetic": "non_food",
    "medicine": "non_food", "medication": "non_food",
    "shampoo": "non_food", "toiletry": "non_food",
    "toiletries": "non_food", "toiletry bag": "non_food",
    "personal care": "non_food", "skincare": "non_food",
    "skin care": "non_food", "beauty": "non_food",
    "hygiene": "non_food", "nonfood": "non_food",
    "化妝品": "non_food", "藥品": "non_food", "盥洗用品": "non_food",
    # unknown
    "uncertain": "unknown", "other": "unknown",
    "other food": "unknown", "cannot identify": "unknown",
    "unidentified": "unknown",
}

# category 合法但 item 缺失 / 退化時用的泛用物品名
_GENERIC_ITEM_BY_CATEGORY = {
    "plant": "fruit",
    "meat_seafood": "meat",
    "seeds_nuts": "seeds",
    "processed": "snack",
    "non_food": "bottle",
    "unknown": "unknown",
}

# 全部已知 item（精確比對用）：item 恰為另一分類的已知物品時，
# 視為 category/item 自相矛盾而拒絕（見 _validate_category_item）。
_ALL_KNOWN_ITEMS = {
    item: category
    for category, items in ITEMS_BY_CATEGORY.items() for item in items
}


def _clamp_confidence(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))


def _clean_category_text(category):
    """category 原文清理：小寫、連字號/底線統一、壓空白。"""
    text = str(category or "").strip().lower()
    text = text.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def _map_category(category):
    """把 VLM 寫的 category 映射為六個精確名稱；未知回 None。

    順序：精確名稱（容忍 non-food / meat seafood 等寫法）->
    CATEGORY_SYNONYMS 同義詞 -> category 恰為已知 item 名時
    用該 item 的分類（如 shampoo -> non_food）。其餘拒絕，不硬猜。
    """
    cleaned = _clean_category_text(category)
    if not cleaned:
        return None
    underscored = cleaned.replace(" ", "_")
    if underscored in CATEGORIES:
        return underscored
    if cleaned in CATEGORY_SYNONYMS:
        return CATEGORY_SYNONYMS[cleaned]
    normalized = normalize_label(cleaned)
    if normalized in _ALL_KNOWN_ITEMS:
        return _ALL_KNOWN_ITEMS[normalized]
    return None


def _is_degenerate_text(text):
    """退化輸出判定：無字母/漢字，或幾乎全為重複標點（如 !!!!...）。

    Qwen 在 Colab 消融中出現約 17 筆整段 "!!!!" 退化輸出，
    這類原文不含任何分類資訊，視為解析失敗（fallback OCR /
    unknown），須重跑模型才可能救回，parser 不硬猜。
    """
    if not isinstance(text, str) or not text.strip():
        return True
    letters = sum(1 for ch in text if ch.isalpha())
    if letters == 0:
        return True
    return letters / max(len(text.strip()), 1) < 0.1


def _validate_category_item(category, item):
    """驗證 (category, item)，回傳正規化後的 (category, item) 或 None。

    規則（v2.1）：
        1. category 經 _map_category 映射：精確名稱、同義詞
           （fruit/vegetable -> plant、cosmetics/medicine/shampoo
           -> non_food 等）或已知 item 名皆可；未知詞拒絕（None）。
        2. category 為 unknown 時 item 一律正規化為 "unknown"。
        3. item 經 normalize_label 後在該分類清單內 -> 用標準標籤
           （如 Tuna Can -> canned tuna、dragon fruit -> fruit）。
        4. item 恰為另一分類的已知物品（如 category=plant、
           item=ham）-> 自相矛盾，拒絕（None），不以 item 覆蓋
           category 硬改答案。
        5. 其餘清單外但有意義的 item（如 body spray、earplugs、
           spice）-> 接受映射後 category，item 保留原文
           （去頭尾空白、轉小寫），供使用者確認/改名與法規查核；
           不因 item 不在清單就把答對的 category 丟棄。
        6. item 缺失/退化但 category 合法 -> 以該分類泛用物品名
           （fruit/meat/seeds/snack/bottle）代替。
    """
    mapped = _map_category(category)
    if mapped is None:
        return None
    if mapped == "unknown":
        return "unknown", "unknown"

    item_text = str(item or "").strip()
    normalized_item = normalize_label(item_text)
    if normalized_item in ITEMS_BY_CATEGORY[mapped]:
        if category_of(normalized_item) != mapped:
            return None
        return mapped, normalized_item

    cleaned_item = _clean_category_text(item_text)
    if cleaned_item in _ALL_KNOWN_ITEMS:
        # 已知物品但屬於另一分類：category/item 矛盾，拒絕
        return None
    if item_text and not _is_degenerate_text(item_text):
        return mapped, item_text.lower()
    return mapped, _GENERIC_ITEM_BY_CATEGORY[mapped]


def _extract_json_object(text):
    """從 VLM 原文抽出 JSON 物件：容忍 markdown fence 與前後說明文字。"""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str) or not text.strip():
        return None

    candidates = [text.strip()]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_vlm_output(text):
    """解析 VLM 整圖分類輸出，回傳 dict 或 None。

    容忍 markdown fence（```json ... ```）與 JSON 前後的說明文字。
    回傳欄位：category、item、confidence（0~1，缺失/非法時 0.0）、
    top3（至多 3 筆 {category, item, confidence}，第一筆為主預測；
    非法條目會被丟棄，top3 缺失時以主預測合成一筆）。
    category 接受精確名稱與同義詞映射（fruit/vegetable -> plant、
    cosmetics/medicine/shampoo -> non_food 等，見 CATEGORY_SYNONYMS）；
    item 不在清單但 category 可映射時接受 category、item 保留原文。
    未知 category、item 與 category 明顯矛盾、或退化輸出
    （整段 !!!! 等無資訊文字）時回傳 None，由呼叫端 fallback
    OCR / unknown；退化輸出須重跑模型才可能救回。
    """
    if isinstance(text, str) and _is_degenerate_text(text):
        return None
    data = _extract_json_object(text)
    if data is None:
        return None

    validated = _validate_category_item(data.get("category"), data.get("item"))
    if validated is None:
        return None
    category, item = validated
    confidence = _clamp_confidence(data.get("confidence"))

    top3 = []
    seen = set()
    raw_top3 = data.get("top3")
    if isinstance(raw_top3, list):
        for entry in raw_top3:
            if not isinstance(entry, dict):
                continue
            entry_validated = _validate_category_item(
                entry.get("category"), entry.get("item"))
            if entry_validated is None:
                continue
            entry_category, entry_item = entry_validated
            if (entry_category, entry_item) in seen:
                continue
            seen.add((entry_category, entry_item))
            top3.append({
                "category": entry_category,
                "item": entry_item,
                "confidence": _clamp_confidence(entry.get("confidence")),
            })

    main_entry = {
        "category": category,
        "item": item,
        "confidence": confidence,
    }
    if (category, item) in seen:
        # 主預測移到第一筆，方便圖片級 top-1 / top-3 評估
        top3.sort(key=lambda e: (e["category"], e["item"]) != (category, item))
        for entry in top3:
            if (entry["category"], entry["item"]) == (category, item):
                entry["confidence"] = confidence
    else:
        top3.insert(0, main_entry)

    return {
        "category": category,
        "item": item,
        "confidence": confidence,
        "top3": top3[:3],
    }


# ---------------------------------------------------------------------------
# OCR 文字分類：通用商品關鍵字
#
# 只用一般商品 / 包裝常見詞（label_map 通用詞 + bacon、sausage、
# shampoo 等常見包裝詞），不用資料集專屬詞彙，避免對 GT 作弊。
# 每筆：關鍵字 -> (category, item, 是否為具體品名詞)。
# 比對用 word boundary（中文子字串），避免 ham 命中 shampoo、
# egg 命中 eggplant、rice 命中 price；長詞優先並遮罩已命中區間，
# 讓 orange juice 只算 processed 的 juice、不再算 plant 的 orange，
# banana chips 只算 chips、不再算 banana。
# ---------------------------------------------------------------------------

_OCR_KEYWORDS = {
    # plant
    "apple": ("plant", "apple", True),
    "apples": ("plant", "apple", True),
    "banana": ("plant", "banana", True),
    "bananas": ("plant", "banana", True),
    "orange": ("plant", "orange", True),
    "oranges": ("plant", "orange", True),
    "mandarin": ("plant", "orange", True),
    "tangerine": ("plant", "orange", True),
    "kiwi": ("plant", "kiwi", True),
    "kiwifruit": ("plant", "kiwi", True),
    "pear": ("plant", "pear", True),
    "pears": ("plant", "pear", True),
    "carrot": ("plant", "carrot", True),
    "carrots": ("plant", "carrot", True),
    "cucumber": ("plant", "cucumber", True),
    "eggplant": ("plant", "eggplant", True),
    "onion": ("plant", "onion", True),
    "onions": ("plant", "onion", True),
    "bell pepper": ("plant", "bell pepper", True),
    "tomato": ("plant", "tomato", True),
    "tomatoes": ("plant", "tomato", True),
    "dried fruit": ("plant", "dried fruit", True),
    "raisins": ("plant", "dried fruit", True),
    "raisin": ("plant", "dried fruit", True),
    "fresh fruit": ("plant", "fruit", False),
    "fresh vegetables": ("plant", "vegetable", False),
    "vegetables": ("plant", "vegetable", False),
    "vegetable": ("plant", "vegetable", False),
    "蘋果": ("plant", "apple", True),
    "香蕉": ("plant", "banana", True),
    "柳橙": ("plant", "orange", True),
    "橘子": ("plant", "orange", True),
    "奇異果": ("plant", "kiwi", True),
    "水梨": ("plant", "pear", True),
    "紅蘿蔔": ("plant", "carrot", True),
    "胡蘿蔔": ("plant", "carrot", True),
    "小黃瓜": ("plant", "cucumber", True),
    "茄子": ("plant", "eggplant", True),
    "洋蔥": ("plant", "onion", True),
    "甜椒": ("plant", "bell pepper", True),
    "番茄": ("plant", "tomato", True),
    "果乾": ("plant", "dried fruit", True),
    "葡萄乾": ("plant", "dried fruit", True),
    "新鮮水果": ("plant", "fruit", False),
    "新鮮蔬菜": ("plant", "vegetable", False),
    # meat_seafood
    "beef jerky": ("meat_seafood", "beef jerky", True),
    "pork jerky": ("meat_seafood", "pork jerky", True),
    "jerky": ("meat_seafood", "jerky", True),
    "sausage": ("meat_seafood", "sausage", True),
    "sausages": ("meat_seafood", "sausage", True),
    "salami": ("meat_seafood", "salami", True),
    "bacon": ("meat_seafood", "bacon", True),
    "ham": ("meat_seafood", "ham", True),
    "beef": ("meat_seafood", "beef", True),
    "pork": ("meat_seafood", "pork", True),
    "chicken": ("meat_seafood", "chicken", True),
    "turkey": ("meat_seafood", "turkey", True),
    "canned tuna": ("meat_seafood", "canned tuna", True),
    "tuna": ("meat_seafood", "tuna", True),
    "canned salmon": ("meat_seafood", "canned salmon", True),
    "smoked salmon": ("meat_seafood", "smoked salmon", True),
    "salmon": ("meat_seafood", "salmon", True),
    "sardines": ("meat_seafood", "sardines", True),
    "sardine": ("meat_seafood", "sardines", True),
    "mackerel": ("meat_seafood", "mackerel", True),
    "shrimp": ("meat_seafood", "shrimp", True),
    "prawns": ("meat_seafood", "shrimp", True),
    "seafood": ("meat_seafood", "seafood", False),
    "meat": ("meat_seafood", "meat", False),
    "牛肉乾": ("meat_seafood", "beef jerky", True),
    "豬肉乾": ("meat_seafood", "pork jerky", True),
    "肉乾": ("meat_seafood", "jerky", True),
    "香腸": ("meat_seafood", "sausage", True),
    "臘腸": ("meat_seafood", "sausage", True),
    "培根": ("meat_seafood", "bacon", True),
    "火腿": ("meat_seafood", "ham", True),
    "牛肉": ("meat_seafood", "beef", True),
    "豬肉": ("meat_seafood", "pork", True),
    "雞肉": ("meat_seafood", "chicken", True),
    "鮪魚罐頭": ("meat_seafood", "canned tuna", True),
    "鮪魚": ("meat_seafood", "tuna", True),
    "鮭魚": ("meat_seafood", "salmon", True),
    "沙丁魚": ("meat_seafood", "sardines", True),
    "鯖魚": ("meat_seafood", "mackerel", True),
    "蝦仁": ("meat_seafood", "shrimp", True),
    "海鮮": ("meat_seafood", "seafood", False),
    # seeds_nuts
    "chia seeds": ("seeds_nuts", "chia seeds", True),
    "chia": ("seeds_nuts", "chia seeds", True),
    "sunflower seeds": ("seeds_nuts", "sunflower seeds", True),
    "cashew": ("seeds_nuts", "cashew", True),
    "cashews": ("seeds_nuts", "cashew", True),
    "pistachio": ("seeds_nuts", "pistachio", True),
    "pistachios": ("seeds_nuts", "pistachio", True),
    "almond": ("seeds_nuts", "almond", True),
    "almonds": ("seeds_nuts", "almond", True),
    "mixed nuts": ("seeds_nuts", "nuts", False),
    "nuts": ("seeds_nuts", "nuts", False),
    "seeds": ("seeds_nuts", "seeds", False),
    "rice": ("seeds_nuts", "rice", True),
    "奇亞籽": ("seeds_nuts", "chia seeds", True),
    "葵花籽": ("seeds_nuts", "sunflower seeds", True),
    "腰果": ("seeds_nuts", "cashew", True),
    "開心果": ("seeds_nuts", "pistachio", True),
    "杏仁": ("seeds_nuts", "almond", True),
    "堅果": ("seeds_nuts", "nuts", False),
    "種子": ("seeds_nuts", "seeds", False),
    "白米": ("seeds_nuts", "rice", True),
    "糙米": ("seeds_nuts", "rice", True),
    # processed（長詞優先遮罩，避免 orange juice / banana chips 誤算蔬果）
    "orange juice": ("processed", "juice", True),
    "apple juice": ("processed", "juice", True),
    "fruit juice": ("processed", "juice", True),
    "juice": ("processed", "juice", True),
    "banana chips": ("processed", "chips", True),
    "potato chips": ("processed", "chips", True),
    "tortilla chips": ("processed", "chips", True),
    "chips": ("processed", "chips", True),
    "crisps": ("processed", "chips", True),
    "instant noodles": ("processed", "instant noodles", True),
    "instant noodle": ("processed", "instant noodles", True),
    "cup noodles": ("processed", "instant noodles", True),
    "ramen": ("processed", "instant noodles", True),
    "cookies": ("processed", "cookies", True),
    "cookie": ("processed", "cookies", True),
    "biscuits": ("processed", "cookies", True),
    "biscuit": ("processed", "cookies", True),
    "chocolate": ("processed", "chocolate", True),
    "candy": ("processed", "candy", True),
    "candies": ("processed", "candy", True),
    "gummy": ("processed", "candy", True),
    "strawberry jam": ("processed", "jam", True),
    "jam": ("processed", "jam", True),
    "hot sauce": ("processed", "sauce", False),
    "soy sauce": ("processed", "sauce", False),
    "sauce": ("processed", "sauce", False),
    "cheese": ("processed", "cheese", True),
    "milk": ("processed", "milk", True),
    "eggs": ("processed", "egg", True),
    "egg": ("processed", "egg", True),
    "snack": ("processed", "snack", False),
    "snacks": ("processed", "snack", False),
    "果汁": ("processed", "juice", True),
    "柳橙汁": ("processed", "juice", True),
    "蘋果汁": ("processed", "juice", True),
    "洋芋片": ("processed", "chips", True),
    "薯片": ("processed", "chips", True),
    "泡麵": ("processed", "instant noodles", True),
    "速食麵": ("processed", "instant noodles", True),
    "餅乾": ("processed", "cookies", True),
    "巧克力": ("processed", "chocolate", True),
    "糖果": ("processed", "candy", True),
    "軟糖": ("processed", "candy", True),
    "果醬": ("processed", "jam", True),
    "起司": ("processed", "cheese", True),
    "乳酪": ("processed", "cheese", True),
    "牛奶": ("processed", "milk", True),
    "鮮奶": ("processed", "milk", True),
    "雞蛋": ("processed", "egg", True),
    "零食": ("processed", "snack", False),
    # non_food
    "body lotion": ("non_food", "lotion", True),
    "lotion": ("non_food", "lotion", True),
    "moisturizer": ("non_food", "lotion", True),
    "moisturiser": ("non_food", "lotion", True),
    "shampoo": ("non_food", "shampoo", True),
    "conditioner": ("non_food", "shampoo", True),
    "sunscreen": ("non_food", "sunscreen", True),
    "sunblock": ("non_food", "sunscreen", True),
    "toothpaste": ("non_food", "toothpaste", True),
    "toothbrush": ("non_food", "toothbrush", True),
    "wet wipes": ("non_food", "wet wipes", True),
    "baby wipes": ("non_food", "wet wipes", True),
    "wipes": ("non_food", "wet wipes", True),
    "medicine bottle": ("non_food", "medicine bottle", True),
    "pill bottle": ("non_food", "medicine bottle", True),
    "medication": ("non_food", "medicine bottle", True),
    "medicine": ("non_food", "medicine bottle", True),
    "vitamin bottle": ("non_food", "vitamin bottle", True),
    "vitamins": ("non_food", "vitamin bottle", True),
    "vitamin": ("non_food", "vitamin bottle", True),
    "supplement": ("non_food", "vitamin bottle", True),
    "lipstick": ("non_food", "cosmetics", True),
    "makeup": ("non_food", "cosmetics", True),
    "cosmetics": ("non_food", "cosmetics", True),
    "cosmetic": ("non_food", "cosmetics", True),
    "charger": ("non_food", "charger", True),
    "charging cable": ("non_food", "charger", True),
    "suitcase": ("non_food", "suitcase", True),
    "luggage": ("non_food", "suitcase", True),
    "clothing": ("non_food", "clothing", True),
    "shirt": ("non_food", "clothing", True),
    "t-shirt": ("non_food", "clothing", True),
    "toiletry": ("non_food", "toiletry bag", True),
    "toiletries": ("non_food", "toiletry bag", True),
    "乳液": ("non_food", "lotion", True),
    "洗髮精": ("non_food", "shampoo", True),
    "洗髮乳": ("non_food", "shampoo", True),
    "防曬乳": ("non_food", "sunscreen", True),
    "防曬": ("non_food", "sunscreen", True),
    "牙膏": ("non_food", "toothpaste", True),
    "牙刷": ("non_food", "toothbrush", True),
    "濕紙巾": ("non_food", "wet wipes", True),
    "藥瓶": ("non_food", "medicine bottle", True),
    "藥品": ("non_food", "medicine bottle", True),
    "維他命": ("non_food", "vitamin bottle", True),
    "維生素": ("non_food", "vitamin bottle", True),
    "化妝品": ("non_food", "cosmetics", True),
    "充電器": ("non_food", "charger", True),
    "充電線": ("non_food", "charger", True),
    "行李箱": ("non_food", "suitcase", True),
    "衣服": ("non_food", "clothing", True),
}

# 長詞優先，讓 orange juice / beef jerky 先於 orange / beef 命中並遮罩
_OCR_TERMS_BY_LENGTH = sorted(_OCR_KEYWORDS, key=len, reverse=True)


def _find_keyword_spans(term, lowered_text):
    """關鍵字在文字中的所有 (start, end) 區間；英文用 word boundary。"""
    if term.isascii():
        pattern = r"\b" + re.escape(term) + r"\b"
        return [(m.start(), m.end())
                for m in re.finditer(pattern, lowered_text)]
    spans = []
    start = lowered_text.find(term)
    while start != -1:
        spans.append((start, start + len(term)))
        start = lowered_text.find(term, start + len(term))
    return spans


def classify_from_ocr_text(text):
    """依 OCR 包裝文字的通用商品關鍵字分類。

    回傳 {category, item, score, confidence, matched_terms,
    item_name_match, strong, source: "ocr"}，或 None：
        - 無任何關鍵字命中 -> None
        - 兩個以上類別同分（ambiguous）-> None，不硬猜
    計分：每個不同關鍵字 1 分，具體品名詞（如 sausage、shampoo）
    額外 +1 分；同類別內取分數最高的物品（同分取較長關鍵字者）。
    score 為信心值：單一泛用詞 0.55、單一品名詞 0.75、
    命中 2 個不同詞 0.80、3 個以上 0.90。
    strong（供 fuse_predictions 判斷強命中）：命中 >= 2 個不同
    通用詞，或命中具體品名詞。
    """
    if not text or not str(text).strip():
        return None
    lowered = str(text).lower()

    claimed = []          # 已被長詞占用的區間，避免子詞重複計分
    matches = []          # (term, category, item, is_item_name)
    for term in _OCR_TERMS_BY_LENGTH:
        category, item, is_item_name = _OCR_KEYWORDS[term]
        for start, end in _find_keyword_spans(term, lowered):
            if any(start < c_end and c_start < end
                   for c_start, c_end in claimed):
                continue
            claimed.append((start, end))
            matches.append((term, category, item, is_item_name))
            break  # 同一關鍵字只計一次

    if not matches:
        return None

    category_points = {}
    item_points = {}
    for term, category, item, is_item_name in matches:
        points = 2 if is_item_name else 1
        category_points[category] = category_points.get(category, 0) + points
        key = (category, item)
        # 同分時以較長關鍵字（較具體）優先
        item_points[key] = item_points.get(key, 0) + points

    ranked = sorted(category_points.items(), key=lambda kv: kv[1],
                    reverse=True)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None  # ambiguous：多類別同分，不硬猜

    category = ranked[0][0]
    category_matches = [m for m in matches if m[1] == category]
    item = max(
        category_matches,
        key=lambda m: (item_points[(m[1], m[2])], len(m[0])),
    )[2]
    matched_terms = [m[0] for m in category_matches]
    item_name_match = any(m[3] for m in category_matches)
    strong = len(matched_terms) >= 2 or item_name_match

    if len(matched_terms) >= 3:
        score = 0.90
    elif len(matched_terms) == 2:
        score = 0.80
    elif item_name_match:
        score = 0.75
    else:
        score = 0.55

    return {
        "category": category,
        "item": item,
        "score": score,
        "confidence": score,
        "matched_terms": matched_terms,
        "item_name_match": item_name_match,
        "strong": strong,
        "source": "ocr",
    }


# ---------------------------------------------------------------------------
# VLM + OCR 融合
# ---------------------------------------------------------------------------

def _as_prediction(result, default_source):
    """把 parse / classify / ocr 的回傳統一成融合用格式；非法回 None。"""
    if not isinstance(result, dict):
        return None
    validated = _validate_category_item(result.get("category"),
                                        result.get("item"))
    if validated is None:
        return None
    category, item = validated
    confidence = _clamp_confidence(
        result.get("confidence", result.get("score")))
    top3 = result.get("top3") if isinstance(result.get("top3"), list) else []
    return {
        "category": category,
        "item": item,
        "confidence": confidence,
        "score": confidence,
        "top3": top3,
        "source": result.get("source") or default_source,
        "matched_terms": result.get("matched_terms") or [],
        "item_name_match": bool(result.get("item_name_match")),
        "strong": result.get("strong"),
    }


def _ocr_is_strong(ocr_prediction):
    """OCR 是否為強命中：>= 2 個不同通用詞，或命中具體品名詞。

    優先用 classify_from_ocr_text 的 strong 旗標；外部傳入的 dict
    沒有旗標時，以 matched_terms 推斷（品名詞 = 命中詞正規化後
    等於 item 且 item 非泛用名）。
    """
    if ocr_prediction.get("strong") is not None:
        return bool(ocr_prediction["strong"])
    matched = ocr_prediction.get("matched_terms") or []
    if len(set(matched)) >= 2:
        return True
    if ocr_prediction.get("item_name_match"):
        return True
    item = ocr_prediction["item"]
    return item not in _GENERIC_ITEMS and any(
        normalize_label(term) == item for term in matched)


def _unknown_prediction(source="unknown", reason=""):
    return {
        "category": "unknown",
        "item": "unknown",
        "confidence": 0.0,
        "score": 0.0,
        "top3": [{"category": "unknown", "item": "unknown",
                  "confidence": 0.0}],
        "source": source,
        "ocr_category": None,
        "fusion_reason": reason,
    }


def fuse_predictions(vlm_result, ocr_result):
    """融合 VLM 整圖分類與 OCR 文字分類，回傳統一格式 dict。

    規則（依序）：
        1. 兩者皆 None / 非法 -> unknown dict（source="unknown"）。
        2. 任一為 None -> 採另一方（保留其 source）。
        3. 兩者同類別（且非 unknown）-> 採 VLM 物品；若 VLM 物品
           為泛用名（fruit / meat / snack 等）而 OCR 物品較具體，
           改採 OCR 物品。信心提升為
           min(0.99, max + 0.1 * (1 - max))，source="vlm+ocr"。
        4. OCR 強命中（>= 2 個不同通用詞或命中品名詞）且
           VLM 信心 < 0.6 或 VLM 為 unknown -> 採 OCR，
           source="ocr"，信心取兩者較高者。
        5. 其餘（VLM 信心 >= 0.6 且與 OCR 不同類，或 OCR 弱命中）
           -> 採 VLM，source="vlm"，並保留 ocr_category /
           ocr_item 欄位供報告分析衝突。
    回傳含 category、item、confidence、score（=confidence）、
    top3、source、ocr_category、fusion_reason。
    """
    vlm = _as_prediction(vlm_result, "vlm")
    ocr = _as_prediction(ocr_result, "ocr")

    if vlm is None and ocr is None:
        return _unknown_prediction(reason="vlm 與 ocr 皆無結果")

    if ocr is None:
        return {**vlm, "ocr_category": None,
                "fusion_reason": "只有 vlm 結果"}
    if vlm is None:
        return {**ocr, "ocr_category": ocr["category"],
                "fusion_reason": "只有 ocr 結果"}

    ocr_category = ocr["category"]

    # 規則 3：同類別互相印證
    if vlm["category"] == ocr["category"] != "unknown":
        item = vlm["item"]
        if item in _GENERIC_ITEMS and ocr["item"] not in _GENERIC_ITEMS:
            item = ocr["item"]
        base = max(vlm["confidence"], ocr["confidence"])
        confidence = min(0.99, base + 0.1 * (1.0 - base))
        return {
            "category": vlm["category"],
            "item": item,
            "confidence": confidence,
            "score": confidence,
            "top3": vlm["top3"] or [{
                "category": vlm["category"], "item": item,
                "confidence": confidence}],
            "source": "vlm+ocr",
            "ocr_category": ocr_category,
            "ocr_item": ocr["item"],
            "matched_terms": ocr["matched_terms"],
            "fusion_reason": "vlm 與 ocr 同類別，信心提升",
        }

    # 規則 4：OCR 強命中且 VLM 不確定 -> 採 OCR
    if _ocr_is_strong(ocr) and (
            vlm["category"] == "unknown" or vlm["confidence"] < 0.6):
        confidence = max(ocr["confidence"], vlm["confidence"])
        top3 = [{
            "category": ocr["category"], "item": ocr["item"],
            "confidence": confidence,
        }]
        for entry in vlm["top3"]:
            if (entry.get("category"), entry.get("item")) != (
                    ocr["category"], ocr["item"]) and len(top3) < 3:
                top3.append(entry)
        return {
            "category": ocr["category"],
            "item": ocr["item"],
            "confidence": confidence,
            "score": confidence,
            "top3": top3,
            "source": "ocr",
            "ocr_category": ocr_category,
            "ocr_item": ocr["item"],
            "vlm_category": vlm["category"],
            "matched_terms": ocr["matched_terms"],
            "fusion_reason": "ocr 強命中且 vlm 信心 < 0.6 或 unknown，採 ocr",
        }

    # 規則 5：其餘採 VLM，保留 OCR 類別供報告
    return {
        **vlm,
        "source": "vlm",
        "ocr_category": ocr_category,
        "ocr_item": ocr["item"],
        "matched_terms": ocr["matched_terms"],
        "fusion_reason": "vlm 信心足夠或 ocr 弱命中，採 vlm",
    }


# ---------------------------------------------------------------------------
# 整圖分類
# ---------------------------------------------------------------------------

def _build_prompt(ocr_text=None):
    lines = [
        "You are inspecting one luggage item photo for a customs "
        "declaration helper. Classify the main, most prominent item "
        "in the whole image into exactly one category and one item.",
        "The category field must be exactly one of these six names, "
        "copied character for character: plant, meat_seafood, "
        "seeds_nuts, processed, non_food, unknown. "
        "Do NOT invent other category names. In particular, "
        "fruit and vegetable are NOT categories: use plant. "
        "cosmetics, medicine and shampoo are NOT categories: "
        "use non_food. meat and seafood are NOT categories: "
        "use meat_seafood. seeds, nuts, grains and rice are NOT "
        "categories: use seeds_nuts. snack and processed food "
        "are NOT categories: use processed.",
        "Choose the item only from the list for that category:",
    ]
    for category in CATEGORIES:
        if category == "unknown":
            continue
        lines.append(f"- {category}: {', '.join(ITEMS_BY_CATEGORY[category])}")
    lines += [
        "- unknown: unknown (only if the item cannot be identified "
        "reliably or fits no category above)",
        "Example: a photo of an apple must use "
        '{"category": "plant", "item": "apple", ...}, '
        "never category fruit. A photo of shampoo must use "
        '{"category": "non_food", "item": "shampoo", ...}, '
        "never category cosmetics or shampoo.",
        "Use visible appearance and any readable packaging text. "
        "Do not guess hidden contents. Do not infer whether an item "
        "is legal or prohibited.",
    ]
    if ocr_text:
        lines += [
            "OCR text extracted from the packaging (may contain "
            "errors; use it only as supporting evidence):",
            str(ocr_text)[:1000],
        ]
    lines += [
        "Reply with only one JSON object, no markdown, no explanation, "
        "in exactly this shape:",
        '{"category": "<category>", "item": "<item>", '
        '"confidence": <0.0-1.0>, "top3": ['
        '{"category": "<category>", "item": "<item>", '
        '"confidence": <0.0-1.0>}, '
        '{"category": "<category>", "item": "<item>", '
        '"confidence": <0.0-1.0>}, '
        '{"category": "<category>", "item": "<item>", '
        '"confidence": <0.0-1.0>}]}',
        "top3 must list your three most likely (category, item) pairs, "
        "most likely first; the first top3 entry must equal the main "
        "category and item. confidence is your estimated probability "
        "that the classification is correct.",
    ]
    return "\n".join(lines)


def _finalize(result, raw="", error=None):
    """補上 app 相容欄位：label / label_en / label_zh / score / raw。"""
    item = result["item"]
    finalized = {
        **result,
        "label": item,
        "label_en": item,
        "label_zh": to_zh(item),
        "score": result["confidence"],
        "raw": raw,
    }
    if error:
        finalized["error"] = error
    return finalized


def classify_whole_image(image, ocr_text=None, use_ocr=False):
    """Qwen2.5-VL 整圖分類，回傳統一格式 dict（不拋例外）。

    參數：
        image: PIL.Image（型別錯誤拋 TypeError，其餘失敗不拋）
        ocr_text: OCR 擷取文字（可選）
        use_ocr: True 且有 ocr_text 時，把 OCR 文字併入 prompt
            作為證據，並以 fuse_predictions 融合 OCR 分類結果；
            False 時完全不用 OCR（量化消融的 VLM-only 模式，
            模型失敗也不會偷用 OCR fallback）。

    流程：VLM 只回 JSON -> parse_vlm_output 嚴格驗證 ->
    （use_ocr 時）與 OCR 分類融合。解析失敗或模型失敗時
    fallback：先 OCR 分類（use_ocr 時）、再 unknown dict。

    回傳含 label、label_en、label_zh、category、item、score
    （=confidence）、confidence、top3、source、raw（VLM 原文，
    失敗時為已取得的原文或空字串，原因另見 error 欄位）。
    """
    if Image is None:
        raise ImportError("需要 Pillow 才能分類圖片")
    if not isinstance(image, Image.Image):
        raise TypeError("image 必須是 PIL.Image.Image")

    ocr_result = None
    if use_ocr and ocr_text and str(ocr_text).strip():
        ocr_result = classify_from_ocr_text(ocr_text)

    raw = ""
    try:
        # 延遲 import：重用 image_model 的 VLM 載入機制，
        # 且測試可 monkeypatch image_model.run_vlm_raw。
        from image_model import run_vlm_raw

        prompt = _build_prompt(ocr_text if ocr_result is not None
                               or (use_ocr and ocr_text) else None)
        raw = run_vlm_raw(image.convert("RGB"), prompt,
                          max_new_tokens=256) or ""
        parsed = parse_vlm_output(raw)
        if parsed is None:
            raise ValueError(f"VLM 輸出無法解析或不在清單內：{raw[:200]!r}")
    except Exception as exc:
        # fallback：先 OCR 分類、再 unknown，不拋例外
        if ocr_result is not None:
            fused = fuse_predictions(None, ocr_result)
            return _finalize(fused, raw=raw,
                             error=f"VLM 失敗，改用 OCR 分類：{exc}")
        return _finalize(
            _unknown_prediction(reason="vlm 失敗且無 ocr 結果"),
            raw=raw, error=f"VLM 失敗：{exc}")

    if ocr_result is not None:
        fused = fuse_predictions(parsed, ocr_result)
    else:
        fused = {**parsed, "score": parsed["confidence"],
                 "source": "vlm", "ocr_category": None,
                 "fusion_reason": "只有 vlm 結果"}
    return _finalize(fused, raw=raw)


def detections_from_classification(result, image_size):
    """把整圖分類結果轉成 app 相容的 detections 清單。

    整圖框 [0, 0, w, h]；每筆含 box、label、label_en、label_zh、
    category、item、score、detector_label（""，整圖分類無 detector）、
    source。result 為 None / unknown / 非法，或 image_size 非法時
    回傳空清單。
    """
    prediction = _as_prediction(result, "vlm")
    if prediction is None or prediction["category"] == "unknown":
        return []
    try:
        width, height = image_size
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        return []
    if width <= 0 or height <= 0:
        return []

    item = prediction["item"]
    return [{
        "box": [0, 0, width, height],
        "label": item,
        "label_en": item,
        "label_zh": to_zh(item),
        "category": prediction["category"],
        "item": item,
        "score": round(prediction["confidence"], 4),
        "detector_label": "",
        "source": prediction["source"],
    }]
