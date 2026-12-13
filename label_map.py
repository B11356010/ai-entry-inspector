"""
label_map.py
英文偵測標籤 <-> 中文顯示名稱對照、標籤正規化與粗分類。

用途：
    1. image_model：把 Grounding DINO / Qwen 回傳的各種寫法
       （例如 "blue lotion tube"、"tuna can"）統一成標準英文標籤，
       並附上中文名稱（label_zh）與粗分類（category）。
    2. regulation_checker：把物品名稱 / 成分展開成中英文同義詞集合，
       讓英文偵測標籤（orange、beef jerky）也能命中中文法規關鍵字，
       反之亦然。

粗分類（category）只有六種：
    plant        蔬果、植物產品
    meat_seafood 加工肉 / 海鮮（動物產品）
    seeds_nuts   種子、堅果、穀物（植物檢疫相關）
    processed    一般加工食品（含蛋奶加工品）
    non_food     非食品對照組
    unknown      無法歸類

注意：本模組只做名稱對照，不做任何法規判定；
命中關鍵字不代表允許或禁止入境。
"""

import re

# ---------------------------------------------------------------------------
# 標準標籤表：canonical 英文標籤 -> (中文名稱, 粗分類, 同義詞清單)
# 同義詞可混中英文；順序上「較具體」者排在「較泛用」者之前
# （例如 canned tuna 在 tuna 之前、chia seeds 在 seeds 之前），
# 讓 normalize_label 的子字串比對優先選到具體標籤。
# ---------------------------------------------------------------------------

_ENTRIES = {
    # --- A 蔬果 -----------------------------------------------------------
    "apple": ("蘋果", "plant", ["apples", "紅蘋果", "青蘋果"]),
    "banana": ("香蕉", "plant", ["bananas"]),
    "orange": ("柳橙", "plant",
               ["oranges", "mandarin orange", "tangerine",
                "橘子", "柑橘", "橙子", "柳丁"]),
    "kiwi": ("奇異果", "plant", ["kiwis", "kiwi fruit", "kiwifruit", "獼猴桃"]),
    "pear": ("梨子", "plant", ["pears", "asian pear", "水梨", "梨"]),
    "carrot": ("紅蘿蔔", "plant", ["carrots", "胡蘿蔔"]),
    "cucumber": ("小黃瓜", "plant", ["cucumbers", "黃瓜", "青瓜"]),
    "eggplant": ("茄子", "plant", ["eggplants", "aubergine"]),
    "onion": ("洋蔥", "plant", ["onions"]),
    "bell pepper": ("甜椒", "plant",
                    ["bell peppers", "sweet pepper", "capsicum",
                     "青椒", "彩椒", "燈籠椒"]),
    "tomato": ("番茄", "plant", ["tomatoes", "西紅柿"]),
    "dried fruit": ("果乾", "plant",
                    ["dried fruits", "raisin", "raisins", "水果乾", "葡萄乾"]),
    "fruit": ("水果", "plant",
              ["fruits", "fresh fruit", "新鮮水果", "鮮果實", "鮮果"]),
    "vegetable": ("蔬菜", "plant",
                  ["vegetables", "veggie", "veggies",
                   "fresh vegetable", "新鮮蔬菜", "青菜"]),

    # --- B 加工肉 / 海鮮 ---------------------------------------------------
    "beef jerky": ("牛肉乾", "meat_seafood",
                   ["beef jerkies", "dried beef", "牛肉干"]),
    "pork jerky": ("豬肉乾", "meat_seafood",
                   ["pork jerkies", "dried pork", "豬肉干"]),
    "jerky": ("肉乾", "meat_seafood",
              ["meat jerky", "dried meat", "jerky in a plastic bag", "肉干"]),
    "sausage": ("香腸", "meat_seafood", ["sausages", "臘腸"]),
    "salami": ("沙拉米香腸", "meat_seafood",
               ["salami sausage", "義式臘腸", "沙拉米"]),
    "bacon": ("培根", "meat_seafood", ["培根肉"]),
    "ham": ("火腿", "meat_seafood", ["hams", "火腿肉"]),
    "beef": ("牛肉", "meat_seafood", []),
    "pork": ("豬肉", "meat_seafood", []),
    "chicken": ("雞肉", "meat_seafood", []),
    "turkey": ("火雞肉", "meat_seafood", []),
    "meat": ("肉類", "meat_seafood", ["meats", "肉"]),
    "canned tuna": ("鮪魚罐頭", "meat_seafood",
                    ["tuna can", "can of tuna", "canned tuna fish",
                     "鮪魚罐", "金槍魚罐頭"]),
    "canned salmon": ("鮭魚罐頭", "meat_seafood",
                      ["salmon can", "can of salmon", "鮭魚罐"]),
    "smoked salmon": ("煙燻鮭魚", "meat_seafood",
                      ["smoked salmon slices", "燻鮭魚"]),
    "canned fish": ("魚罐頭", "meat_seafood",
                    ["fish can", "can of fish",
                     "魚類罐頭", "魚肉罐頭", "魚罐"]),
    "sardines": ("沙丁魚", "meat_seafood",
                 ["sardine", "canned sardines", "沙丁魚罐頭"]),
    "mackerel": ("鯖魚", "meat_seafood", ["canned mackerel", "鯖魚罐頭"]),
    "tuna": ("鮪魚", "meat_seafood", ["金槍魚"]),
    "salmon": ("鮭魚", "meat_seafood", ["三文魚"]),
    "shrimp": ("蝦子", "meat_seafood", ["shrimps", "prawn", "prawns", "蝦"]),
    "fish": ("魚", "meat_seafood", ["魚類", "魚肉"]),
    "seafood": ("海鮮", "meat_seafood", ["seafoods", "水產品", "海產"]),

    # --- C 種子堅果穀物（植物檢疫相關） -------------------------------------
    "chia seeds": ("奇亞籽", "seeds_nuts", ["chia seed", "chia", "奇亞子"]),
    "sunflower seeds": ("葵花籽", "seeds_nuts",
                        ["sunflower seed", "葵瓜子", "瓜子"]),
    "cashew": ("腰果", "seeds_nuts", ["cashews", "cashew nut", "cashew nuts"]),
    "pistachio": ("開心果", "seeds_nuts",
                  ["pistachios", "pistachio nut", "pistachio nuts"]),
    "almond": ("杏仁", "seeds_nuts", ["almonds", "almond nuts", "杏仁果"]),
    "seeds": ("種子", "seeds_nuts", ["seed", "植物種子", "種籽"]),
    "nuts": ("堅果", "seeds_nuts", ["nut", "mixed nuts", "堅果類", "綜合堅果"]),
    "rice": ("米", "seeds_nuts", ["uncooked rice", "白米", "糙米"]),

    # --- D 一般加工食品（含蛋奶） -------------------------------------------
    "instant noodles": ("泡麵", "processed",
                        ["instant noodle", "cup noodles", "ramen",
                         "速食麵", "即食麵", "方便麵"]),
    "cookies": ("餅乾", "processed",
                ["cookie", "biscuit", "biscuits", "曲奇", "餅干"]),
    "chocolate": ("巧克力", "processed",
                  ["chocolates", "chocolate bar", "朱古力"]),
    "candy": ("糖果", "processed", ["candies", "sweets", "gummy candy", "軟糖"]),
    "chips": ("洋芋片", "processed",
              ["chip", "potato chips", "crisps", "tortilla chips",
               "banana chips", "薯片"]),
    "juice": ("果汁", "processed",
              ["juices", "fruit juice", "orange juice", "apple juice",
               "柳橙汁", "蘋果汁"]),
    "jam": ("果醬", "processed", ["jams", "fruit jam", "strawberry jam",
                                  "草莓果醬"]),
    "sauce": ("醬料", "processed",
              ["sauces", "hot sauce", "soy sauce", "調味醬", "醬"]),
    "snack": ("零食", "processed", ["snacks", "零嘴"]),
    "cheese": ("起司", "processed", ["cheeses", "乳酪", "芝士", "起士"]),
    "milk": ("牛奶", "processed", ["fresh milk", "鮮乳", "鮮奶"]),
    "egg": ("雞蛋", "processed", ["eggs", "duck egg", "鴨蛋", "蛋"]),

    # --- E 非食品對照組 ------------------------------------------------------
    "lotion": ("乳液", "non_food",
               ["body lotion", "lotion tube", "body lotion tube",
                "moisturizer", "moisturiser", "cream tube", "skincare tube",
                "身體乳", "保濕乳液", "潤膚乳"]),
    "shampoo": ("洗髮精", "non_food", ["shampoo bottle", "洗髮乳", "洗髮水"]),
    "sunscreen": ("防曬乳", "non_food",
                  ["sunscreen tube", "sunblock", "防曬霜", "防曬"]),
    "toothpaste": ("牙膏", "non_food", ["toothpaste tube"]),
    "wet wipes": ("濕紙巾", "non_food",
                  ["wet wipe", "wipes", "baby wipes", "濕巾"]),
    "medicine bottle": ("藥瓶", "non_food",
                        ["medicine", "medication", "pill bottle",
                         "prescription pill bottle",
                         "prescription medicine bottle",
                         "white medicine bottle",
                         "white plastic pill bottle",
                         "medication bottle", "medication container",
                         "pharmacy bottle", "pill container",
                         "bottle with an orange label",
                         "tablets", "capsules", "pills",
                         "藥品", "藥物", "藥罐"]),
    "vitamin bottle": ("維他命瓶", "non_food",
                       ["vitamin", "vitamins", "supplement bottle",
                        "維生素瓶"]),
    "cosmetics": ("化妝品", "non_food",
                  ["cosmetic", "cosmetic tube", "makeup", "lipstick",
                   "化妝", "美妝用品", "口紅"]),
    "clothing": ("衣服", "non_food",
                 ["clothes", "shirt", "sweater", "jeans", "t-shirt",
                  "cap", "baseball cap", "hat", "衣物", "上衣", "褲子", "帽子"]),
    "charger": ("充電器", "non_food",
                ["charging cable", "usb-c charger", "charging adapter",
                 "cable", "充電線", "傳輸線"]),
    "toothbrush": ("牙刷", "non_food", ["toothbrushes"]),
    "toiletry bag": ("盥洗包", "non_food",
                     ["toiletries", "toiletry", "盥洗用品"]),
    "bottle": ("瓶子", "non_food",
               ["water bottle", "plastic water bottle", "liquid container",
                "水瓶", "保溫瓶", "瓶"]),
    "suitcase": ("行李箱", "non_food", ["suitcases", "luggage", "旅行箱", "行李"]),

    # --- 無法判定 -------------------------------------------------------------
    "other food": ("其他食品", "unknown", []),
    "uncertain": ("不確定", "unknown", []),
    "unknown": ("未知", "unknown", ["不明", "未知物品"]),
}

# 標準英文標籤 -> 中文名稱（image_model / UI 顯示用）
LABEL_ZH = {label: zh for label, (zh, _cat, _aliases) in _ENTRIES.items()}

# 標準英文標籤 -> 粗分類
LABEL_CATEGORY = {
    label: category for label, (_zh, category, _aliases) in _ENTRIES.items()
}

FOOD_CATEGORIES = {"plant", "meat_seafood", "seeds_nuts", "processed"}

# 食品類標準標籤（classify_food_crop 的候選類別）
FOOD_LABELS = [
    label for label, (_zh, category, _aliases) in _ENTRIES.items()
    if category in FOOD_CATEGORIES
]


def _clean(text):
    """小寫、去標點、統一空白；中文原樣保留。"""
    text = str(text).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[\"'`.,:;!?()\[\]{}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    return text


# 任一寫法（標準標籤 / 中文名 / 同義詞）-> 標準標籤；先到先得，
# 因此 _ENTRIES 的順序決定衝突時誰優先。
_ALIAS_TO_CANONICAL = {}
# 標準標籤 -> 全部寫法集合（expand 用）
_CANONICAL_TERMS = {}

for _label, (_zh, _category, _aliases) in _ENTRIES.items():
    _terms = {_label, _zh}
    _terms.update(_clean(alias) for alias in _aliases)
    _CANONICAL_TERMS[_label] = _terms
    for _term in _terms:
        _ALIAS_TO_CANONICAL.setdefault(_term, _label)

# 子字串掃描用：長詞優先，讓 "beef jerky" 勝過 "beef" / "jerky"。
_TERMS_BY_LENGTH = sorted(_ALIAS_TO_CANONICAL, key=len, reverse=True)


def _term_in_text(term, text):
    """term 是否出現在 text 中。

    英文詞用 word boundary，避免 ham 命中 shampoo、egg 命中 eggplant、
    rice 命中 price；中文沒有詞界，直接子字串比對。
    """
    if not term or not text:
        return False
    if term.isascii():
        return re.search(r"\b" + re.escape(term) + r"\b", text) is not None
    return term in text


# 包裝 / 外觀贅詞：blue lotion tube -> lotion
_SUFFIX_WORDS = {"tube", "package", "pack", "bag", "box", "jar",
                 "can", "bottle", "container", "wrapper"}
_PREFIX_WORDS = {"blue", "white", "plastic", "transparent", "clear",
                 "small", "large", "fresh"}


def normalize_label(label):
    """把任意寫法的標籤統一成標準英文標籤。

    例： "Blue Lotion Tube" -> "lotion"、"tuna can" -> "canned tuna"、
         "柳橙" -> "orange"、"牛肉乾" -> "beef jerky"。
    對照不到時回傳清理後的小寫原文（不硬猜），空值回傳 "unknown"。
    """
    if label is None:
        return "unknown"
    text = _clean(label)
    if not text:
        return "unknown"

    if text in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[text]

    # 去掉包裝 / 外觀贅詞後再查一次（可重複，如 white plastic ... bottle）
    stripped = text
    changed = True
    while changed:
        changed = False
        words = stripped.split(" ")
        if len(words) > 1 and words[-1] in _SUFFIX_WORDS:
            stripped = " ".join(words[:-1])
            changed = True
        words = stripped.split(" ")
        if len(words) > 1 and words[0] in _PREFIX_WORDS:
            stripped = " ".join(words[1:])
            changed = True
        if stripped in _ALIAS_TO_CANONICAL:
            return _ALIAS_TO_CANONICAL[stripped]

    # 子字串比對：bag of beef jerky -> beef jerky（長詞優先）
    for term in _TERMS_BY_LENGTH:
        if len(term) >= 2 and _term_in_text(term, text):
            return _ALIAS_TO_CANONICAL[term]

    # 簡單去複數：apples -> apple（上面同義詞多半已涵蓋，這是保險）
    if text.endswith("s") and text[:-1] in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[text[:-1]]

    return text


def is_known_label_term(term):
    """term 是否為已知標籤寫法（標準標籤 / 中文名 / 同義詞）。

    regulation_checker 用它區分：已知標籤詞（如 orange）只能經
    同義詞展開命中，避免 orange juice 的原文子字串誤命中柳橙；
    規則專屬詞（如肉鬆、高溫滅菌罐頭）才用原文子字串比對。
    """
    return _clean(term or "") in _ALIAS_TO_CANONICAL


def to_zh(label):
    """標準標籤（或任一寫法）-> 中文名稱；對照不到回傳原文。"""
    if label is None or not str(label).strip():
        return "未知"
    canonical = normalize_label(label)
    return LABEL_ZH.get(canonical, str(label).strip())


def category_of(label):
    """標籤 -> 粗分類（plant / meat_seafood / seeds_nuts /
    processed / non_food / unknown）。"""
    return LABEL_CATEGORY.get(normalize_label(label), "unknown")


def expand_keywords_for_regulation(name):
    """把物品名稱 / 成分文字展開成中英文同義詞集合，供法規關鍵字比對。

    - 完全對照得到（orange、牛肉乾）時，只展開該物品的全部寫法，
      避免 "bottle with an orange label" 被誤展成柳橙。
    - 自由文字（"beef jerky 100g"、成分 "pork, sugar"）時，掃描其中
      出現的已知物品詞並逐一展開。
    - 加工食品的口味詞不另外展開：orange juice 只展果汁，
      不展柳橙，避免果汁命中新鮮水果的植物檢疫規則。
    - 非食品（lotion、shampoo 等）只展開自身寫法，不含任何食品詞，
      因此不會命中食品法規關鍵字。
    - 完全對照不到時回傳原文小寫，讓 checker 仍能用子字串命中
      規則關鍵字（例如「高溫滅菌罐頭」）。
    """
    if isinstance(name, (list, tuple, set)):
        name = " ".join(str(part) for part in name)
    text = _clean(name or "")
    if not text:
        return set()

    if text in _ALIAS_TO_CANONICAL:
        canonical = _ALIAS_TO_CANONICAL[text]
        return set(_CANONICAL_TERMS[canonical]) | {text}

    # 掃描自由文字中出現的已知詞，記錄命中的寫法以便後續修剪
    matched = {}  # canonical -> 命中的寫法集合
    for term in _TERMS_BY_LENGTH:
        if _term_in_text(term, text):
            canonical = _ALIAS_TO_CANONICAL[term]
            matched.setdefault(canonical, set()).add(term)

    if not matched:
        return {text}

    # 修剪：加工食品詞包含植物詞時（蘋果汁含蘋果、banana chips 含 banana），
    # 植物詞只是口味，不應另外命中植物檢疫規則。
    processed_terms = [
        term
        for canonical, terms in matched.items()
        if LABEL_CATEGORY.get(canonical) == "processed"
        for term in terms
    ]
    if processed_terms:
        for canonical in list(matched):
            if LABEL_CATEGORY.get(canonical) not in ("plant", "seeds_nuts"):
                continue
            if all(
                any(term != p_term and term in p_term
                    for p_term in processed_terms)
                for term in matched[canonical]
            ):
                del matched[canonical]

    expanded = {text}
    for canonical in matched:
        expanded.update(_CANONICAL_TERMS[canonical])
    return expanded
