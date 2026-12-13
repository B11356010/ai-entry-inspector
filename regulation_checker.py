"""
regulation_checker.py
依據物品資訊查找相關入境規定。

比對方式：物品名稱與成分先經 label_map.expand_keywords_for_regulation
展開成中英文同義詞集合（orange <-> 柳橙/橘子、beef jerky <-> 牛肉乾、
canned tuna <-> 鮪魚罐頭），再與 data/regulation_rules.json 的
中英文 keywords 比對。因此英文偵測標籤、中文手填名稱、OCR 成分文字
都能命中同一條規則；非食品（lotion、shampoo 等）展開後不含食品詞，
不會命中食品規則。

判定語意（不變）：關鍵字命中只代表「找到相關規定，需進一步確認」
（status="needs_review"），資訊不足或查無規則為
"insufficient_info"；本模組不判定允許 / 禁止入境。
"""

import json
import re
from pathlib import Path

from label_map import (
    expand_keywords_for_regulation,
    is_known_label_term,
    to_zh,
)


DATA_FILE = Path(__file__).parent / "data" / "regulation_rules.json"


def _as_text(value):
    """欄位可能是字串或清單（成分），統一成一段文字。"""
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(part) for part in value)
    return str(value or "")


def _contains_term(haystack, needle):
    """needle 是否出現在 haystack 中。

    英文用 word boundary，避免 ham 命中 shampoo、egg 命中 eggplant；
    中文用子字串。
    """
    if not haystack or not needle:
        return False
    if needle.isascii():
        return re.search(
            r"\b" + re.escape(needle) + r"\b", haystack
        ) is not None
    return needle in haystack


# 泛用詞只做完全相等比對，不做包含比對：
# 否則 snack（零食）會因「魚皮零食」命中海鮮規則。
_GENERIC_TERMS = {"snack", "snacks", "零食", "零嘴", "other food", "其他食品"}


def _term_ends_with_keyword(term, keyword):
    """關鍵字是否為展開詞的中心詞（詞尾）。

    sunflower seeds -> seeds、beef jerky -> jerky、植物種子 -> 種子
    算命中；orange juice -> orange、banana chips -> banana、
    bottle with an orange label -> orange 只是口味 / 描述詞，
    不算命中，避免果汁、藥瓶誤命中植物檢疫規則。
    """
    if term.isascii() and keyword.isascii():
        return term == keyword or term.endswith(" " + keyword)
    return term.endswith(keyword)


def _keyword_matches(keyword, text, expanded):
    """單一規則關鍵字是否命中。

    命中條件（任一）：
        1. 規則專屬關鍵字（非已知標籤詞，如肉鬆、高溫滅菌罐頭）
           出現在原文；已知標籤詞（orange）不走原文子字串，
           避免 orange juice 誤命中柳橙的植物檢疫規則；
        2. 關鍵字等於展開後的某個同義詞；
        3. 展開詞是關鍵字的中心詞（種子 <-> 植物種子、
           beef <-> processed beef、egg <-> egg powder），
           讓泛稱與具體品名能互相命中。中文展開詞至少 2 字才用
           包含比對，避免「魚」「肉」等單字造成誤命中。
    """
    keyword = keyword.strip().casefold()
    if not keyword:
        return False
    if keyword in expanded:
        return True
    if not is_known_label_term(keyword) and _contains_term(text, keyword):
        return True
    for term in expanded:
        if term == keyword:
            return True
        if term in _GENERIC_TERMS:
            continue
        if not term.isascii() and len(term) < 2:
            continue
        if _contains_term(keyword, term) or _term_ends_with_keyword(
            term, keyword
        ):
            return True
    return False


def check_regulations(item_info):
    """依據物品資訊查找相關入境規定。

    回傳 dict 主要欄位：
        status: "needs_review" | "insufficient_info"
        name: 中文顯示名稱（可對照時），否則原文
        name_original: 輸入的原始名稱
        matched_rule_ids: 命中的規則 id 清單（依規則檔順序、去重）
        matched_product_types: 命中的商品分類 [{id, name}]
        summary / reasons / sources / missing_info
    """

    result = {
        "status": "insufficient_info",
        "summary": "資訊不足，無法做出可靠判定。",
        "reasons": [],
        "sources": [],
        "missing_info": [],
        "matched_rule_ids": [],
        "matched_product_types": [],
        "matched_rules": [],
    }

    # 1. 檢查輸入格式
    if not isinstance(item_info, dict):
        result["reasons"].append("輸入資料必須是字典。")
        return result

    # 2. 檢查必要欄位
    required_fields = [
        "name", "ingredients", "origin", "quantity", "purpose"
    ]

    for field in required_fields:
        value = item_info.get(field)

        if value is None:
            result["missing_info"].append(field)
        elif isinstance(value, str):
            if not value.strip() or value.strip().casefold() in {
                "unknown", "不明", "未知"
            }:
                result["missing_info"].append(field)

    result["missing_info"] = list(
        dict.fromkeys(result["missing_info"])
    )
    name = item_info.get("name")
    ingredients = item_info.get("ingredients")

    # 名稱顯示：可對照到標準標籤時顯示中文，原文另存 name_original
    name_original = _as_text(name).strip()
    result["name_original"] = name_original
    # to_zh 對照得到回中文，對照不到回原文
    result["name"] = to_zh(name_original) if name_original else ""

    # 3. 讀取規則資料
    try:
        with DATA_FILE.open("r", encoding="utf-8") as file:
            rules = json.load(file)
        if not isinstance(rules, list):
            raise ValueError("規則資料必須是清單")

    except (OSError, json.JSONDecodeError, ValueError):
        result["summary"] = "規則資料無法讀取，暫時無法查詢。"
        result["reasons"].append("請檢查規則檔案是否存在及格式是否正確。")
        return result

    # 4. 比對物品名稱與成分（中英文同義詞展開後比對）
    name_text = _as_text(name).casefold()
    ingredients_text = _as_text(ingredients).casefold()
    text = f"{name_text} {ingredients_text}".strip()

    expanded_name = expand_keywords_for_regulation(name_text)
    expanded_all = expanded_name | expand_keywords_for_regulation(
        ingredients_text
    )

    matched_rules = []
    matched_product_types = []

    for rule in rules:
        if not isinstance(rule, dict):
            continue

        # 法規關鍵字比對：名稱 + 成分，展開後的中英文同義詞
        keywords = rule.get("keywords", [])
        if isinstance(keywords, list) and any(
            isinstance(keyword, str)
            and _keyword_matches(keyword, text, expanded_all)
            for keyword in keywords
        ):
            matched_rules.append(rule)

        # 商品分類關鍵字比對：只看名稱（成分不決定商品分類）
        product_types = rule.get("product_types", {})
        if not isinstance(product_types, dict):
            continue

        for product_id, product_info in product_types.items():
            if not isinstance(product_info, dict):
                continue

            product_keywords = product_info.get("keywords", [])
            if not isinstance(product_keywords, list):
                continue

            # 排除詞守衛：如葡萄乾/水果乾不應命中鮮果實禁止、
            # orange juice 不應命中鮮果；排除詞出現在名稱即跳過此分類
            exclude_keywords = product_info.get("exclude_keywords", [])
            if isinstance(exclude_keywords, list) and any(
                isinstance(keyword, str)
                and _contains_term(name_text, keyword.strip().casefold())
                for keyword in exclude_keywords
            ):
                continue

            if any(
                isinstance(keyword, str)
                and _keyword_matches(keyword, name_text, expanded_name)
                for keyword in product_keywords
            ):
                matched_product_types.append({
                    "id": product_id,
                    "name": product_info.get("name"),
                    "rule_id": rule.get("id"),
                    "action": product_info.get("action"),
                    "summary": product_info.get("summary"),
                    "limits": product_info.get("limits"),
                })

                # 商品分類命中時，也將所屬法規規則加入結果
                if rule not in matched_rules:
                    matched_rules.append(rule)

    # 命中規則 id（去重、保持規則檔順序），供量化評估統計
    result["matched_rule_ids"] = list(dict.fromkeys(
        rule["id"] for rule in matched_rules
        if isinstance(rule.get("id"), str) and rule["id"]
    ))

    # 5. 整理官方來源
    for rule in matched_rules:
        # 先收集主要來源
        sources = [{
            "title": rule.get("source_title"),
            "url": rule.get("source_url")
        }]

        # 再收集額外來源
        additional_sources = rule.get("additional_sources", [])
        if isinstance(additional_sources, list):
            sources.extend(
                source for source in additional_sources
                if isinstance(source, dict)
            )

        # 檢查來源格式
        for source in sources:
            title = source.get("title")
            url = source.get("url")

            if (
                isinstance(title, str)
                and isinstance(url, str)
                and url.startswith("https://")
            ):
                source_item = {
                    "title": title,
                    "url": url
                }

                if source_item not in result["sources"]:
                    result["sources"].append(source_item)

    # 6. 決定初步結果（語意不變：命中 != 允許/禁止，只代表需確認）
    if matched_rules and result["sources"]:
        result["status"] = "needs_review"
        result["summary"] = "已找到相關規定，仍須確認適用條件。"
        result["reasons"].append(
            "找到相關規則，但關鍵字比對不能直接判定是否允許入境。"
        )
    elif result["missing_info"]:
        result["status"] = "insufficient_info"
        result["summary"] = "物品資訊不足，無法可靠查詢。"
        result["reasons"].append("請補充缺少的物品資訊。")
    else:
        result["status"] = "insufficient_info"
        result["summary"] = "查無可用的相關規則，無法可靠判定。"
        result["reasons"].append(
            "未找到可用的相關規則，不代表允許入境。"
        )
    result["matched_product_types"] = matched_product_types
    # 命中規則明細（summary/限量/罰鍰/申報），供 UI 顯示細分結果；
    # 既有欄位不變，量化評估仍用 matched_rule_ids
    result["matched_rules"] = [
        {
            "id": rule.get("id"),
            "category": rule.get("category"),
            "summary": rule.get("summary"),
            "limits": rule.get("limits"),
            "penalty": rule.get("penalty"),
            "declaration": rule.get("declaration"),
            "notes": rule.get("notes"),
        }
        for rule in matched_rules
    ]
    return result
