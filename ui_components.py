"""
ui_components.py
網站介面元件（Streamlit）

負責人：黃亭瑜

固定函式（名稱與參數不可任意更改）：
    render_detection_results(detections, annotated_image)
    render_ocr_results(ocr_result)
    render_regulation_result(regulation_result)

新增函式：
    render_batch_results(batch_results)          批次查核結果列表
    render_step_progress(current_step, done)     步驟進度指示
    show_friendly_error(title, exc, hint)        友善錯誤訊息（細節收進 expander）
    build_report_text(results)                   純函式：產生 txt 報告字串
    build_report_csv(results)                    純函式：產生 csv 報告字串
    detections_to_edited_items(detections)       純函式：辨識結果轉可編輯清單
    label_to_zh(label, label_zh=None)            純函式：英文標籤轉中文

原則：
    - 只負責「顯示」資料，不載入 AI 模型、不重新查詢法規。
    - 輸入是 None、空值或格式不對時，顯示提示訊息，不讓程式崩潰。
    - 信心分數只是模型自評，不是實際準確率。
    - AI 偵測結果不是法規結論，法規結論以 check_regulations() 與官方公告為準。
    - streamlit 未安裝時仍可 import 本模組，純函式（報告產生等）可獨立測試；
      render_* 函式在缺少 streamlit 時只回傳資料、不顯示。
    - label_map.py（另一模組提供 to_zh / normalize_label）若存在優先使用，
      不存在時使用本檔內建的簡易英中對照表，不會壞掉。
"""

import csv
import io
import traceback
from collections import Counter
from datetime import datetime

try:
    import streamlit as st
except ImportError:  # 測試環境或未安裝 streamlit 時，純函式仍可用
    st = None

# label_map 為選用模組：存在就用它的對照/正規化，不存在用內建表
try:
    from label_map import to_zh as _label_map_to_zh
except Exception:
    _label_map_to_zh = None

try:
    from label_map import normalize_label as _label_map_normalize
except Exception:
    _label_map_normalize = None


# ---------------------------------------------------------------------------
# 共用小工具
# ---------------------------------------------------------------------------

def _get(data, *keys, default=None):
    """從字典中依序找第一個存在且不是 None 的欄位。

    因為 OCR 與法規模組的欄位名稱可能微調，這裡容許幾種常見寫法，
    正式欄位名稱請以組員的回傳規格為準。
    """
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _manual_check_notice():
    """人工確認提醒。"""
    if st is not None:
        st.info("🧑‍✈️ 本系統結果僅供參考，請以人工確認及現場海關判定為準。")


def show_friendly_error(title, exc=None, hint=None):
    """友善錯誤訊息：一般使用者只看到白話提示，技術細節收進 expander。"""
    message = title
    if hint:
        message = f"{title}\n\n{hint}"
    if st is None:
        print(message)
        if exc is not None:
            print(f"{type(exc).__name__}: {exc}")
        return
    st.error(message)
    if exc is not None:
        with st.expander("查看技術細節（給開發者）"):
            st.code(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                language="text",
            )


# DETR / COCO 等模型英文標籤 -> 中文（常見行李物品，可再擴充）
# label_map.py 存在時優先用它的 to_zh()，此表只是 fallback。
LABEL_ZH = {
    "person": "人物", "bicycle": "腳踏車", "car": "汽車",
    "motorcycle": "機車", "airplane": "飛機", "bus": "公車",
    "train": "火車", "truck": "卡車", "boat": "船",
    "traffic light": "紅綠燈", "bench": "長椅", "bird": "鳥",
    "cat": "貓", "dog": "狗", "horse": "馬", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑馬",
    "giraffe": "長頸鹿", "backpack": "背包", "umbrella": "雨傘",
    "handbag": "手提包", "tie": "領帶", "suitcase": "行李箱",
    "frisbee": "飛盤", "skis": "滑雪板", "snowboard": "單板滑雪板",
    "sports ball": "球類", "kite": "風箏", "baseball bat": "棒球棒",
    "baseball glove": "棒球手套", "skateboard": "滑板",
    "surfboard": "衝浪板", "tennis racket": "網球拍",
    "bottle": "瓶子", "wine glass": "酒杯", "cup": "杯子",
    "fork": "叉子", "knife": "刀子", "spoon": "湯匙", "bowl": "碗",
    "banana": "香蕉", "apple": "蘋果", "sandwich": "三明治",
    "orange": "柳橙", "broccoli": "花椰菜", "carrot": "紅蘿蔔",
    "hot dog": "熱狗", "pizza": "披薩", "donut": "甜甜圈", "cake": "蛋糕",
    "chair": "椅子", "couch": "沙發", "potted plant": "盆栽植物",
    "bed": "床", "dining table": "餐桌", "toilet": "馬桶",
    "tv": "電視", "laptop": "筆記型電腦", "mouse": "滑鼠",
    "remote": "遙控器", "keyboard": "鍵盤", "cell phone": "手機",
    "microwave": "微波爐", "oven": "烤箱", "toaster": "烤麵包機",
    "sink": "水槽", "refrigerator": "冰箱", "book": "書",
    "clock": "時鐘", "vase": "花瓶", "scissors": "剪刀",
    "teddy bear": "玩偶", "hair drier": "吹風機", "toothbrush": "牙刷",
    # 食品 / 入境常見物品（模型或 VLM 可能回傳的標籤）
    "meat": "肉品", "pork": "豬肉", "beef": "牛肉", "chicken": "雞肉",
    "sausage": "香腸", "ham": "火腿", "bacon": "培根",
    "seafood": "海鮮", "fish": "魚", "shrimp": "蝦子", "crab": "螃蟹",
    "fruit": "水果", "vegetable": "蔬菜", "mango": "芒果",
    "pineapple": "鳳梨", "watermelon": "西瓜", "grape": "葡萄",
    "strawberry": "草莓", "lemon": "檸檬", "peach": "桃子",
    "pear": "梨子", "cherry": "櫻桃", "kiwi": "奇異果",
    "egg": "蛋", "milk": "牛奶", "cheese": "起司", "bread": "麵包",
    "noodle": "麵條", "instant noodles": "泡麵", "rice": "米",
    "snack": "零食", "candy": "糖果", "chocolate": "巧克力",
    "cookie": "餅乾", "coffee": "咖啡", "tea": "茶",
    "wine": "酒", "beer": "啤酒", "medicine": "藥品",
    "cosmetics": "化妝品", "perfume": "香水", "cigarette": "香菸",
    "seed": "種子", "nut": "堅果", "plant": "植物", "flower": "花",
    "honey": "蜂蜜", "canned food": "罐頭食品",
    "processed food": "加工食品", "dried food": "乾貨",
    "daily necessities": "日用品", "unknown": "未知物品",
}

# 法規判定狀態 -> (顯示文字, 圖示, Streamlit 顏色)
STATUS_STYLE = {
    "needs_review": ("已找到相關規定，需進一步確認", "⚠️", "orange"),
    "insufficient_info": ("資訊不足，請人工確認", "❔", "gray"),
    "allowed":    ("可攜帶入境", "✅", "green"),
    "declare":    ("需申報 / 進一步查核", "⚠️", "orange"),
    "restricted": ("有限制條件，需進一步確認", "⚠️", "orange"),
    "prohibited": ("禁止攜帶入境", "⛔", "red"),
    "unknown":    ("無法判斷，請人工確認", "❔", "gray"),
}

# 顯示排序：越需要處理的排越前面
_STATUS_ORDER = {
    "prohibited": 0, "declare": 1, "needs_review": 2, "restricted": 2,
    "insufficient_info": 3, "unknown": 3, "allowed": 4,
}


def _normalize(label):
    """正規化英文標籤（小寫、去空白）；label_map 有提供就用它的。"""
    text = str(label or "").strip()
    if _label_map_normalize is not None:
        try:
            return str(_label_map_normalize(text)).strip()
        except Exception:
            pass
    return text.lower().replace("_", " ")


def label_to_zh(label, label_zh=None):
    """英文標籤轉中文：label_zh 欄位優先，其次 label_map.to_zh，最後內建表。

    都查不到時回傳原始標籤，保證不會回傳空字串（除非輸入本身是空的）。
    """
    if label_zh and str(label_zh).strip():
        return str(label_zh).strip()
    raw = str(label or "").strip()
    if not raw:
        return ""
    if _label_map_to_zh is not None:
        try:
            zh = _label_map_to_zh(raw)
            if zh and str(zh).strip() and str(zh).strip() != raw:
                return str(zh).strip()
        except Exception:
            pass
    return LABEL_ZH.get(_normalize(raw), raw)


def detection_display_name(item):
    """單筆辨識結果的顯示名稱：中文優先，附英文標籤。"""
    if not isinstance(item, dict):
        return str(item)
    label = str(item.get("label", "") or "").strip()
    zh = label_to_zh(label, item.get("label_zh"))
    if zh and label and zh != label:
        return f"{zh}（{label}）"
    return zh or label or "未知物品"


def detections_to_edited_items(detections):
    """把 detect_objects 的結果轉成可編輯清單（純函式）。

    每筆：{"uid", "name"（中文顯示名，可編輯）, "label"（英文）,
           "label_zh", "score", "category", "source"}
    uid 為穩定識別碼，讓 app.py 的逐項編輯欄位在刪除/重排時不會串位。
    """
    items = []
    if not isinstance(detections, list):
        return items
    for idx, det in enumerate(detections):
        if not isinstance(det, dict):
            continue
        label = str(det.get("label", "") or "").strip()
        zh = label_to_zh(label, det.get("label_zh"))
        try:
            score = float(det.get("score")) if det.get("score") is not None else None
        except (TypeError, ValueError):
            score = None
        items.append({
            "uid": f"det-{idx}-{label or 'item'}",
            "name": zh or label or "未知物品",
            "label": label,
            "label_zh": zh,
            "score": score,
            "category": str(det.get("category", "") or "").strip(),
            "source": "detection",
        })
    return items


def status_label(status):
    """法規狀態代碼 -> 中文顯示文字（純函式）。"""
    return STATUS_STYLE.get(str(status or "unknown").lower(), STATUS_STYLE["unknown"])[0]


# ---------------------------------------------------------------------------
# 步驟進度
# ---------------------------------------------------------------------------

STEP_NAMES = ["辨識物品", "確認物品清單", "標籤 OCR", "查核報告"]


def render_step_progress(current_step=1, done_steps=None):
    """顯示 1 辨識 → 2 確認物品 → 3 標籤 OCR → 4 查核報告 的進度。

    current_step: 目前所在步驟（1-4）；done_steps: 已完成步驟編號的集合。
    """
    if st is None:
        return
    done = set(done_steps or [])
    current_step = max(1, min(4, int(current_step or 1)))
    cols = st.columns(4)
    for i, name in enumerate(STEP_NAMES, start=1):
        if i in done:
            mark, style = "✅", f"~~{i}. {name}~~"
        elif i == current_step:
            mark, style = "👉", f"**{i}. {name}**"
        else:
            mark, style = "⬜", f"{i}. {name}"
        cols[i - 1].markdown(f"{mark} {style}")
    progress = len([s for s in done if 1 <= s <= 4]) / 4
    st.progress(progress, text=f"目前進度：第 {current_step} 步／共 4 步（{STEP_NAMES[current_step - 1]}）")


# ---------------------------------------------------------------------------
# 1. 物品辨識結果
# ---------------------------------------------------------------------------

def render_detection_results(detections, annotated_image=None):
    """顯示物品辨識結果（相容舊呼叫：兩個位置參數）。

    參數：
        detections: list[dict]，每筆含 label（英文）、score、box，
                    新版另含 label_zh（中文）、category
        annotated_image: PIL Image，畫好方框的圖片
    """
    if st is None:
        return
    st.subheader("🔍 物品辨識結果")

    if annotated_image is not None:
        try:
            st.image(
                annotated_image,
                caption="標註後照片（方框為 AI 偵測到的物品）",
                use_container_width=True,
            )
        except Exception as e:
            show_friendly_error("標註圖片無法顯示，但下方清單仍可使用。", e)
    else:
        st.warning("沒有收到標註後的圖片。")

    if not isinstance(detections, list) or len(detections) == 0:
        st.warning(
            "沒有偵測到物品。請嘗試更清楚、光線更好、物品不互相遮擋的照片，"
            "或降低信心門檻再試一次；也可以在下方「確認物品清單」手動新增物品。"
            "未偵測到不代表行李內沒有受管制物品。"
        )
        return

    rows = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "") or "").strip()
        try:
            score = f"{float(item.get('score')):.1%}"
        except (TypeError, ValueError):
            score = "—"
        row = {
            "物品": label_to_zh(label, item.get("label_zh")) or "未知",
            "英文標籤": label or "—",
            "模型信心分數": score,
        }
        category = str(item.get("category", "") or "").strip()
        if category:
            row["類別"] = category
        rows.append(row)

    if not rows:
        st.warning("辨識資料格式不正確，無法顯示物品清單。")
        return

    st.success(f"共偵測到 {len(rows)} 個物品，請到下方「確認物品清單」檢查、修正或刪除誤判項目。")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(
        "「模型信心分數」是模型對自己判斷的把握程度，不等於實際準確率；"
        "偵測到物品也不代表該物品違規。"
    )


# ---------------------------------------------------------------------------
# 2. OCR 結果
# ---------------------------------------------------------------------------

def _ocr_text_of(ocr_result):
    """從各種可能的 OCR 回傳格式取出純文字（純函式）。"""
    if isinstance(ocr_result, str):
        return ocr_result.strip()
    if not isinstance(ocr_result, dict):
        return ""
    text = _get(ocr_result, "text", "full_text", default="")
    lines = _get(ocr_result, "lines", "texts", default=[])
    if isinstance(text, (list, tuple)):
        text = "\n".join(str(t) for t in text)
    if not text and isinstance(lines, (list, tuple)):
        text = "\n".join(
            str(_get(line, "text", default=line)) if isinstance(line, dict) else str(line)
            for line in lines
        )
    return str(text or "").strip()


def render_ocr_results(ocr_result, key="ocr_text_input"):
    """顯示 OCR 標籤文字辨識結果，並提供可修正的文字欄位。

    參數：
        ocr_result: dict，OCR 模組的回傳值
        key: 編輯欄位的 session_state key（app 更新 OCR 結果時同步此 key）

    回傳：
        str，使用者確認 / 修改後的文字（沒有文字時回傳空字串）
    """
    text = _ocr_text_of(ocr_result)
    if st is None:
        return text

    st.subheader("🏷️ 標籤文字辨識（OCR）")

    if not isinstance(ocr_result, (dict, str)):
        st.error("OCR 結果格式不正確或沒有回傳資料，可在下方手動輸入標籤文字。")
        _manual_check_notice()

    if isinstance(ocr_result, dict):
        success = _get(ocr_result, "success", "ok", default=True)
        error = _get(ocr_result, "error", "message", "error_message")
        if success is False and error:
            st.warning(f"OCR 提醒：{error}")

    if not text:
        st.info("沒有辨識到文字。可在下方手動輸入標籤上的文字。")

    # key 已在 session_state 時不傳 value，避免 Streamlit 警告且保留使用者編輯；
    # app 在拿到新 OCR 結果時會先把新文字寫進 session_state[key]。
    if key in st.session_state:
        edited = st.text_area(
            "辨識文字（可自行修正，修正後會帶入查核的成分／標籤欄位）",
            height=150,
            key=key,
        )
    else:
        edited = st.text_area(
            "辨識文字（可自行修正，修正後會帶入查核的成分／標籤欄位）",
            value=text,
            height=150,
            key=key,
        )

    if isinstance(ocr_result, dict):
        confidence = _get(ocr_result, "confidence", "score")
        if confidence is not None:
            try:
                st.caption(f"OCR 模型信心分數：{float(confidence):.1%}（不等於實際準確率）")
            except (TypeError, ValueError):
                pass

    st.caption("OCR 可能認錯字，特別是手寫、反光或小字，請務必人工核對。")
    return edited


# ---------------------------------------------------------------------------
# 3. 法規查詢結果（單項 / 批次）
# ---------------------------------------------------------------------------

def _normalize_result_entry(entry):
    """把各種查核結果格式統一成 {"item": 名稱, "result": {...}}（純函式）。

    支援：
      - {"item": 名稱, "result": check_regulations 回傳 dict}（批次格式）
      - check_regulations 回傳 dict 本身（可能含 name / item 欄位）
    """
    if not isinstance(entry, dict):
        return {"item": str(entry), "result": {}}
    inner = entry.get("result")
    if isinstance(inner, dict):
        item = _get(entry, "item", "item_name", "name",
                    default=_get(inner, "name", "item", "item_name", default="未知物品"))
        return {"item": str(item), "result": inner}
    item = _get(entry, "name", "item", "item_name", default="未知物品")
    return {"item": str(item), "result": entry}


def _extract_entries(results):
    """把單一 dict / 含 results 清單的 dict / 清單 統一成 entry 清單（純函式）。"""
    if results is None:
        return []
    if isinstance(results, dict):
        inner = _get(results, "results", "items")
        if isinstance(inner, list):
            return [_normalize_result_entry(r) for r in inner]
        return [_normalize_result_entry(results)]
    if isinstance(results, (list, tuple)):
        return [_normalize_result_entry(r) for r in results]
    return []


def _sources_of(result):
    """取出官方來源清單，統一成 [{"title":..., "url":...}]（純函式）。"""
    sources = _get(result, "sources", "source_urls", "source_url", "source", "url", default=[])
    if isinstance(sources, (str, dict)):
        sources = [sources]
    cleaned = []
    for s in sources or []:
        if isinstance(s, dict):
            url = str(_get(s, "url", "link", default="") or "")
            title = str(_get(s, "title", "name", default="") or url)
        else:
            url = title = str(s)
        if title or url:
            cleaned.append({"title": title, "url": url})
    return cleaned


def _as_text_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    return [str(value)] if str(value).strip() else []

# 子規則處置代碼 -> 顯示文字（未知代碼原樣顯示）
ACTION_LABEL = {
    "prohibited": "禁止攜入",
    "declare_with_certificate": "須主動申報檢疫並檢附檢疫證明書",
    "declare": "須主動申報檢疫",
    "quarantine_isolation": "須事先核可並隔離栽植檢疫",
    "exempt_highly_processed": "高度加工，免申請檢疫",
    "exempt": "免申請檢疫",
    "needs_review": "須確認適用條件",
}


def _format_limits(limits):
    """限量欄位（dict/str/list）轉一行可讀文字。"""
    if not limits:
        return ""
    if isinstance(limits, dict):
        note = str(limits.get("note") or "").strip()
        if note:
            return note
        parts = [f"{k}：{v}" for k, v in limits.items() if v not in (None, "")]
        return "；".join(parts)
    return "；".join(_as_text_list(limits))


def rule_detail_lines(result):
    """把 checker 命中的規則內容組成顯示行（純函式，可獨立測試）。

    順序：命中子規則名稱 → 處置 action → 規則說明 summary → 限量；
    無子規則時改顯示 matched_rules 的 summary；
    最後補 matched_rules 的限量/罰鍰/申報/備註（去重）。
    回傳 list[str]，每行已含標籤前綴。
    """
    if not isinstance(result, dict):
        return []
    lines = []
    seen = set()

    def add(line):
        line = str(line or "").strip()
        if line and line not in seen:
            seen.add(line)
            lines.append(line)

    product_types = result.get("matched_product_types")
    has_sub = isinstance(product_types, list) and any(
        isinstance(p, dict) for p in product_types)
    if has_sub:
        for p in product_types:
            if not isinstance(p, dict):
                continue
            name = str(_get(p, "name", "id", default="") or "").strip()
            if name:
                add(f"命中規則：{name}")
            action = str(p.get("action") or "").strip()
            if action:
                add(f"處置：{ACTION_LABEL.get(action, action)}")
            if p.get("summary"):
                add(f"規則說明：{p['summary']}")
            limits = _format_limits(p.get("limits"))
            if limits:
                add(f"限量：{limits}")

    matched_rules = result.get("matched_rules")
    if isinstance(matched_rules, list):
        for rule in matched_rules:
            if not isinstance(rule, dict):
                continue
            if not has_sub and rule.get("summary"):
                add(f"規則說明：{rule['summary']}")
            limits = _format_limits(rule.get("limits"))
            if limits:
                add(f"限量：{limits}")
            if rule.get("penalty"):
                add(f"罰鍰：{rule['penalty']}")
            if rule.get("declaration"):
                add(f"申報：{rule['declaration']}")
            for note in _as_text_list(rule.get("notes")):
                add(f"備註：{note}")
    return lines


def rule_headline(result):
    """批次表/報告摘要用的一行規則重點（子規則名＋處置，否則規則 summary）。"""
    lines = rule_detail_lines(result)
    if lines:
        head = [l for l in lines if l.startswith(("命中規則：", "處置："))]
        return "；".join(head) if head else lines[0]
    return str(_get(result, "summary", "reason", default="") or "")


def _render_one_rule(entry):
    """顯示單一物品的法規判定。"""
    item = entry["item"]
    result = entry["result"]
    status = str(_get(result, "status", "result", default="unknown")).lower()
    summary = _get(result, "summary", "reason", "description", "message")
    text, icon, color = STATUS_STYLE.get(status, STATUS_STYLE["unknown"])

    with st.container(border=True):
        st.markdown(f"**{icon} {item}**　:{color}[{text}]")

        # 偵測物品 -> 命中的實際規則內容（子規則/處置/說明/限量/罰鍰/申報）
        detail_lines = rule_detail_lines(result)
        for line in detail_lines:
            st.write(line)
        if not detail_lines and summary:
            st.write(str(summary))
        for reason in _as_text_list(result.get("reasons")):
            st.write(f"• {reason}")

        missing = _as_text_list(result.get("missing_info"))
        if missing:
            st.write(f"缺少資訊：{'、'.join(missing)}（補齊後再查，結果會更可靠）")

        rule_ids = _as_text_list(_get(result, "matched_rule_ids", "rule_ids"))
        product_types = result.get("matched_product_types")
        if isinstance(product_types, list) and product_types:
            names = [
                str(_get(p, "name", "id", default="")) if isinstance(p, dict) else str(p)
                for p in product_types
            ]
            names = [n for n in names if n]
            if names:
                st.caption(f"命中商品分類：{'、'.join(names)}")
        if rule_ids:
            st.caption(f"命中規則編號：{'、'.join(rule_ids)}")

        links = []
        for s in _sources_of(result):
            if s["url"].startswith("http"):
                links.append(f"- [{s['title'] or s['url']}]({s['url']})")
            elif s["title"]:
                links.append(f"- {s['title']}")
        if links:
            st.markdown("官方來源：\n" + "\n".join(links))
        else:
            st.caption("⚠️ 此判定沒有附上官方來源，請自行查證。")


def render_regulation_result(regulation_result):
    """顯示單項入境規定查詢結果（相容舊呼叫）。

    參數：
        regulation_result: dict，check_regulations() 的回傳值，
            也可以是含 "results" / "items" 清單的總結果。
    """
    if st is None:
        return
    st.subheader("📋 入境規定查詢結果")

    if isinstance(regulation_result, dict):
        error = _get(regulation_result, "error", "error_message")
        if error or _get(regulation_result, "success", default=True) is False:
            st.error(f"法規查詢失敗：{error or '未知錯誤'}")

    entries = _extract_entries(regulation_result)
    if not entries:
        st.info("沒有可顯示的法規查詢結果。")
        _manual_check_notice()
        return

    entries = sorted(
        entries,
        key=lambda e: _STATUS_ORDER.get(
            str(_get(e["result"], "status", "result", default="unknown")).lower(), 3),
    )
    for entry in entries:
        _render_one_rule(entry)
    _manual_check_notice()


def summarize_batch(batch_results):
    """批次結果各狀態數量（純函式），回傳 Counter。"""
    return Counter(
        str(_get(e["result"], "status", "result", default="unknown")).lower()
        for e in _extract_entries(batch_results)
    )


def render_batch_results(batch_results):
    """顯示一鍵批次查核的全部結果：摘要統計 + 總表 + 逐項明細。"""
    if st is None:
        return
    st.subheader("📋 批次查核結果")

    entries = _extract_entries(batch_results)
    if not entries:
        st.info("尚無批次查核結果。確認物品清單後，按「一鍵批次查核全部物品」。")
        return

    counts = summarize_batch(batch_results)
    cols = st.columns(max(1, min(4, len(counts) + 1)))
    cols[0].metric("查核物品總數", len(entries))
    for col, (status, count) in zip(
            cols[1:], sorted(counts.items(), key=lambda kv: _STATUS_ORDER.get(kv[0], 3))):
        text, icon, _ = STATUS_STYLE.get(status, STATUS_STYLE["unknown"])
        col.metric(f"{icon} {text}", count)

    rows = []
    for e in entries:
        result = e["result"]
        status = str(_get(result, "status", "result", default="unknown")).lower()
        text, icon, _ = STATUS_STYLE.get(status, STATUS_STYLE["unknown"])
        rows.append({
            "物品": e["item"],
            "狀態": f"{icon} {text}",
            "摘要": rule_headline(result),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown("#### 逐項明細")
    for entry in sorted(
            entries,
            key=lambda e: _STATUS_ORDER.get(
                str(_get(e["result"], "status", "result", default="unknown")).lower(), 3)):
        _render_one_rule(entry)
    _manual_check_notice()


# ---------------------------------------------------------------------------
# 查核報告（純函式，可獨立測試）
# ---------------------------------------------------------------------------

REPORT_DISCLAIMER = (
    "本報告由 AI 入境物品檢查系統產生，僅供專題展示與初步查詢參考，"
    "不代表海關核准或正式法律判定；請以主管機關最新公告及現場查驗為準。"
)


def build_report_text(results, generated_at=None):
    """產生 txt 查核報告字串（純函式）。

    results 可為：批次清單 [{"item":..., "result": {...}}, ...]、
    check_regulations 單一 dict、或含 results 清單的 dict。
    """
    entries = _extract_entries(results)
    when = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "AI 入境物品檢查系統 — 查核報告",
        f"產生時間：{when}",
        f"查核物品數：{len(entries)}",
        "=" * 60,
    ]
    if not entries:
        lines.append("（尚無查核結果）")
    for idx, entry in enumerate(entries, start=1):
        result = entry["result"]
        status = str(_get(result, "status", "result", default="unknown")).lower()
        lines += [
            "",
            f"{idx}. 物品：{entry['item']}",
            f"   狀態：{status_label(status)}（{status}）",
        ]
        for line in rule_detail_lines(result):
            lines.append(f"   {line}")
        summary = _get(result, "summary", "reason", "description", "message")
        if summary and not rule_detail_lines(result):
            lines.append(f"   摘要：{summary}")
        for reason in _as_text_list(result.get("reasons")):
            lines.append(f"   - {reason}")
        missing = _as_text_list(result.get("missing_info"))
        if missing:
            lines.append(f"   缺少資訊：{'、'.join(missing)}")
        rule_ids = _as_text_list(_get(result, "matched_rule_ids", "rule_ids"))
        if rule_ids:
            lines.append(f"   命中規則編號：{'、'.join(rule_ids)}")
        sources = _sources_of(result)
        if sources:
            lines.append("   官方來源：")
            for s in sources:
                lines.append(f"   - {s['title']} {s['url']}".rstrip())
        else:
            lines.append("   官方來源：（無，請自行查證）")
    lines += ["", "=" * 60, REPORT_DISCLAIMER, ""]
    return "\n".join(lines)


def build_report_csv(results):
    """產生 csv 查核報告字串（純函式，用 csv 模組組裝）。

    欄位：物品、狀態、狀態說明、摘要、原因、缺少資訊、命中規則編號、來源標題、來源連結
    """
    entries = _extract_entries(results)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["物品", "狀態", "狀態說明", "摘要", "原因",
                     "缺少資訊", "命中規則編號", "來源標題", "來源連結"])
    for entry in entries:
        result = entry["result"]
        status = str(_get(result, "status", "result", default="unknown")).lower()
        sources = _sources_of(result)
        writer.writerow([
            entry["item"],
            status,
            status_label(status),
            rule_headline(result),
            "；".join(_as_text_list(result.get("reasons"))),
            "、".join(_as_text_list(result.get("missing_info"))),
            "、".join(_as_text_list(_get(result, "matched_rule_ids", "rule_ids"))),
            "；".join(s["title"] for s in sources),
            "；".join(s["url"] for s in sources),
        ])
    return buffer.getvalue()
