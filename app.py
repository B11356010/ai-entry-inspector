"""
app.py
AI 入境物品檢查系統 - Streamlit 本地端主程式

流程（頁面上方有步驟進度指示）：
1. 辨識物品：上傳行李照片，AI 辨識（可調信心門檻、可關 VLM 用快速模式）
2. 確認物品清單：辨識結果可編輯名稱、刪除誤判，也可手動新增漏判物品
   （不需照片也能手動新增，直接進入查核）
3. 標籤 OCR：上傳標籤照片擷取文字，結果可修正
4. 查核報告：單項查核或一鍵批次查核全部物品，報告可下載 txt / csv
"""

import inspect
import uuid
from datetime import datetime

import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="AI 入境物品檢查系統",
    page_icon="🧳",
    layout="wide",
)

# UI 模組只負責顯示結果與產生報告字串
from ui_components import (
    build_report_csv,
    build_report_text,
    detections_to_edited_items,
    render_batch_results,
    render_detection_results,
    render_ocr_results,
    render_regulation_result,
    render_step_progress,
    show_friendly_error,
)


# ---------------------------------------------------------------------------
# session_state 初始化 / 清除
# ---------------------------------------------------------------------------

def init_state():
    defaults = {
        "detections": [],
        "annotated_image": None,
        "detected_image_name": None,
        "edited_items": [],          # 確認後物品清單：[{uid,name,label,label_zh,score,category,source}]
        "ocr_result": None,
        "ocr_annotated_image": None,
        "ocr_text": "",
        "regulation_result": None,   # 單項查核結果
        "regulation_item_name": "",
        "batch_results": [],         # [{"item": 名稱, "result": {...}}, ...]
        "flash": "",
        # 側邊欄設定（widget key 與此相同，widget 不再傳 value）
        # v2：預設整圖分類 VLM（新方法）；門檻 0.35、最多 5 筆
        # 為 2026-12-10 量化後的新預設（舊偵測模式適用）。
        "recognition_mode": "整圖分類 VLM（新）",
        "detection_threshold": 0.35,
        "use_vlm": True,
        "max_detections": 5,
        # 查核共用欄位（單項與批次共用）
        "shared_ingredients": "",
        "shared_origin": "",
        "shared_quantity": "",
        "shared_purpose": "",
        "manual_item_name": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_all_state():
    """重新開始：清掉全部 session_state（含上傳檔與編輯欄位），下一輪重新初始化。"""
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def add_manual_item():
    """手動新增物品（按鈕 callback，執行時機在畫面重繪前，可安全改欄位值）。"""
    name = str(st.session_state.get("manual_item_name", "")).strip()
    if not name:
        st.session_state["flash"] = "⚠️ 請先輸入要新增的物品名稱。"
        return
    items = st.session_state.setdefault("edited_items", [])
    items.append({
        "uid": f"manual-{uuid.uuid4().hex[:8]}",
        "name": name,
        "label": "",
        "label_zh": name,
        "score": None,
        "category": "手動新增",
        "source": "manual",
    })
    st.session_state["manual_item_name"] = ""
    st.session_state["flash"] = f"✅ 已新增「{name}」，可在下方清單確認後直接查核。"


def safe_image(uploaded_file):
    """將 Streamlit 上傳檔轉成 RGB PIL Image。"""
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    return Image.open(uploaded_file).convert("RGB")


def run_detection(image, threshold, use_vlm, max_detections):
    """呼叫 image_model.detect_objects，相容新舊簽名。

    新版支援 detection_threshold / text_threshold / max_detections / use_vlm；
    先用 inspect 只傳對方支援的參數，若仍 TypeError 再 fallback 舊簽名
    detect_objects(image)。
    """
    from image_model import detect_objects

    wanted = {
        "detection_threshold": threshold,
        "text_threshold": threshold,
        "max_detections": max_detections,
        "use_vlm": use_vlm,
    }
    try:
        params = inspect.signature(detect_objects).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = wanted
        else:
            kwargs = {k: v for k, v in wanted.items() if k in params}
    except (TypeError, ValueError):
        kwargs = wanted

    if not kwargs:
        return detect_objects(image)
    try:
        return detect_objects(image, **kwargs)
    except TypeError:
        # 簽名與預期不同（例如舊版模型檔）：退回最基本的呼叫方式
        return detect_objects(image)


def run_whole_image_classification(image):
    """v2 新方法：整圖 VLM 分類，回傳與 run_detection 相同的
    (detections, annotated_image)。

    若第 ③ 步已做過 OCR，併入 OCR 文字作為證據（use_ocr=True）；
    模型 / 解析失敗時 vlm_classifier 內部 fallback 到 OCR 分類
    或 unknown（detections 為空清單），不拋例外。
    """
    from PIL import ImageDraw

    from vlm_classifier import (
        classify_whole_image,
        detections_from_classification,
    )

    ocr_text = str(st.session_state.get("ocr_text", "") or "").strip()
    result = classify_whole_image(
        image,
        ocr_text=ocr_text or None,
        use_ocr=bool(ocr_text),
    )
    detections = detections_from_classification(result, image.size)

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text(
            (x1, max(0, y1 - 18)),
            f"{detection['label_en']} {detection['score']:.2f}",
            fill="red",
        )
    return detections, annotated_image


def check_one_item(item):
    """對單一物品呼叫 regulation_checker.check_regulations，回傳批次格式 entry。"""
    name_zh = str(item.get("name", "")).strip()
    label_en = str(item.get("label", "")).strip()
    # 中英文一起送，讓法規關鍵字無論中文或英文都能命中
    query_name = name_zh if not label_en or label_en == name_zh else f"{name_zh} {label_en}"
    display_name = name_zh if not label_en or label_en == name_zh else f"{name_zh}（{label_en}）"
    item_info = {
        "name": query_name,
        "ingredients": st.session_state.shared_ingredients.strip(),
        "origin": st.session_state.shared_origin.strip(),
        "quantity": st.session_state.shared_quantity.strip(),
        "purpose": st.session_state.shared_purpose.strip(),
    }
    try:
        from regulation_checker import check_regulations

        result = check_regulations(item_info)
        if not isinstance(result, dict):
            raise ValueError(f"check_regulations 回傳格式不正確：{type(result).__name__}")
    except Exception as exc:  # 單項失敗不拖垮整批，標記為資訊不足並保留原因
        result = {
            "status": "insufficient_info",
            "summary": "法規查詢程式執行失敗，請人工確認。",
            "reasons": [f"{type(exc).__name__}: {exc}"],
            "sources": [],
            "missing_info": [],
        }
    return {"item": display_name, "result": result}


init_state()

# ---------------------------------------------------------------------------
# 側邊欄：使用說明、範例流程、設定、免責聲明
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🧳 使用說明")
    st.markdown(
        "**四個步驟**\n"
        "1. **辨識物品**：上傳行李照片，AI 找出物品\n"
        "2. **確認物品清單**：修正名稱、刪除誤判、手動補上漏判\n"
        "3. **標籤 OCR**：上傳標籤照片擷取成分/產地文字（可略過）\n"
        "4. **查核報告**：一鍵批次查核全部物品，下載報告\n\n"
        "沒有照片也可以：直接在第 2 步手動新增物品，就能查法規。"
    )
    with st.expander("📖 範例流程"):
        st.markdown(
            "範例：從日本帶回香腸與蘋果\n\n"
            "1. 上傳行李照片 → 按「開始辨識」\n"
            "2. 清單出現「香腸（sausage）」「蘋果（apple）」，"
            "誤判的「瓶子」勾選刪除；漏判的「泡麵」手動新增\n"
            "3. 上傳香腸包裝標籤做 OCR，修正辨識文字\n"
            "4. 共用欄位填產地「日本」、數量「2 包」、目的「個人自用」，"
            "按「一鍵批次查核全部物品」\n"
            "5. 看每項狀態與官方來源，下載 txt / csv 報告留存"
        )
    st.divider()
    st.header("⚙️ 辨識設定")
    st.radio(
        "辨識方式",
        options=["整圖分類 VLM（新）", "物件偵測（舊）"],
        key="recognition_mode",
        help="整圖分類 VLM（新，預設）：VLM 直接看整張圖分類，"
             "量化顯示類別命中率較高；若已做 OCR 會併入標籤文字證據。"
             "物件偵測（舊）：Grounding DINO 找框 + VLM 確認標籤，"
             "可框出多個物品，但誤報較多。",
    )
    st.slider(
        "信心門檻（越高越嚴格、誤判越少但可能漏判）",
        min_value=0.10,
        max_value=0.50,
        step=0.05,
        key="detection_threshold",
        help="物件偵測（舊）模式適用，預設 0.35（量化後的新預設）。"
             "偵測不到物品時可調低（例如 0.15）；誤判太多時調高。",
    )
    st.toggle(
        "使用 VLM 輔助辨識",
        key="use_vlm",
        help="物件偵測（舊）模式適用。開啟：用視覺語言模型輔助判斷，"
             "較慢但可能更準。關閉：快速模式，只用一般偵測模型；"
             "電腦較慢或模型載入失敗時建議關閉。"
             "整圖分類 VLM（新）模式本身即使用 VLM，不受此開關影響。",
    )
    if not st.session_state.use_vlm:
        st.caption("⚡ 快速模式中（物件偵測不使用 VLM）")
    st.slider(
        "最多顯示物品數",
        min_value=5,
        max_value=30,
        step=1,
        key="max_detections",
    )
    st.divider()
    st.button(
        "🔄 重新開始／清除全部",
        on_click=clear_all_state,
        use_container_width=True,
        help="清掉照片、清單、OCR 與查核結果，回到初始狀態。",
    )
    st.divider()
    st.caption(
        "免責聲明：本系統為專題展示與初步查詢工具。AI 辨識及關鍵字比對可能有誤，"
        "不代表海關核准或正式法律判定；請以主管機關最新公告及現場查驗為準。"
    )
    st.caption("本地端執行：請保持啟動 Streamlit 的終端機開啟。")

# ---------------------------------------------------------------------------
# 頁面標題與步驟進度
# ---------------------------------------------------------------------------
st.title("🧳 AI 入境物品檢查系統")
st.caption("行李物品辨識・標籤文字擷取・台灣入境規定提醒")
st.info(
    "本系統為專題展示與初步查詢工具。AI 辨識及關鍵字比對可能有誤，"
    "不代表海關核准或正式法律判定；請以主管機關最新公告及現場查驗為準。"
)

_edited_now = [i for i in st.session_state.edited_items if str(i.get("name", "")).strip()]
_done_steps = set()
if st.session_state.detections or _edited_now:
    _done_steps.add(1)  # 手動新增也算完成第 1 步（略過照片辨識）
if _edited_now:
    _done_steps.add(2)
if st.session_state.ocr_text.strip():
    _done_steps.add(3)
if st.session_state.batch_results or st.session_state.regulation_result:
    _done_steps.add(4)
if 4 in _done_steps or 3 in _done_steps:
    _current_step = 4
elif 2 in _done_steps:
    _current_step = 3
else:
    _current_step = 1
render_step_progress(_current_step, _done_steps)

if st.session_state.flash:
    st.success(st.session_state.flash)
    st.session_state.flash = ""

# ---------------------------------------------------------------------------
# 1. 行李照片與物品辨識
# ---------------------------------------------------------------------------
st.header("① 辨識物品")

luggage_file = st.file_uploader(
    "請上傳行李照片（也可以不傳，直接到第 ② 步手動新增物品）",
    type=["jpg", "jpeg", "png", "webp"],
    key="luggage_uploader",
    help="建議使用光線充足、物品盡量分開且清楚可見的照片。",
)

if luggage_file is not None:
    try:
        luggage_image = safe_image(luggage_file)
        st.image(luggage_image, caption="已上傳的行李照片", use_container_width=True)

        whole_image_mode = (
            st.session_state.recognition_mode == "整圖分類 VLM（新）")
        if whole_image_mode:
            mode_text = "整圖分類 VLM（新）"
        else:
            mode_text = (
                f"物件偵測（舊）・門檻 "
                f"{st.session_state.detection_threshold:.2f}・"
                + ("VLM 輔助" if st.session_state.use_vlm else "快速模式"))
        if st.button(
            f"🔍 開始辨識行李物品（{mode_text}）",
            type="primary",
            use_container_width=True,
            key="detect_button",
        ):
            with st.spinner("AI 正在辨識行李物品，第一次執行需載入模型，請稍候……"):
                try:
                    if whole_image_mode:
                        detections, annotated_image = \
                            run_whole_image_classification(luggage_image)
                    else:
                        detections, annotated_image = run_detection(
                            luggage_image,
                            threshold=st.session_state.detection_threshold,
                            use_vlm=st.session_state.use_vlm,
                            max_detections=st.session_state.max_detections,
                        )
                    detections = detections if isinstance(detections, list) else []
                    st.session_state.detections = detections
                    st.session_state.annotated_image = annotated_image
                    st.session_state.detected_image_name = luggage_file.name
                    # 辨識結果轉成可編輯清單；uid 加上隨機碼避免與上一輪欄位串位
                    edited = detections_to_edited_items(detections)
                    for item in edited:
                        item["uid"] = f"{item['uid']}-{uuid.uuid4().hex[:6]}"
                    st.session_state.edited_items = edited
                    st.session_state.batch_results = []
                    st.session_state.regulation_result = None
                    if detections:
                        st.success(f"物品辨識完成，共 {len(detections)} 個物品，請到第 ② 步確認清單。")
                    else:
                        st.warning(
                            "沒有辨識到物品。可以換一張更清楚的照片、"
                            "切換側邊欄的辨識方式再試（物件偵測模式也可降低信心門檻），"
                            "或到第 ② 步手動新增物品。"
                        )
                except Exception as exc:
                    show_friendly_error(
                        "物品辨識失敗，模型可能尚未載入完成或記憶體不足。",
                        exc,
                        hint="建議：到側邊欄關閉「使用 VLM 輔助辨識」改用快速模式再試一次；"
                             "或直接到第 ② 步手動新增物品，不用照片也能查法規。",
                    )

        if st.session_state.detected_image_name == luggage_file.name and st.session_state.detections:
            render_detection_results(
                st.session_state.detections,
                st.session_state.annotated_image,
            )
        elif st.session_state.detections and st.session_state.detected_image_name != luggage_file.name:
            st.info("你換了一張照片，下方清單仍是上一張的辨識結果；按上方按鈕重新辨識可更新清單。")
    except Exception as exc:
        show_friendly_error(
            "這張圖片讀取失敗，請確認檔案沒有損壞，或換一張 jpg / png 照片。",
            exc,
        )
else:
    st.info("尚未上傳照片。你可以上傳行李照片讓 AI 辨識，或直接到第 ② 步手動新增物品查法規。")

# ---------------------------------------------------------------------------
# 2. 確認物品清單（可編輯 / 刪除 / 手動新增）
# ---------------------------------------------------------------------------
st.divider()
st.header("② 確認物品清單")
st.caption("AI 可能誤判或漏判：請修正名稱、勾選刪除不要的項目，漏掉的物品用下方欄位手動新增。")

if st.session_state.edited_items:
    updated_items = []
    for item in st.session_state.edited_items:
        uid = item["uid"]
        col_name, col_info, col_delete = st.columns([3, 2, 1])
        with col_name:
            new_name = st.text_input(
                "物品名稱",
                value=item.get("name", ""),
                key=f"item_name_{uid}",
                label_visibility="collapsed",
            )
        with col_info:
            bits = []
            if item.get("label"):
                bits.append(f"英文：{item['label']}")
            if item.get("category"):
                bits.append(f"類別：{item['category']}")
            if item.get("score") is not None:
                bits.append(f"信心 {item['score']:.0%}")
            if item.get("source") == "manual":
                bits.append("手動新增")
            st.caption("・".join(bits) if bits else "—")
        with col_delete:
            delete = st.checkbox("刪除", key=f"item_delete_{uid}")
        if not delete:
            updated_items.append({**item, "name": new_name})
    st.session_state.edited_items = updated_items
    valid_count = len([i for i in updated_items if str(i.get("name", "")).strip()])
    st.caption(f"目前清單共 {len(updated_items)} 項（名稱不為空 {valid_count} 項會進入查核）。")
    if valid_count == 0:
        st.warning("清單中沒有可用物品名稱，請填寫名稱或手動新增。")
else:
    st.info("清單是空的。完成第 ① 步辨識，或用下方欄位手動新增物品（例如：香腸、蘋果、泡麵）。")

col_manual, col_add = st.columns([3, 1])
with col_manual:
    st.text_input(
        "手動新增漏判物品",
        key="manual_item_name",
        placeholder="輸入物品名稱，例如：豬肉乾",
        label_visibility="collapsed",
    )
with col_add:
    st.button("➕ 新增物品", on_click=add_manual_item, use_container_width=True)

# ---------------------------------------------------------------------------
# 3. 標籤 OCR（可略過）
# ---------------------------------------------------------------------------
st.divider()
st.header("③ 標籤文字辨識（OCR，可略過）")
st.write("拍攝或上傳物品的成分、產地或商品標籤照片，擷取文字帶入查核；沒有標籤也可以跳過，直接到第 ④ 步手動填寫。")

label_file = st.file_uploader(
    "上傳物品標籤照片",
    type=["jpg", "jpeg", "png", "webp"],
    key="label_uploader",
)

if label_file is not None:
    try:
        label_image = safe_image(label_file)
        st.image(label_image, caption="已上傳的標籤照片", use_container_width=True)

        if st.button("🔤 辨識標籤文字（OCR）", use_container_width=True, key="ocr_button"):
            with st.spinner("正在辨識標籤文字，第一次執行可能需要載入 OCR 模型……"):
                try:
                    from ocr_model import get_full_text, recognize_text

                    ocr_lines, ocr_annotated = recognize_text(label_image)
                    full_text = get_full_text(ocr_lines)
                    st.session_state.ocr_result = {
                        "success": bool(full_text.strip()),
                        "text": full_text,
                        "lines": ocr_lines,
                        "message": "" if full_text.strip() else "沒有辨識到文字",
                    }
                    st.session_state.ocr_annotated_image = ocr_annotated
                    st.session_state.ocr_text = full_text
                    # 同步到可編輯欄位與查核共用成分欄位（此時第 ④ 步欄位尚未建立）
                    st.session_state["ocr_text_input"] = full_text
                    st.session_state.shared_ingredients = full_text
                    if full_text.strip():
                        st.success("OCR 完成，請檢查下方文字是否正確，可直接修正。")
                    else:
                        st.warning("沒有辨識到文字，可在下方手動輸入標籤內容。")
                except Exception as exc:
                    show_friendly_error(
                        "標籤文字辨識（OCR）失敗。",
                        exc,
                        hint="可以改在第 ④ 步的「成分／標籤文字」欄位手動輸入，"
                             "不影響法規查核。",
                    )

        if st.session_state.ocr_annotated_image is not None:
            st.image(
                st.session_state.ocr_annotated_image,
                caption="OCR 文字位置標註圖",
                use_container_width=True,
            )
    except Exception as exc:
        show_friendly_error("標籤圖片讀取失敗，請換一張清楚的 jpg / png 照片。", exc)

if st.session_state.ocr_result is not None:
    edited_ocr_text = render_ocr_results(st.session_state.ocr_result)
    if edited_ocr_text != st.session_state.ocr_text:
        # 使用者修正了 OCR 文字：同步到查核共用成分欄位（第 ④ 步欄位尚未建立）
        st.session_state.ocr_text = edited_ocr_text
        st.session_state.shared_ingredients = edited_ocr_text

# ---------------------------------------------------------------------------
# 4. 法規查核（批次 + 單項）與報告下載
# ---------------------------------------------------------------------------
st.divider()
st.header("④ 查核報告")

valid_items = [i for i in st.session_state.edited_items if str(i.get("name", "")).strip()]

st.markdown("**查核共用資料**（單項與批次查核共用；OCR 文字會先帶入成分欄位，可自行修正）")
st.text_area(
    "成分／標籤文字",
    key="shared_ingredients",
    height=100,
    help="可貼上或修改 OCR 辨識出的文字；批次查核時全部物品共用這份文字，沒有可留空。",
)
col_origin, col_quantity, col_purpose = st.columns(3)
with col_origin:
    st.text_input("產地／原產國", key="shared_origin", placeholder="例如：日本；不清楚可填「不明」")
with col_quantity:
    st.text_input("攜帶數量", key="shared_quantity", placeholder="例如：2 包、500 公克")
with col_purpose:
    st.text_input("攜帶目的", key="shared_purpose", placeholder="例如：個人自用、送禮")

# 一鍵批次查核
if st.button(
    f"📋 一鍵批次查核全部物品（共 {len(valid_items)} 項）",
    type="primary",
    use_container_width=True,
    disabled=not valid_items,
    key="batch_check_button",
):
    results = []
    progress = st.progress(0, text="批次查核中……")
    for idx, item in enumerate(valid_items, start=1):
        results.append(check_one_item(item))
        progress.progress(idx / len(valid_items),
                          text=f"批次查核中……{idx}／{len(valid_items)}：{item.get('name', '')}")
    progress.empty()
    st.session_state.batch_results = results
    st.success(f"批次查核完成，共 {len(results)} 項，結果如下，可下載報告。")
if not valid_items:
    st.caption("清單目前沒有物品：先完成辨識，或在第 ② 步手動新增後再查核。")

if st.session_state.batch_results:
    render_batch_results(st.session_state.batch_results)

# 單項查核（保留原流程）
st.markdown("#### 單項查核")
if valid_items:
    if st.session_state.get("selected_item_index", 0) >= len(valid_items):
        st.session_state["selected_item_index"] = 0
    selected_index = st.selectbox(
        "選擇要單獨查核的物品",
        options=list(range(len(valid_items))),
        format_func=lambda i: (
            f"{i + 1}. {valid_items[i].get('name', '')}"
            + (f"（{valid_items[i]['label']}）" if valid_items[i].get("label") else "")
        ),
        key="selected_item_index",
    )
    if st.button("🔎 查核這一項", use_container_width=True, key="single_check_button"):
        with st.spinner("正在比對專案內的法規規則資料……"):
            entry = check_one_item(valid_items[selected_index])
        st.session_state.regulation_result = entry["result"]
        st.session_state.regulation_item_name = entry["item"]
else:
    st.info("尚無可查核的物品。")

if st.session_state.regulation_result is not None:
    if st.session_state.regulation_item_name:
        st.write(f"單項查核物品：**{st.session_state.regulation_item_name}**")
    render_regulation_result(st.session_state.regulation_result)

# 報告下載（批次優先，否則單項）
report_source = None
if st.session_state.batch_results:
    report_source = st.session_state.batch_results
elif st.session_state.regulation_result is not None:
    report_source = [{
        "item": st.session_state.regulation_item_name or "未知物品",
        "result": st.session_state.regulation_result,
    }]

if report_source:
    st.markdown("#### 下載查核報告")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    col_txt, col_csv = st.columns(2)
    with col_txt:
        st.download_button(
            "⬇️ 下載報告（txt）",
            data=build_report_text(report_source).encode("utf-8"),
            file_name=f"入境查核報告_{stamp}.txt",
            mime="text/plain",
            use_container_width=True,
            key="download_txt",
        )
    with col_csv:
        # utf-8-sig 讓 Excel 開啟中文 csv 不亂碼
        st.download_button(
            "⬇️ 下載報告（csv）",
            data=build_report_csv(report_source).encode("utf-8-sig"),
            file_name=f"入境查核報告_{stamp}.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_csv",
        )

st.caption(
    "查核結果來自專案內的 data/regulation_rules.json 規則資料。"
    "若資料未建立、內容不完整或未命中規則，系統不能據此認定物品可以入境。"
)

col_reset, _ = st.columns([1, 3])
with col_reset:
    st.button(
        "🔄 重新開始／清除全部",
        on_click=clear_all_state,
        use_container_width=True,
        key="reset_bottom",
    )

# ---------------------------------------------------------------------------
# 頁尾
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "🧳 AI 入境物品檢查系統（專題展示）・結果僅供參考，"
    "請以主管機關最新公告及現場海關查驗為準。"
)
