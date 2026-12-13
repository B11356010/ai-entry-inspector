# 量化評估（Quantitative Evaluation）

## 現況（2026-12-10 讀 repo 後確認）

- 定性測試只有 `tests/README.md` 的 T01–T05：T02 部分通過（橘子／手錶／玩偶對，大耳狗泡澡球漏判、有誤判）、T03 OCR 未測、T04 通過、T05 法規查詢修正後通過。
- **還沒有量化評估**：沒有測試資料集清單、沒有 ground truth、沒有算 Precision / Recall / CER 的程式或結果表。
- 系統現況（`image_model.py` / `ocr_model.py` / `regulation_checker.py`）：
  - 影像：Grounding DINO（門檻 0.25、文字門檻 0.20、最多 15 個、框 >60% 圖片面積排除）+ Qwen2.5-VL-3B 再分類。
  - OCR：EasyOCR 繁中+英文，信心 <0.3 過濾。
  - 法規：`data/regulation_rules.json` 關鍵字比對，5 類（`meat_products`、`seafood_products`、`plant_products`、`egg_dairy_products`、`processed_foods`），只回 `needs_review` / `insufficient_info`，**不做「允許／禁止」判定**（`tests/README.md` 也寫了這是待改善事項）。

## 這個目錄有什麼

| 檔案 | 用途 |
|---|---|
| `evaluate.py` | 純標準函式庫計分器，不載入模型、不 import 專案模型模組；算影像 P/R/F1、OCR CER、法規規則命中率 |
| `ground_truth.csv` | 影像 GT 模板：每列一張圖裡的一個真實物品 + 框（`x1,y1,x2,y2`，像素） |
| `predictions.json` | 影像預測模板：`detect_objects()` 回傳的 `label / score / box`，外加每張耗時 `seconds`（可空） |
| `ocr_ground_truth.csv` | OCR GT 模板：標籤正確全文 |
| `ocr_predictions.csv` | OCR 預測模板：辨識文字 + 平均信心 |
| `regulation_cases.csv` | 法規測資表：6 個案例，覆蓋 5 類規則 + 1 個預期查無規則的案例（R06） |
| `regulation_results.csv` | 法規結果模板：填 `predicted_rule_ids`（分號分隔）與 `status` 後計分 |

## 怎麼跑（先用範例驗證流程，再換真資料）

```bash
# 在專案根目錄
python tests/quantitative_evaluation/evaluate.py detection \
  --ground-truth tests/quantitative_evaluation/ground_truth.csv \
  --predictions tests/quantitative_evaluation/predictions.json --iou-threshold 0.5

python tests/quantitative_evaluation/evaluate.py ocr \
  --ground-truth tests/quantitative_evaluation/ocr_ground_truth.csv \
  --predictions tests/quantitative_evaluation/ocr_predictions.csv

python tests/quantitative_evaluation/evaluate.py regulation \
  --predictions tests/quantitative_evaluation/regulation_results.csv
```

加 `--out results.json` 可把結果存檔。範例資料跑出來的數字只是格式驗證，不是真實成績。

## 判定規則（寫死在 `evaluate.py`，報告時請照實引用）

- **影像命中**：IoU ≥ 0.5（預設，可改 `--iou-threshold`）**且**正規化後標籤相同。標籤正規化沿用 `image_model.py` 的別名（如 water bottle → bottle）。貪婪配對，每個 GT／預測最多配一次；沒配到的 GT 是 FN（漏判），沒配到的預測是 FP（誤判）。
- **門檻比較**：現行門檻是 0.25。想比較 0.15 / 0.25 / 0.35 時，用不同門檻各跑一次、存三份 `predictions.json`，再分別計分——不要只憑感覺說哪個比較好。
- **OCR**：CER = 字元編輯距離 ÷ 參考文字字元數；另算完全正確率、平均信心。信心分數不等於準確率，報告要分開列。
- **法規**：算「命中正確規則 id 的比率」。不要把 `needs_review` 解讀成允許或禁止；系統目前沒有那個判定。
- **效能**：`predictions.json` 的 `seconds` 有填才會算平均每張耗時。

## 下一步需要你做的事（兩件，缺一不可）

1. **說一句「可以執行」**：跑模型、執行 repo 程式需要你的明確許可（布丁在 2026-12-10 15:26 的訊息裡問過，還沒收到回覆）。
2. **D:\ 資料的內容**：`D:\ai-entry-inspector` 在你 Windows 本機，布丁這邊看不到。請告訴我：裡面是只有照片，還是已有標註好的答案（Excel / CSV / JSON / 資料夾分類）？大概幾張？最方便是壓成 zip 上傳，或推到 repo 的 `tests/` / `data/`。

拿到資料後，標註流程是：先把照片檔名填進 `ground_truth.csv`（一物一列、畫框），標籤圖的正確全文填進 `ocr_ground_truth.csv`，跑一次系統產出 `predictions.json` / `ocr_predictions.csv` / `regulation_results.csv`，再用 `evaluate.py` 計分、把結果表貼回 `tests/README.md`。

## 2026-12-10 更新：真實資料已上傳，法規量化已實跑

- data 已盤點：唯一圖片 165 張（A20/B33/C20/D20/E20/food30/多物品22），YOLO 框 344 個。詳見 `RESULTS_chapter4.md`（含與報告 180+100 宣稱的落差說明）。
- 新增 `prepare_dataset.py`（zip YOLO 標註 → `ground_truth_real.csv`）、`evaluate_regulation_real.py`（法規命中率實跑：舊版英文 14.0% → 新版 100%，n=143，同詞彙過擬合限制見 RESULTS）、`run_batch_evaluation.py`（GPU 批次偵測/OCR，cache/resume，門檻 0.15/0.25/0.35 比較）。
- 偵測/OCR 全量需在 RTX 4050/Colab 跑，指令見 `RESULTS_chapter4.md`。
