# 量化評估結果（可直接填入期末報告第肆章，2026-12-10 Colab 實跑）

> 本文件所有數字均來自實際執行：偵測與 OCR 於 Google Colab GPU 環境以 Grounding DINO（`IDEA-Research/grounding-dino-tiny`）＋ Qwen2.5-VL-3B（`Qwen/Qwen2.5-VL-3B-Instruct`）與 EasyOCR 批次跑完 165 張圖片，再以 `rescore_predictions.py` 對 `predictions_thr*.json` 重算。法規查核為純 Python 實跑。低分據實呈現，不美化。

## 一、資料集與評估口徑

### 表 4-0 資料集盤點（GitHub commit 34fbc1f，data/*.zip 實查）

| 資料包 | 唯一圖片 | YOLO 框 | 類別 | 備註 |
|---|---:|---:|---|---|
| A 蔬菜水果類 | 20 | 20 | 10 種蔬果各 2 張 | zip 內 40 jpg = 原始命名＋去名稱重複各一份 |
| B 肉類、海鮮加工食品 | 33 | 34 | 8 類（加工魚肉 21 框最多） | zip 內 66 jpg 重複兩份；1 張牛肉乾有 2 框 |
| C 種子堅果農產品 | 20 | 20 | 乾穀物 10／堅果 8／食用種子 2 | zip 內 40 jpg 重複 |
| D 一般加工食品 | 20 | 20 | 5 類各 4 | zip 內 40 jpg 重複 |
| E 非食品對照組 | 20 | 20 | 非食品 20 | zip 內 40 jpg 重複 |
| food_dataset（ham/sausage） | 30 | 0（圖片級標籤） | ham 15／sausage 15 | sources.csv 有品名／條碼 |
| 標註多物品 | 22 | 230 | 統一類別表 128 類 | 行李多物品場景，平均 10.5 框/張 |
| **合計唯一圖片** | **165** | **344 框＋30 圖片級** | | zip 條目共 278 jpg，因 A–E 重複存放 |

報告原寫「180 張＋100 張＝280 張」必須修正為 **165 張唯一圖片、344 個標註框，另有 30 張圖片級標籤**；重複存放的同一圖片不可重複計算。期中「資料集太少」的意見仍成立，且類別不平衡明顯（B 組加工魚肉佔該組 21/34＝62%）。

Ground truth 由 `prepare_dataset.py` 直接讀 zip 內 YOLO txt（class_id＋正規化座標）與 classes.txt 產生 `ground_truth_real.csv`（374 列＝344 框＋30 圖片級），框座標為真實標註。

評估口徑（四者分開，不混算）：

1. **A–E 分類層級**：113 張、114 框；GT 分類由組別定義（A=plant、B=meat_seafood、C=seeds_nuts、D=processed、E=non_food），IoU≥0.5 且預測分類相同算 TP。注意 B 組有 1 框 chicken instant noodles 依組別計入 meat_seafood，報告需註明。
2. **精確標籤層級**：全部有框圖片 135 張、344 框（含多物品組）；IoU≥0.5 且正規化後標籤完全相同算 TP。多物品組 128 類與模型 54 個候選標籤不完全對齊，分數偏低屬實。
3. **ham/sausage 圖片級**：30 張無框，僅算精確標籤命中與肉類分類命中，不與框級分數合併。
4. **E 組誤報**：非食品 20 張中被偵測出食品分類的張數與比率。

原 `run_batch_evaluation.py` 的 `category_level` 有計分缺陷（344 框中 204 框 GT 分類變成 unknown，F1 被系統性低估），故本文件分類數字一律採用 `rescore_predictions.py` 重算結果；`exact_label_level` 不受該缺陷影響。

## 二、RQ1 影像辨識：三門檻比較

### 表 4-1 三種偵測門檻比較（165 張全量，含 VLM）

| 門檻 | A–E 分類 P | A–E 分類 R | A–E 分類 F1 | TP/FP/FN（A–E，114 框） | 精確標籤 F1（344 框） | ham/sausage 精確命中 | E 組誤報 | 總偵測數（每張） | 平均耗時 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0.15 | 0.0335 | 0.2632 | 0.0594 | 30 / 866 / 84 | 0.0452 | 13/30 | 18/20（90%） | 1530（9.3） | 4.201 秒/張 |
| 0.25 | 0.0584 | 0.1930 | 0.0896 | 22 / 355 / 92 | 0.0511 | 10/30 | 15/20（75%） | 675（4.1） | 3.297 秒/張 |
| **0.35** | **0.1417** | 0.1579 | **0.1494** | 18 / 109 / 96 | 0.0510 | 7/30 | **6/20（30%）** | 231（1.4） | **1.071 秒/張** |

精確標籤明細：門檻 0.15 為 P=0.0290、R=0.1017、TP/FP/FN=35/1170/309；0.25 為 P=0.0413、R=0.0669、23/534/321；0.35 為 P=0.0683、R=0.0407、14/191/330。

ham/sausage 肉類分類命中（圖片級）：0.15 為 29/30、0.25 為 26/30、0.35 為 14/30。此數字只表示「有偵測到肉類分類」，不等於正確分辨 ham 與 sausage；精確命中率明顯較低（13/30、10/30、7/30）。

### 表 4-2 門檻 0.35 每類別成績（A–E 分類層級，114 框）

| 類別 | GT 框數（support） | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plant（A 蔬果） | 20 | 3 | 24 | 17 | 0.1111 | 0.1500 | 0.1277 |
| meat_seafood（B 肉類海鮮） | 34 | 1 | 23 | 33 | 0.0417 | 0.0294 | 0.0345 |
| seeds_nuts（C 種子堅果） | 20 | 0 | 19 | 20 | 0.0000 | 0.0000 | 0.0000 |
| processed（D 一般加工食品） | 20 | 0 | 13 | 20 | 0.0000 | 0.0000 | 0.0000 |
| non_food（E 非食品） | 20 | 14 | 29 | 6 | 0.3256 | 0.7000 | 0.4444 |
| unknown（預測無分類） | 0 | 0 | 1 | 0 | 0.0000 | — | 0.0000 |
| **整體** | **114** | **18** | **109** | **96** | **0.1417** | **0.1579** | **0.1494** |

非食品類相對最好（F1=0.4444、Recall=0.7000），但 processed 與 seeds_nuts 在門檻 0.35 均為 TP=0，表示這兩類在高門檻下完全沒有框級命中；meat_seafood 亦僅 TP=1。這是本系統目前最嚴重的弱點，不能以整體 F1 掩蓋。

### 門檻建議與取捨（誠實討論）

**建議將預設門檻由 0.25 改為 0.35，介面保留滑桿供使用者下調。** 理由：A–E 分類 F1 由 0.0896 提升至 0.1494，Precision 由 0.0584 提升至 0.1417，E 組誤報由 15/20 降至 6/20，總偵測數由 675 降至 231（平均 1.4 個/張，較接近 A–E 每張約 1 個真實物品的使用情境），平均耗時亦由 3.297 秒/張降至 1.071 秒/張。

但此建議有明確代價：Recall 由 0.1930 降至 0.1579，ham/sausage 精確命中由 10/30 降至 7/30，processed 與 seeds_nuts 變為零命中。若使用情境是「寧可多提醒、不可漏掉管制食品」的入境篩查，低門檻的 Recall 較高（0.15 時 R=0.2632）看似較安全，惟其 FP 高達 866、E 組誤報 18/20、每張平均跳出 9.3 個偵測，使用者幾乎無法逐項確認，實務上同樣不可用。因此 0.35 是「誤報可管理」與「漏判」之間的折衷，不是效能已達可自動判定水準；即使採用 0.35，A–E Recall 僅 0.1579，仍有 96/114 個真實框未命中，系統必須保留人工新增／修正物品與人工查核流程，不得宣稱可取代海關查驗。

可直接引用句：

> 三種門檻中，0.35 之 A–E 分類 F1 最高（0.1494），且非食品誤報與平均耗時最低，故本研究採 0.35 為預設門檻；惟其 Recall 僅 0.1579，顯示現階段模型漏判仍嚴重，系統定位應為輔助提醒而非自動判定。

## 三、錯誤分析

1. **大量誤報是主要問題，而非單純漏判。** 門檻 0.15 時 A–E 有 866 個 FP、總偵測 1530 個；即使門檻提高至 0.35，A–E 仍有 109 個 FP，Precision 僅 0.1417。模型傾向對同一張圖提出許多候選物品，跨標籤 NMS 與 VLM 確認仍不足以抑制。
2. **`medicine bottle` 系統性誤報。** 門檻 0.35 時全資料仍有 68 個 medicine bottle 偵測（多物品組 29 個、E 組 19 個、D 組 9 個、B 組 6 個、C 組 3 個、food 組 2 個），為最常見標籤。這會灌高 non_food 偵測並干擾使用者判斷，顯示瓶狀／包裝外觀容易被歸入藥瓶。後處理應考慮提高 medicine bottle 的專屬門檻、要求 VLM 二次確認，或在無藥品脈絡時抑制此標籤；此類規則可先用既有 `predictions_thr*.json` 快取離線模擬，不必重跑 GPU，但調整後必須以未參與調參的資料驗證，避免過擬合本測試集。
3. **`unknown` 標籤在低門檻爆量。** 門檻 0.15 有 251 個 unknown 標籤偵測，A–E 計分中 unknown FP 達 316；門檻 0.35 降至全資料 17 個 unknown、A–E unknown FP 1 個。這支持提高預設門檻，也顯示 VLM 無法確認時直接輸出 unknown 對使用者沒有查核價值，介面應隱藏或摺疊低信心 unknown。
4. **食品細分類弱於非食品。** 門檻 0.35 時 non_food F1=0.4444，明顯高於 plant 0.1277 與 meat_seafood 0.0345，processed、seeds_nuts 更為 0。包裝食品、種子堅果與加工肉海鮮外觀差異大且標籤語意重疊，零樣本偵測＋VLM 裁切分類不足以穩定分辨。
5. **精確標籤分數低。** 三門檻精確標籤 F1 僅 0.0452–0.0511。部分原因為多物品組 128 類與候選標籤不完全對齊，但即使只看 A–E 分類層級 F1 最高也僅 0.1494，故不能把低分全歸因於標籤對齊。
6. **類別不平衡與小樣本放大波動。** A–E 每組僅 20–33 張，B 組加工魚肉佔 62%；單一類別多命中或少命中幾個框，F1 即大幅變動。結果適合作為專題原型評估，不適合作為模型泛化能力的強結論。

不需重跑 GPU 的後續改進（列為未來工作，並以快取離線驗證）：依標籤設定不同門檻（尤其 medicine bottle、unknown）、限制每張圖顯示數量、隱藏 unknown、對 generic 標籤（fruit/vegetable/meat/seafood/snack）與具體標籤重疊時只保留具體標籤、加強跨標籤 NMS、要求 detector 與 VLM 標籤一致才顯示為高信心。需要重跑或重新訓練者：擴充每類樣本並平衡類別、加入行李場景負樣本、以本資料微調或改用較大偵測模型、建立獨立驗證集後再調門檻。

## 四、RQ2 OCR 量化

固定設定：EasyOCR、語言 `ch_tra`＋`en`、信心門檻 0.3、圖片最長邊 1600px。165 張全量實跑結果如下；信心分數不等於正確率。

### 表 4-3 OCR 批次統計（165 張）

| 組別 | 張數 | 平均行數/張 | 零行張數 | 有文字圖片平均信心 | 平均耗時 |
|---|---:|---:|---:|---:|---:|
| A_plant | 20 | 0.00 | 20 | — | 0.822 秒/張 |
| B_meat_seafood | 33 | 5.70 | 2 | 0.7397 | 0.630 秒/張 |
| C_seeds_nuts | 20 | 7.15 | 1 | 0.7715 | 0.762 秒/張 |
| D_processed | 20 | 8.40 | 0 | 0.6972 | 1.172 秒/張 |
| E_nonfood | 20 | 1.95 | 7 | 0.6834 | 0.297 秒/張 |
| food_ham_sausage | 30 | 3.40 | 4 | 0.6344 | 0.314 秒/張 |
| multi | 22 | 3.00 | 9 | 0.6404 | 1.005 秒/張 |
| **整體** | **165** | **4.28** | **43** | 約 0.63–0.77（依組別） | — |

A 組蔬果 20 張全為零行，與該組多為無包裝文字的蔬果照片相符，不應直接解讀為 OCR 失敗。D 一般加工食品平均 8.4 行/張最高，符合包裝文字較多的特性。整體 43/165 張零行，包含本來就少文字或無文字的圖片。

**CER 尚不能計算**：目前沒有標籤全文 ground truth。需人工完成 20–30 張包裝圖全文轉錄（已備 `ocr_ground_truth_assignment.csv`，30 張、每人 5 張），再以 `evaluate.py ocr` 計算 CER、字元正確率（1−CER）與完全正確率。在此之前，報告只能寫行數、零行比例、信心與耗時，不得把平均信心寫成 OCR 正確率。

可直接引用句：

> OCR 於 165 張圖片平均擷取 4.28 行文字，其中 43 張為零行；A 組蔬果因多無包裝文字而全數零行，D 組加工食品則平均達 8.4 行/張。由於尚無標籤全文 ground truth，本研究現階段不報告 CER，待人工轉錄 30 張後另行計算。

## 五、RQ3 法規查核量化

方法：以 GT 標籤為查核輸入（n=143 個唯一「圖片×標籤」，多物品組因預期規則不明確不納入），預期規則依組別定義，E 非食品預期不命中。指標為**規則命中率**，系統只回 `needs_review`／`insufficient_info`，不判定允許或禁止入境。

### 表 4-4 法規規則命中率（n=143）

| 輸入形式 | 舊版 | 新版 |
|---|---:|---:|
| 英文標籤（如 orange、sausage） | 20/143＝14.0%（僅非食品對照組正確，食品幾乎全漏） | **143/143＝100%** |
| 中文標籤（如蘋果、加工豬肉） | 25/143＝17.5% | **143/143＝100%** |
| 中英合併 | — | **143/143＝100%** |

新版各組：A 20/20、B 33/33、C 20/20、D 20/20、E 20/20（正確不命中）、food 30/30。另以模型常見英文輸出詞做泛化檢查 30 詞，補齊後 30/30。

誠實限制：新版關鍵字係依本資料集類別詞彙補齊，100% 屬同詞彙測試，有過擬合風險。它證明的是「標籤正確時，英中對照漏洞已修復」，不能推論對資料集外未知物品亦達 100%，也不是端到端正確率；端到端表現仍受 RQ1 低 Recall 與大量 FP 限制。換言之，法規比對模組在標籤正確時可正確對接，但影像辨識尚未能穩定提供正確標籤。

可直接引用句：

> 法規查核舊版以英文標籤輸入僅命中 20/143（14.0%），加入英中標籤對照與中英文關鍵字比對後達 143/143（100%）；惟此為依資料集詞彙補齊關鍵字之同詞彙測試，證明英中對接漏洞已修復，不代表對未知物品之端到端正確率為 100%。

重現：`python tests/quantitative_evaluation/prepare_dataset.py && python tests/quantitative_evaluation/evaluate_regulation_real.py`；明細見 `results/regulation_real_results.csv`、`results/regulation_summary.json`。

## 六、研究問題回答

| 研究問題 | 回答程度 | 主要發現 |
|---|---|---|
| RQ1：Grounding DINO 能否有效辨識行李常見物品？漏檢情形為何？ | **部分回答（結果偏弱）** | 三門檻 A–E 分類 F1 為 0.0594／0.0896／0.1494；最佳門檻 0.35 之 Precision=0.1417、Recall=0.1579，114 框漏判 96 框、誤報 109 框。非食品相對較好（F1=0.4444），processed 與 seeds_nuts 於 0.35 為零命中。現階段不能稱為有效自動辨識，僅能作人工確認的輔助候選。 |
| RQ2：OCR 能否正確擷取品名、成分、產地？圖片品質影響為何？ | **部分回答** | 165 張平均 4.28 行/張，D 組包裝食品 8.4 行/張、A 組無文字蔬果全零行，顯示擷取量與包裝文字多寡有關；有文字圖片平均信心約 0.63–0.77。但無全文 GT，CER 與欄位正確率尚不能回答，須完成 30 張人工轉錄後補算。 |
| RQ3：整合後能否提供清楚且有依據的初步查核？錯誤與限制為何？ | **部分回答** | 標籤正確時法規命中率由英文輸入 14.0% 提升至 100%（同詞彙限制如上），且結果附原因與官方來源；但端到端受偵測低 Recall、medicine bottle 誤報與 E 組誤報限制，必須保留人工新增、修正與查核，不能作正式入境判定。 |

## 七、限制

1. **樣本數小**：165 張唯一圖片，A–E 每組僅 20–33 張；多物品組雖有 230 框，但僅 22 張場景。
2. **類別不平衡**：B 組加工魚肉佔 62%，C 組食用種子僅 2 張，少數類別成績不穩定。
3. **同一測試集調門檻**：三門檻在同一批資料上比較並選 0.35，沒有獨立驗證集，門檻結論有過擬合本資料的風險。
4. **法規關鍵字同詞彙過擬合**：100% 命中不能外推至未知物品或新法規用語。
5. **OCR 無全文 GT**：CER、完全正確率與品名／成分／產地欄位正確率尚未量化。
6. **medicine bottle 與 unknown 誤報**：顯示後處理與標籤抑制不足，是 Precision 低落的重要來源。
7. **環境差異**：偵測與 OCR 於 Colab GPU 實跑，平均耗時（門檻 0.35 為 1.071 秒/張）不可直接推論至無 GPU 的本機；報告表 3-5 實驗環境應據實寫 Colab 與實際套件版本。
8. **指標範圍**：本研究報告 IoU≥0.5 下的 Precision／Recall／F1，未計算 mAP；報告表 3-4 若寫 mAP@0.5，應改為 F1（IoU≥0.5）或另行補算，不可把 F1 稱為 mAP。

## 八、重現方式與檔案

```bash
pip install -r requirements.txt
python tests/quantitative_evaluation/prepare_dataset.py
python tests/quantitative_evaluation/run_batch_evaluation.py --thresholds 0.15 0.25 0.35
python tests/quantitative_evaluation/run_batch_evaluation.py --ocr
python tests/quantitative_evaluation/rescore_predictions.py
python tests/quantitative_evaluation/evaluate_regulation_real.py
```

原始與重算檔案：`results/predictions_thr0.15.json`、`predictions_thr0.25.json`、`predictions_thr0.35.json`、`results/score_thr*.json`、`results/rescore_thr*.json`、`results/ocr_predictions_real.csv`、`results/regulation_real_results.csv`、`results/regulation_summary.json`。

## 九、改進分析（v2）

> 本節數字分兩類，務必分清：**(甲) 離線分析**——用既有 Colab 快取（`predictions_thr*.json`、`ocr_predictions_real.csv`）以 `offline_analysis.py` 重算，不需 GPU，數字已實跑驗證（輸出 `results/offline_analysis.json`）；**(乙) v2 消融**——已於 2026-12-10 在 Colab（T4）全量跑完 165 張（detector-only / coarse / whole / whole-ocr）。whole / whole-ocr 數字為 **parser 修正後以同一批 VLM 原始輸出（`classification.raw`）離線重算，未重跑模型**（見 9.4）；耗時為 Colab 原始紀錄。

### 9.1 口徑分清：框級 F1 vs 圖片級命中（不可混稱）

- **框級 F1**（第二節）：要求「分類對 **且** 框位置 IoU≥0.5」，A–E 114 框。舊方法最佳 thr 0.35 為 F1=0.1494（P=0.1417、R=0.1579）。
- **圖片級 top1/top3/any**（本節新增）：只問「正確分類有沒有出現在這張圖的預測清單裡」，**不看框位置**。top1＝score 最高偵測的分類正確；top3＝前 3 個偵測中含正確分類；any＝任一偵測含正確分類（含 unknown 分類的偵測亦計入排序）。
- 兩者回答不同問題：圖片級高、框級低，表示「大致知道是什麼、但框不準／框太多」；入境輔助查核的實際使用情境是「跳出候選物品請使用者確認」，圖片級 top3 與之較接近，但**圖片級數字絕不可寫成框級 F1 或 mAP**，報告引用時須註明口徑與分母。

### 表 4-5 舊方法圖片級分類命中（離線重算，舊快取）

| 門檻 | A–E（113 張）top1 | A–E top3 | A–E any | A–E+food（143 張）top1 | top3 | any | 總偵測數 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 63/113＝55.8% | 86/113＝76.1% | 95/113＝84.1% | 77/143＝53.8% | 115/143＝80.4% | 124/143＝86.7% | 1530（9.3/張） |
| 0.25 | 62/113＝54.9% | 79/113＝69.9% | 83/113＝73.5% | 76/143＝53.1% | 105/143＝73.4% | 109/143＝76.2% | 675（4.1/張） |
| 0.35 | 46/113＝40.7% | 54/113＝47.8% | 55/113＝48.7% | 55/143＝38.5% | 68/143＝47.5% | 69/143＝48.2% | 231（1.4/張） |

解讀（誠實版）：低門檻 any 84.1% 是用每張平均 9.3 個偵測「撒網」換來的，其中 unknown 分類偵測 562 個、medicine bottle 151 個，不能解讀為模型準確；門檻拉到 0.35 後偵測數降至 1.4/張、框級 F1 最佳，但圖片級 top1 同步掉到 40.7%。換言之舊管線的問題不是單一門檻選錯，而是「偵測清單品質」本身：正確分類常在清單裡、卻不在第一名，且伴隨大量雜訊框。thr 0.15 每類別 top1：non_food 15/20＝75.0%、seeds_nuts 14/20＝70.0%、meat_seafood 22/33＝66.7%、processed 7/20＝35.0%、plant 5/20＝25.0%（plant any 也僅 7/20，蔬果是最弱類別；processed any 17/20 但 top1 僅 7/20，屬「找得到、排不前面」）。

### 9.2 舊方法診斷（離線證據）

1. **定位與分類脫鉤**：thr 0.35 框級 F1 隨 IoU 門檻放寬而上升——IoU≥0.1 時 F1=0.3485（TP 42）、IoU≥0.3 時 0.2158（TP 26）、IoU≥0.5 時 0.1494（TP 18）。同一批預測、只改定位嚴格度 F1 差一倍以上，顯示相當比例是「分類對、框不準」，而非完全認不出。
2. **過度偵測稀釋 Precision**：每張只留 score 最高 1 個偵測（top-1 cap）時，thr 0.25 快取框級 F1 由 0.0896 升至 0.1792、thr 0.35 由 0.1494 升至 0.1720、thr 0.15 由 0.0594 升至 0.1719；cap 5 亦優於不設上限（thr 0.15：0.0939 vs 0.0594）。score 掃描同理：score≥0.45 時 P=0.4615、F1=0.1714（但 R 僅 0.1053）。顯示「少而準的清單」比「多而雜」更適合本任務——但這些是在同一測試集快取上的後處理模擬，只能作設計依據，正式成績須以 v2 重跑為準，不可把模擬值寫成新方法成績。
3. **VLM 逐框改標過於自由**：thr 0.25 共 675 個偵測中，改標後 label 與 detector 原始標籤相同者僅 128 個（19.0%）；thr 0.35 更僅 26/231（11.3%）。且 detector 標籤常為串接詞（thr 0.35 前兩名：`medicine bottle vitamin bottle` 41 個、`medicine bottle vitamin bottle bottle` 25 個），串接詞經正規化後大量落入 medicine bottle（thr 0.35 共 68 個，為最常見標籤）。改標自由度高＋串接標籤未拆解，是 medicine bottle 系統性誤報的來源之一。
4. **medicine bottle 不能直接刪**：離線模擬直接刪除 medicine bottle 偵測，thr 0.35 框級 F1 反而由 0.1494 崩至 0.0392——因為 E 組 non_food 的 TP 大多正是靠 medicine bottle 命中。正確作法是**門控**（僅在 detector 確實看到瓶狀物時才允許此標籤），而非一律刪除。刪除 unknown 則幾乎無影響（F1 0.1494→0.1500），但可改善介面清單品質。
5. **OCR 單獨分類：覆蓋低、命中時準**：以 v2 的 `vlm_classifier.classify_from_ocr_text`（強關鍵字才回分類、否則 unknown）對既有 OCR 文字分類，A–E+food 143 張命中 30 張（21.0%）、覆蓋（有給分類）33 張（23.1%）、覆蓋子集正確率 30/33＝90.9%。每類別：processed 8/20、seeds_nuts 7/20、meat_seafood 14/63、non_food 1/20、plant 0/20（A 組無包裝文字，OCR 必然無從判斷）。通用關鍵字版（`offline_analysis.py` 內建、未用 GT 詞彙調參）為命中 35/143＝24.5%、覆蓋 40/143、覆蓋子集 87.5%，結論一致：**OCR 適合作為融合時的強證據，不適合單獨當分類器**；報告 OCR 數字時須同時給 coverage，不可只報覆蓋子集正確率。food 組 OCR 關鍵字命中 ham 0/15、sausage 3/15（分類命中 sausage 5/15），外文包裝是主因。

### 9.3 新方法（v2）設計

針對上列診斷，v2 做四項改變（實作於 `vlm_classifier.py` 與 `image_model.py`，量化腳本 `run_v2_evaluation.py`）：

1. **整圖分類（whole）**：Qwen2.5-VL 直接對整圖在封閉清單（5 分類＋各分類 item）內選一，輸出 JSON（category/item/confidence/top3）並解析驗證（v2.1 起 category 接受同義詞映射、清單外 item 保留原文，見 9.4）。理由：本資料多為單一主體照片、查核情境需要的是「這是什麼分類」而非精確框；圖片級 top3 76.1%（thr 0.15）顯示分類訊號存在，整圖分類可避開定位誤差與逐框改標雜訊。代價：無框定位，多物品圖只能給主體分類，故 multi 組分開報、且不算框級 F1。
2. **OCR 融合（whole-ocr）**：整圖分類時併入 OCR 文字證據並以規則融合；OCR 分類僅在強關鍵字命中時介入（離線顯示其覆蓋子集正確率約九成）。量化時 OCR 文字取自既有 `ocr_predictions_real.csv` 快取、**不重跑 OCR**，耗時不含 OCR，報告須註明。
3. **粗分類偵測（coarse）**：Grounding DINO 改用粗分類詞彙提示（label_mode="coarse"）、不用 VLM 改標、門檻 0.35、上限 5 個偵測、drop unknown。量「候選詞少而準＋清單上限」對框級 F1 的效果。
4. **純偵測對照（detector-only）**：細標籤偵測、不用 VLM 改標（其餘同 coarse 設定），與舊方法（偵測＋VLM 改標）對照，量 VLM 改標的淨效果；同時 medicine bottle 門控、串接標籤拆解、unknown 丟棄、上限 5 個等後處理一併生效。

### 9.4 消融實驗結果（Colab 全量 165 張；whole 類為 parser 修正後離線重算）

執行：Colab T4 依序跑 `run_v2_evaluation.py --mode detector-only|coarse|whole|whole-ocr`，全量 165 張（A–E+food 143 張、multi 22 張分開報）。

**parser bug 與修正（重要，報告須交代）**：初跑 whole 有 60 筆、whole-ocr 有 55 筆 error，top1 僅 84/143＝58.7% 與 89/143＝62.2%。檢查 `classification.raw` 發現多數不是模型答錯，而是 category 欄位寫子類別詞被舊 parser 拒絕：A 組 20 張中 19 張寫 `fruit`（9）/`vegetable`（10）、E 組寫 `cosmetics`（12）/`medicine`/`shampoo` 等。v2.1 修正：(1) category 同義詞映射（fruit/vegetable/fresh produce→plant、cosmetics/medicine/shampoo/toiletry/personal care→non_food、meat/seafood→meat_seafood、seeds/nuts/grains/rice→seeds_nuts、processed food/snack→processed，未知詞仍拒絕）；(2) item 不在清單但 category 可映射時接受 category、item 保留原文（如 body spray、earplugs）；item 恰為另一分類已知物品（如 processed 配 rice/sausage）視為自相矛盾拒絕，不以 item 硬改 category；(3) prompt 明列 category 只能用六個精確名稱並給範例；(4) 整段 `!!!!` 退化輸出判解析失敗。修正後以 `recompute_v2_parser.py` 對同一批 raw 離線重算（whole-ocr 融合以既有 OCR 快取重演），**未重跑模型**，輸出 `results/v2_summary_parser_fixed.json`。

### 表 4-6 v2 消融結果（全量 165 張；圖片級 A–E+food 143 張）

| 方法 | top1 | top3 | ham item top1 | sausage item top1 | multi 任一命中 | 框級 F1（A–E, IoU≥0.5） | error | 平均耗時 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 舊方法 thr 0.35（對照，離線重算） | 55/143＝38.5% | 68/143＝47.5% | 精確命中合計 7/30 | — | — | 0.1494 | — | 1.071 秒/張 |
| detector-only（thr 0.35, cap 5） | 40/143＝28.0% | 49/143＝34.3% | 0/15 | 1/15 | 15/22（可評 18 張中 83.3%） | 0.1500（P=0.1429, R=0.1579） | 0 | 0.551 秒/張 |
| coarse（粗分類提示） | 0/143＝0% | 0/143＝0% | 0/15 | 0/15 | 0/22 | 0（TP=0） | 0 | 0.535 秒/張 |
| whole（整圖分類） | 120/143＝83.9% | 123/143＝86.0% | 5/15 | 9/15 | 7/22（可評 18 張中 38.9%） | 不適用（無框） | 22 | 8.595 秒/張 |
| **whole-ocr（整圖＋OCR 融合，採為主方法）** | **125/143＝87.4%** | **129/143＝90.2%** | 5/15 | 9/15 | 7/22（可評 18 張中 38.9%） | 不適用（無框） | 16 | 8.542 秒/張（不含 OCR） |

註：multi 22 張中 4 張 GT 分類無法由 label_map 推得，命中率分母為可評 18 張；multi 口徑為「預測分類命中任一 GT 分類」，不代表多物品逐一辨識正確。whole/whole-ocr 框級欄為「不適用」，不可用整圖框硬算 F1。圖片級與框級為不同口徑，不可互相冒充。本表與方法選擇同在同一測試集上，仍有過擬合風險（見第七節限制 3），結論用語限於「本資料集上」。

**每類別 top1（whole-ocr，parser 修正後）**：plant 19/20＝95.0%（修正前 0/20）、non_food 20/20＝100%（修正前 4/20）、processed 17/20＝85.0%（修正前 16/20）、meat_seafood 54/63＝85.7%、seeds_nuts 15/20＝75.0%。whole 對照：plant 19/20、non_food 20/20、processed 15/20、meat_seafood 53/63、seeds_nuts 13/20。OCR 融合淨增 +5 張 top1（83.9%→87.4%），主要來自 VLM 退化輸出時 OCR fallback 救回（6 筆 fallback 中 5 筆分類正確、1 筆誤判 seeds_nuts）。

**混淆重點（whole-ocr，GT→預測 top1）**：meat_seafood 有 7 張被判 processed（香腸/火腿類包裝易與一般加工食品混淆）、2 張 unknown；seeds_nuts 4 張 unknown、1 張 processed；processed 2 張 unknown、1 張 seeds_nuts；plant 1 張 seeds_nuts。ham 分類 top1 14/15 但 item 精確僅 5/15（常答 sausage 等同類物品），sausage 分類與 item 皆 9/15。

**仍失敗筆數與原因（whole-ocr，165 張）**：error 16 筆＝退化輸出 `!!!!` 且 OCR 無法 fallback 11 筆＋category/item 自相矛盾被拒 5 筆（processed 配 rice 3 筆、processed 配 sausage 1 筆、processed 配 canned tuna 1 筆）。退化輸出共 17 筆（whole 亦 17 筆），其中 whole-ocr 靠 OCR fallback 救回 6 筆；其餘 11 筆須重跑模型才可能救回（可只重跑 whole 模式）。coarse 幾乎全滅：165 張僅 8 個偵測、全部 processed，顯示 Grounding DINO tiny 對粗分類提示詞（processed food package 等）幾乎無反應，此路徑不採。detector-only 框級 F1=0.1500 與舊方法 0.1494 相近、圖片級 top1 僅 28.0%，顯示瓶頸在偵測器本身而非 VLM 改標。

**結論（可直接引用）**：

> 消融實驗顯示，整圖分類＋OCR 融合（whole-ocr）在本資料集 A–E+food 143 張圖片級 top1 分類正確率達 87.4%（125/143）、top3 達 90.2%，顯著高於舊偵測管線的 38.5% 與 detector-only 的 28.0%；粗分類偵測（coarse）幾乎無偵測結果。故本研究採 whole-ocr 為主辨識方法、舊偵測保留為輔助定位。惟整圖分類無框定位、多物品圖命中率僅 38.9%（7/18）、平均耗時約 8.5 秒/張（Colab T4），且仍有 11 筆 VLM 退化輸出無法解析，系統定位仍為輔助提醒而非自動判定。whole/whole-ocr 數字為 parser 同義詞映射修正後，以同一批 VLM 原始輸出離線重算，未重跑模型。

重現：離線分析 `python tests/quantitative_evaluation/offline_analysis.py`；消融重算 `python tests/quantitative_evaluation/recompute_v2_parser.py`（讀 `results/v2_*.json` 與 `ocr_predictions_real.csv`，輸出 `results/v2_summary_parser_fixed.json`）；模型重跑（Colab）`python tests/quantitative_evaluation/run_v2_evaluation.py --mode <模式>`。
