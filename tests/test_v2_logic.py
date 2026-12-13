"""
tests/test_v2_logic.py
v2 純邏輯測試：不需 torch / 真模型，VLM 輸出以 mock 字串代替。

涵蓋：
    - vlm_classifier.parse_vlm_output：成功 / markdown fence /
      前後文字 / 非法 category / item 與 category 不符 / top3 清理
    - classify_from_ocr_text：品名命中、word boundary
      （ham 不命中 shampoo、egg 不命中 eggplant）、
      orange juice 遮罩、多類別同分 ambiguous 回 None
    - fuse_predictions 四情境：同類別提升、OCR 強命中採 OCR、
      VLM 高信心採 VLM 並保留 ocr_category、任一 / 皆 None
    - classify_whole_image：mock run_vlm_raw 成功、解析失敗
      fallback OCR、模型失敗 fallback unknown、型別錯誤拋 TypeError
    - detections_from_classification：整圖框、unknown 回空清單
    - image_model.split_detector_label 黏連拆解
    - image_model.gate_vlm_label 門控（含 medicine bottle 限制）
    - 粗類別對照完整性、預設門檻 0.35 / 最多 5 筆

執行：python -m pytest tests/test_v2_logic.py
  或：python tests/test_v2_logic.py
"""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import image_model
import vlm_classifier
from image_model import (
    COARSE_LABEL_CATEGORY,
    COARSE_LABEL_REPRESENTATIVE,
    COARSE_LABELS,
    DETECTION_THRESHOLD,
    DETECTOR_IDS,
    MAX_DETECTIONS,
    gate_vlm_label,
    split_detector_label,
)
from label_map import category_of
from vlm_classifier import (
    CATEGORIES,
    ITEMS_BY_CATEGORY,
    classify_from_ocr_text,
    classify_whole_image,
    detections_from_classification,
    fuse_predictions,
    parse_vlm_output,
)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


class TestParseVlmOutput(unittest.TestCase):
    def test_parse_success(self):
        result = parse_vlm_output(
            '{"category": "meat_seafood", "item": "ham", '
            '"confidence": 0.82, "top3": ['
            '{"category": "meat_seafood", "item": "ham", "confidence": 0.82},'
            '{"category": "meat_seafood", "item": "sausage", "confidence": 0.1},'
            '{"category": "processed", "item": "snack", "confidence": 0.05}]}')
        self.assertEqual(result["category"], "meat_seafood")
        self.assertEqual(result["item"], "ham")
        self.assertAlmostEqual(result["confidence"], 0.82)
        self.assertEqual(len(result["top3"]), 3)
        self.assertEqual(result["top3"][0]["item"], "ham")

    def test_parse_markdown_fence_and_surrounding_text(self):
        result = parse_vlm_output(
            'Here is the result:\n```json\n'
            '{"category": "plant", "item": "apple", "confidence": 0.9, '
            '"top3": [{"category": "plant", "item": "apple", '
            '"confidence": 0.9}]}\n```\nDone.')
        self.assertEqual(result["category"], "plant")
        self.assertEqual(result["item"], "apple")

    def test_parse_illegal_category(self):
        self.assertIsNone(parse_vlm_output(
            '{"category": "animal", "item": "ham", "confidence": 0.9}'))
        self.assertIsNone(parse_vlm_output("not json at all"))
        self.assertIsNone(parse_vlm_output(""))
        self.assertIsNone(parse_vlm_output(None))

    def test_parse_item_category_mismatch(self):
        # ham 屬於 meat_seafood，不能配 plant（自相矛盾，拒絕）
        self.assertIsNone(parse_vlm_output(
            '{"category": "plant", "item": "ham", "confidence": 0.9}'))
        # rice 屬於 seeds_nuts，配 processed 亦拒絕（不以 item 硬改 category）
        self.assertIsNone(parse_vlm_output(
            '{"category": "processed", "item": "rice", '
            '"confidence": 0.95}'))
        # 清單外但有意義的 item：接受 category、item 保留原文（v2.1）
        result = parse_vlm_output(
            '{"category": "plant", "item": "spaceship", '
            '"confidence": 0.9}')
        self.assertEqual(result["category"], "plant")
        self.assertEqual(result["item"], "spaceship")
        # dragon fruit 經 normalize 變 fruit，屬 plant 清單內，接受
        result = parse_vlm_output(
            '{"category": "plant", "item": "dragon fruit", '
            '"confidence": 0.9}')
        self.assertEqual(result["item"], "fruit")

    def test_parse_category_synonyms(self):
        # Colab 消融實測：VLM 常把子類別詞寫進 category 欄位
        cases = [
            ("fruit", "apple", "plant", "apple"),
            ("vegetable", "carrot", "plant", "carrot"),
            ("fresh produce", "banana", "plant", "banana"),
            ("cosmetics", "lotion", "non_food", "lotion"),
            ("cosmetics", "body spray", "non_food", "body spray"),
            ("medicine", "plaster", "non_food", "plaster"),
            ("shampoo", "shampoo", "non_food", "shampoo"),
            ("toiletry bag", "shell-shaped container",
             "non_food", "shell-shaped container"),
            ("personal care", "toothpaste", "non_food", "toothpaste"),
            ("meat", "ham", "meat_seafood", "ham"),
            ("seafood", "salmon", "meat_seafood", "salmon"),
            ("grains", "rice", "seeds_nuts", "rice"),
            ("nuts", "almond", "seeds_nuts", "almond"),
            ("processed food", "cookies", "processed", "cookies"),
            ("snack", "chips", "processed", "chips"),
            ("non-food", "earplugs", "non_food", "earplugs"),
        ]
        for raw_category, item, category, expected_item in cases:
            result = parse_vlm_output(
                '{"category": "%s", "item": "%s", "confidence": 0.9}'
                % (raw_category, item))
            self.assertIsNotNone(result, raw_category)
            self.assertEqual(result["category"], category, raw_category)
            self.assertEqual(result["item"], expected_item, raw_category)
        # 未知 category 仍拒絕，不硬猜
        self.assertIsNone(parse_vlm_output(
            '{"category": "animal", "item": "ham", "confidence": 0.9}'))
        self.assertIsNone(parse_vlm_output(
            '{"category": "food", "item": "apple", "confidence": 0.9}'))

    def test_parse_unlisted_item_kept_and_top3_synonyms(self):
        result = parse_vlm_output(
            '{"category": "cosmetics", "item": "Hand Cream", '
            '"confidence": 0.95, "top3": ['
            '{"category": "cosmetics", "item": "hand cream", '
            '"confidence": 0.95},'
            '{"category": "fruit", "item": "apple", "confidence": 0.03},'
            '{"category": "unknown", "item": "unknown", '
            '"confidence": 0.02}]}')
        self.assertEqual(result["category"], "non_food")
        self.assertEqual(result["item"], "hand cream")
        self.assertEqual(result["top3"][1]["category"], "plant")
        # item 缺失但 category 合法：以泛用物品名代替
        result = parse_vlm_output(
            '{"category": "vegetable", "item": "", "confidence": 0.8}')
        self.assertEqual(result["category"], "plant")
        self.assertEqual(result["item"], "fruit")

    def test_parse_degenerate_output(self):
        # Qwen 退化輸出：整段 !!!! 無分類資訊，判解析失敗
        self.assertIsNone(parse_vlm_output("!" * 40))
        self.assertIsNone(parse_vlm_output("!!!! !!!! !!!!"))
        self.assertIsNone(parse_vlm_output("12345"))

    def test_parse_item_normalized(self):
        # 同義詞 / 大小寫經 normalize_label 後驗證
        result = parse_vlm_output(
            '{"category": "meat_seafood", "item": "Tuna Can", '
            '"confidence": 0.7}')
        self.assertEqual(result["item"], "canned tuna")
        # top3 缺失時以主預測合成
        self.assertEqual(result["top3"][0]["item"], "canned tuna")

    def test_parse_unknown_and_top3_cleanup(self):
        result = parse_vlm_output(
            '{"category": "unknown", "item": "something", '
            '"confidence": 0.3, "top3": ['
            '{"category": "bad", "item": "x", "confidence": 0.2},'
            '{"category": "plant", "item": "apple", "confidence": 0.2},'
            '{"category": "plant", "item": "apple", "confidence": 0.2}]}')
        self.assertEqual(result["category"], "unknown")
        self.assertEqual(result["item"], "unknown")
        # 非法與重複 top3 條目被丟棄，主預測在第一筆
        self.assertEqual(result["top3"][0]["category"], "unknown")
        self.assertEqual(len(result["top3"]), 2)


class TestClassifyFromOcrText(unittest.TestCase):
    def test_item_name_hit_is_strong(self):
        result = classify_from_ocr_text("Smoked Sausage 500g")
        self.assertEqual(result["category"], "meat_seafood")
        self.assertEqual(result["item"], "sausage")
        self.assertEqual(result["source"], "ocr")
        self.assertTrue(result["strong"])
        self.assertIn("sausage", result["matched_terms"])

    def test_word_boundary_ham_not_in_shampoo(self):
        result = classify_from_ocr_text("Herbal Shampoo 300ml")
        self.assertEqual(result["category"], "non_food")
        self.assertEqual(result["item"], "shampoo")
        self.assertNotIn("ham", result["matched_terms"])

    def test_word_boundary_egg_not_in_eggplant(self):
        result = classify_from_ocr_text("fresh eggplant")
        self.assertEqual(result["category"], "plant")
        self.assertEqual(result["item"], "eggplant")

    def test_phrase_masking_orange_juice(self):
        # orange juice 只算 processed，不算 plant 的 orange
        result = classify_from_ocr_text("100% Orange Juice")
        self.assertEqual(result["category"], "processed")
        self.assertEqual(result["item"], "juice")
        self.assertNotIn("orange", result["matched_terms"])

    def test_no_hit_returns_none(self):
        self.assertIsNone(classify_from_ocr_text("hello world 123"))
        self.assertIsNone(classify_from_ocr_text(""))
        self.assertIsNone(classify_from_ocr_text(None))

    def test_ambiguous_tie_returns_none(self):
        # apple（plant 品名 2 分）與 shampoo（non_food 品名 2 分）同分
        self.assertIsNone(classify_from_ocr_text("apple shampoo"))


class TestFusePredictions(unittest.TestCase):
    def test_same_category_boosts_confidence(self):
        vlm = parse_vlm_output(
            '{"category": "meat_seafood", "item": "ham", '
            '"confidence": 0.7}')
        ocr = classify_from_ocr_text("sliced ham")
        fused = fuse_predictions(vlm, ocr)
        self.assertEqual(fused["category"], "meat_seafood")
        self.assertEqual(fused["item"], "ham")
        self.assertEqual(fused["source"], "vlm+ocr")
        self.assertGreater(fused["confidence"], 0.7)
        self.assertEqual(fused["score"], fused["confidence"])

    def test_ocr_strong_overrides_low_confidence_vlm(self):
        vlm = parse_vlm_output(
            '{"category": "non_food", "item": "medicine bottle", '
            '"confidence": 0.4}')
        ocr = classify_from_ocr_text("pork sausage bacon")
        fused = fuse_predictions(vlm, ocr)
        self.assertEqual(fused["category"], "meat_seafood")
        self.assertEqual(fused["source"], "ocr")
        self.assertEqual(fused["ocr_category"], "meat_seafood")

    def test_ocr_strong_overrides_unknown_vlm(self):
        vlm = parse_vlm_output(
            '{"category": "unknown", "item": "unknown", '
            '"confidence": 0.9}')
        ocr = classify_from_ocr_text("shampoo")
        fused = fuse_predictions(vlm, ocr)
        self.assertEqual(fused["category"], "non_food")
        self.assertEqual(fused["item"], "shampoo")

    def test_high_confidence_vlm_wins_keeps_ocr_category(self):
        vlm = parse_vlm_output(
            '{"category": "plant", "item": "apple", "confidence": 0.9}')
        ocr = classify_from_ocr_text("shampoo")
        fused = fuse_predictions(vlm, ocr)
        self.assertEqual(fused["category"], "plant")
        self.assertEqual(fused["item"], "apple")
        self.assertEqual(fused["source"], "vlm")
        self.assertEqual(fused["ocr_category"], "non_food")

    def test_none_cases(self):
        ocr = classify_from_ocr_text("bacon")
        fused = fuse_predictions(None, ocr)
        self.assertEqual(fused["category"], "meat_seafood")
        self.assertEqual(fused["source"], "ocr")

        vlm = parse_vlm_output(
            '{"category": "plant", "item": "banana", "confidence": 0.8}')
        fused = fuse_predictions(vlm, None)
        self.assertEqual(fused["category"], "plant")
        self.assertIsNone(fused["ocr_category"])

        fused = fuse_predictions(None, None)
        self.assertEqual(fused["category"], "unknown")
        self.assertEqual(fused["item"], "unknown")
        self.assertEqual(fused["score"], 0.0)


@unittest.skipIf(Image is None, "需要 Pillow")
class TestClassifyWholeImage(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (64, 48), "white")
        self._orig_run_vlm_raw = image_model.run_vlm_raw

    def tearDown(self):
        image_model.run_vlm_raw = self._orig_run_vlm_raw

    def test_success_with_mock_vlm(self):
        image_model.run_vlm_raw = lambda image, prompt, max_new_tokens=256: (
            '{"category": "seeds_nuts", "item": "almond", '
            '"confidence": 0.88, "top3": ['
            '{"category": "seeds_nuts", "item": "almond", '
            '"confidence": 0.88}]}')
        result = classify_whole_image(self.image)
        self.assertEqual(result["category"], "seeds_nuts")
        self.assertEqual(result["item"], "almond")
        self.assertEqual(result["label"], "almond")
        self.assertEqual(result["label_en"], "almond")
        self.assertEqual(result["label_zh"], "杏仁")
        self.assertAlmostEqual(result["score"], 0.88)
        self.assertEqual(result["source"], "vlm")
        self.assertIn("almond", result["raw"])

    def test_parse_failure_falls_back_to_ocr(self):
        image_model.run_vlm_raw = lambda image, prompt, max_new_tokens=256: \
            "I cannot tell."
        result = classify_whole_image(
            self.image, ocr_text="beef jerky original",
            use_ocr=True)
        self.assertEqual(result["category"], "meat_seafood")
        self.assertEqual(result["source"], "ocr")
        self.assertIn("error", result)

    def test_model_failure_falls_back_to_unknown(self):
        def boom(image, prompt, max_new_tokens=256):
            raise RuntimeError("VLM 不可用")
        image_model.run_vlm_raw = boom
        result = classify_whole_image(self.image)
        self.assertEqual(result["category"], "unknown")
        self.assertEqual(result["label"], "unknown")
        self.assertEqual(result["score"], 0.0)

    def test_use_ocr_false_does_not_use_ocr_fallback(self):
        # 消融 VLM-only：use_ocr=False 時模型失敗不偷用 OCR
        def boom(image, prompt, max_new_tokens=256):
            raise RuntimeError("VLM 不可用")
        image_model.run_vlm_raw = boom
        result = classify_whole_image(
            self.image, ocr_text="beef jerky", use_ocr=False)
        self.assertEqual(result["category"], "unknown")

    def test_type_error_for_non_image(self):
        with self.assertRaises(TypeError):
            classify_whole_image("not an image")

    def test_detections_from_classification(self):
        result = {
            "category": "plant", "item": "apple",
            "confidence": 0.9, "score": 0.9, "source": "vlm",
        }
        detections = detections_from_classification(result, (640, 480))
        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det["box"], [0, 0, 640, 480])
        self.assertEqual(det["label"], "apple")
        self.assertEqual(det["label_zh"], "蘋果")
        self.assertEqual(det["category"], "plant")
        self.assertEqual(det["detector_label"], "")

        unknown = {"category": "unknown", "item": "unknown",
                   "confidence": 0.0}
        self.assertEqual(
            detections_from_classification(unknown, (640, 480)), [])
        self.assertEqual(detections_from_classification(None, (640, 480)), [])


class TestSplitDetectorLabel(unittest.TestCase):
    def test_concatenated_medicine_vitamin(self):
        self.assertEqual(
            split_detector_label("medicine bottle vitamin bottle"),
            "medicine bottle")
        self.assertEqual(
            split_detector_label("vitamin bottle medicine bottle"),
            "vitamin bottle")

    def test_concatenated_other_labels(self):
        self.assertEqual(split_detector_label("ham sausage"), "ham")
        self.assertEqual(
            split_detector_label("beef jerky meat"), "beef jerky")
        self.assertEqual(
            split_detector_label("canned tuna seafood"), "canned tuna")

    def test_single_and_unknown_labels(self):
        self.assertEqual(split_detector_label("apple"), "apple")
        self.assertEqual(split_detector_label("blue lotion tube"), "lotion")
        self.assertEqual(split_detector_label(""), "unknown")
        self.assertEqual(split_detector_label(None), "unknown")


class TestGateVlmLabel(unittest.TestCase):
    def test_same_category_accepted(self):
        self.assertEqual(gate_vlm_label("ham", "sausage"), "sausage")
        self.assertEqual(gate_vlm_label("apple", "banana"), "banana")

    def test_cross_category_rejected(self):
        # 舊版 VLM 自由改標的主要錯誤型態
        self.assertEqual(gate_vlm_label("apple", "sausage"), "apple")
        self.assertEqual(gate_vlm_label("lotion", "apple"), "lotion")

    def test_medicine_bottle_requires_bottle_evidence(self):
        # detector 沒看到瓶子時，VLM 說藥瓶一律不接受
        self.assertEqual(
            gate_vlm_label("lotion", "medicine bottle"), "lotion")
        self.assertEqual(
            gate_vlm_label("apple", "medicine bottle"), "apple")
        self.assertEqual(
            gate_vlm_label("shampoo", "vitamin bottle"), "shampoo")
        # detector 看到 bottle / medicine 時可接受
        self.assertEqual(
            gate_vlm_label("bottle", "medicine bottle"),
            "medicine bottle")
        self.assertEqual(
            gate_vlm_label("medicine bottle vitamin bottle",
                           "vitamin bottle"),
            "vitamin bottle")

    def test_unknown_and_unlisted_vlm_dropped(self):
        self.assertEqual(gate_vlm_label("ham", "unknown"), "ham")
        self.assertEqual(gate_vlm_label("ham", "uncertain"), "ham")
        self.assertEqual(gate_vlm_label("ham", "other food"), "ham")
        self.assertEqual(gate_vlm_label("ham", "dragon fruit"), "ham")

    def test_generic_detector_can_be_refined(self):
        self.assertEqual(gate_vlm_label("snack", "sausage"), "sausage")
        self.assertEqual(gate_vlm_label("fruit", "apple"), "apple")
        self.assertEqual(gate_vlm_label("meat", "ham"), "ham")
        self.assertEqual(gate_vlm_label("bottle", "lotion"), "lotion")

    def test_unknown_detector_accepts_known_vlm(self):
        self.assertEqual(
            gate_vlm_label("unknown", "apple"), "apple")


class TestCoarseAndDefaults(unittest.TestCase):
    def test_coarse_mapping_complete(self):
        self.assertEqual(len(COARSE_LABELS), 5)
        for label in COARSE_LABELS:
            self.assertIn(label, COARSE_LABEL_CATEGORY)
            self.assertIn(COARSE_LABEL_CATEGORY[label], CATEGORIES)
            representative, zh = COARSE_LABEL_REPRESENTATIVE[label]
            self.assertTrue(representative)
            self.assertTrue(zh)
        self.assertEqual(
            set(COARSE_LABEL_CATEGORY.values()),
            {"plant", "meat_seafood", "seeds_nuts",
             "processed", "non_food"})

    def test_coarse_split(self):
        self.assertEqual(
            split_detector_label("processed food package"),
            "processed food package")
        self.assertEqual(
            split_detector_label(
                "fresh fruit and vegetables non-food product"),
            "fresh fruit and vegetables")

    def test_defaults(self):
        self.assertEqual(DETECTION_THRESHOLD, 0.35)
        self.assertEqual(MAX_DETECTIONS, 5)
        self.assertEqual(
            DETECTOR_IDS["base"], "IDEA-Research/grounding-dino-base")

    def test_items_by_category_consistent_with_label_map(self):
        self.assertEqual(set(ITEMS_BY_CATEGORY), set(CATEGORIES))
        for category, items in ITEMS_BY_CATEGORY.items():
            self.assertTrue(items)
            for item in items:
                self.assertEqual(category_of(item), category,
                                 f"{item} 分類與 {category} 不符")
        self.assertIn("ham", ITEMS_BY_CATEGORY["meat_seafood"])
        self.assertIn("sausage", ITEMS_BY_CATEGORY["meat_seafood"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
