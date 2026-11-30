"""
LinguaLens Automated Test Suite (zero external download required).
Run with:
    python tests/test_lingualens.py
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lingualens.affect_emotion import compute_affect_profile
from lingualens.aspect_engine import analyze_aspects
from lingualens.comparator import compare_texts
from lingualens.discourse import analyze_discourse
from lingualens.ingest import extract_document_text, split_reviews
from lingualens.language_id import detect_language
from lingualens.pipeline import LinguaLensEngine
from lingualens.report_export import build_single_html_report
from lingualens.stance_engine import analyze_stance


class TestLinguaLens(unittest.TestCase):
    def setUp(self):
        self.engine = LinguaLensEngine(model=None, enable_transformers=False)

    def test_language_and_codemix_detection(self):
        self.assertEqual(detect_language("The camera is excellent")["code"], "en")
        self.assertEqual(detect_language("यह फोन बहुत अच्छा है")["code"], "hi")
        self.assertEqual(detect_language("ఈ ఫోన్ చాలా బాగుంది")["code"], "te")
        self.assertEqual(detect_language("இந்த போன் மிகவும் நன்றாக உள்ளது")["code"], "ta")
        self.assertEqual(detect_language("ಈ ಫೋನ್ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ")["code"], "kn")
        self.assertEqual(detect_language("12345 !!!")["code"], "unknown")

        hinglish = detect_language("Is phone ka camera bahut mast hai lekin battery bekar hai")
        self.assertEqual(hinglish["code"], "hi-en")
        self.assertTrue(hinglish["is_code_mixed"])

        tenglish = detect_language("Ee phone camera chala bagundi kani battery waste")
        self.assertEqual(tenglish["code"], "te-en")
        self.assertTrue(tenglish["is_code_mixed"])

    def test_multilingual_absa(self):
        en = analyze_aspects("The camera is sharp, but the battery drains fast.", "en")
        by_asp = {a["aspect"]: a["sentiment"] for a in en["aspects"]}
        self.assertEqual(by_asp.get("camera"), "Positive")
        self.assertEqual(by_asp.get("battery"), "Negative")

        te = analyze_aspects("ఈ ఫోన్ కెమెరా చాలా బాగుంది కానీ బ్యాటరీ త్వరగా అయిపోతుంది.", "te")
        te_map = {a["aspect"]: a["sentiment"] for a in te["aspects"]}
        self.assertEqual(te_map.get("కెమెరా"), "Positive")
        self.assertEqual(te_map.get("బ్యాటరీ"), "Negative")

        kn = analyze_aspects("ಈ ಫೋನ್ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಆದರೆ ಬ್ಯಾಟರಿ ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ.", "kn")
        kn_map = {a["aspect"]: a["sentiment"] for a in kn["aspects"]}
        self.assertEqual(kn_map.get("ಕ್ಯಾಮೆರಾ"), "Positive")
        self.assertEqual(kn_map.get("ಬ್ಯಾಟರಿ"), "Negative")

        hi = analyze_aspects("इस फोन का कैमरा अच्छा है लेकिन बैटरी खराब है।", "hi")
        hi_map = {a["aspect"]: a["sentiment"] for a in hi["aspects"]}
        self.assertEqual(hi_map.get("कैमरा"), "Positive")
        self.assertEqual(hi_map.get("बैटरी"), "Negative")

        ta = analyze_aspects("இந்த போன் கேமரா அருமையானது ஆனால் விலை அதிகம்.", "ta")
        ta_map = {a["aspect"]: a["sentiment"] for a in ta["aspects"]}
        self.assertEqual(ta_map.get("கேமரா"), "Positive")

        hinglish = analyze_aspects("Is phone ka camera bahut mast hai lekin battery bekar hai", "hi-en")
        hg_map = {a["aspect"]: a["sentiment"] for a in hinglish["aspects"]}
        self.assertEqual(hg_map.get("camera"), "Positive")
        self.assertEqual(hg_map.get("battery"), "Negative")

        negated = analyze_aspects("The camera is not good and battery is not bad.", "en")
        neg_map = {a["aspect"]: a["sentiment"] for a in negated["aspects"]}
        self.assertEqual(neg_map.get("camera"), "Negative")
        self.assertEqual(neg_map.get("battery"), "Positive")

    def test_multi_target_stance(self):
        text = "The camera is amazing, but the battery is terrible."
        aspects = analyze_aspects(text, "en")["aspects"]
        st = analyze_stance(text, targets="camera, battery", aspects=aspects, overall_sentiment="Mixed", overall_conf=0.8)
        per = {t["target"]: t["label"] for t in st["targets"]}
        self.assertEqual(per["camera"], "Support")
        self.assertEqual(per["battery"], "Against")
        self.assertEqual(st["label"], "Mixed / Conditional")

    def test_affect_and_emotions(self):
        aff = compute_affect_profile("Amazing camera, love it!", "Positive", 0.9, [{"sentiment": "Positive", "confidence": 0.9}])
        self.assertGreater(aff["valence"], 0.65)
        self.assertAlmostEqual(sum(aff["emotions"].values()), 1.0, places=2)
        self.assertIn("dominance", aff)

    def test_discourse_sarcasm_and_recommendations(self):
        text = '"Great" battery that died in 1 hour! Love how the screen freezes.'
        aspects = analyze_aspects(text, "en")["aspects"]
        disc = analyze_discourse(text, aspects)
        self.assertTrue(disc["sarcasm_flag"])
        self.assertGreater(disc["sarcasm_risk"], 0.35)
        self.assertTrue(len(disc["recommendations"]) >= 1)

    def test_end_to_end_presets(self):
        samples = [
            ("The camera is sharp, but the battery drains fast.", "phone, camera, battery"),
            ("Is phone ka camera bahut mast hai lekin battery backup bekar hai.", "camera, battery"),
            ("Ee phone camera chala bagundi kani battery waste.", "camera, battery"),
            ("इस फोन का कैमरा शानदार है लेकिन बैटरी जल्दी खत्म हो जाती है।", "कैमरा, बैटरी"),
            ("ఈ ఫోన్ కెమెరా చాలా బాగుంది కానీ బ్యాటరీ త్వరగా అయిపోతుంది.", "కెమెరా, బ్యాటరీ"),
            ("ಈ ಫೋನ್ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಆದರೆ ಬ್ಯಾಟರಿ ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ.", "ಕ್ಯಾಮೆರಾ, ಬ್ಯಾಟರಿ"),
        ]
        for txt, tgts in samples:
            out = self.engine.analyze(txt, targets=tgts)
            self.assertIn("overall_sentiment", out)
            self.assertTrue(len(out["aspects"]) >= 1)
            self.assertTrue(len(out["stance"]["targets"]) >= 1)

    def test_comparator_and_html_export(self):
        cmp_res = compare_texts(
            "Camera is brilliant and display is bright.",
            "Camera is blurry and battery is dead.",
            label_a="Alpha",
            label_b="Beta",
            targets="camera",
            engine=self.engine,
        )
        self.assertEqual(cmp_res["overall_advantage"], "Alpha")
        html_doc = build_single_html_report(cmp_res["result_a"])
        self.assertIn("LinguaLens Intelligence Dossier", html_doc)

    def test_ingest_and_splitter(self):
        class FakeTXT:
            name = "reviews.txt"
            def getvalue(self):
                return b"Review 1\nCamera is great.\nReview 2\nBattery is bad."

        extracted = extract_document_text(FakeTXT())
        reviews = split_reviews(extracted)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[0]["review_id"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
