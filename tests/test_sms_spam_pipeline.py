import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from sms_spam_pipeline import (
    SMSPreprocessor,
    build_classical_models,
    choose_best_threshold,
    load_model_artifacts,
    predict_with_local_model,
    run_zero_shot_gemini_sample,
    save_model_artifacts,
)


class SmsSpamPipelineTests(unittest.TestCase):
    def test_preprocessor_keeps_spam_signal_words(self):
        cleaned = SMSPreprocessor().clean("URGENT! Win a FREE prize, call now.")

        self.assertIn("urgent", cleaned)
        self.assertIn("free", cleaned)
        self.assertIn("call", cleaned)

    def test_choose_best_threshold_finds_non_default_cutoff(self):
        y_true = np.array([0, 0, 1, 1])
        probs = np.array([0.05, 0.20, 0.35, 0.40])

        threshold, score = choose_best_threshold(y_true, probs)

        self.assertGreater(threshold, 0.20)
        self.assertLessEqual(threshold, 0.40)
        self.assertEqual(score, 1.0)

    def test_classical_models_can_predict_spam_and_ham(self):
        X = pd.Series([
            "free prize call now",
            "urgent claim reward",
            "hello are we meeting today",
            "please call mom later",
            "win cash now",
            "see you at class",
        ])
        y = pd.Series([1, 1, 0, 0, 1, 0])
        models = build_classical_models(max_features=1000)
        nb = models["Naive Bayes"].fit(X, y)

        spam_prediction = predict_with_local_model(nb, "free cash prize call now")
        ham_prediction = predict_with_local_model(nb, "see you at class today")

        self.assertEqual(spam_prediction["label"], "spam")
        self.assertEqual(ham_prediction["label"], "ham")
        self.assertGreaterEqual(spam_prediction["confidence"], 0.0)
        self.assertLessEqual(spam_prediction["confidence"], 1.0)

    def test_artifacts_save_load_and_predict(self):
        X = pd.Series([
            "free prize call now",
            "urgent claim reward",
            "hello are we meeting today",
            "please call mom later",
            "win cash now",
            "see you at class",
        ])
        y = pd.Series([1, 1, 0, 0, 1, 0])
        models = build_classical_models(max_features=1000)
        trained = {"Naive Bayes": models["Naive Bayes"].fit(X, y)}

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            save_model_artifacts(model_dir, trained, metadata={"best_model": "Naive Bayes"})
            loaded_models, metadata = load_model_artifacts(model_dir)

        prediction = predict_with_local_model(
            loaded_models["Naive Bayes"], "urgent free prize call now"
        )
        self.assertEqual(metadata["best_model"], "Naive Bayes")
        self.assertEqual(prediction["label"], "spam")

    def test_dashboard_module_exposes_prediction_helpers(self):
        app = importlib.import_module("app")

        self.assertTrue(callable(app.select_model_name))
        self.assertTrue(callable(app.format_prediction_label))
        self.assertEqual(app.OUT_DIR.name, "results_updated")

    def test_gemini_sample_skips_when_api_classification_fails(self):
        X = pd.Series(["free prize call now", "see you later"])
        y = pd.Series([1, 0])

        with patch("sms_spam_pipeline.gemini_api_key_available", return_value=True):
            with patch("builtins.print"):
                with patch(
                    "sms_spam_pipeline.classify_with_gemini",
                    return_value={"label": None, "status": "Gemini API error"},
                ):
                    result = run_zero_shot_gemini_sample(X, y, sample_size=2)

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
