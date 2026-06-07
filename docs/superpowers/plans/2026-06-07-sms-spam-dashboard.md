# SMS Spam Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible training/prediction pipeline, fix CNN-LSTM/GPT result handling, and add a Streamlit dashboard for live SMS spam detection.

**Architecture:** Create a focused `sms_spam_pipeline.py` module that owns data loading, preprocessing, model training, artifact persistence, and prediction helpers. Keep `train_models.py` as the command-line training/report generator, and `app.py` as the Streamlit frontend that consumes saved artifacts.

**Tech Stack:** Python, pandas, scikit-learn, TensorFlow/Keras when available, OpenAI SDK, python-dotenv, Streamlit, unittest.

---

### Task 1: Project Config and Environment Files

**Files:**
- Create: `.env.example`
- Create: `requirements.txt`

- [ ] **Step 1: Add `.env.example`**

Create `.env.example` with:

```text
OPENAI_API_KEY=
```

- [ ] **Step 2: Add `requirements.txt`**

Create `requirements.txt` with:

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
nltk
openai
python-dotenv
streamlit
joblib
tensorflow
```

### Task 2: Core Pipeline Tests

**Files:**
- Create: `tests/test_sms_spam_pipeline.py`
- Create: `sms_spam_pipeline.py`

- [ ] **Step 1: Write failing tests**

Create tests for:

```python
from pathlib import Path

import numpy as np
import pandas as pd

from sms_spam_pipeline import (
    SMSPreprocessor,
    build_classical_models,
    choose_best_threshold,
    predict_with_local_model,
)


def test_preprocessor_keeps_spam_signal_words():
    cleaned = SMSPreprocessor().clean("URGENT! Win a FREE prize, call now.")
    assert "urgent" in cleaned
    assert "free" in cleaned
    assert "call" in cleaned


def test_choose_best_threshold_finds_non_default_cutoff():
    y_true = np.array([0, 0, 1, 1])
    probs = np.array([0.05, 0.20, 0.35, 0.40])
    threshold, score = choose_best_threshold(y_true, probs)
    assert 0.20 < threshold <= 0.40
    assert score == 1.0


def test_classical_models_can_predict_spam_and_ham():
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
    prediction = predict_with_local_model(nb, "free cash prize call now")
    assert prediction["label"] == "spam"
    assert 0.0 <= prediction["confidence"] <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: FAIL because `sms_spam_pipeline.py` or functions do not exist yet.

- [ ] **Step 3: Implement `sms_spam_pipeline.py`**

Implement the module with:

- `SMSPreprocessor`
- `load_dataset`
- `build_classical_models`
- `choose_best_threshold`
- `evaluate_predictions`
- `predict_with_local_model`
- GPT helpers that read `OPENAI_API_KEY`
- optional TensorFlow CNN-LSTM helpers
- artifact save/load helpers

- [ ] **Step 4: Run tests to verify they pass**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: PASS.

### Task 3: Training Script

**Files:**
- Create: `train_models.py`
- Modify: `tests/test_sms_spam_pipeline.py`

- [ ] **Step 1: Add training smoke test**

Add a test that trains local classical models on a tiny fixture, saves them, reloads them, and predicts one spam SMS.

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: FAIL because artifact persistence is incomplete.

- [ ] **Step 3: Implement `train_models.py`**

The script should:

- Load `SMSSpamCollection`.
- Train Naive Bayes and SVM.
- Train CNN-LSTM if TensorFlow is available.
- Use class weights and validation-threshold selection for CNN-LSTM.
- Run GPT if `OPENAI_API_KEY` is available.
- Save reusable artifacts under `output/models/`.
- Save `output/results_summary.csv`.

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: PASS.

### Task 4: Streamlit Dashboard

**Files:**
- Create: `app.py`
- Modify: `tests/test_sms_spam_pipeline.py`

- [ ] **Step 1: Add dashboard import test**

Add a test that imports `app.py` without launching Streamlit and confirms dashboard helper functions are present.

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: FAIL because `app.py` does not exist yet.

- [ ] **Step 3: Implement `app.py`**

The dashboard should:

- Load saved model artifacts.
- Accept SMS input.
- Let user select Best available, Naive Bayes, SVM, CNN-LSTM, or Zero-Shot GPT.
- Show spam/ham prediction and confidence/status.
- Show `output/results_summary.csv`.
- Show saved chart images from `output/`.

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: PASS.

### Task 5: Notebook Integration

**Files:**
- Modify: `SMS_Spam_Detection_Showdown.ipynb`

- [ ] **Step 1: Update dependency install cell**

Include `python-dotenv`, `streamlit`, and `joblib`.

- [ ] **Step 2: Update GPT cells**

Make GPT load `.env`, read `OPENAI_API_KEY`, and report skipped status clearly.

- [ ] **Step 3: Update CNN-LSTM cells**

Use class weights and validation-threshold selection so CNN-LSTM does not rely only on a fixed `0.5` threshold.

- [ ] **Step 4: Add dashboard note cell**

Show:

```powershell
streamlit run app.py
```

### Task 6: Verification

**Files:**
- Generated: `output/results_summary.csv`
- Generated: `output/models/*`

- [ ] **Step 1: Run tests**

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Expected: PASS.

- [ ] **Step 2: Run training script**

Run:

```powershell
python train_models.py --skip-gpt
```

Expected: Naive Bayes, SVM, and CNN-LSTM rows are saved. CNN-LSTM F1-score is not `0.0`.

- [ ] **Step 3: Run dashboard syntax/import check**

Run:

```powershell
python -m py_compile sms_spam_pipeline.py train_models.py app.py
```

Expected: no output and exit code 0.

- [ ] **Step 4: Start Streamlit**

Run:

```powershell
streamlit run app.py
```

Expected: dashboard starts locally and prints a localhost URL.
