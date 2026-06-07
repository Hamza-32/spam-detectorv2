# SMS Spam Detection Showdown Handbook

## 1. Project Overview

This project compares four approaches for SMS spam detection on the UCI SMS Spam Collection dataset:

- Multinomial Naive Bayes
- Support Vector Machine using `LinearSVC`
- CNN-LSTM deep learning model
- Zero-shot Gemini LLM classification using `gemini-2.5-flash-lite`

The goal is to compare traditional machine learning, deep learning, and zero-shot LLM behavior using the same spam/ham dataset. The primary metric is F1-score because the dataset is imbalanced: most messages are ham and fewer are spam.

## 2. Dataset

The file `SMSSpamCollection` contains one SMS per line:

```text
label<TAB>message
```

Labels are:

- `ham`: legitimate SMS
- `spam`: unwanted/promotional/scam SMS

The notebook and training script convert labels to numbers:

```python
ham  -> 0
spam -> 1
```

## 3. Main Files

| File | Purpose |
|---|---|
| `SMS_Spam_Detection_Showdown.ipynb` | Main notebook for explanation, training flow, visualizations, and conclusion |
| `sms_spam_pipeline.py` | Reusable preprocessing, model training, prediction, Gemini, and artifact helper functions |
| `train_models.py` | Command-line script that regenerates model artifacts and result charts |
| `app.py` | Streamlit dashboard for live SMS input and result viewing |
| `tests/test_sms_spam_pipeline.py` | Regression tests for preprocessing, threshold tuning, artifacts, dashboard helpers, and Gemini failure handling |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template showing the required Gemini key variable |
| `results_updated/` | Updated generated results, charts, and model artifacts |

## 4. Environment Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never commit `.env` to Git. It contains a private API key.

## 5. Preprocessing

The classical ML models use `SMSPreprocessor` from `sms_spam_pipeline.py`.

It:

- Lowercases text
- Replaces URLs with `urltok`
- Replaces long phone-like numbers with `phonetok`
- Replaces money symbols with `moneytok`
- Replaces standalone numbers with `numtok`
- Removes non-letter characters
- Removes common English stop words
- Keeps spam-signal words such as `free`, `win`, `urgent`, `call`, `now`, and `prize`

The CNN-LSTM uses a less aggressive neural text normalization so sequence information is not destroyed by stemming.

## 6. Models

### Naive Bayes

Naive Bayes uses TF-IDF features with uni-grams and bi-grams, then trains `MultinomialNB(alpha=0.1)`.

Strengths:

- Very fast
- Interpretable
- Strong baseline for text classification

Weakness:

- Does not understand word order deeply

### SVM

The SVM model uses TF-IDF features and `LinearSVC`, wrapped with `CalibratedClassifierCV` so probabilities can be shown in the dashboard.

Strengths:

- Strong sparse-text performance
- Fast inference
- Best F1-score in the updated results

Weakness:

- Less interpretable than Naive Bayes

### CNN-LSTM

The CNN-LSTM model is implemented in PyTorch for the command-line training path because this local Python environment has PyTorch available.

Architecture:

- Embedding layer
- Two Conv1D layers
- MaxPool1D
- LSTM
- Dense layers
- Sigmoid probability output

The training code uses:

- Class weighting to handle imbalance
- A validation split
- Threshold tuning based on validation F1-score

This fixed the earlier `0.0` F1-score issue.

### Zero-Shot Gemini

The Gemini model uses the Google Gemini API through the official `google-genai` SDK.

Default model:

```python
gemini-2.5-flash-lite
```

Default sample size:

```python
5
```

The sample is intentionally small for free-tier-friendly testing. Each message is sent as a separate zero-shot classification request. The prompt asks Gemini to reply with only `spam` or `ham`.

## 7. Updated Results

Generated file:

```text
results_updated/results_summary.csv
```

Current results:

| Model | Accuracy | Precision | Recall | F1-Score | Inference |
|---|---:|---:|---:|---:|---:|
| SVM (LinearSVC) | 0.9857 | 0.9404 | 0.9530 | 0.9467 | 0.0114 ms/msg |
| Naive Bayes | 0.9839 | 0.9712 | 0.9060 | 0.9375 | 0.0086 ms/msg |
| CNN-LSTM | 0.9668 | 0.8636 | 0.8926 | 0.8779 | 0.0622 ms/msg |
| Zero-Shot Gemini | 0.8000 | 0.5000 | 1.0000 | 0.6667 | 1686.6293 ms/msg |

Important note: Gemini was evaluated on only 5 messages, so its metrics are not directly as stable as the local model metrics. It is included as a zero-shot LLM demonstration.

## 8. Generated Artifacts

The `results_updated/` folder contains:

```text
01_class_distribution.png
03_confusion_matrices.png
04_performance_heatmap.png
05_comparison_dashboard.png
results_summary.csv
models/
```

The `models/` folder contains:

```text
naive_bayes.joblib
svm_linearsvc.joblib
cnn_lstm_torch.pt
metadata.json
```

These are loaded by the Streamlit dashboard.

## 9. Regenerating Results

Run this from the project folder:

```powershell
python train_models.py --epochs 10 --out-dir results_updated
```

Skip Gemini if you do not want to use API quota:

```powershell
python train_models.py --epochs 10 --out-dir results_updated --skip-gemini
```

Use fewer CNN-LSTM epochs for a faster test:

```powershell
python train_models.py --epochs 4 --out-dir results_updated --skip-gemini
```

## 10. Running the Frontend

Run:

```powershell
streamlit run app.py
```

The dashboard shows:

- SMS input text box
- Model selector
- Spam/ham prediction
- Confidence or probability when available
- Results table from `results_updated/results_summary.csv`
- Saved chart previews from `results_updated/`

## 11. Dashboard Model Choices

Dashboard options:

- Best available
- Naive Bayes
- SVM
- CNN-LSTM
- Zero-Shot Gemini

`Best available` uses the best model listed in `results_updated/models/metadata.json`. In the current run, the best model is SVM by F1-score.

## 12. Notebook Notes

If VS Code/Jupyter still shows old GPT/OpenAI text:

1. Save any changes you need.
2. Reload the notebook from disk.
3. Restart the kernel.
4. Run the install/import/config cells again.

The corrected notebook uses:

```python
'llm_sample': 5,
'gemini_model': 'gemini-2.5-flash-lite',
'out_dir': 'results_updated',
```

## 13. Testing

Run:

```powershell
python -m unittest tests.test_sms_spam_pipeline -v
```

Run syntax checks:

```powershell
python -m py_compile sms_spam_pipeline.py train_models.py app.py
```

## 14. Git Upload Guide

The project is prepared so `.env` is ignored and should not be uploaded.

If you already have a GitHub repository URL:

```powershell
git init
git add .
git commit -m "Add SMS spam detection showdown project"
git branch -M main
git remote add origin YOUR_GITHUB_REPO_URL
git push -u origin main
```

Before pushing, verify:

```powershell
git status --short
git remote -v
```

Do not commit:

- `.env`
- `__pycache__/`
- local logs
- temporary notebook checkpoints

## 15. Recommended Submission Summary

This project implements a full SMS spam detection comparison using classical ML, deep learning, and zero-shot LLM inference. SVM achieved the best updated F1-score, Naive Bayes was the fastest strong baseline, CNN-LSTM produced a valid deep-learning comparison after class weighting and threshold tuning, and Gemini Flash-Lite demonstrated zero-shot classification on a small free-tier-friendly sample.
