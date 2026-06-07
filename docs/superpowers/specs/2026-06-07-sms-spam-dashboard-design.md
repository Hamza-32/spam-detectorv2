# SMS Spam Detection Fixes and Dashboard Design

Date: 2026-06-07

## Goal

Fix the missing zero-shot GPT result, improve the CNN-LSTM result so it is usable for submission, and add a local Streamlit dashboard for live SMS prediction and model-result viewing.

## Current State

The notebook already contains four required model families:

- Multinomial Naive Bayes
- SVM with LinearSVC
- CNN-LSTM
- Zero-shot GPT through the OpenAI API

The generated `output/results_summary.csv` currently includes Naive Bayes, SVM, and CNN-LSTM only. The GPT row is absent because the API key was not available when the notebook ran. CNN-LSTM is present but produced an F1-score of `0.0`, which means it failed to identify spam in the saved run.

## Chosen Approach

Keep `SMS_Spam_Detection_Showdown.ipynb` as the training/reporting notebook and add a small Streamlit app as the dashboard. This keeps the academic workflow clear while adding a usable frontend.

## Model Fix Design

### GPT

- Read `OPENAI_API_KEY` from the environment.
- Also support a local `.env` file through `python-dotenv`.
- Never hard-code the API key in notebook or app code.
- Add `.env.example` with the expected variable name.
- Keep GPT optional: if no key is available, show a clear skipped status instead of failing.
- When the key is present, run zero-shot GPT on the configured sample and append its metrics to `output/results_summary.csv`.

### CNN-LSTM

- Investigate the zero-F1 behavior before changing model code.
- Use class weighting during training to address the spam/ham imbalance.
- Use neural-friendly text input for tokenization, avoiding overly aggressive stemming if that hurts sequence learning.
- Select a decision threshold from validation predictions instead of relying only on a fixed `0.5` threshold.
- Save the trained CNN-LSTM model, tokenizer, and threshold so the dashboard can reuse them.

## Dashboard Design

Build `app.py` with Streamlit.

The dashboard will include:

- SMS input text area.
- Model selector with: Best available, Naive Bayes, SVM, CNN-LSTM, and Zero-Shot GPT.
- Prediction result showing spam or ham.
- Confidence or probability when the selected model can provide it.
- Clear status message when GPT key or CNN-LSTM artifact is missing.
- Results table loaded from `output/results_summary.csv`.
- Saved chart previews from `output/` when the image files exist.

The visual direction follows `dashboard_mockup.html`: compact, work-focused, and results-first.

## Artifacts

The implementation should save reusable files under `output/models/`, such as:

- Naive Bayes pipeline
- SVM pipeline
- CNN-LSTM model
- CNN-LSTM tokenizer
- CNN-LSTM threshold/config

The dashboard should read these artifacts instead of retraining on every page load.

## Error Handling

- Missing `.env` or `OPENAI_API_KEY`: GPT remains disabled with a clear message.
- Missing local model artifacts: the dashboard explains that the notebook/training script must be run first.
- API error during GPT classification: show a readable error and do not crash the app.
- Missing output CSV or charts: show an empty-state message.

## Verification

Implementation is done when:

- Naive Bayes and SVM artifacts load and predict a sample SMS.
- CNN-LSTM no longer reports F1-score `0.0` in a fresh run.
- GPT produces a row in `results_summary.csv` when `OPENAI_API_KEY` is configured.
- GPT is clearly skipped, not crashed, when no key is configured.
- Streamlit app starts locally and accepts user SMS input.
- Dashboard shows saved results and charts.

## Out of Scope

- Deploying the dashboard online.
- Storing or exposing the OpenAI API key in the repository.
- Replacing the notebook entirely with a web app.
- Building a full backend API server.
