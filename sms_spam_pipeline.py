from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


SPAM_SIGNAL_WORDS = {
    "free",
    "win",
    "won",
    "urgent",
    "call",
    "now",
    "offer",
    "prize",
    "claim",
    "cash",
    "reward",
}

MODEL_FILENAMES = {
    "Naive Bayes": "naive_bayes.joblib",
    "SVM (LinearSVC)": "svm_linearsvc.joblib",
}


class SMSPreprocessor:
    def __init__(self) -> None:
        self.stop_words = set(ENGLISH_STOP_WORDS) - SPAM_SIGNAL_WORDS

    def clean(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"http\S+|www\S+", " urltok ", text)
        text = re.sub(r"\b\d{7,}\b", " phonetok ", text)
        text = re.sub(r"[ps]\d{7,}\b", " phonetok ", text)
        text = re.sub(r"[$#]", " moneytok ", text)
        text = re.sub(r"\b\d+\b", " numtok ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [
            token
            for token in text.split()
            if len(token) > 1 and token not in self.stop_words
        ]
        return " ".join(tokens)

    def transform(self, series: pd.Series) -> pd.Series:
        return series.fillna("").map(self.clean)


def normalize_for_neural(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " urltok ", text)
    text = re.sub(r"\b\d{7,}\b", " phonetok ", text)
    text = re.sub(r"[ps]\d{7,}\b", " phonetok ", text)
    text = re.sub(r"[$#]", " moneytok ", text)
    text = re.sub(r"\b\d+\b", " numtok ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(token for token in text.split() if len(token) > 1)


def load_dataset(dataset_file: str | Path = "SMSSpamCollection") -> pd.DataFrame:
    df = pd.read_csv(
        dataset_file,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1",
    )
    df["label_num"] = (df["label"] == "spam").astype(int)
    return df


def build_classical_models(
    max_features: int = 15000,
    ngram_range: tuple[int, int] = (1, 2),
) -> dict[str, Pipeline]:
    vectorizer = {
        "max_features": max_features,
        "ngram_range": ngram_range,
        "sublinear_tf": True,
    }
    return {
        "Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer)),
                ("clf", MultinomialNB(alpha=0.1)),
            ]
        ),
        "SVM (LinearSVC)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, max_iter=4000, dual=False),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def choose_best_threshold(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray | pd.Series,
) -> tuple[float, float]:
    y_arr = np.asarray(y_true).astype(int)
    p_arr = np.asarray(probs).astype(float)
    candidates = np.unique(np.concatenate([p_arr, np.linspace(0.05, 0.95, 19)]))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        pred = (p_arr >= threshold).astype(int)
        score = f1_score(y_arr, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, float(best_f1)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    name: str,
    train_time: float = 0.0,
    inference_ms: float = 0.0,
) -> dict[str, Any]:
    y_arr = np.asarray(y_true).astype(int)
    pred_arr = np.asarray(y_pred).astype(int)
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_arr, pred_arr), 4),
        "Precision": round(precision_score(y_arr, pred_arr, zero_division=0), 4),
        "Recall": round(recall_score(y_arr, pred_arr, zero_division=0), 4),
        "F1-Score": round(f1_score(y_arr, pred_arr, zero_division=0), 4),
        "Train Time (s)": round(float(train_time), 3),
        "Inference (ms/msg)": round(float(inference_ms), 4),
        "_y_true": y_arr.tolist(),
        "_y_pred": pred_arr.tolist(),
    }


def _positive_probability(model: Any, texts: list[str]) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts))[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(texts), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    pred = np.asarray(model.predict(texts), dtype=float)
    return pred


def predict_with_local_model(
    model: Any,
    message: str,
    preprocessor: SMSPreprocessor | None = None,
) -> dict[str, Any]:
    proc = preprocessor or SMSPreprocessor()
    cleaned = proc.clean(message)
    prob = float(_positive_probability(model, [cleaned])[0])
    label = "spam" if prob >= 0.5 else "ham"
    confidence = prob if label == "spam" else 1.0 - prob
    return {
        "label": label,
        "probability_spam": prob,
        "confidence": float(confidence),
        "cleaned": cleaned,
    }


def save_model_artifacts(
    model_dir: str | Path,
    models: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(model_dir)
    path.mkdir(parents=True, exist_ok=True)
    stored_models: dict[str, str] = {}
    for name, model in models.items():
        filename = MODEL_FILENAMES.get(name, f"{slugify(name)}.joblib")
        joblib.dump(model, path / filename)
        stored_models[name] = filename
    meta = dict(metadata or {})
    meta["models"] = stored_models
    (path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model_artifacts(model_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(model_dir)
    meta_path = path / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model metadata: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    models = {
        name: joblib.load(path / filename)
        for name, filename in metadata.get("models", {}).items()
    }
    return models, metadata


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def gemini_api_key_available() -> bool:
    load_dotenv()
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def classify_with_gemini(
    message: str,
    model: str = "gemini-2.5-flash-lite",
    api_key: str | None = None,
) -> dict[str, Any]:
    load_dotenv()
    key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return {
            "label": None,
            "confidence": None,
            "status": "GEMINI_API_KEY is not set.",
        }
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=f"SMS: {message}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an expert SMS spam classifier. "
                    "Reply with only one word: spam or ham."
                ),
                temperature=0,
                max_output_tokens=5,
            ),
        )
        raw_label = str(response.text or "").strip().lower()
        label = "spam" if raw_label.startswith("spam") else "ham"
        return {
            "label": label,
            "confidence": None,
            "status": f"Classified with Gemini model {model}.",
            "raw": raw_label,
        }
    except Exception as exc:
        return {
            "label": None,
            "confidence": None,
            "status": f"Gemini API error: {exc}",
        }


def run_zero_shot_gemini_sample(
    X_test: pd.Series,
    y_test: pd.Series,
    sample_size: int = 200,
    model: str = "gemini-2.5-flash-lite",
) -> dict[str, Any] | None:
    if not gemini_api_key_available():
        return None
    n = min(sample_size, len(X_test))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), n, replace=False)
    X_sample = X_test.iloc[idx]
    y_sample = y_test.iloc[idx]
    preds: list[int] = []
    t0 = time.perf_counter()
    for message in X_sample:
        result = classify_with_gemini(message, model=model)
        label = result.get("label")
        if label not in {"spam", "ham"}:
            print(result.get("status", "Gemini classification failed; skipping Gemini metrics."))
            return None
        preds.append(1 if label == "spam" else 0)
    inference_ms = (time.perf_counter() - t0) / n * 1000
    return evaluate_predictions(
        y_sample,
        np.asarray(preds),
        f"Zero-Shot Gemini ({model})",
        train_time=0.0,
        inference_ms=inference_ms,
    )


@dataclass
class CnnLstmConfig:
    vocab_size: int = 10000
    max_seq_len: int = 80
    embed_dim: int = 64
    conv_channels: int = 64
    lstm_hidden: int = 64
    batch_size: int = 64
    epochs: int = 6
    learning_rate: float = 0.001
    random_state: int = 42


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def build_vocab(texts: pd.Series, max_vocab: int = 10000) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts.fillna("").map(normalize_for_neural):
        counter.update(text.split())
    vocab = {"<PAD>": 0, "<OOV>": 1}
    for token, _count in counter.most_common(max_vocab - 2):
        vocab[token] = len(vocab)
    return vocab


def encode_texts(
    texts: pd.Series | list[str],
    vocab: dict[str, int],
    max_seq_len: int,
) -> np.ndarray:
    rows: list[list[int]] = []
    series = pd.Series(texts)
    for text in series.fillna("").map(normalize_for_neural):
        ids = [vocab.get(token, 1) for token in text.split()[:max_seq_len]]
        ids += [0] * (max_seq_len - len(ids))
        rows.append(ids)
    return np.asarray(rows, dtype=np.int64)


def create_torch_cnn_lstm(vocab_size: int, config: CnnLstmConfig):
    import torch
    from torch import nn

    class TorchCnnLstm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, config.embed_dim, padding_idx=0)
            self.conv1 = nn.Conv1d(
                config.embed_dim,
                config.conv_channels,
                kernel_size=5,
                padding=2,
            )
            self.conv2 = nn.Conv1d(
                config.conv_channels,
                config.conv_channels,
                kernel_size=3,
                padding=1,
            )
            self.pool = nn.MaxPool1d(2)
            self.lstm = nn.LSTM(
                config.conv_channels,
                config.lstm_hidden,
                batch_first=True,
            )
            self.dropout = nn.Dropout(0.3)
            self.fc1 = nn.Linear(config.lstm_hidden, 32)
            self.fc2 = nn.Linear(32, 1)
            self.relu = nn.ReLU()

        def forward(self, x):
            embedded = self.embedding(x).transpose(1, 2)
            features = self.pool(self.relu(self.conv2(self.relu(self.conv1(embedded)))))
            sequence = features.transpose(1, 2)
            output, _state = self.lstm(sequence)
            last = output[:, -1, :]
            hidden = self.dropout(self.relu(self.fc1(last)))
            return self.fc2(hidden).squeeze(1)

    return TorchCnnLstm()


def train_torch_cnn_lstm(
    X_train: pd.Series,
    y_train: pd.Series,
    X_val: pd.Series,
    y_val: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
    config: CnnLstmConfig | None = None,
) -> tuple[Any, dict[str, int], float, dict[str, Any]]:
    if not torch_available():
        raise RuntimeError("PyTorch is not installed.")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    cfg = config or CnnLstmConfig()
    torch.manual_seed(cfg.random_state)
    np.random.seed(cfg.random_state)

    vocab = build_vocab(X_train, cfg.vocab_size)
    X_train_enc = encode_texts(X_train, vocab, cfg.max_seq_len)
    X_val_enc = encode_texts(X_val, vocab, cfg.max_seq_len)
    X_test_enc = encode_texts(X_test, vocab, cfg.max_seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_torch_cnn_lstm(len(vocab), cfg).to(device)

    y_train_arr = np.asarray(y_train, dtype=np.float32)
    pos = max(float(y_train_arr.sum()), 1.0)
    neg = max(float(len(y_train_arr) - y_train_arr.sum()), 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    dataset = TensorDataset(
        torch.tensor(X_train_enc, dtype=torch.long),
        torch.tensor(y_train_arr, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    t0 = time.perf_counter()
    for _epoch in range(cfg.epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    train_time = time.perf_counter() - t0

    val_probs = predict_torch_cnn_lstm_proba(model, X_val_enc, device=device)
    threshold, _val_f1 = choose_best_threshold(np.asarray(y_val), val_probs)

    t0 = time.perf_counter()
    test_probs = predict_torch_cnn_lstm_proba(model, X_test_enc, device=device)
    inference_ms = (time.perf_counter() - t0) / len(X_test_enc) * 1000
    test_pred = (test_probs >= threshold).astype(int)
    result = evaluate_predictions(
        y_test,
        test_pred,
        "CNN-LSTM",
        train_time=train_time,
        inference_ms=inference_ms,
    )
    result["Threshold"] = round(threshold, 4)
    return model, vocab, threshold, result


def predict_torch_cnn_lstm_proba(model: Any, encoded: np.ndarray, device: Any = None) -> np.ndarray:
    import torch

    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(encoded, dtype=torch.long, device=device)
        logits = model(tensor)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
    return probs


def save_torch_cnn_lstm_artifact(
    model_dir: str | Path,
    model: Any,
    vocab: dict[str, int],
    threshold: float,
    config: CnnLstmConfig,
) -> None:
    import torch

    path = Path(model_dir)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "vocab": vocab,
            "threshold": threshold,
            "config": config.__dict__,
        },
        path / "cnn_lstm_torch.pt",
    )


def load_torch_cnn_lstm_artifact(model_dir: str | Path) -> tuple[Any, dict[str, int], float, CnnLstmConfig]:
    import torch

    artifact = torch.load(Path(model_dir) / "cnn_lstm_torch.pt", map_location="cpu")
    config = CnnLstmConfig(**artifact["config"])
    vocab = artifact["vocab"]
    model = create_torch_cnn_lstm(len(vocab), config)
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    return model, vocab, float(artifact["threshold"]), config


def predict_with_cnn_lstm_artifact(model_dir: str | Path, message: str) -> dict[str, Any]:
    model, vocab, threshold, config = load_torch_cnn_lstm_artifact(model_dir)
    encoded = encode_texts([message], vocab, config.max_seq_len)
    prob = float(predict_torch_cnn_lstm_proba(model, encoded)[0])
    label = "spam" if prob >= threshold else "ham"
    confidence = prob if label == "spam" else 1.0 - prob
    return {
        "label": label,
        "probability_spam": prob,
        "confidence": confidence,
        "threshold": threshold,
    }


def public_results_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    cols = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Train Time (s)",
        "Inference (ms/msg)",
    ]
    return pd.DataFrame(results)[cols].sort_values("F1-Score", ascending=False)
