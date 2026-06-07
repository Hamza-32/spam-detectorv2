from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from sms_spam_pipeline import (
    CnnLstmConfig,
    SMSPreprocessor,
    build_classical_models,
    evaluate_predictions,
    load_dataset,
    gemini_api_key_available,
    public_results_frame,
    run_zero_shot_gemini_sample,
    save_model_artifacts,
    save_torch_cnn_lstm_artifact,
    torch_available,
    train_torch_cnn_lstm,
)


OUT_DIR = Path("results_updated")
MODEL_DIR = OUT_DIR / "models"


def set_output_dir(out_dir: str | Path) -> None:
    global OUT_DIR, MODEL_DIR
    OUT_DIR = Path(out_dir)
    MODEL_DIR = OUT_DIR / "models"


def train_classical_models(X_train, X_test, y_train, y_test):
    models = build_classical_models()
    trained = {}
    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        import time

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = model.predict(X_test)
        inference_ms = (time.perf_counter() - t0) / len(X_test) * 1000

        trained[name] = model
        result = evaluate_predictions(y_test, pred, name, train_time, inference_ms)
        results.append(result)
        print(
            f"  F1={result['F1-Score']:.4f} "
            f"Precision={result['Precision']:.4f} Recall={result['Recall']:.4f}"
        )
    return trained, results


def train_deep_model(raw_train, raw_test, y_train, y_test, epochs: int):
    if not torch_available():
        print("PyTorch not available; skipping CNN-LSTM.")
        return None, None, None, None

    X_deep_train, X_val, y_deep_train, y_val = train_test_split(
        raw_train,
        y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train,
    )
    config = CnnLstmConfig(epochs=epochs)
    print(f"Training CNN-LSTM with PyTorch for {epochs} epochs...")
    model, vocab, threshold, result = train_torch_cnn_lstm(
        X_deep_train,
        y_deep_train,
        X_val,
        y_val,
        raw_test,
        y_test,
        config=config,
    )
    print(
        f"  F1={result['F1-Score']:.4f} "
        f"Precision={result['Precision']:.4f} Recall={result['Recall']:.4f} "
        f"Threshold={threshold:.4f}"
    )
    return model, vocab, threshold, result


def save_distribution_chart(df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    counts = df["label"].value_counts().reindex(["ham", "spam"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(["Ham", "Spam"], counts.values, color=["#1f5eff", "#c73535"])
    axes[0].set_title("Class Distribution", fontweight="bold")
    for idx, value in enumerate(counts.values):
        axes[0].text(idx, value + 35, str(value), ha="center", fontweight="bold")
    for label, color in [("ham", "#1f5eff"), ("spam", "#c73535")]:
        axes[1].hist(
            df.loc[df["label"] == label, "message"].str.len(),
            bins=40,
            alpha=0.65,
            label=label,
            color=color,
        )
    axes[1].set_title("Message Length Distribution", fontweight="bold")
    axes[1].set_xlabel("Characters")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)


def save_result_charts(results: list[dict]) -> None:
    public = public_results_frame(results)
    chart_results = [row for row in results if "_y_true" in row and "_y_pred" in row]

    if chart_results:
        fig, axes = plt.subplots(1, len(chart_results), figsize=(5 * len(chart_results), 4.5))
        if len(chart_results) == 1:
            axes = [axes]
        for ax, row in zip(axes, chart_results):
            cm = confusion_matrix(row["_y_true"], row["_y_pred"])
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax,
                xticklabels=["Ham", "Spam"],
                yticklabels=["Ham", "Spam"],
            )
            ax.set_title(f"{row['Model']}\nF1={row['F1-Score']:.4f}", fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "03_confusion_matrices.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fig, ax = plt.subplots(figsize=(9, max(3, len(public) * 1.1)))
    sns.heatmap(
        public.set_index("Model")[metric_cols],
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Model Performance Heatmap", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_performance_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    colors = ["#0f8f63", "#1f5eff", "#725ac1", "#a76b00"][: len(public)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(public["Model"], public["F1-Score"], color=colors)
    axes[0].set_title("F1-Score Ranking", fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(public["Model"], public["Inference (ms/msg)"], color=colors)
    axes[1].set_title("Inference Latency", fontweight="bold")
    axes[1].set_ylabel("ms/message")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_comparison_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_all(args) -> pd.DataFrame:
    set_output_dir(args.out_dir)
    OUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    proc = SMSPreprocessor()
    df["processed"] = proc.transform(df["message"])

    X_train, X_test, raw_train, raw_test, y_train, y_test = train_test_split(
        df["processed"],
        df["message"],
        df["label_num"],
        test_size=args.test_size,
        random_state=42,
        stratify=df["label_num"],
    )

    trained_models, results = train_classical_models(X_train, X_test, y_train, y_test)

    cnn_artifact = None
    if not args.skip_cnn:
        cnn_model, vocab, threshold, cnn_result = train_deep_model(
            raw_train,
            raw_test,
            y_train,
            y_test,
            epochs=args.epochs,
        )
        if cnn_result is not None:
            config = CnnLstmConfig(epochs=args.epochs)
            save_torch_cnn_lstm_artifact(MODEL_DIR, cnn_model, vocab, threshold, config)
            cnn_artifact = "cnn_lstm_torch.pt"
            results.append(cnn_result)

    if not args.skip_gemini:
        if gemini_api_key_available():
            print(f"Running zero-shot Gemini sample with {args.gemini_model}...")
            gemini_result = run_zero_shot_gemini_sample(
                raw_test,
                y_test,
                sample_size=args.llm_sample,
                model=args.gemini_model,
            )
            if gemini_result:
                results.append(gemini_result)
        else:
            print("GEMINI_API_KEY not set; skipping Gemini result.")

    public = public_results_frame(results).reset_index(drop=True)
    best_model = str(public.iloc[0]["Model"]) if len(public) else None
    metadata = {
        "best_model": best_model,
        "cnn_lstm_artifact": cnn_artifact,
        "gemini_model": args.gemini_model,
    }
    save_model_artifacts(MODEL_DIR, trained_models, metadata=metadata)

    public.to_csv(OUT_DIR / "results_summary.csv", index=False)
    save_distribution_chart(df)
    save_result_charts(results)
    print(f"\nSaved results to {OUT_DIR / 'results_summary.csv'}")
    print(public.to_string(index=False))
    return public


def parse_args():
    parser = argparse.ArgumentParser(description="Train SMS spam detection models.")
    parser.add_argument("--dataset", default="SMSSpamCollection")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--llm-sample", type=int, default=5)
    parser.add_argument("--gemini-model", default="gemini-2.5-flash-lite")
    parser.add_argument("--out-dir", default="results_updated")
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--skip-cnn", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train_all(parse_args())
