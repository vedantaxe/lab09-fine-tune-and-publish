"""Evaluate the selected models on held-out support tickets."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from baselines import (
    calculate_metrics,
    train_majority,
    train_tfidf,
)
from finetune import (
    DEVICE,
    create_loader,
    predict,
)
from prepare import (
    ID_TO_LABEL,
    LABELS,
    load_data,
    sample_training,
    split_data,
)

REPORTS_DIR = Path("reports")
MODEL_DIR = Path("model")
OWN_MESSAGES_FILE = Path("data/own_messages.csv")
FINAL_FILE = REPORTS_DIR / "final.json"


def load_own_messages() -> pd.DataFrame:
    """Load and validate the independently written messages."""
    data = pd.read_csv(OWN_MESSAGES_FILE)

    if set(data.columns) != {"text", "label"}:
        raise ValueError("Expected text and label columns.")

    if len(data) != 40:
        raise ValueError("Expected exactly 40 messages.")

    if data.isna().any().any():
        raise ValueError("Messages contain missing values.")

    if data["text"].str.strip().eq("").any():
        raise ValueError("Messages contain empty text.")

    if data["text"].duplicated().any():
        raise ValueError("Duplicate messages found.")

    counts = data["label"].value_counts().to_dict()

    expected = {label: 10 for label in LABELS}

    if counts != expected:
        raise ValueError("Expected 10 messages per label.")

    return data


def load_saved_model():
    """Load the selected DistilBERT model and tokenizer."""
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )

    if model.config.id2label != ID_TO_LABEL:
        raise ValueError("Saved model label mapping is incorrect.")

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


def evaluate_dataset(
    data,
    majority,
    tfidf,
    model,
    tokenizer,
):
    """Evaluate all selected methods on identical examples."""
    actual = data["label"].tolist()

    majority_predictions = majority.predict(data[["text"]]).tolist()

    tfidf_predictions = tfidf.predict(data["text"]).tolist()

    loader = create_loader(
        data,
        tokenizer,
        shuffle=False,
    )

    model_actual, model_predictions = predict(
        model,
        loader,
    )

    assert actual == model_actual

    metrics = {
        "majority": calculate_metrics(
            actual,
            majority_predictions,
        ),
        "tfidf": calculate_metrics(
            actual,
            tfidf_predictions,
        ),
        "distilbert": calculate_metrics(
            actual,
            model_predictions,
        ),
    }

    predictions = data.copy()

    predictions["majority_prediction"] = majority_predictions

    predictions["tfidf_prediction"] = tfidf_predictions

    predictions["distilbert_prediction"] = model_predictions

    predictions["distilbert_correct"] = (
        predictions["label"] == predictions["distilbert_prediction"]
    )

    return metrics, predictions


def save_confusion_matrix(
    predictions: pd.DataFrame,
) -> None:
    """Save the selected model's test confusion matrix."""
    matrix = confusion_matrix(
        predictions["label"],
        predictions["distilbert_prediction"],
        labels=list(LABELS),
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(LABELS),
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("DistilBERT: Held-out Test Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def print_metrics(
    title: str,
    metrics: dict,
) -> None:
    """Display final evaluation metrics."""
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    for method, scores in metrics.items():
        print(
            f"{method:15s} | "
            f"Accuracy={scores['accuracy']:.4f} | "
            f"Macro F1={scores['macro_f1']:.4f}"
        )


def main() -> None:
    """Perform the final held-out evaluation."""
    if FINAL_FILE.exists():
        raise RuntimeError(
            "Final evaluation already exists. "
            "Do not repeatedly evaluate the held-out datasets."
        )

    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best = json.loads((REPORTS_DIR / "best_model.json").read_text(encoding="utf-8"))

    seed = int(best["seed"])
    size = int(best["train_size"])

    train, validation, test = split_data(load_data())

    sample = sample_training(
        train,
        size,
        seed,
    )

    own_messages = load_own_messages()

    assert len(test) == 240
    assert len(own_messages) == 40

    assert set(sample["ticket_id"]).isdisjoint(test["ticket_id"])

    assert set(validation["ticket_id"]).isdisjoint(test["ticket_id"])

    print("=" * 65)
    print("LAKESHORE TICKET SORTER - FINAL EVALUATION")
    print("=" * 65)

    print(f"Selected method: {best['method']}")
    print(f"Training samples: {size}")
    print(f"Seed: {seed}")
    print(f"Best epoch: {best['best_epoch']}")
    print(f"Test examples: {len(test)}")
    print(f"Own messages: {len(own_messages)}")

    majority = train_majority(sample)
    tfidf = train_tfidf(sample, seed)

    model, tokenizer = load_saved_model()

    test_metrics, test_predictions = evaluate_dataset(
        test,
        majority,
        tfidf,
        model,
        tokenizer,
    )

    own_metrics, own_predictions = evaluate_dataset(
        own_messages,
        majority,
        tfidf,
        model,
        tokenizer,
    )

    test_predictions.to_csv(
        REPORTS_DIR / "test_predictions.csv",
        index=False,
    )

    own_predictions.to_csv(
        REPORTS_DIR / "own_predictions.csv",
        index=False,
    )

    save_confusion_matrix(test_predictions)

    results = pd.read_csv(REPORTS_DIR / "results.csv")

    matched = results[(results["train_size"] == size) & (results["seed"] == seed)]

    validation_metrics = {}

    for _, row in matched.iterrows():
        validation_metrics[row["method"]] = {
            "accuracy": float(row["val_accuracy"]),
            "macro_f1": float(row["val_macro_f1"]),
        }

    final = {
        "selected_model": best,
        "training_size": size,
        "seed": seed,
        "test_size": len(test),
        "own_messages_size": len(own_messages),
        "validation": validation_metrics,
        "test": test_metrics,
        "own_messages": own_metrics,
        "test_to_own_accuracy_change": {
            method: (own_metrics[method]["accuracy"] - test_metrics[method]["accuracy"])
            for method in test_metrics
        },
    }

    FINAL_FILE.write_text(
        json.dumps(final, indent=2),
        encoding="utf-8",
    )

    print_metrics(
        "SYNTHETIC TEST SET RESULTS",
        test_metrics,
    )

    print_metrics(
        "OWN MESSAGES RESULTS",
        own_metrics,
    )

    print("\nGENERALIZATION COMPARISON")

    for method, change in final["test_to_own_accuracy_change"].items():
        print(f"{method:15s} | Accuracy change={change * 100:+.2f} pp")

    print("\nDISTILBERT TEST CONFUSION MATRIX")

    matrix = confusion_matrix(
        test_predictions["label"],
        test_predictions["distilbert_prediction"],
        labels=list(LABELS),
    )

    print(
        pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS,
        ).to_string()
    )

    print("\nDISTILBERT MISCLASSIFICATION COUNTS")

    print(
        "Test errors:",
        int((~test_predictions["distilbert_correct"]).sum()),
    )

    print(
        "Own message errors:",
        int((~own_predictions["distilbert_correct"]).sum()),
    )

    print("\n[PASS] Final metrics saved")
    print("[PASS] Confusion matrix saved")
    print("[PASS] Prediction files saved")
    print("[PASS] Identical training rows used")
    print("[PASS] No test-based model tuning")

    print("\nFINAL EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
