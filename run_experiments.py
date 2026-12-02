"""Run reproducible baseline and DistilBERT experiments."""

import gc
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch

from baselines import (
    evaluate_majority,
    evaluate_tfidf,
    train_majority,
    train_tfidf,
)
from finetune import (
    BATCH_SIZE,
    EPOCHS,
    save_model,
    train_model,
)
from prepare import (
    EXPERIMENT_SEEDS,
    TRAIN_SIZES,
    load_data,
    sample_training,
    split_data,
)

REPORTS_DIR = Path("reports")
MODEL_DIR = Path("model")

RESULTS_FILE = REPORTS_DIR / "results.csv"
HISTORY_FILE = REPORTS_DIR / "training_history.csv"
BEST_MODEL_FILE = REPORTS_DIR / "best_model.json"

METHODS = (
    "majority",
    "tfidf",
    "head_only",
    "full",
)

METHOD_NAMES = {
    "majority": "Majority baseline",
    "tfidf": "TF-IDF Logistic Regression",
    "head_only": "DistilBERT Head-only",
    "full": "DistilBERT Full Fine-tuning",
}


def load_records(path: Path) -> list[dict]:
    """Load previously completed experiment records."""
    if not path.exists():
        return []

    return pd.read_csv(path).to_dict("records")


def save_records(
    records: list[dict],
    path: Path,
) -> None:
    """Save experiment records to CSV."""
    pd.DataFrame(records).to_csv(
        path,
        index=False,
    )


def experiment_key(record: dict) -> tuple:
    """Identify a unique experiment."""
    return (
        record["method"],
        int(record["train_size"]),
        int(record["seed"]),
    )


def plot_learning_curve(
    results: pd.DataFrame,
) -> None:
    """Plot mean validation accuracy and seed ranges."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for method in METHODS:
        subset = results[results["method"] == method]

        if subset.empty:
            continue

        grouped = (
            subset.groupby("train_size")["val_accuracy"]
            .agg(["mean", "min", "max"])
            .sort_index()
        )

        sizes = grouped.index.to_numpy(dtype=float)

        means = grouped["mean"].to_numpy(dtype=float)
        minimums = grouped["min"].to_numpy(dtype=float)
        maximums = grouped["max"].to_numpy(dtype=float)

        line = ax.plot(
            sizes,
            means,
            marker="o",
            linewidth=2,
            label=METHOD_NAMES[method],
        )[0]

        ax.fill_between(
            sizes,
            minimums,
            maximums,
            alpha=0.15,
            color=line.get_color(),
        )

    ax.set_title("Lakeshore Ticket Sorter: Validation Learning Curve")

    ax.set_xlabel("Number of training tickets")
    ax.set_ylabel("Validation accuracy")

    ax.set_xticks(TRAIN_SIZES)
    ax.set_ylim(0, 1.05)

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR / "learning_curve.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    """Execute all validation-only experiments."""
    start = time.perf_counter()

    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, _ = split_data(load_data())

    results = load_records(RESULTS_FILE)
    histories = load_records(HISTORY_FILE)

    completed = {experiment_key(record) for record in results}

    best_model = None

    if BEST_MODEL_FILE.exists():
        best_model = json.loads(BEST_MODEL_FILE.read_text(encoding="utf-8"))

    best_accuracy = (
        float(best_model["val_accuracy"]) if best_model is not None else -1.0
    )

    if best_model is not None:
        if not (MODEL_DIR / "config.json").exists():
            raise RuntimeError(
                "Saved model is missing. Restore it "
                "or restart experiments from scratch."
            )

    total_runs = len(METHODS) * len(TRAIN_SIZES) * len(EXPERIMENT_SEEDS)

    print("=" * 70)
    print("LAKESHORE TICKET SORTER - FULL EXPERIMENTS")
    print("=" * 70)

    print(f"Total experiments: {total_runs}")
    print(f"Already completed: {len(completed)}")
    print(f"Training sizes: {TRAIN_SIZES}")
    print(f"Seeds: {EXPERIMENT_SEEDS}")
    print(f"DistilBERT epochs: {EPOCHS}")

    for size in TRAIN_SIZES:
        for seed in EXPERIMENT_SEEDS:
            sample = sample_training(
                train,
                size,
                seed,
            )

            for method in METHODS:
                key = (method, size, seed)

                if key in completed:
                    print(f"\n[SKIP] {key}")
                    continue

                print("\n" + "=" * 70)

                print(
                    f"Experiment {len(completed) + 1}"
                    f"/{total_runs} | "
                    f"{method} | Size={size} | Seed={seed}"
                )

                run_start = time.perf_counter()

                if method == "majority":
                    model = train_majority(sample)

                    metrics = evaluate_majority(
                        model,
                        validation,
                    )

                    result = {
                        "method": method,
                        "train_size": size,
                        "seed": seed,
                        "val_accuracy": metrics["accuracy"],
                        "val_macro_f1": metrics["macro_f1"],
                        "seconds": (time.perf_counter() - run_start),
                    }

                    del model

                elif method == "tfidf":
                    model = train_tfidf(
                        sample,
                        seed,
                    )

                    metrics = evaluate_tfidf(
                        model,
                        validation,
                    )

                    result = {
                        "method": method,
                        "train_size": size,
                        "seed": seed,
                        "val_accuracy": metrics["accuracy"],
                        "val_macro_f1": metrics["macro_f1"],
                        "seconds": (time.perf_counter() - run_start),
                    }

                    del model

                else:
                    model, tokenizer, result = train_model(
                        sample,
                        validation,
                        method=method,
                        seed=seed,
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                    )

                    history = result.pop("history")

                    histories = [
                        record for record in histories if experiment_key(record) != key
                    ]

                    for epoch_record in history:
                        histories.append(
                            {
                                "method": method,
                                "train_size": size,
                                "seed": seed,
                                **epoch_record,
                            }
                        )

                    save_records(
                        histories,
                        HISTORY_FILE,
                    )

                    if result["val_accuracy"] > best_accuracy:
                        print("\nSaving new best DistilBERT model")

                        save_model(
                            model,
                            tokenizer,
                            MODEL_DIR,
                        )

                        best_accuracy = result["val_accuracy"]

                        best_model = result.copy()

                        BEST_MODEL_FILE.write_text(
                            json.dumps(
                                best_model,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )

                    del model
                    del tokenizer

                results.append(result)
                completed.add(key)

                save_records(
                    results,
                    RESULTS_FILE,
                )

                print(
                    f"[PASS] {method} | "
                    f"Accuracy={result['val_accuracy']:.4f} | "
                    f"Macro F1={result['val_macro_f1']:.4f}"
                )

                print(
                    f"Completed: {len(completed)}/{total_runs}",
                    flush=True,
                )

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    results_df = pd.DataFrame(results)

    assert len(results_df) == total_runs

    assert not results_df.duplicated(subset=["method", "train_size", "seed"]).any()

    plot_learning_curve(results_df)

    summary = (
        results_df.groupby(["method", "train_size"])[["val_accuracy", "val_macro_f1"]]
        .agg(["mean", "min", "max"])
        .round(4)
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 70)

    print(summary.to_string())

    print("\nBEST DISTILBERT MODEL")

    print(
        json.dumps(
            best_model,
            indent=2,
        )
    )

    elapsed = time.perf_counter() - start

    print(f"\nExecution time: {elapsed / 60:.2f} minutes")

    print("\n[PASS] All 36 experiments completed")
    print("[PASS] Results saved")
    print("[PASS] Training history saved")
    print("[PASS] Learning curve saved")
    print("[PASS] Best DistilBERT model saved")
    print("[PASS] Test set not evaluated")
    print("[PASS] External messages not evaluated")

    print("\nALL EXPERIMENTS COMPLETE")


if __name__ == "__main__":
    main()
