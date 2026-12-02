"""Train and evaluate traditional text classification baselines."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from prepare import (
    EXPERIMENT_SEEDS,
    LABELS,
    TRAIN_SIZES,
    load_data,
    sample_training,
    split_data,
)


def train_majority(train: pd.DataFrame) -> DummyClassifier:
    """Fit a classifier that predicts the most frequent label."""
    model = DummyClassifier(strategy="most_frequent")

    model.fit(
        train[["text"]],
        train["label"],
    )

    return model


def train_tfidf(
    train: pd.DataFrame,
    seed: int,
    c: float = 1.0,
) -> Pipeline:
    """Fit a TF-IDF logistic regression text classifier."""
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c,
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )

    model.fit(
        train["text"],
        train["label"],
    )

    return model


def calculate_metrics(
    actual,
    predicted,
) -> dict[str, float]:
    """Calculate accuracy and macro-averaged F1."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(LABELS),
                average="macro",
                zero_division=0,
            )
        ),
    }


def evaluate_majority(
    model: DummyClassifier,
    data: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate the majority-class baseline."""
    predictions = model.predict(data[["text"]])

    return calculate_metrics(
        data["label"],
        predictions,
    )


def evaluate_tfidf(
    model: Pipeline,
    data: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate the TF-IDF classifier."""
    predictions = model.predict(data["text"])

    return calculate_metrics(
        data["label"],
        predictions,
    )


def main() -> None:
    """Run baseline comparisons using validation data only."""
    train, validation, _ = split_data(load_data())

    results = []

    print("=" * 70)
    print("LAKESHORE TICKET SORTER - BASELINE EXPERIMENTS")
    print("=" * 70)

    for seed in EXPERIMENT_SEEDS:
        for size in TRAIN_SIZES:
            sample = sample_training(train, size, seed)

            majority = train_majority(sample)
            majority_metrics = evaluate_majority(
                majority,
                validation,
            )

            tfidf = train_tfidf(sample, seed)
            tfidf_metrics = evaluate_tfidf(
                tfidf,
                validation,
            )

            for method, metrics in (
                ("majority", majority_metrics),
                ("tfidf", tfidf_metrics),
            ):
                results.append(
                    {
                        "method": method,
                        "train_size": size,
                        "seed": seed,
                        "val_accuracy": metrics["accuracy"],
                        "val_macro_f1": metrics["macro_f1"],
                    }
                )

                print(
                    f"{method:10s} | "
                    f"Size={size:3d} | "
                    f"Seed={seed:2d} | "
                    f"Accuracy={metrics['accuracy']:.4f} | "
                    f"Macro F1={metrics['macro_f1']:.4f}"
                )

    results_df = pd.DataFrame(results)

    summary = (
        results_df.groupby(["method", "train_size"])[["val_accuracy", "val_macro_f1"]]
        .agg(["mean", "min", "max"])
        .round(4)
    )

    print("\nBASELINE SUMMARY")
    print(summary.to_string())

    largest = results_df[results_df["train_size"] == max(TRAIN_SIZES)]

    majority_mean = largest.loc[
        largest["method"] == "majority",
        "val_accuracy",
    ].mean()

    tfidf_mean = largest.loc[
        largest["method"] == "tfidf",
        "val_accuracy",
    ].mean()

    print("\nLARGEST TRAINING SIZE COMPARISON")
    print(f"Majority mean accuracy: {majority_mean:.4f}")
    print(f"TF-IDF mean accuracy:    {tfidf_mean:.4f}")
    print(f"Improvement:            {tfidf_mean - majority_mean:.4f}")

    assert len(results_df) == 18
    assert tfidf_mean > majority_mean

    print("\n[PASS] All 18 baseline runs completed")
    print("[PASS] TF-IDF outperforms majority baseline")
    print("[PASS] Test set not evaluated")
    print("[PASS] External messages not evaluated")
    print("\nBASELINE EXPERIMENTS COMPLETE")


if __name__ == "__main__":
    main()
