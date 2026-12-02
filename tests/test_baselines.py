"""Tests for majority and TF-IDF baseline classifiers."""

import numpy as np
import pytest

from baselines import (
    calculate_metrics,
    evaluate_majority,
    evaluate_tfidf,
    train_majority,
    train_tfidf,
)
from prepare import LABELS, load_data, sample_training, split_data


@pytest.fixture(scope="module")
def baseline_data():
    """Provide a fixed training sample and validation partition."""
    train, validation, _ = split_data(load_data())
    sample = sample_training(train, size=300, seed=22)

    return sample, validation


def test_majority_predicts_most_frequent_label(baseline_data):
    """The majority classifier always predicts the dominant label."""
    train, validation = baseline_data

    model = train_majority(train)
    predictions = model.predict(validation[["text"]])

    expected_label = train["label"].value_counts().idxmax()

    assert len(predictions) == len(validation)
    assert set(predictions) == {expected_label}


def test_tfidf_beats_majority_on_validation(baseline_data):
    """TF-IDF must outperform the majority baseline."""
    train, validation = baseline_data

    majority = train_majority(train)
    tfidf = train_tfidf(train, seed=22)

    majority_metrics = evaluate_majority(majority, validation)
    tfidf_metrics = evaluate_tfidf(tfidf, validation)

    assert tfidf_metrics["accuracy"] > majority_metrics["accuracy"]
    assert tfidf_metrics["macro_f1"] > majority_metrics["macro_f1"]


def test_tfidf_predictions_are_valid(baseline_data):
    """TF-IDF produces one valid label per validation ticket."""
    train, validation = baseline_data

    model = train_tfidf(train, seed=22)
    predictions = model.predict(validation["text"])

    assert len(predictions) == len(validation)
    assert set(predictions).issubset(set(LABELS))


def test_tfidf_probabilities_sum_to_one(baseline_data):
    """Class probabilities are valid and normalized."""
    train, validation = baseline_data

    model = train_tfidf(train, seed=22)
    probabilities = model.predict_proba(validation["text"])

    assert probabilities.shape == (len(validation), len(LABELS))
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_tfidf_is_reproducible(baseline_data):
    """The same training data and seed reproduce predictions."""
    train, validation = baseline_data

    first = train_tfidf(train, seed=22)
    second = train_tfidf(train, seed=22)

    first_predictions = first.predict(validation["text"])
    second_predictions = second.predict(validation["text"])

    assert np.array_equal(first_predictions, second_predictions)

    assert np.allclose(
        first.predict_proba(validation["text"]),
        second.predict_proba(validation["text"]),
    )


def test_perfect_predictions_produce_perfect_metrics():
    """Correct predictions for every class produce perfect scores."""
    actual = list(LABELS)
    predicted = list(LABELS)

    metrics = calculate_metrics(actual, predicted)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_completely_wrong_predictions_produce_zero_metrics():
    """Incorrect predictions for every class produce zero scores."""
    actual = list(LABELS)
    predicted = actual[1:] + actual[:1]

    metrics = calculate_metrics(actual, predicted)

    assert metrics["accuracy"] == pytest.approx(0.0)
    assert metrics["macro_f1"] == pytest.approx(0.0)
