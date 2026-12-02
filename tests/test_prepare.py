"""Tests for dataset preparation and stratified sampling."""

import pytest

from prepare import LABELS, load_data, sample_training, split_data


def test_dataset_structure():
    """The generated dataset has the expected structure."""
    data = load_data()

    assert len(data) == 1200
    assert set(data.columns) == {"ticket_id", "text", "label"}
    assert data["ticket_id"].is_unique
    assert not data.isna().any().any()
    assert set(data["label"]) == set(LABELS)


@pytest.mark.parametrize("seed", [11, 22, 33, 2026])
def test_split_sizes_and_non_overlap(seed):
    """All splits have the correct sizes and disjoint ticket IDs."""
    data = load_data()
    train, validation, test = split_data(data, seed=seed)

    assert len(train) == 720
    assert len(validation) == 240
    assert len(test) == 240

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert train_ids | validation_ids | test_ids == set(data["ticket_id"])

    for partition in (train, validation, test):
        assert set(partition["label"]) == set(LABELS)


def test_split_is_reproducible():
    """Using the same seed produces identical partitions."""
    data = load_data()

    first = split_data(data, seed=2026)
    second = split_data(data, seed=2026)

    for left, right in zip(first, second, strict=True):
        assert left.equals(right)


@pytest.mark.parametrize("size", [50, 100, 300])
@pytest.mark.parametrize("seed", [11, 22, 33])
def test_stratified_training_sample(size, seed):
    """Samples contain all labels and only training tickets."""
    train, validation, test = split_data(load_data())

    sample = sample_training(train, size=size, seed=seed)

    assert len(sample) == size
    assert sample["ticket_id"].is_unique
    assert set(sample["label"]) == set(LABELS)

    sample_ids = set(sample["ticket_id"])

    assert sample_ids.issubset(set(train["ticket_id"]))
    assert sample_ids.isdisjoint(set(validation["ticket_id"]))
    assert sample_ids.isdisjoint(set(test["ticket_id"]))

    expected = train["label"].value_counts(normalize=True)
    observed = sample["label"].value_counts(normalize=True)

    for label in LABELS:
        assert abs(expected[label] - observed[label]) <= 1 / size


def test_training_sample_is_reproducible():
    """Identical sampling seeds produce identical training samples."""
    train, _, _ = split_data(load_data())

    first = sample_training(train, size=100, seed=11)
    second = sample_training(train, size=100, seed=11)

    assert first.equals(second)


@pytest.mark.parametrize("size", [1, 721])
def test_invalid_sample_size(size):
    """Invalid training sample sizes raise an error."""
    train, _, _ = split_data(load_data())

    with pytest.raises(ValueError):
        sample_training(train, size=size, seed=11)
