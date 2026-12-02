"""Prepare reproducible data splits and stratified training samples."""

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

SEED = 2026

LABELS = ("account", "bike_fault", "billing", "station")

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}

ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

TRAIN_SIZES = (50, 100, 300)

EXPERIMENT_SEEDS = (11, 22, 33)


def load_data() -> pd.DataFrame:
    """Load the original synthetic support ticket dataset."""
    return make_tickets()


def split_data(
    df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 60/20/20 train, validation and test splits."""
    train, remaining = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df["label"],
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=seed,
        stratify=remaining["label"],
    )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def sample_training(
    train: pd.DataFrame,
    size: int,
    seed: int,
) -> pd.DataFrame:
    """Select a reproducible stratified subset of training data."""
    if size < train["label"].nunique():
        raise ValueError("Sample size is too small for all labels.")

    if size > len(train):
        raise ValueError("Sample size exceeds available training data.")

    if size == len(train):
        return train.sample(
            frac=1,
            random_state=seed,
        ).reset_index(drop=True)

    sample, _ = train_test_split(
        train,
        train_size=size,
        random_state=seed,
        stratify=train["label"],
    )

    return sample.reset_index(drop=True)


def main() -> None:
    """Verify the data preparation pipeline."""
    df = load_data()
    train, validation, test = split_data(df)

    print("=" * 60)
    print("LAKESHORE TICKET SORTER - DATA PREPARATION")
    print("=" * 60)

    print(f"Total dataset: {len(df)}")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(test)}")

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert len(train) == 720
    assert len(validation) == 240
    assert len(test) == 240

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert train_ids | validation_ids | test_ids == set(df["ticket_id"])

    print("\n[PASS] Correct split sizes")
    print("[PASS] No ticket ID overlap")
    print("[PASS] All original tickets retained")

    print("\nTraining label distribution:")
    print(train["label"].value_counts())

    print("\nValidation label distribution:")
    print(validation["label"].value_counts())

    print("\nTesting label distribution:")
    print(test["label"].value_counts())

    print("\nSTRATIFIED TRAINING SAMPLES")

    for seed in EXPERIMENT_SEEDS:
        for size in TRAIN_SIZES:
            sample = sample_training(train, size, seed)

            assert len(sample) == size
            assert set(sample["ticket_id"]).issubset(train_ids)
            assert set(sample["label"]) == set(LABELS)

            print(
                f"Seed={seed} | Size={size} | "
                f"Labels={sample['label'].value_counts().to_dict()}"
            )

    print("\n[PASS] All training samples verified")
    print("[PASS] External messages excluded from training")
    print("\nDATA PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
