"""Fine-tune DistilBERT for support ticket classification."""

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from baselines import calculate_metrics
from prepare import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    load_data,
    sample_training,
    split_data,
)

MODEL_NAME = "distilbert/distilbert-base-uncased"

MAX_LENGTH = 64
BATCH_SIZE = 16
EPOCHS = 3

HEAD_LR = 1e-3
FULL_LR = 5e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Set reproducible random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TicketDataset(Dataset):
    """Tokenized support tickets."""

    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        max_length: int = MAX_LENGTH,
    ):
        self.texts = data["text"].astype(str).tolist()

        self.labels = [LABEL_TO_ID[label] for label in data["label"]]

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )

        encoded["labels"] = self.labels[index]

        return encoded


def create_model(
    method: str,
    seed: int,
):
    """Load DistilBERT and configure trainable parameters."""
    if method not in ("head_only", "full"):
        raise ValueError(f"Unknown method: {method}")

    set_seed(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    if method == "head_only":
        for parameter in model.distilbert.parameters():
            parameter.requires_grad = False

    return model.to(DEVICE)


def count_parameters(model) -> dict[str, int]:
    """Count total, trainable and frozen parameters."""
    total = sum(parameter.numel() for parameter in model.parameters())

    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def create_loader(
    data: pd.DataFrame,
    tokenizer,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    seed: int = 11,
) -> DataLoader:
    """Create a reproducible dynamically padded loader."""
    dataset = TicketDataset(data, tokenizer)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=0,
    )


def train_epoch(
    model,
    loader: DataLoader,
    optimizer,
) -> float:
    """Train the model for one epoch."""
    model.train()

    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = {key: value.to(DEVICE) for key, value in batch.items()}

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        batch_size = batch["labels"].size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


@torch.inference_mode()
def predict(
    model,
    loader: DataLoader,
) -> tuple[list[str], list[str]]:
    """Return true and predicted labels."""
    model.eval()

    actual = []
    predicted = []

    for batch in loader:
        batch = {key: value.to(DEVICE) for key, value in batch.items()}

        labels = batch.pop("labels")

        outputs = model(**batch)

        predictions = outputs.logits.argmax(dim=1)

        actual.extend(ID_TO_LABEL[int(value)] for value in labels.cpu().tolist())

        predicted.extend(
            ID_TO_LABEL[int(value)] for value in predictions.cpu().tolist()
        )

    return actual, predicted


def evaluate(
    model,
    loader: DataLoader,
) -> dict[str, float]:
    """Calculate accuracy and macro F1."""
    actual, predicted = predict(model, loader)

    return calculate_metrics(actual, predicted)


def train_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    method: str,
    seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float | None = None,
):
    """Train DistilBERT and retain the best validation epoch."""
    start = time.perf_counter()

    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = create_model(method, seed)

    parameter_counts = count_parameters(model)

    print(f"\nMethod: {method}")
    print(f"Seed: {seed}")
    print(f"Training examples: {len(train)}")
    print(f"Validation examples: {len(validation)}")
    print(f"Device: {DEVICE}")
    print(f"Parameters: {parameter_counts}")

    train_loader = create_loader(
        train,
        tokenizer,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    validation_loader = create_loader(
        validation,
        tokenizer,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    if learning_rate is None:
        learning_rate = HEAD_LR if method == "head_only" else FULL_LR

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=0.01,
    )

    history = []
    best_accuracy = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        loss = train_epoch(
            model,
            train_loader,
            optimizer,
        )

        metrics = evaluate(
            model,
            validation_loader,
        )

        elapsed = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "seconds": elapsed,
        }

        history.append(record)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss={loss:.4f} | "
            f"Val accuracy={metrics['accuracy']:.4f} | "
            f"Val macro F1={metrics['macro_f1']:.4f} | "
            f"Time={elapsed:.2f}s",
            flush=True,
        )

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_epoch = epoch

            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    best_record = history[best_epoch - 1]

    result = {
        "method": method,
        "train_size": len(train),
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "val_accuracy": best_record["val_accuracy"],
        "val_macro_f1": best_record["val_macro_f1"],
        "trainable_parameters": parameter_counts["trainable"],
        "seconds": time.perf_counter() - start,
        "history": history,
    }

    return model, tokenizer, result


def save_model(
    model,
    tokenizer,
    directory: str | Path,
) -> None:
    """Save the trained model and tokenizer."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def main() -> None:
    """Run a configurable validation-only training experiment."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["head_only", "full"],
        default="head_only",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=11,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(2)

    train, validation, _ = split_data(load_data())

    sample = sample_training(
        train,
        args.size,
        args.seed,
    )

    _, _, result = train_model(
        sample,
        validation,
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    print("\nEXPERIMENT RESULT")

    for key, value in result.items():
        if key != "history":
            print(f"{key}: {value}")

    print("\n[PASS] Training completed")
    print("[PASS] Test set not evaluated")
    print("[PASS] External messages not evaluated")


if __name__ == "__main__":
    main()
