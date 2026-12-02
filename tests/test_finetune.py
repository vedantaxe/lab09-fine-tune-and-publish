"""Tests for DistilBERT tokenization and training behavior."""

import pandas as pd
import pytest
import torch
from transformers import (
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

import finetune
from finetune import (
    MAX_LENGTH,
    MODEL_NAME,
    TicketDataset,
    count_parameters,
    create_loader,
    create_model,
    evaluate,
    train_epoch,
)
from prepare import ID_TO_LABEL, LABEL_TO_ID, LABELS


@pytest.fixture(scope="module")
def tokenizer():
    """Load the actual pretrained tokenizer."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture(scope="module")
def tiny_data():
    """Provide a small independent dataset for training tests."""
    return pd.DataFrame(
        {
            "text": [
                "password login account password",
                "broken bicycle wheel brakes",
                "payment refund charge payment",
                "station dock empty station",
            ],
            "label": [
                "account",
                "bike_fault",
                "billing",
                "station",
            ],
        }
    )


@pytest.fixture
def tiny_model_factory(monkeypatch):
    """Use a small DistilBERT model for fast CPU tests."""
    monkeypatch.setattr(finetune, "DEVICE", torch.device("cpu"))

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)

    def build_tiny_model(*args, **kwargs):
        config = DistilBertConfig(
            vocab_size=30522,
            max_position_embeddings=128,
            n_layers=1,
            n_heads=2,
            dim=32,
            hidden_dim=64,
            dropout=0.0,
            attention_dropout=0.0,
            seq_classif_dropout=0.0,
            num_labels=len(LABELS),
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )

        return DistilBertForSequenceClassification(config)

    monkeypatch.setattr(
        finetune.AutoModelForSequenceClassification,
        "from_pretrained",
        build_tiny_model,
    )

    yield

    torch.set_num_threads(previous_threads)


def test_tokenization_preserves_labels(tokenizer, tiny_data):
    """Tokenization retains the correct numeric class labels."""
    dataset = TicketDataset(tiny_data, tokenizer)

    assert len(dataset) == len(tiny_data)

    for index in range(len(dataset)):
        item = dataset[index]

        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item

        expected = LABEL_TO_ID[tiny_data.iloc[index]["label"]]

        assert item["labels"] == expected


def test_tokenization_truncates_long_messages(tokenizer):
    """Long messages cannot exceed the configured token limit."""
    data = pd.DataFrame(
        {
            "text": ["bicycle payment station " * 200],
            "label": ["billing"],
        }
    )

    dataset = TicketDataset(data, tokenizer)
    item = dataset[0]

    assert len(item["input_ids"]) == MAX_LENGTH
    assert len(item["attention_mask"]) == MAX_LENGTH
    assert item["labels"] == LABEL_TO_ID["billing"]


def test_dynamic_padding(tokenizer):
    """Batches are padded to their longest sequence."""
    data = pd.DataFrame(
        {
            "text": [
                "Refund",
                "My bicycle has a broken wheel and needs repair",
            ],
            "label": ["billing", "bike_fault"],
        }
    )

    dataset = TicketDataset(data, tokenizer)

    expected_length = max(
        len(dataset[index]["input_ids"]) for index in range(len(dataset))
    )

    loader = create_loader(
        data,
        tokenizer,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["input_ids"].shape == (2, expected_length)
    assert batch["attention_mask"].shape == (2, expected_length)
    assert batch["labels"].shape == (2,)
    assert expected_length < MAX_LENGTH
    assert (batch["attention_mask"] == 0).any().item()


def test_head_only_freezes_encoder(tiny_model_factory):
    """Only classification head parameters remain trainable."""
    model = create_model("head_only", seed=11)

    assert all(
        not parameter.requires_grad for parameter in model.distilbert.parameters()
    )

    assert all(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("distilbert.")
    )

    counts = count_parameters(model)

    assert counts["trainable"] > 0
    assert counts["frozen"] > 0
    assert counts["total"] == (counts["trainable"] + counts["frozen"])


def test_frozen_encoder_unchanged_after_training(
    tiny_model_factory,
    tokenizer,
    tiny_data,
):
    """Head-only training changes the head but not the encoder."""
    model = create_model("head_only", seed=11)

    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }

    loader = create_loader(
        tiny_data,
        tokenizer,
        batch_size=4,
        shuffle=True,
        seed=11,
    )

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.01,
    )

    loss = train_epoch(model, loader, optimizer)

    assert loss > 0

    for name, parameter in model.named_parameters():
        if name.startswith("distilbert."):
            assert torch.equal(before[name], parameter)

    assert any(
        not torch.equal(before[name], parameter)
        for name, parameter in model.named_parameters()
        if not name.startswith("distilbert.")
    )


def test_full_finetuning_changes_encoder(
    tiny_model_factory,
    tokenizer,
    tiny_data,
):
    """Full fine-tuning updates pretrained encoder parameters."""
    model = create_model("full", seed=11)

    assert all(parameter.requires_grad for parameter in model.parameters())

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.distilbert.named_parameters()
    }

    loader = create_loader(
        tiny_data,
        tokenizer,
        batch_size=4,
        shuffle=True,
        seed=11,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
    )

    train_epoch(model, loader, optimizer)

    assert any(
        not torch.equal(before[name], parameter)
        for name, parameter in model.distilbert.named_parameters()
    )


def test_same_seed_reproduces_training(
    tiny_model_factory,
    tokenizer,
    tiny_data,
):
    """Identical seeds reproduce model weights and training loss."""

    def run_training():
        model = create_model("full", seed=22)

        loader = create_loader(
            tiny_data,
            tokenizer,
            batch_size=2,
            shuffle=True,
            seed=22,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
        )

        loss = train_epoch(model, loader, optimizer)

        weights = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        return loss, weights

    first_loss, first_weights = run_training()
    second_loss, second_weights = run_training()

    assert first_loss == pytest.approx(second_loss, abs=1e-6)

    for name in first_weights:
        assert torch.allclose(
            first_weights[name],
            second_weights[name],
            atol=1e-6,
            rtol=1e-5,
        )


def test_tiny_batch_memorization(
    tiny_model_factory,
    tokenizer,
    tiny_data,
):
    """A small model can memorize four training examples."""
    model = create_model("full", seed=11)

    loader = create_loader(
        tiny_data,
        tokenizer,
        batch_size=4,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
        weight_decay=0.0,
    )

    first_loss = train_epoch(model, loader, optimizer)

    final_loss = first_loss

    for _ in range(199):
        final_loss = train_epoch(model, loader, optimizer)

        if final_loss < 0.05:
            break

    metrics = evaluate(model, loader)

    assert final_loss < first_loss
    assert final_loss < 0.2
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_invalid_training_method(tiny_model_factory):
    """Unsupported training methods raise an error."""
    with pytest.raises(ValueError):
        create_model("invalid_method", seed=11)
