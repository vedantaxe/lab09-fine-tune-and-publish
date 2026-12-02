"""Tests for model persistence, model cards, and application behavior."""

import json
from pathlib import Path

import gradio as gr
import pytest
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

import app
from finetune import MODEL_NAME, save_model
from prepare import ID_TO_LABEL, LABEL_TO_ID, LABELS
from share import build_model_card


@pytest.fixture(scope="module")
def tokenizer():
    """Load the actual DistilBERT tokenizer."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture
def tiny_model():
    """Create a small deterministic model for independent tests."""
    torch.manual_seed(11)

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

    model = DistilBertForSequenceClassification(config)
    model.eval()

    return model


@pytest.fixture(scope="module")
def final_results():
    """Read existing evaluation results without rerunning evaluation."""
    path = Path("reports/final.json")

    return json.loads(path.read_text(encoding="utf-8"))


def test_model_save_and_reload(
    tmp_path,
    tiny_model,
    tokenizer,
):
    """Saving and reloading preserves predictions and probabilities."""
    directory = tmp_path / "saved_model"

    inputs = tokenizer(
        [
            "My bicycle has a broken wheel.",
            "I was charged twice.",
            "I cannot access my account.",
            "There are no available docks.",
        ],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    with torch.inference_mode():
        before = tiny_model(**inputs).logits

    save_model(tiny_model, tokenizer, directory)

    assert (directory / "config.json").is_file()
    assert (directory / "model.safetensors").is_file()
    assert (directory / "tokenizer.json").is_file()

    restored_model = AutoModelForSequenceClassification.from_pretrained(
        directory,
        local_files_only=True,
    )

    restored_tokenizer = AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
    )

    restored_model.eval()

    restored_inputs = restored_tokenizer(
        [
            "My bicycle has a broken wheel.",
            "I was charged twice.",
            "I cannot access my account.",
            "There are no available docks.",
        ],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    with torch.inference_mode():
        after = restored_model(**restored_inputs).logits

    assert torch.equal(
        inputs["input_ids"],
        restored_inputs["input_ids"],
    )

    assert torch.allclose(
        before,
        after,
        atol=1e-6,
        rtol=1e-5,
    )

    assert torch.equal(
        before.argmax(dim=1),
        after.argmax(dim=1),
    )

    assert restored_model.config.id2label == ID_TO_LABEL


def test_model_card_required_headings(final_results):
    """The generated model card contains all required sections."""
    card = build_model_card(final_results)

    assert card.startswith("---")

    required_headings = [
        "## Intended use",
        "## Training data",
        "## Results",
        "## Limitations",
    ]

    for heading in required_headings:
        assert heading in card


def test_model_card_metadata(final_results):
    """The model card identifies its license, base model, and task."""
    card = build_model_card(final_results)

    assert "license: apache-2.0" in card
    assert f"base_model: {MODEL_NAME}" in card
    assert "pipeline_tag: text-classification" in card


def test_model_card_reports_baselines(final_results):
    """The model card includes baseline comparisons."""
    card = build_model_card(final_results).lower()

    assert "majority" in card
    assert "tf-idf" in card
    assert "distilbert" in card


def test_model_card_discloses_synthetic_data(final_results):
    """The model card explains the synthetic-data limitation."""
    card = build_model_card(final_results).lower()

    assert "synthetic" in card or "invented" in card
    assert "limitations" in card


@pytest.fixture
def local_app_model(monkeypatch, tiny_model, tokenizer):
    """Provide an independent model without accessing the Hub."""
    monkeypatch.setattr(
        app,
        "load_model",
        lambda: (tiny_model, tokenizer),
    )


@pytest.mark.parametrize(
    "message",
    [
        "I forgot my password.",
        "The brakes on my bicycle are broken.",
        "I was charged twice for my ride.",
        "There are no available docking spaces.",
    ],
)
def test_app_returns_all_four_scores(
    local_app_model,
    message,
):
    """Application predictions contain all four normalized scores."""
    scores = app.classify(message)

    assert isinstance(scores, dict)
    assert len(scores) == 4
    assert set(scores) == set(LABELS)

    for probability in scores.values():
        assert isinstance(probability, float)
        assert 0.0 <= probability <= 1.0

    assert sum(scores.values()) == pytest.approx(
        1.0,
        abs=1e-6,
    )


@pytest.mark.parametrize(
    "message",
    ["", " ", "   ", "\n\t"],
)
def test_app_rejects_empty_input(message):
    """Empty and whitespace-only inputs produce a clear error."""
    with pytest.raises(
        gr.Error,
        match="Please enter a support message",
    ):
        app.classify(message)


def test_app_uses_public_model():
    """The default model points to the published Hub repository."""
    assert app.MODEL_ID == "vedantaxe/lakeshore-ticket-sorter"


def test_gradio_interface_builds():
    """The application interface can be constructed."""
    interface = app.build_app()

    assert isinstance(interface, gr.Interface)
