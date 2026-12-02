"""Gradio application for Lakeshore support ticket classification."""

import os
from functools import lru_cache

import gradio as gr
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

try:
    import spaces

    gpu = spaces.GPU

except ImportError:

    def gpu(function):
        """Use the original function when ZeroGPU is unavailable."""
        return function


MODEL_ID = os.environ.get("MODEL", "vedantaxe/lakeshore-ticket-sorter")
MAX_LENGTH = 64

LABELS = (
    "account",
    "bike_fault",
    "billing",
    "station",
)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the configured model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    model.eval()

    return model, tokenizer


@gpu
@torch.inference_mode()
def classify(message: str) -> dict[str, float]:
    """Return probability scores for all four support queues."""
    if not message or not message.strip():
        raise gr.Error("Please enter a support message before classifying.")

    model, tokenizer = load_model()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    inputs = tokenizer(
        message.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    outputs = model(**inputs)

    probabilities = (
        torch.softmax(
            outputs.logits,
            dim=-1,
        )[0]
        .cpu()
        .tolist()
    )

    scores = {
        model.config.id2label[index]: float(probability)
        for index, probability in enumerate(probabilities)
    }

    return scores


def build_app():
    """Create the interactive ticket sorting interface."""
    return gr.Interface(
        fn=classify,
        inputs=gr.Textbox(
            lines=5,
            label="Customer support message",
            placeholder=(
                "Describe the issue you experienced with Lakeshore Bike Share..."
            ),
        ),
        outputs=gr.Label(
            num_top_classes=4,
            label="Suggested support queue",
        ),
        title="Lakeshore Ticket Sorter",
        description=(
            "AI-powered support ticket classification using "
            "fine-tuned DistilBERT. Enter a short English "
            "support message to see scores for all four queues."
        ),
        examples=[
            ["My payment went through twice."],
            ["The bicycle chain keeps slipping."],
            ["There are no available docks at this station."],
            ["I cannot access my account."],
        ],
        article=(
            "Developed for Humber AIGC 5005 - Lab 09. "
            "This educational model was trained on synthetic "
            "support tickets. Predictions require human review."
        ),
        flagging_mode="never",
    )


demo = build_app()


if __name__ == "__main__":
    torch.set_num_threads(8)

    demo.launch()
