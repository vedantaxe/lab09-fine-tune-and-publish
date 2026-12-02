"""Generate the Hugging Face model card."""

import json
from pathlib import Path

MODEL_ID = "vedantaxe/lakeshore-ticket-sorter"
BASE_MODEL = "distilbert/distilbert-base-uncased"


def build_model_card(results: dict) -> str:
    """Generate a model card from final evaluation results."""
    selected = results["selected_model"]
    validation = results["validation"]
    test = results["test"]
    own = results["own_messages"]

    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {BASE_MODEL}",
        "pipeline_tag: text-classification",
        "library_name: transformers",
        "language:",
        "- en",
        "tags:",
        "- distilbert",
        "- text-classification",
        "- customer-support",
        "- synthetic-data",
        "---",
        "",
        "# Lakeshore Ticket Sorter",
        "",
        "A fine-tuned DistilBERT model for classifying English",
        "bike-share customer support tickets.",
        "",
        "Developed for Humber College AIGC 5005, Lab 09.",
        "",
        "## Intended use",
        "",
        "The model suggests one of four customer support queues:",
        "",
        "- account: login, registration and account issues.",
        "- bike_fault: mechanical and bicycle-related problems.",
        "- billing: payments, charges and refunds.",
        "- station: docking and station-related problems.",
        "",
        "This educational prototype assists human support staff.",
        "It is not intended to replace human judgment.",
        "",
        "## Training data",
        "",
        "The dataset contains 1,200 synthetic support tickets",
        "generated using tickets_data.py.",
        "",
        "The stratified dataset splits were:",
        "",
        "- Training pool: 720 tickets.",
        "- Validation set: 240 tickets.",
        "- Held-out test set: 240 tickets.",
        "",
        "Experiments used training sizes of 50, 100 and 300",
        "tickets across random seeds 11, 22 and 33.",
        "",
        "The selected model used full fine-tuning.",
        "",
        f"- Base model: {BASE_MODEL}",
        f"- Training tickets: {selected['train_size']}",
        f"- Random seed: {selected['seed']}",
        f"- Batch size: {selected['batch_size']}",
        f"- Learning rate: {selected['learning_rate']}",
        f"- Maximum epochs: {selected['epochs']}",
        f"- Selected epoch: {selected['best_epoch']}",
        f"- Trainable parameters: {selected['trainable_parameters']:,}",
        "- Maximum sequence length: 64 tokens.",
        "- Optimizer: AdamW.",
        "- Training device: CPU.",
        "",
        "Model selection used validation accuracy only.",
        "The test set was not used for model tuning.",
        "",
        "## Results",
        "",
        "All compared methods used the same 300 training",
        "tickets sampled with seed 22.",
        "",
        "| Method | Validation accuracy | Test accuracy | Macro F1 |",
        "|---|---:|---:|---:|",
    ]

    methods = [
        ("Majority", "majority", "majority"),
        ("TF-IDF", "tfidf", "tfidf"),
        ("DistilBERT", "full", "distilbert"),
    ]

    for name, val_key, test_key in methods:
        val_acc = validation[val_key]["accuracy"]
        test_acc = test[test_key]["accuracy"]
        test_f1 = test[test_key]["macro_f1"]

        lines.append(f"| {name} | {val_acc:.4f} | {test_acc:.4f} | {test_f1:.4f} |")

    lines.extend(
        [
            "",
            "### External message evaluation",
            "",
            "A separate set of 40 messages was excluded from",
            "training and model selection.",
            "",
            "| Method | Accuracy | Macro F1 |",
            "|---|---:|---:|",
        ]
    )

    for name, _, test_key in methods:
        accuracy = own[test_key]["accuracy"]
        macro_f1 = own[test_key]["macro_f1"]

        lines.append(f"| {name} | {accuracy:.4f} | {macro_f1:.4f} |")

    lines.extend(
        [
            "",
            "DistilBERT achieved a modest improvement over TF-IDF",
            "on the synthetic test set and a larger improvement",
            "on the external message set.",
            "",
            "## Limitations",
            "",
            "- The 40 external evaluation messages were generated using ChatGPT.",
            "- They were retained without independent student rewriting.",
            "- The external results do not satisfy the independent-authorship requirement.",
            "- External evaluation results should therefore be treated as preliminary.",
            "- The selected 300 training rows contain 288 unique message texts.",
            "- 28 validation rows and 25 test rows exactly match training texts.",
            "- This text overlap may inflate estimated generalization performance.",
            "",
            "- Training tickets contain invented synthetic text.",
            "- Repeated templates may inflate performance.",
            "- The external evaluation contains only 40 messages.",
            "- Real customer support performance is not established.",
            "- Ambiguous and multi-topic tickets may be misclassified.",
            "- The model is intended for English-language messages.",
            "- Inputs longer than 64 tokens are truncated.",
            "- Probability scores may not be calibrated.",
            "- Human review is recommended before operational use.",
            "",
            "## Usage",
            "",
            "Load the model using the Transformers library.",
            "",
            f"Model repository: {MODEL_ID}",
            "",
            "## License",
            "",
            "Apache 2.0, consistent with the base DistilBERT model.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    """Save the generated model card."""
    results = json.loads(Path("reports/final.json").read_text(encoding="utf-8"))

    card = build_model_card(results)

    output = Path("model/README.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(card, encoding="utf-8")

    print(f"Model card saved: {output}")
    print("[PASS] Model card generated successfully")


if __name__ == "__main__":
    main()
