"""Publish the trained model to the Hugging Face Hub."""

from pathlib import Path

from huggingface_hub import HfApi

from share import MODEL_ID
from share import main as generate_model_card

MODEL_DIR = Path("model")


def publish_model() -> str:
    """Upload the model, tokenizer and model card."""
    generate_model_card()

    required_files = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "README.md",
    )

    for filename in required_files:
        path = MODEL_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

    api = HfApi()

    account = api.whoami()
    username = account["name"]

    print(f"Authenticated user: {username}")

    if username != MODEL_ID.split("/")[0]:
        raise RuntimeError("Authenticated account does not match model owner.")

    api.create_repo(
        repo_id=MODEL_ID,
        repo_type="model",
        private=False,
        exist_ok=True,
    )

    print(f"Model repository ready: {MODEL_ID}")
    print("Uploading trained model and tokenizer...")

    api.upload_folder(
        folder_path=str(MODEL_DIR),
        repo_id=MODEL_ID,
        repo_type="model",
        allow_patterns=list(required_files),
        commit_message=("Publish fine-tuned Lakeshore ticket classifier"),
    )

    info = api.model_info(MODEL_ID)

    if info.private:
        raise RuntimeError("Model repository is not public.")

    url = f"https://huggingface.co/{MODEL_ID}"

    print("\n[PASS] Model uploaded successfully")
    print("[PASS] Public repository verified")
    print(f"Model URL: {url}")

    return url


if __name__ == "__main__":
    publish_model()
