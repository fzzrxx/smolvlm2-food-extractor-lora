import os
from huggingface_hub import HfApi, create_repo, login

from config import OUTPUT_DIR, HF_REPO_ID


def upload_model_to_hub():
    """Upload the fine-tuned model folder to the Hugging Face Hub."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN environment variable not set. "
            "Copy .env.example to .env and add your token."
        )

    login(token=hf_token)

    api = HfApi()
    create_repo(HF_REPO_ID, repo_type="model", exist_ok=True)
    print(f"[INFO] Repo ready: https://huggingface.co/{HF_REPO_ID}")

    api.upload_folder(
        folder_path=f"./{OUTPUT_DIR}/",
        repo_id=HF_REPO_ID,
        repo_type="model",
    )
    print(f"[INFO] Upload complete → https://huggingface.co/{HF_REPO_ID}")


if __name__ == "__main__":
    upload_model_to_hub()
