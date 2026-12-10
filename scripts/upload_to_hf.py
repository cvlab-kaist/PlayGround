"""Upload the released weights and data to the Hugging Face Hub.

    huggingface-cli login            # or export HF_TOKEN
    python scripts/upload_to_hf.py --namespace <user-or-org> --models checkpoints [--private]
    python scripts/upload_to_hf.py --namespace <user-or-org> --data hf_data [--gated]

`--models` creates <namespace>/<prefix>-planner, -predictor and -retrieval-agent and uploads each
folder (written by scripts/export_checkpoint.py) together with its model card from
scripts/model_cards/. `--data` uploads a folder written by scripts/pack_data.py to the dataset
repository <namespace>/<prefix>-data; `--gated` makes visitors accept the dataset card's terms
before downloading.
"""
from __future__ import annotations

import argparse
import os
import shutil

AGENTS = {"planner": "planner", "predictor": "predictor", "retrieval_agent": "retrieval-agent"}


def upload_models(api, a) -> None:
    cards = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cards")
    for folder, suffix in AGENTS.items():
        src = os.path.join(a.models, folder)
        if not os.path.isdir(src):
            print(f"skip {folder}: {src} not found")
            continue
        card = os.path.join(cards, f"{folder}.md")
        if os.path.exists(card):
            shutil.copyfile(card, os.path.join(src, "README.md"))
        repo = f"{a.namespace}/{a.prefix}-{suffix}"
        api.create_repo(repo, repo_type="model", private=a.private, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=src, repo_type="model",
                          commit_message=f"Upload {folder}")
        print(f"uploaded {src} -> https://huggingface.co/{repo}")


def upload_data(api, a) -> None:
    repo = f"{a.namespace}/{a.prefix}-data"
    api.create_repo(repo, repo_type="dataset", private=a.private, exist_ok=True)
    if a.gated:
        api.update_repo_settings(repo, gated="auto", repo_type="dataset")
    # resumable, and splits the ~50 GB into many commits
    api.upload_large_folder(repo_id=repo, folder_path=a.data, repo_type="dataset")
    print(f"uploaded {a.data} -> https://huggingface.co/datasets/{repo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", required=True, help="Hugging Face user or organisation")
    ap.add_argument("--prefix", default="PlayGround", help="repo name prefix")
    ap.add_argument("--models", help="directory holding planner/, predictor/ and retrieval_agent/")
    ap.add_argument("--data", help="directory written by scripts/pack_data.py")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--gated", action="store_true", help="dataset: require accepting the terms")
    a = ap.parse_args()
    if not a.models and not a.data:
        ap.error("give --models and/or --data")

    from huggingface_hub import HfApi

    api = HfApi()
    if a.models:
        upload_models(api, a)
    if a.data:
        upload_data(api, a)


if __name__ == "__main__":
    main()
