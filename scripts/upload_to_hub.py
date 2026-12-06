"""Upload the built dataset folder to the Hugging Face Hub.

    huggingface-cli login                                   # once, with a write token
    python scripts/build_hf_dataset.py --out ../eventbound-lit-hf
    python scripts/check_hf_dataset.py ../eventbound-lit-hf
    python scripts/upload_to_hub.py ../eventbound-lit-hf --repo-id yupengtang/eventbound-lit            # dry run
    python scripts/upload_to_hub.py ../eventbound-lit-hf --repo-id yupengtang/eventbound-lit --push     # upload

Without --push the script only lists what would be uploaded. The repository is created public unless --private.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--push", action="store_true", help="actually create the repo and upload")
    ap.add_argument("--message", default="Release EventBound-Lit v1.0")
    args = ap.parse_args()

    files = sorted(p for p in args.folder.rglob("*") if p.is_file())
    if not (args.folder / "README.md").exists():
        raise SystemExit("README.md (dataset card) missing; run build_hf_dataset.py first")
    total = sum(p.stat().st_size for p in files)
    for p in files:
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(args.folder).as_posix()}")
    print(f"{len(files)} files, {total / 1e6:.1f} MB -> datasets/{args.repo_id}")
    if not args.push:
        print("dry run: nothing uploaded (add --push to upload)")
        return

    api = HfApi()
    print("signed in as", api.whoami()["name"])
    api.create_repo(args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    info = api.upload_folder(folder_path=str(args.folder), repo_id=args.repo_id, repo_type="dataset",
                             commit_message=args.message)
    print("uploaded:", info)


if __name__ == "__main__":
    main()
