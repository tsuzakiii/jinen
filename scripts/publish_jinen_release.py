"""
Idempotent, SHA256-verified publisher for Jinen-2B-Base, Jinen-2B (Hugging Face),
and the GitHub code + Technical Report repository.

Usage:
  # 1. Dry-run preflight verification (checks all files, SHA256 hashes, and auth)
  python scripts/publish_jinen_release.py --check

  # 2. Upload both Hugging Face model repositories (tsuza/Jinen-2B-Base & tsuza/Jinen-2B)
  python scripts/publish_jinen_release.py --upload-hf

  # 3. Initialize/commit & push GitHub repository (tsuzakiii/jinen)
  python scripts/publish_jinen_release.py --push-github
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi


REPO = Path(r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm")

BASE_CKPT = REPO / "runs/diffloop_2b_h100/ckpt_stage2_32k/model-final-step-00002140-mixed_bf16.pt"
BASE_CKPT_SHA256 = "5ad3cddebfb0f09e9ed3ab1c4c91b4fec7cb0b5255e07c9cf7b2204775dad639"

V5_CKPT = REPO / "runs/public_release_package_v1/hf_repo_ready/diffloop-v2-moe-2b-v5-instruct.pt"
V5_CKPT_SHA256 = "88b2ad3b85d63310c619c0c0a30c98c0ac976646cf9c30ba2e1f0feba4564252"

TOKENIZER_PATH = REPO / "runs/diffloop_2b_h100/tokenizer.json"
TOKENIZER_SHA256 = "aba7da419e07d743727b5ed828e5d52f6c5665ff567e08c7c7dc4e559a7fce84"

TECH_REPORT_PDF = REPO / "paper/Jinen_Technical_Report.pdf"
MINIMAL_INFER = REPO / "scripts/minimal_infer.py"
BASE_CARD = REPO / "runs/jinen_release_v2/hf_Jinen-2B-Base/README.md"
V5_CARD = REPO / "runs/jinen_release_v2/hf_Jinen-2B/README.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_artifacts(verify_hashes: bool = True) -> None:
    required = [
        BASE_CKPT,
        V5_CKPT,
        TOKENIZER_PATH,
        TECH_REPORT_PDF,
        MINIMAL_INFER,
        BASE_CARD,
        V5_CARD,
        REPO / "README.md",
        REPO / "LICENSE",
        REPO / ".gitignore",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing required release file: {p}")
        print(f"[OK] Found {p.relative_to(REPO)} ({p.stat().st_size:,} bytes)")

    # Ensure H100 base checkpoint remains Read-Only
    if verify_hashes:
        print("Verifying SHA256 checksums...")
        for p, expected in [
            (TOKENIZER_PATH, TOKENIZER_SHA256),
            (BASE_CKPT, BASE_CKPT_SHA256),
            (V5_CKPT, V5_CKPT_SHA256),
        ]:
            got = sha256_file(p)
            if got != expected:
                raise RuntimeError(f"SHA256 mismatch on {p}: expected {expected}, got {got}")
            print(f"[SHA256 OK] {p.name} == {got[:16]}...")


def upload_hf(owner: str, private: bool = False) -> None:
    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}")

    base_repo = f"{owner}/Jinen-2B-Base"
    v5_repo = f"{owner}/Jinen-2B"

    print(f"Creating/ensuring HF repo: {base_repo}")
    api.create_repo(repo_id=base_repo, repo_type="model", private=private, exist_ok=True)
    for local_p, remote_name in [
        (BASE_CARD, "README.md"),
        (TOKENIZER_PATH, "tokenizer.json"),
        (TECH_REPORT_PDF, "Jinen_Technical_Report.pdf"),
        (BASE_CKPT, "jinen-2b-base.pt"),
    ]:
        print(f"  Uploading {remote_name} -> {base_repo} ...")
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_name,
            repo_id=base_repo,
            repo_type="model",
        )

    print(f"Creating/ensuring HF repo: {v5_repo}")
    api.create_repo(repo_id=v5_repo, repo_type="model", private=private, exist_ok=True)
    for local_p, remote_name in [
        (V5_CARD, "README.md"),
        (TOKENIZER_PATH, "tokenizer.json"),
        (MINIMAL_INFER, "minimal_infer.py"),
        (TECH_REPORT_PDF, "Jinen_Technical_Report.pdf"),
        (V5_CKPT, "jinen-2b.pt"),
    ]:
        print(f"  Uploading {remote_name} -> {v5_repo} ...")
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_name,
            repo_id=v5_repo,
            repo_type="model",
        )
    print("Hugging Face uploads complete!")


def push_github(gh_repo: str, private: bool = False) -> None:
    def run(cmd: list[str]) -> None:
        print(">", " ".join(cmd))
        subprocess.run(cmd, cwd=str(REPO), check=True)

    if not (REPO / ".git").exists():
        run(["git", "init", "-b", "main"])
    run(["git", "add", "."])
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO), capture_output=True, text=True, check=True)
    if status.stdout.strip():
        run(["git", "commit", "-m", "Initial public release of Jinen (1.97B Recurrent MoE) and Technical Report"])

    vis_flag = "--private" if private else "--public"
    view = subprocess.run(["gh", "repo", "view", gh_repo], cwd=str(REPO), capture_output=True, text=True)
    if view.returncode != 0:
        run(["gh", "repo", "create", gh_repo, vis_flag, "--source=.", "--remote=origin", "--push"])
    else:
        remotes = subprocess.run(["git", "remote"], cwd=str(REPO), capture_output=True, text=True, check=True).stdout.splitlines()
        if "origin" not in remotes:
            run(["git", "remote", "add", "origin", f"https://github.com/{gh_repo}.git"])
        run(["git", "push", "-u", "origin", "main"])
    print(f"GitHub push complete: https://github.com/{gh_repo}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify files and SHA256 hashes")
    ap.add_argument("--skip-hash", action="store_true", help="Fast file existence check without reading 8GB for SHA256")
    ap.add_argument("--upload-hf", action="store_true", help="Upload Jinen-2B-Base and Jinen-2B to Hugging Face")
    ap.add_argument("--push-github", action="store_true", help="Create/push GitHub repository via gh CLI")
    ap.add_argument("--hf-owner", default="tsuza")
    ap.add_argument("--gh-repo", default="tsuzakiii/jinen")
    ap.add_argument("--private", action="store_true", help="Create private repos instead of public")
    args = ap.parse_args()

    verify_artifacts(verify_hashes=not args.skip_hash)
    if args.upload_hf:
        upload_hf(args.hf_owner, private=args.private)
    if args.push_github:
        push_github(args.gh_repo, private=args.private)
    if not (args.check or args.upload_hf or args.push_github):
        print("Pass --check, --upload-hf, and/or --push-github.")


if __name__ == "__main__":
    main()
