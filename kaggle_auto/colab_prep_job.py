"""Remote Colab job executed via `colab run -s ao2-prep --timeout 0 --env HF_TOKEN=...`.

Streams Cognitive-Core pretraining datasets on Colab CPU, tokenizes them, and uploads
each 250M-token (500 MB) shard live to HF Hub while pruning local shards.
"""

import argparse
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="aether-omni-2-max")
    ap.add_argument("--git-url", default="https://github.com/a5yt00/Aether-Omni.git")
    ap.add_argument("--tokens", type=float, default=50e9)
    ap.add_argument("--shard-tokens", type=float, default=2.5e8)
    ap.add_argument("--shards-per-cycle", type=int, default=1)
    ap.add_argument("--hours", type=float, default=11.0)
    args = ap.parse_args()

    assert os.environ.get("HF_TOKEN"), "Pass --env HF_TOKEN=<write_token> to colab run"

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "datasets", "tokenizers", "huggingface_hub", "psutil"],
        check=True,
    )

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    me = api.whoami()
    hf_repo = args.hf_repo
    if "/" not in hf_repo:
        hf_repo = f"{me['name']}/{hf_repo or 'aether-omni-2-max'}"
    api.create_repo(hf_repo, private=True, exist_ok=True)
    print(f"Colab Prep -> HF repo: {hf_repo}", flush=True)

    code_dir, run_dir = "/content/Aether-Omni", "/content/prep_run"
    if os.path.isdir(code_dir):
        subprocess.run(["git", "-C", code_dir, "pull", "--ff-only", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", args.git_url, code_dir], check=True)

    snapshot_download(
        hf_repo,
        local_dir=run_dir,
        allow_patterns=["data/tokenizer.json", "data/*/state.json", "data/*/DONE", "data/DONE"],
    )
    if os.path.exists(f"{run_dir}/data/DONE"):
        print("data: ALL DONE!", flush=True)
        return

    cmd = [
        sys.executable,
        "-u",
        f"{code_dir}/src/ao2_kaggle_max.py",
        "prep",
        "--out",
        f"{run_dir}/data",
        "--tokens",
        str(args.tokens),
        "--shard_tokens",
        str(args.shard_tokens),
        "--shards_per_cycle",
        str(args.shards_per_cycle),
        "--hours",
        str(args.hours),
        "--sync_repo",
        hf_repo,
        "--prune_uploaded",
    ]
    print(" ".join(cmd), flush=True)
    # Child stdout bypasses the Jupyter kernel's capture; relay it so `colab run` logs show progress.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
