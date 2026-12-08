"""Local orchestrator for the Colab (Prep) -> HF Hub -> Kaggle (GPU T4 x2) loop.

Designed to be run manually or on a recurring `/schedule` timer (e.g. every 30-60 min):
1. Checks HF Hub for Colab's uploaded shards (`data/tokenizer.json` + `data/*/train_*.bin`),
   `pretrain/hf/config.json`, and `sft/hf/config.json`.
2. Checks `kaggle kernels status <id>`.
3. When the previous Kaggle session finishes (and >= 2 shards exist on HF Hub), syncs
   `../AO2_Kaggle_Max.ipynb` and triggers `kaggle kernels push -p kaggle_auto`.

Usage:
    python kaggle_auto/orchestrator.py --status-only
    python kaggle_auto/orchestrator.py --hf-repo <user>/aether-omni-2-max
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
META_PATH = os.path.join(HERE, "kernel-metadata.json")
SRC_NB = os.path.join(ROOT, "AO2_Kaggle_Max.ipynb")
DST_NB = os.path.join(HERE, "AO2_Kaggle_Max.ipynb")


def check_hf_state(hf_repo: str):
    token = os.environ.get("HF_TOKEN")
    if not token:
        return {"ok": False, "reason": "HF_TOKEN env var not set (skipping HF Hub check)"}
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        if "/" not in hf_repo:
            me = api.whoami()["name"]
            hf_repo = f"{me}/{hf_repo or 'aether-omni-2-max'}"
        if not api.repo_exists(hf_repo):
            return {"ok": True, "repo": hf_repo, "has_tok": False, "shards": 0, "pretrain_done": False, "sft_done": False}
        files = set(api.list_repo_files(hf_repo))
        shards = sum(1 for f in files if re.match(r"^data/\d+/train_\d+\.bin$", f))
        return {
            "ok": True,
            "repo": hf_repo,
            "has_tok": "data/tokenizer.json" in files,
            "shards": shards,
            "data_done": "data/DONE" in files,
            "pretrain_done": "pretrain/hf/config.json" in files,
            "sft_done": "sft/hf/config.json" in files,
        }
    except Exception as e:
        return {"ok": False, "reason": str(e)}


def run_kaggle(args):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    return p.returncode, (p.stdout + "\n" + p.stderr).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="aether-omni-2-max")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    kernel_id = meta["id"]
    if "YOUR_KAGGLE_USERNAME" in kernel_id:
        print("[SETUP NEEDED] Edit kaggle_auto/kernel-metadata.json and set your real Kaggle username in 'id'.")
        sys.exit(2)

    kaggle_exe = shutil.which("kaggle")
    cred_ok = os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")) or os.path.exists(
        os.path.expanduser("~/.kaggle/access_token")
    )
    if not kaggle_exe:
        print("[SETUP NEEDED] Kaggle CLI not installed. Run: pip install kaggle")
        sys.exit(2)
    if not cred_ok:
        print("[SETUP NEEDED] Kaggle credentials missing. Save kaggle.json to ~/.kaggle/kaggle.json")
        sys.exit(2)

    hf = check_hf_state(args.hf_repo)
    print(f"HF Hub: {json.dumps(hf)}")
    if hf.get("sft_done"):
        print(f"ALL DONE! Final model ready at https://huggingface.co/{hf['repo']}/tree/main/sft/hf")
        return

    rc, status_out = run_kaggle(["kernels", "status", kernel_id])
    print(f"Kaggle [{kernel_id}] (rc={rc}): {status_out}")
    low = status_out.lower()

    if "running" in low or "queued" in low:
        print("Session already active on Kaggle; waiting until next check.")
        return

    if args.status_only:
        return

    if hf.get("ok") and not (hf.get("pretrain_done") or (hf.get("has_tok") and hf.get("shards", 0) >= 2)):
        print("Waiting for Colab to upload data/tokenizer.json and >= 2 shards before launching GPU session.")
        return

    if "quota" in low:
        print("Kaggle weekly GPU quota reached; waiting for Saturday 00:00 UTC reset.")
        return

    # Sync latest notebook and ensure T4 x2 metadata
    shutil.copy2(SRC_NB, DST_NB)
    meta["enable_gpu"] = True
    meta["enable_internet"] = True
    meta["machine_shape"] = "NvidiaTeslaT4"
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if args.dry_run:
        print(f"[DRY RUN] Would run: kaggle kernels push -p {HERE}")
        return

    rc_push, push_out = run_kaggle(["kernels", "push", "-p", HERE])
    print(f"Push (rc={rc_push}): {push_out}")
    if rc_push != 0:
        sys.exit(rc_push)


if __name__ == "__main__":
    main()
