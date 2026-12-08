"""Local orchestrator for the automated Colab (Data Prep) -> HF Hub -> Kaggle (GPU T4 x2) loop.

Designed to be run manually or on a recurring `/schedule` timer (e.g. every 30-60 min):
1. Checks HF Hub for `data/tokenizer.json`, shard count, `data/DONE`, `pretrain/hf/config.json`,
   and `sft/hf/config.json`.
2. Colab Producer (`colab` CLI): If `data/DONE` is not yet on HF Hub and session `ao2-prep` is not
   BUSY, launches `colab run -s ao2-prep --timeout 0 --env HF_TOKEN=... colab_prep_job.py`
   in the background (logs to `kaggle_auto/colab_prep.log`).
3. Kaggle Consumer (`kaggle` CLI): Once `data/tokenizer.json` and >= 2 shards exist on HF Hub,
   checks `kaggle kernels status <id>` and pushes `kaggle_auto/` (`GPU T4 x2`) whenever idle.

Usage:
    python kaggle_auto/orchestrator.py --status-only
    python kaggle_auto/orchestrator.py --hf-repo aether-omni-2-max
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
COLAB_JOB = os.path.join(HERE, "colab_prep_job.py")
COLAB_LOG = os.path.join(HERE, "colab_prep.log")


def get_hf_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def check_hf_state(hf_repo: str):
    token = get_hf_token()
    if not token:
        return {"ok": False, "reason": "HF_TOKEN not set in env or ~/.cache/huggingface/token"}
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        if "/" not in hf_repo:
            me = api.whoami()["name"]
            hf_repo = f"{me}/{hf_repo or 'aether-omni-2-max'}"
        if not api.repo_exists(hf_repo):
            return {
                "ok": True,
                "repo": hf_repo,
                "has_tok": False,
                "shards": 0,
                "data_done": False,
                "pretrain_done": False,
                "sft_done": False,
            }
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


def run_cmd(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout + "\n" + p.stderr).strip()


def manage_colab_prep(hf_repo: str, status_only: bool, dry_run: bool):
    colab_exe = shutil.which("colab")
    if not colab_exe:
        print("Colab CLI not installed (`pip install google-colab-cli`). Skipping Colab stage.")
        return

    rc, out = run_cmd([colab_exe, "status", "-s", "ao2-prep"])
    print(f"Colab [ao2-prep] (rc={rc}): {out}")
    if rc == 0 and "busy" in out.lower():
        print("Colab prep session already BUSY; leaving running.")
        return
    if status_only:
        return
    hf_token = get_hf_token()
    if not hf_token:
        print("[SETUP NEEDED] Run `hf auth login` (or set User env HF_TOKEN) before launching Colab prep.")
        return

    cmd = [
        colab_exe,
        "run",
        "-s",
        "ao2-prep",
        "--timeout",
        "0",
        "--env",
        f"HF_TOKEN={hf_token}",
        COLAB_JOB,
        "--hf-repo",
        hf_repo,
    ]
    if dry_run:
        print("[DRY RUN] Would launch detached Colab prep job: colab run -s ao2-prep ...")
        return

    logf = open(COLAB_LOG, "a", encoding="utf-8")
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, **kwargs)
    print(f"Launched background Colab prep (PID={proc.pid}), log -> {COLAB_LOG}")


def manage_kaggle_train(hf: dict, status_only: bool, dry_run: bool):
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    kernel_id = meta["id"]
    if "YOUR_KAGGLE_USERNAME" in kernel_id:
        print("[SETUP NEEDED] Edit kaggle_auto/kernel-metadata.json and set your real Kaggle username in 'id'.")
        return False

    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        print("[SETUP NEEDED] Kaggle CLI not installed (`pip install kaggle`).")
        return False

    rc, status_out = run_cmd([kaggle_exe, "kernels", "status", kernel_id])
    if rc != 0 and ("unauthorized" in status_out.lower() or "could not find" in status_out.lower()):
        print(f"[SETUP NEEDED] Kaggle credentials missing or invalid: {status_out}")
        return False
    print(f"Kaggle [{kernel_id}] (rc={rc}): {status_out}")
    low = status_out.lower()

    if "running" in low or "queued" in low:
        print("Kaggle GPU session already active; waiting until next check.")
        return True
    if status_only:
        return True
    if hf.get("ok") and not (hf.get("pretrain_done") or (hf.get("has_tok") and hf.get("shards", 0) >= 2)):
        print("Kaggle waiting for Colab to upload data/tokenizer.json and >= 2 shards.")
        return True
    if "quota" in low:
        print("Kaggle weekly GPU quota reached; waiting for Saturday 00:00 UTC reset.")
        return True

    shutil.copy2(SRC_NB, DST_NB)
    meta["enable_gpu"] = True
    meta["enable_internet"] = True
    meta["machine_shape"] = "NvidiaTeslaT4"
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if dry_run:
        print(f"[DRY RUN] Would run: kaggle kernels push -p {HERE}")
        return True

    rc_push, push_out = run_cmd([kaggle_exe, "kernels", "push", "-p", HERE, "--accelerator", "NvidiaTeslaT4"])
    print(f"Kaggle push (rc={rc_push}): {push_out}")
    return rc_push == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="aether-omni-2-max")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-colab", action="store_true")
    ap.add_argument("--skip-kaggle", action="store_true")
    args = ap.parse_args()

    hf = check_hf_state(args.hf_repo)
    print(f"HF Hub: {json.dumps(hf)}")
    if hf.get("sft_done"):
        print(f"ALL DONE! Final model ready at https://huggingface.co/{hf['repo']}/tree/main/sft/hf")
        return

    if not args.skip_colab and not hf.get("data_done"):
        manage_colab_prep(args.hf_repo, args.status_only, args.dry_run)

    if not args.skip_kaggle:
        ok = manage_kaggle_train(hf, args.status_only, args.dry_run)
        if not ok:
            sys.exit(2)


if __name__ == "__main__":
    main()
