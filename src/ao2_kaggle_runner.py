# %% [markdown]
# # Aether-Omni-2: continuous Kaggle run
# Every **Save Version -> Save & Run All** continues exactly where the last run stopped:
# data prep -> pretraining (multi-session) -> chat SFT -> done. Progress lives in a private Hugging Face repo,
# so nothing depends on attaching old outputs.
#
# **One-time setup**
# 1. Add-ons -> Secrets: `HF_TOKEN` (a Hugging Face token with **write** access). Settings: Internet **On**.
# 2. Accept the terms on HF for `trendmicro-ailab/Primus-FineWeb`.
# 3. **Run with Accelerator = None until it prints `data: done`**: data prep is CPU-only (no GPU quota) and
#    resumes across runs, so it may take a few sessions.
# 4. Switch Accelerator to **GPU T4 x2** and re-run (Save & Run All) until it prints `ALL DONE`.

# %%
HF_REPO       = ""      # "" = <your HF username>/aether-omni-2-run (private, created automatically)
GIT_URL       = "https://github.com/a5yt00/Aether-Omni.git"  # must contain src/ao2_kaggle.py (push first!)
TOKENS        = 1.2e9   # pretraining tokens. Read tok/s from the log, then set tok/s * seconds you can afford
PREP_TOKENS   = 5e9     # tokens written by prep (~10 GB); enough that TOKENS can grow without repeating data
SESSION_HOURS = 11.0    # Kaggle kills at 12h; the last hour is for downloads/uploads
EXTRA         = []      # extra train flags, e.g. ["--bs", "4", "--accum", "64"] if out of memory

# %%
import os, subprocess, sys, time
import torch
T0 = time.time()
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import HfApi, snapshot_download

api = HfApi()
me = api.whoami()  # the account HF_TOKEN belongs to (may differ from your GitHub name)
role = me.get("auth", {}).get("accessToken", {}).get("role")
if role == "read":
    raise SystemExit("HF_TOKEN is read-only. Create a token with WRITE access at "
                     "https://huggingface.co/settings/tokens and update the Kaggle secret.")
if "/" not in HF_REPO:  # "" or a bare name -> put it under the token's account
    HF_REPO = f"{me['name']}/{HF_REPO or 'aether-omni-2-run'}"
print(f"HF account: {me['name']} | token role: {role} | repo: {HF_REPO}")
api.create_repo(HF_REPO, private=True, exist_ok=True)
CODE, R = "/tmp/Aether-Omni", "/tmp/run"  # big files stay off /kaggle/working (20 GB output cap)
if os.path.isdir(CODE):  # interactive session re-run: pick up the latest fixes
    subprocess.run(["git", "-C", CODE, "pull", "--ff-only", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", GIT_URL, CODE], check=True)
SCRIPT = f"{CODE}/src/ao2_kaggle.py"
GPUS = torch.cuda.device_count()
files = lambda: set(api.list_repo_files(HF_REPO))
hours_left = lambda: SESSION_HOURS - (time.time() - T0) / 3600


def pull(*patterns):
    snapshot_download(HF_REPO, local_dir=R, allow_patterns=list(patterns))


def push(sub):
    if os.path.isdir(f"{R}/{sub}"):  # *.tmp = half-written file, never upload it
        api.upload_folder(repo_id=HF_REPO, folder_path=f"{R}/{sub}", path_in_repo=sub, ignore_patterns=["*.tmp"])
        print(f"uploaded {sub}/ to {HF_REPO}")


def run(mode, *args):
    launcher = [sys.executable] if mode == "prep" else ["torchrun", f"--nproc_per_node={GPUS}"]
    cmd = launcher + [SCRIPT, mode, *args]
    if mode != "prep":
        cmd += ["--hours", f"{hours_left():.2f}", *EXTRA]
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:  # stream the child's log into the notebook
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"{mode} exited with code {p.returncode}")


print(f"GPUs: {GPUS} | repo files: {len(files())}")

# %% [markdown]
# ## Stage 1: data (run with Accelerator = None)

# %%
if "data/DONE" not in files():  # prep is resumable: each run continues from data/state.json
    if GPUS:
        print("WARNING: prepping data on a GPU session burns GPU quota. Accelerator=None is free.")
    pull("data/tokenizer.json", "data/*/state.json", "data/*/DONE")  # resume points only, not the shards
    try:
        run("prep", "--out", f"{R}/data", "--tokens", str(PREP_TOKENS), "--hours", f"{hours_left():.2f}")
    finally:
        push("data")
    if "data/DONE" not in files():
        print("data: not finished yet. Save & Run All again (keep Accelerator = None).")
else:
    print("data: done")

# %% [markdown]
# ## Stage 2: pretraining (GPU, resumes across sessions)

# %%
if GPUS and "data/DONE" in files() and "pretrain/hf/config.json" not in files() and hours_left() > 0.5:
    pull("data/*", "pretrain/ckpt.pt", "pretrain/tokenizer.json")
    resume = ["--resume", f"{R}/pretrain/ckpt.pt"] if os.path.exists(f"{R}/pretrain/ckpt.pt") else []
    try:
        run("pretrain", "--data", f"{R}/data", "--out", f"{R}/pretrain", "--tokens", str(TOKENS), *resume)
    finally:
        push("pretrain")  # upload whatever was saved, even if training crashed
elif "data/DONE" not in files():
    print("pretrain waits for data prep to finish")
elif not GPUS:
    print("no GPU: switch Accelerator to GPU T4 x2 and run again")
else:
    print("pretrain: done")

# %% [markdown]
# ## Stage 3: chat SFT (starts in the same session if time is left)

# %%
if GPUS and "pretrain/hf/config.json" in files() and "sft/hf/config.json" not in files() and hours_left() > 0.5:
    pull("pretrain/ckpt.pt", "pretrain/tokenizer.json", "sft/ckpt.pt", "sft/tokenizer.json")
    start = (["--resume", f"{R}/sft/ckpt.pt"] if os.path.exists(f"{R}/sft/ckpt.pt")
             else ["--init", f"{R}/pretrain/ckpt.pt"])
    try:
        run("sft", "--out", f"{R}/sft", "--tok", f"{R}/pretrain/tokenizer.json", *start)
    finally:
        push("sft")

# %%
if "sft/hf/config.json" in files():
    print(f"ALL DONE. Final model: https://huggingface.co/{HF_REPO}/tree/main/sft/hf")
    print("Chat (interactive session): python src/ao2_kaggle.py chat --resume <run>/sft/ckpt.pt")
else:
    print(f"Not finished ({hours_left():.1f}h of session budget left). Save Version -> Save & Run All again.")
