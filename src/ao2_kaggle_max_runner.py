# %% [markdown]
# # Aether-Omni-2 (394M): Max-Resource Continuous Kaggle Runner
# Upgraded from `AO2_Kaggle_Continuous.ipynb` to use Kaggle's maximum resources and token limits:
# - **30 hrs/week GPU (`T4 x2`, 12h sessions)** + **free unlimited CPU prep (`Accelerator = None`, 12h sessions)**.
# - **Rolling 18 GB Shard Window (`MAX_LOCAL_SHARDS = 36`):** Prep 50B+ tokens (~100 GB) into your private HF repo across CPU sessions without overflowing Kaggle's ephemeral disk during GPU training.
# - **Optimized Engine (`src/ao2_kaggle_max.py`):** Eliminates MoE `nonzero()` GPU-CPU syncs, caches sliding-window attention masks, pre-slices LM/MTP heads, prefetches pinned shards asynchronously, and pre-tokenizes SFT data.
# - **Upgraded Mix:** Cognitive-Core pretraining (`DCLM`, `FineWeb-Edu`, `Nemotron-CC`, `FinePDFs-Edu`, `OPC`, `FineMath`) + upgraded SFT (`SmolTalk`, `Tulu-3`, `OpenMathInstruct-2`, `OpenThoughts-114k`).
#
# **Setup**
# 1. Push `src/ao2_kaggle_max.py` to your `GIT_URL` repo first.
# 2. Kaggle Add-ons -> Secrets: `HF_TOKEN` (**write** access). Settings -> Internet **On**.
# 3. **Stage 1 (`Accelerator = None`):** Run `Save & Run All` until `data: done` (free CPU quota).
# 4. **Stage 2–3 (`Accelerator = GPU T4 x2`):** Re-run `Save & Run All` across sessions until `ALL DONE`.

# %%
HF_REPO          = ""      # "" = <your HF username>/aether-omni-2-max (private, created automatically)
GIT_URL          = "https://github.com/a5yt00/Aether-Omni.git"  # must contain src/ao2_kaggle_max.py
TOKENS           = 15e9    # pretrain target (~15B tokens across ~4 weeks on T4x2; extendable before 80%)
PREP_TOKENS      = 50e9    # total unique tokens prepped in HF repo (~100 GB across ~200 shards)
MAX_LOCAL_SHARDS = 36      # ~18 GB downloaded per GPU session (fits safely in Kaggle /tmp)
SESSION_HOURS    = 11.4    # Kaggle kills at 12h; reserve ~36 min for HF pull/push
EXTRA            = []      # optional extra flags, e.g. ["--bf16"] on L4/A100/H100 or ["--bs", "2", "--accum", "128"]

# %%
import os, re, subprocess, sys, time
import torch
T0 = time.time()
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import HfApi, snapshot_download

api = HfApi()
me = api.whoami()
role = me.get("auth", {}).get("accessToken", {}).get("role")
if role == "read":
    raise SystemExit("HF_TOKEN is read-only. Create a WRITE token at https://huggingface.co/settings/tokens")
if "/" not in HF_REPO:
    HF_REPO = f"{me['name']}/{HF_REPO or 'aether-omni-2-max'}"
print(f"HF account: {me['name']} | token role: {role} | repo: {HF_REPO}")
api.create_repo(HF_REPO, private=True, exist_ok=True)

CODE, R = "/tmp/Aether-Omni", "/tmp/run"
if os.path.isdir(CODE):
    subprocess.run(["git", "-C", CODE, "pull", "--ff-only", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", GIT_URL, CODE], check=True)

SCRIPT = f"{CODE}/src/ao2_kaggle_max.py"
if not os.path.exists(SCRIPT):
    local_alt = "/kaggle/working/src/ao2_kaggle_max.py"
    if os.path.exists(local_alt):
        SCRIPT = local_alt
    else:
        raise FileNotFoundError(f"Push src/ao2_kaggle_max.py to {GIT_URL} first (missing at {SCRIPT})")

GPUS = torch.cuda.device_count()
files = lambda: set(api.list_repo_files(HF_REPO))
hours_left = lambda: SESSION_HOURS - (time.time() - T0) / 3600


def pull(*patterns):
    snapshot_download(HF_REPO, local_dir=R, allow_patterns=list(patterns))


def push(sub):
    if os.path.isdir(f"{R}/{sub}"):
        api.upload_folder(repo_id=HF_REPO, folder_path=f"{R}/{sub}", path_in_repo=sub, ignore_patterns=["*.tmp"])
        print(f"uploaded {sub}/ to {HF_REPO}")


def run(mode, *args):
    launcher = [sys.executable] if mode == "prep" else ["torchrun", f"--nproc_per_node={GPUS}"]
    cmd = launcher + [SCRIPT, mode, *args]
    if mode != "prep":
        cmd += ["--hours", f"{hours_left():.2f}", *EXTRA]
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"{mode} exited with code {p.returncode}")


def select_rolling_shards(repo_files, step_seed: int, max_shards: int):
    """Interleave shards by (shard_idx, source_dir) and rotate a proportional window across sessions."""
    shards = [f for f in repo_files if re.match(r"^data/\d+/train_\d+\.bin$", f)]
    shards.sort(key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), int(p.split("/")[1])))
    if len(shards) <= max_shards:
        return shards
    start = (step_seed * max_shards) % len(shards)
    return [shards[(start + i) % len(shards)] for i in range(max_shards)]


print(f"GPUs: {GPUS} | repo files: {len(files())}")

# %% [markdown]
# ## Stage 1: Data Prep (fallback only — Colab Producer handles this!)

# %%
repo_files = files()
shard_count = sum(1 for f in repo_files if re.match(r"^data/\d+/train_\d+\.bin$", f))
has_tok = "data/tokenizer.json" in repo_files
print(f"HF Hub status: tokenizer={has_tok} | shards={shard_count} | data/DONE={'data/DONE' in repo_files}")

if "data/DONE" not in repo_files and not GPUS:
    pull("data/tokenizer.json", "data/*/state.json", "data/*/DONE")
    try:
        run(
            "prep",
            "--out", f"{R}/data",
            "--tokens", str(PREP_TOKENS),
            "--shards_per_cycle", "1",
            "--hours", f"{hours_left():.2f}",
            "--sync_repo", HF_REPO,
            "--prune_uploaded",
        )
    finally:
        pass
elif "data/DONE" in repo_files:
    print("data: done")
else:
    print(f"data: {shard_count} shards available on HF Hub (Colab streams more while GPU trains)")

# %% [markdown]
# ## Stage 2: Max-Throughput Pretraining (GPU T4 x2, rolling shard window)

# %%
repo_files = files()
shard_count = sum(1 for f in repo_files if re.match(r"^data/\d+/train_\d+\.bin$", f))
if GPUS and "data/tokenizer.json" in repo_files and shard_count >= 2 and "pretrain/hf/config.json" not in repo_files and hours_left() > 0.6:
    pull("data/tokenizer.json", "pretrain/ckpt.pt", "pretrain/tokenizer.json")
    step_seed = 0
    ckpt_path = f"{R}/pretrain/ckpt.pt"
    if os.path.exists(ckpt_path):
        step_seed = torch.load(ckpt_path, map_location="cpu").get("step", 0) // 500
    shard_window = select_rolling_shards(repo_files, step_seed, MAX_LOCAL_SHARDS)
    print(f"Pulling {len(shard_window)}/{shard_count} rolling shards (~{len(shard_window)*0.5:.1f} GB) for this session...")
    pull(*shard_window)
    resume = ["--resume", ckpt_path] if os.path.exists(ckpt_path) else []
    try:
        run("pretrain", "--data", f"{R}/data", "--out", f"{R}/pretrain", "--tokens", str(TOKENS), *resume)
    finally:
        push("pretrain")
elif "data/tokenizer.json" not in repo_files or shard_count < 2:
    print(f"pretrain waits for Colab prep (tokenizer={'data/tokenizer.json' in repo_files}, shards={shard_count}, need >=2)")
elif not GPUS:
    print("no GPU: switch Accelerator to GPU T4 x2 and run again")
else:
    print("pretrain: done")

# %% [markdown]
# ## Stage 3: Upgraded Chat & Instruction SFT (4,000 steps)

# %%
repo_files = files()
if GPUS and "pretrain/hf/config.json" in repo_files and "sft/hf/config.json" not in repo_files and hours_left() > 0.6:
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
else:
    print(f"Not finished ({hours_left():.1f}h of session budget left). Save Version -> Save & Run All again.")
