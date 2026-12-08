# %% [markdown]
# # Aether-Omni-2 (394M): Colab Data Prep Producer
# Run this notebook on **Google Colab** (CPU runtime is fine — no GPU needed!) to stream, tokenize, and
# upload `250M`-token (`500 MB`) shards **live** into your private Hugging Face repo.
#
# - **Live streaming upload:** Every completed shard is uploaded immediately (`--sync_repo`) and pruned locally
#   (`--prune_uploaded`) so Colab's disk stays under ~1 GB even for `50B` tokens.
# - **Balanced round-robin (`--shards_per_cycle 1`):** Cycles through all 12 Cognitive-Core domains (`DCLM`,
#   `FineWeb-Edu`, `Nemotron`, `FinePDFs`, `Code`, `Math`) so Kaggle can start training immediately without waiting
#   for all `50B` tokens to finish.
#
# **Setup**
# 1. Push `src/ao2_kaggle_max.py` to `GIT_URL` first.
# 2. In Colab left sidebar -> **Secrets (key icon)** -> add `HF_TOKEN` (**write** access) and toggle notebook access ON.
# 3. Click **Runtime -> Run all**.

# %%
HF_REPO          = ""      # "" = <your HF username>/aether-omni-2-max (must match Kaggle notebook!)
GIT_URL          = "https://github.com/a5yt00/Aether-Omni.git"
PREP_TOKENS      = 50e9    # total target across all 12 sources (~200 shards)
SHARD_TOKENS     = 2.5e8   # 250M tokens (~500 MB) per shard upload
SHARDS_PER_CYCLE = 1       # 1 shard per source per pass so all domains appear early
SESSION_HOURS    = 11.0

# %%
!pip install -q datasets tokenizers huggingface_hub psutil

import getpass, os, subprocess, sys, time
T0 = time.time()

try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = getpass.getpass("Enter HF_TOKEN (write access): ")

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

CODE, R = "/content/Aether-Omni", "/content/prep_run"
if os.path.isdir(CODE):
    subprocess.run(["git", "-C", CODE, "pull", "--ff-only", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", GIT_URL, CODE], check=True)
SCRIPT = f"{CODE}/src/ao2_kaggle_max.py"
assert os.path.exists(SCRIPT), f"Push src/ao2_kaggle_max.py to {GIT_URL} first"

# Pull resume checkpoints (tokenizer + state.json + DONE flags, NOT the .bin shards!)
snapshot_download(
    HF_REPO,
    local_dir=R,
    allow_patterns=["data/tokenizer.json", "data/*/state.json", "data/*/DONE", "data/DONE"],
)

# %%
if os.path.exists(f"{R}/data/DONE"):
    print("data: ALL DONE (50B pool complete)!")
else:
    cmd = [
        sys.executable, "-u", SCRIPT, "prep",
        "--out", f"{R}/data",
        "--tokens", str(PREP_TOKENS),
        "--shard_tokens", str(SHARD_TOKENS),
        "--shards_per_cycle", str(SHARDS_PER_CYCLE),
        "--hours", str(SESSION_HOURS),
        "--sync_repo", HF_REPO,
        "--prune_uploaded",
    ]
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"prep exited with code {p.returncode}")
