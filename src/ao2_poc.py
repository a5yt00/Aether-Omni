# %% [markdown]
# # 🌀 Aether-Omni-2 (AO-2) — Proof-of-Concept Foundation Model
#
# **Paper:** Unified Omnimodal Architecture with Latent Compression, Sparse Attention & Hardware-Aligned Expert Routing
#
# This notebook trains a **~250M parameter** AO-2 model **from scratch** on mixed coding + cybersecurity data.
#
# ### Architecture (POC Scale)
# | Component | Description |
# |-----------|-------------|
# | **Multi-Head Latent Attention (MLA)** | KV compression into low-dim latent space → 90% KV-cache reduction |
# | **3:1 Sparse / Global Interleaving** | 3 local-window layers + 1 global layer per cycle (16 layers = 4 full cycles) |
# | **Node-Bound MoE** | 1 shared expert + 8 routed experts with SwiGLU gating |
# | **Multi-Token Prediction (MTP)** | Joint x_{t+1} and x_{t+2} prediction |
# | **RMSNorm + QK-Norm** | Training stability (no loss spikes) |
# | **RoPE** | Rotary Positional Encoding |
#
# ### Datasets
# | Dataset | Source | Samples | Domain |
# |---------|--------|---------|--------|
# | CodeAlpaca-20k | HuggingFace | ~20K | Code instructions |
# | Python Code Instructions 18k | HuggingFace | ~18K | Python-specific |
# | Heimdall v1.1 | HuggingFace | ~21K | Cybersecurity |
# | Trendyol Cybersecurity | HuggingFace | ~53K | Security (200+ domains) |
# | DeepMind Code Contests | HF / Kaggle | ~13K | Competitive programming |

# %%
# ══════════════════════════════════════════════════════════════
#  INSTALL DEPENDENCIES & IMPORTS
# ══════════════════════════════════════════════════════════════
!pip install -q torch datasets tokenizers accelerate matplotlib tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import math, os, time, json, random
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings("ignore")

torch.manual_seed(42)
random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
if device.type == "cuda":
    num_gpus = torch.cuda.device_count()
    print(f"GPUs available: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# %% [markdown]
# ## 📦 Part 1 — Dataset Loading (HuggingFace + Kaggle)
#
# We load instruction-style datasets from **HuggingFace** and flatten them
# into a raw text corpus for causal language-model pre-training.

# %%
# ──────────────────────────────────────────────────────────────
#  LOAD DATASETS
# ──────────────────────────────────────────────────────────────

def safe_load(name, split="train"):
    """Load a HuggingFace dataset with error handling."""
    try:
        ds = load_dataset(name, split=split)
        print(f"  ✅ {name}: {len(ds)} samples")
        return ds
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        return None

print("Loading coding datasets ...")
code_alpaca   = safe_load("sahil2801/CodeAlpaca-20k")
python_code   = safe_load("iamtarun/python_code_instructions_18k_alpaca")

print("\nLoading cybersecurity datasets ...")
cyber_heimdall  = safe_load("AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1")
cyber_trendyol  = safe_load("Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset")

print("\nLoading competitive-programming dataset (Kaggle mirror) ...")
code_contests = safe_load("deepmind/code_contests")

# %%
# ──────────────────────────────────────────────────────────────
#  FLATTEN TO RAW TEXT
# ──────────────────────────────────────────────────────────────

def flatten_dataset(ds, label="dataset"):
    """Convert any instruction-style dataset into a list of raw text strings."""
    if ds is None:
        return []

    cols = set(ds.column_names)
    texts = []

    for row in ds:
        parts = []
        # Alpaca style: instruction / input / output
        if "instruction" in cols and "output" in cols:
            parts.append(f"### Instruction:\n{row['instruction']}")
            inp = row.get("input", "")
            if inp and str(inp).strip():
                parts.append(f"### Input:\n{inp}")
            parts.append(f"### Response:\n{row['output']}")

        # Cybersecurity chat style: system / user / assistant
        elif "system" in cols and "user" in cols and "assistant" in cols:
            if row.get("system", ""):
                parts.append(f"### System:\n{row['system']}")
            parts.append(f"### User:\n{row['user']}")
            parts.append(f"### Assistant:\n{row['assistant']}")

        # Instruction / response pair
        elif "instruction" in cols and "response" in cols:
            parts.append(f"### Instruction:\n{row['instruction']}")
            parts.append(f"### Response:\n{row['response']}")

        # Code-contests: description + solutions
        elif "description" in cols:
            desc = row.get("description", "")
            parts.append(f"### Problem:\n{desc}")
            sols = row.get("solutions", {})
            if isinstance(sols, dict):
                sol_list = sols.get("solution", [])
                if sol_list:
                    parts.append(f"### Solution:\n{sol_list[0]}")

        # Generic fallback
        else:
            for c in cols:
                val = row.get(c, "")
                if isinstance(val, str) and val.strip():
                    parts.append(val)

        if parts:
            texts.append("\n".join(parts))

    print(f"  {label}: {len(texts)} text samples")
    return texts

print("Flattening datasets to raw text ...")
all_texts = []
all_texts += flatten_dataset(code_alpaca,    "CodeAlpaca-20k")
all_texts += flatten_dataset(python_code,    "PythonCode-18k")
all_texts += flatten_dataset(cyber_heimdall, "Heimdall-Cyber")
all_texts += flatten_dataset(cyber_trendyol, "Trendyol-Cyber")

# Code-contests can be large — take a subset
if code_contests is not None:
    cc_subset = code_contests.select(range(min(5000, len(code_contests))))
    all_texts += flatten_dataset(cc_subset, "CodeContests-5k")

random.shuffle(all_texts)
print(f"\n✅ Total corpus: {len(all_texts)} text samples")
print(f"   Sample preview (first 300 chars):\n   {all_texts[0][:300]}...")

# %% [markdown]
# ## 🔤 Part 2 — BPE Tokenizer Training
#
# We train a compact **4096-token BPE** tokenizer on our mixed corpus.
# A small vocabulary keeps the embedding layer lightweight (~262K params).

# %%
# ──────────────────────────────────────────────────────────────
#  TRAIN BPE TOKENIZER
# ──────────────────────────────────────────────────────────────
VOCAB_SIZE     = 4096
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

tokenizer_obj = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer_obj.pre_tokenizer  = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer_obj.decoder        = decoders.ByteLevel()

trainer_tok = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS,
    min_frequency=2,
    show_progress=True,
)
tokenizer_obj.train_from_iterator(all_texts, trainer=trainer_tok)

PAD_ID = tokenizer_obj.token_to_id("<pad>")
BOS_ID = tokenizer_obj.token_to_id("<bos>")
EOS_ID = tokenizer_obj.token_to_id("<eos>")

# Quick smoke test
_test = tokenizer_obj.encode("def hello():\n    print('Hello, World!')")
print(f"Vocab size : {tokenizer_obj.get_vocab_size()}")
print(f"Test tokens: {_test.tokens[:12]}")
print(f"Test IDs   : {_test.ids[:12]}")

# %% [markdown]
# ## 🏗️ Part 3 — AO-2 Architecture
#
# ```
#  Input Token IDs
#       │
#       ▼
#  Token Embedding
#       │
#       ▼
#  ┌───────────────────────┐
#  │   AO-2 Block × 16     │
#  │  ┌──────────────────┐ │
#  │  │ RMSNorm + QK-Norm│ │
#  │  │ MLA (Sparse/Glob)│ │
#  │  │ + Residual        │ │
#  │  ├──────────────────┤ │
#  │  │ RMSNorm           │ │
#  │  │ Node-Bound MoE    │ │
#  │  │ (1 Shared + 8 Rt) │ │
#  │  │ + Residual        │ │
#  │  └──────────────────┘ │
#  └───────────────────────┘
#       │
#       ▼
#  Final RMSNorm
#       │
#   ┌───┴───┐
#   ▼       ▼
#  LM Head  MTP Head
#  (x_t+1)  (x_t+2)
# ```

# %%
# ──────────────────────────────────────────────────────────────
#  MODEL CONFIG
# ──────────────────────────────────────────────────────────────
class AO2Config:
    """Aether-Omni-2 POC hyper-parameters  (~250M params)."""
    vocab_size      = VOCAB_SIZE    # BPE vocabulary
    d_model         = 512           # hidden dimension
    n_heads         = 16            # attention heads
    d_head          = 32            # d_model // n_heads
    d_latent_kv     = 128           # MLA compression dim  (d_c < d_model)
    n_layers        = 16            # transformer blocks
    n_routed_experts= 8             # dynamically routed experts
    top_k           = 2             # experts active per token
    d_ffn           = 1066          # FFN hidden dim per expert
    max_seq_len     = 2048          # context window for POC (2048 tokens)
    sparse_window   = 512           # local attention window (sparse layers)
    rope_theta      = 10000.0       # RoPE base frequency
    mtp_alpha       = 1.0           # weight for x_{t+1} loss
    mtp_beta        = 0.5           # weight for x_{t+2} loss
    pad_id          = PAD_ID

cfg = AO2Config()

# %%
# ──────────────────────────────────────────────────────────────
#  RMSNORM  (Section 3.1)
# ──────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


# ──────────────────────────────────────────────────────────────
#  ROTARY POSITIONAL EMBEDDING  (RoPE)
# ──────────────────────────────────────────────────────────────
class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int, device):
        t    = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freq = torch.outer(t, self.inv_freq)                      # (T, dim/2)
        emb  = torch.cat([freq, freq], dim=-1)                    # (T, dim)
        return emb.cos().unsqueeze(0).unsqueeze(0), \
               emb.sin().unsqueeze(0).unsqueeze(0)                # (1,1,T,dim)

def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q, k, cos, sin):
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k

# %%
# ──────────────────────────────────────────────────────────────
#  MULTI-HEAD LATENT ATTENTION  (Section 2.1)
#   - Compresses K,V to low-dim latent  c^{KV}
#   - QK-Norm for stability
#   - 3:1 sparse / global interleaving
# ──────────────────────────────────────────────────────────────
class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: AO2Config, layer_idx: int):
        super().__init__()
        self.n_heads   = config.n_heads
        self.d_head    = config.d_head
        self.is_global = (layer_idx % 4 == 3)       # every 4th layer is global
        self.window    = config.sparse_window

        # Query projection
        self.W_Q   = nn.Linear(config.d_model, config.n_heads * config.d_head, bias=False)

        # MLA down-projection  (d_model -> d_latent)
        self.W_DKV = nn.Linear(config.d_model, config.d_latent_kv, bias=False)
        # MLA up-projections    (d_latent -> n_heads * d_head)
        self.W_UK  = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)
        self.W_UV  = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)

        # Output projection
        self.W_O   = nn.Linear(config.n_heads * config.d_head, config.d_model, bias=False)

        # QK-Norm  (Section 3.1)
        self.q_norm = RMSNorm(config.d_head)
        self.k_norm = RMSNorm(config.d_head)

        # RoPE
        self.rope   = RotaryEmbedding(config.d_head, config.max_seq_len, config.rope_theta)
        self.scale  = 1.0 / math.sqrt(config.d_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # --- Query ---
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # --- MLA: compress K,V through shared latent ---
        c_kv = self.W_DKV(x)                                       # (B,T,d_latent)
        K    = self.W_UK(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V    = self.W_UV(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # QK-Norm
        Q, K = self.q_norm(Q), self.k_norm(K)

        # RoPE
        cos, sin = self.rope(T, x.device)
        Q, K = apply_rope(Q, K, cos, sin)

        # Attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale   # (B,H,T,T)

        # Build mask: causal + optional sliding window
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(0) > pos.unsqueeze(1)                # upper triangle
        if not self.is_global:
            window = pos.unsqueeze(1) < (pos.unsqueeze(0) - self.window + 1)
            causal = causal | window

        attn = attn.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)                                # (B,H,T,d_h)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_O(out)

# %%
# ──────────────────────────────────────────────────────────────
#  SwiGLU EXPERT  +  NODE-BOUND MoE  (Section 2.3)
# ──────────────────────────────────────────────────────────────
class SwiGLUExpert(nn.Module):
    """SwiGLU-gated feed-forward expert."""
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up   = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NodeBoundMoE(nn.Module):
    """
    1 always-on shared expert  +  N routed experts, top-k selection.
    Auxiliary-loss-free routing  (Section 2.3).
    """
    def __init__(self, config: AO2Config):
        super().__init__()
        self.top_k = config.top_k

        # Shared expert  (always active for every token)
        self.shared = SwiGLUExpert(config.d_model, config.d_ffn)

        # Routed experts
        self.experts = nn.ModuleList(
            [SwiGLUExpert(config.d_model, config.d_ffn) for _ in range(config.n_routed_experts)]
        )

        # Lightweight router
        self.router = nn.Linear(config.d_model, config.n_routed_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        # Shared expert  (always on)
        shared_out = self.shared(x)

        # Router probabilities
        logits = self.router(x)                                     # (B,T,n_exp)
        probs  = F.softmax(logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, k=self.top_k, dim=-1)  # (B,T,k)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)

        # Compute routed output
        flat_x   = x.reshape(-1, D)
        flat_out = torch.zeros_like(flat_x)
        flat_i   = topk_i.reshape(-1, self.top_k)
        flat_w   = topk_w.reshape(-1, self.top_k)

        for ei, expert in enumerate(self.experts):
            mask = (flat_i == ei).any(dim=-1)                       # tokens → this expert
            if not mask.any():
                continue
            w = (flat_w * (flat_i == ei).float()).sum(dim=-1)       # aggregate weight
            flat_out[mask] += expert(flat_x[mask]) * w[mask].unsqueeze(-1)

        return shared_out + flat_out.view(B, T, D)

# %%
# ──────────────────────────────────────────────────────────────
#  AO-2 TRANSFORMER BLOCK  +  FULL MODEL  (Sections 2–3)
# ──────────────────────────────────────────────────────────────
class AO2Block(nn.Module):
    """Pre-norm block:  RMSNorm → MLA → residual → RMSNorm → MoE → residual."""
    def __init__(self, config: AO2Config, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn      = MultiHeadLatentAttention(config, layer_idx)
        self.ffn_norm  = RMSNorm(config.d_model)
        self.moe       = NodeBoundMoE(config)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.moe(self.ffn_norm(x))
        return x


class AetherOmni2(nn.Module):
    """
    Aether-Omni-2 (AO-2) causal language model.
    Includes Multi-Token Prediction (MTP) head  (Section 3.2).
    """
    def __init__(self, config: AO2Config):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        # Token embedding
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model,
                                    padding_idx=config.pad_id)

        # Transformer stack
        self.blocks = nn.ModuleList(
            [AO2Block(config, i) for i in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model)

        # LM head  (weight-tied with token embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # MTP projection  (Section 3.2) — predicts x_{t+2}
        self.mtp_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.mtp_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.mtp_head.weight = self.tok_emb.weight          # also weight-tied

        self._init_weights()

    # ---- Kaiming init ----
    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "tok_emb" not in name:
                nn.init.xavier_uniform_(p)

    # ---- Forward ----
    def forward(self, input_ids, targets_t1=None, targets_t2=None):
        """
        input_ids  : (B, T)
        targets_t1 : (B, T)  — next-token targets  x_{t+1}
        targets_t2 : (B, T)  — skip-token targets   x_{t+2}
        Returns: logits_t1, logits_t2, loss
        """
        x = self.tok_emb(input_ids)

        for blk in self.blocks:
            if self.training and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        x = self.final_norm(x)

        logits_t1 = self.lm_head(x)
        logits_t2 = self.mtp_head(F.gelu(self.mtp_proj(x)))

        loss = None
        if targets_t1 is not None:
            ce1 = F.cross_entropy(logits_t1.view(-1, self.config.vocab_size),
                                  targets_t1.view(-1),
                                  ignore_index=self.config.pad_id)
            loss = self.config.mtp_alpha * ce1
            if targets_t2 is not None:
                ce2 = F.cross_entropy(logits_t2.view(-1, self.config.vocab_size),
                                      targets_t2.view(-1),
                                      ignore_index=self.config.pad_id)
                loss = loss + self.config.mtp_beta * ce2
        return logits_t1, logits_t2, loss

    # ---- Autoregressive generation ----
    @torch.no_grad()
    def generate(self, input_ids, max_new=120, temperature=0.85, top_k=40):
        self.eval()
        for _ in range(max_new):
            idx = input_ids[:, -self.config.max_seq_len:]
            logits, _, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            input_ids = torch.cat([input_ids, nxt], dim=1)
            if nxt.item() == EOS_ID:
                break
        self.train()
        return input_ids

# %%
# ──────────────────────────────────────────────────────────────
#  INSTANTIATE  &  PARAMETER SUMMARY
# ──────────────────────────────────────────────────────────────
model = AetherOmni2(cfg).to(device)

if device.type == "cuda" and torch.cuda.device_count() > 1:
    print(f"Wrapping model in DataParallel across {torch.cuda.device_count()} GPUs!")
    model = nn.DataParallel(model)

raw_model = model.module if isinstance(model, nn.DataParallel) else model
total_p   = sum(p.numel() for p in raw_model.parameters())
unique_p  = sum(p.numel() for p in set(raw_model.parameters()))  # tied weights counted once

print("=" * 56)
print("   AETHER-OMNI-2  (AO-2)  POC  MODEL  SUMMARY")
print("=" * 56)
print(f"  Unique parameters : {unique_p:>12,}")
print(f"  FP32 size         : {unique_p * 4 / 1024**2:>10.2f} MB")
print(f"  FP16 size         : {unique_p * 2 / 1024**2:>10.2f} MB")
print(f"  Layers            : {cfg.n_layers}")
print(f"    Sparse layers   : {sum(1 for i in range(cfg.n_layers) if i % 4 != 3)}")
print(f"    Global layers   : {sum(1 for i in range(cfg.n_layers) if i % 4 == 3)}")
print(f"  d_model           : {cfg.d_model}")
print(f"  Heads / d_head    : {cfg.n_heads} / {cfg.d_head}")
print(f"  MLA latent dim    : {cfg.d_latent_kv}")
print(f"  Experts (shared)  : {cfg.n_routed_experts} + 1 shared, top-{cfg.top_k}")
print(f"  Context window    : {cfg.max_seq_len}")
print("=" * 56)

# %% [markdown]
# ## 🎯 Part 4 — Training
#
# We use the **Multi-Token Prediction (MTP)** objective from the paper:
#
# $$\mathcal{L} = \alpha\,\text{CE}(x_{t+1}) + \beta\,\text{CE}(x_{t+2})$$
#
# with $\alpha = 1.0$ and $\beta = 0.5$.

# %%
# ──────────────────────────────────────────────────────────────
#  DATASET  CLASS  (with MTP targets)
# ──────────────────────────────────────────────────────────────
class AO2Dataset(Dataset):
    """Tokenizes texts and creates fixed-length chunks with t+1/t+2 targets."""
    def __init__(self, texts, tok, max_len=2048, stride=None):
        super().__init__()
        self.max_len = max_len
        stride = stride or max_len // 2

        print("Tokenizing corpus ...")
        all_ids = []
        for t in tqdm(texts, desc="Tokenize"):
            enc = tok.encode(t)
            all_ids += [BOS_ID] + enc.ids + [EOS_ID]

        print(f"Total tokens: {len(all_ids):,}")

        # Carve fixed-length chunks  (need +2 for MTP targets)
        self.chunks = []
        for i in range(0, len(all_ids) - max_len - 2, stride):
            self.chunks.append(all_ids[i : i + max_len + 2])

        print(f"Training chunks: {len(self.chunks):,}  (len={max_len}, stride={stride})")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        c = self.chunks[idx]
        x   = torch.tensor(c[:-2],  dtype=torch.long)   # input
        t1  = torch.tensor(c[1:-1], dtype=torch.long)    # target x_{t+1}
        t2  = torch.tensor(c[2:],   dtype=torch.long)    # target x_{t+2}
        return x, t1, t2

# %%
# ──────────────────────────────────────────────────────────────
#  TRAINING LOOP
# ──────────────────────────────────────────────────────────────
def train_ao2(model, dataset, epochs=5, batch_size=4, lr=3e-4,
              grad_accum=16, warmup_frac=0.05):
    # Enable gradient checkpointing on underlying model
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    raw_model.gradient_checkpointing = True

    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=True, drop_last=True, num_workers=0)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    use_amp = (device.type == "cuda")
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None

    total_steps  = len(loader) * epochs // grad_accum
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_fn(step):
        if step < warmup_steps:
            return step / warmup_steps
        frac = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * frac))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    loss_log = []
    model.train()
    step = 0

    for epoch in range(1, epochs + 1):
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")
        running = 0.0
        for bi, (x, t1, t2) in enumerate(pbar):
            x, t1, t2 = x.to(device), t1.to(device), t2.to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                _, _, loss = model(x, t1, t2)
                loss = loss.mean()
                loss_scaled = loss / grad_accum

            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if (bi + 1) % grad_accum == 0:
                if use_amp:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad()
                step += 1

            running += loss.item()
            avg = running / (bi + 1)
            loss_log.append(loss.item())
            pbar.set_postfix(loss=f"{avg:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")

        print(f"  Epoch {epoch} — avg loss: {running / len(loader):.4f}")

    model.gradient_checkpointing = False
    return loss_log

# %%
# ──────────────────────────────────────────────────────────────
#  CREATE DATASET  &  RUN TRAINING
# ──────────────────────────────────────────────────────────────
MAX_SAMPLES = min(30_000, len(all_texts))     # cap for Colab RAM
train_texts = all_texts[:MAX_SAMPLES]
print(f"Using {len(train_texts):,} samples for training\n")

train_ds = AO2Dataset(train_texts, tokenizer_obj, max_len=cfg.max_seq_len)

loss_log = train_ao2(
    model, train_ds,
    epochs     = 5,
    batch_size = 4,
    lr         = 3e-4,
    grad_accum = 16,
)

# ──── Plot loss curve ────
plt.figure(figsize=(10, 4))
plt.plot(loss_log, alpha=0.3, color="steelblue", label="batch loss")
# Smoothed
window = max(1, len(loss_log) // 50)
smooth = [sum(loss_log[max(0,i-window):i+1])/len(loss_log[max(0,i-window):i+1])
          for i in range(len(loss_log))]
plt.plot(smooth, color="darkblue", linewidth=2, label="smoothed")
plt.xlabel("Step"); plt.ylabel("Loss"); plt.title("AO-2 Training Loss")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 📊 Part 5 — Evaluation & Text Generation
#
# We generate text from several coding and cybersecurity prompts
# to qualitatively evaluate the trained POC model.
#
# > **Note:** A ~800K-param model trained for a few epochs will produce
# > noisy but structurally patterned output — enough to validate
# > the architecture works. Scaling up params & data improves quality.

# %%
# ──────────────────────────────────────────────────────────────
#  TEXT GENERATION
# ──────────────────────────────────────────────────────────────
def generate_text(prompt, max_tokens=120, temp=0.85):
    enc = tokenizer_obj.encode(prompt)
    ids = torch.tensor([[BOS_ID] + enc.ids], dtype=torch.long, device=device)
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    out = raw_model.generate(ids, max_new=max_tokens, temperature=temp)
    return tokenizer_obj.decode(out[0].tolist())

prompts = [
    "### Instruction:\nWrite a Python function to reverse a linked list\n### Response:\n",
    "### Instruction:\nExplain what SQL injection is and how to prevent it\n### Response:\n",
    "### Instruction:\nWhat is a buffer overflow attack?\n### Response:\n",
    "def fibonacci(n):\n",
    "### Instruction:\nDescribe how a firewall works\n### Response:\n",
]

print("=" * 60)
print("  GENERATION  SAMPLES")
print("=" * 60)
for p in prompts:
    print(f"\n{'─' * 60}")
    print(f"PROMPT: {p.strip()[:80]}")
    print(f"{'─' * 60}")
    out = generate_text(p, max_tokens=100)
    print(out[:400])

# %%
# ──────────────────────────────────────────────────────────────
#  PERPLEXITY  (on held-out samples)
# ──────────────────────────────────────────────────────────────
@torch.no_grad()
def compute_perplexity(model, texts, tok, max_len=2048, n_samples=200):
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    raw_model.eval()
    total_loss, total_tokens = 0.0, 0
    for t in texts[:n_samples]:
        enc = tok.encode(t)
        ids = [BOS_ID] + enc.ids + [EOS_ID]
        if len(ids) < 4:
            continue
        ids = ids[:max_len + 2]
        x  = torch.tensor([ids[:-2]], device=device)
        t1 = torch.tensor([ids[1:-1]], device=device)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size),
                               t1.view(-1), ignore_index=PAD_ID)
        total_loss += loss.item() * (len(ids) - 2)
        total_tokens += len(ids) - 2
    raw_model.train()
    ppl = math.exp(total_loss / max(total_tokens, 1))
    return ppl

held_out = all_texts[MAX_SAMPLES:MAX_SAMPLES + 500]
if len(held_out) < 50:
    held_out = all_texts[-500:]
ppl = compute_perplexity(model, held_out, tokenizer_obj)
print(f"\n📏 Held-out perplexity: {ppl:.2f}")

# %% [markdown]
# ## 💾 Part 6 — Save Model & Tokenizer

# %%
# ──────────────────────────────────────────────────────────────
#  SAVE CHECKPOINT
# ──────────────────────────────────────────────────────────────
save_dir = "ao2_poc_checkpoint"
os.makedirs(save_dir, exist_ok=True)

raw_model = model.module if isinstance(model, nn.DataParallel) else model
torch.save({
    "model_state_dict": raw_model.state_dict(),
    "config": {k: v for k, v in vars(AO2Config).items() if not k.startswith("_")},
    "loss_log": loss_log,
}, os.path.join(save_dir, "ao2_model.pt"))

tokenizer_obj.save(os.path.join(save_dir, "tokenizer.json"))

# Optional: save to Google Drive (uncomment below)
# from google.colab import drive
# drive.mount('/content/drive')
# !cp -r {save_dir} /content/drive/MyDrive/

total_size = sum(
    os.path.getsize(os.path.join(save_dir, f))
    for f in os.listdir(save_dir)
) / 1024**2

print(f"\n✅ Saved to '{save_dir}/'")
print(f"   Total size: {total_size:.2f} MB")
print(f"   Files: {os.listdir(save_dir)}")
print("\n🎉 AO-2 POC training complete!")
