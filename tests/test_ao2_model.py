"""
=================================================================
  AO-2 (Aether-Omni-2) POC Model — Test Suite
  Tests the trained ~1.3M param model from model/v1
=================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math, json, os, time, sys
from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding='utf-8')

# ──────────────────────────────────────────────────────────────
#  1. REBUILD ARCHITECTURE  (must match training code exactly)
# ──────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_len=4096, theta=10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freq = torch.outer(t, self.inv_freq)
        emb = torch.cat([freq, freq], dim=-1)
        return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)

def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q, k, cos, sin):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, n_heads, d_head, d_model, d_latent, layer_idx, window, max_seq_len, theta):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.is_global = (layer_idx % 4 == 3)
        self.window = window
        self.W_Q   = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.W_DKV = nn.Linear(d_model, d_latent, bias=False)
        self.W_UK  = nn.Linear(d_latent, n_heads * d_head, bias=False)
        self.W_UV  = nn.Linear(d_latent, n_heads * d_head, bias=False)
        self.W_O   = nn.Linear(n_heads * d_head, d_model, bias=False)
        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)
        self.rope = RotaryEmbedding(d_head, max_seq_len, theta)
        self.scale = 1.0 / math.sqrt(d_head)

    def forward(self, x):
        B, T, _ = x.shape
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        c_kv = self.W_DKV(x)
        K = self.W_UK(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_UV(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        Q, K = self.q_norm(Q), self.k_norm(K)
        cos, sin = self.rope(T, x.device)
        Q, K = apply_rope(Q, K, cos, sin)
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(0) > pos.unsqueeze(1)
        if not self.is_global:
            window_mask = pos.unsqueeze(1) < (pos.unsqueeze(0) - self.window + 1)
            causal = causal | window_mask
        attn = attn.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_O(out)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model, d_ffn):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up   = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NodeBoundMoE(nn.Module):
    def __init__(self, d_model, d_ffn, n_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.shared = SwiGLUExpert(d_model, d_ffn)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ffn) for _ in range(n_experts)])
        self.router = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        shared_out = self.shared(x)
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)
        flat_x = x.reshape(-1, D)
        flat_out = torch.zeros_like(flat_x)
        flat_i = topk_i.reshape(-1, self.top_k)
        flat_w = topk_w.reshape(-1, self.top_k)
        for ei, expert in enumerate(self.experts):
            mask = (flat_i == ei).any(dim=-1)
            if not mask.any():
                continue
            w = (flat_w * (flat_i == ei).float()).sum(dim=-1)
            flat_out[mask] += expert(flat_x[mask]) * w[mask].unsqueeze(-1)
        return shared_out + flat_out.view(B, T, D)


class AO2Block(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.attn_norm = RMSNorm(cfg["d_model"])
        self.attn = MultiHeadLatentAttention(
            cfg["n_heads"], cfg["d_head"], cfg["d_model"], cfg["d_latent_kv"],
            layer_idx, cfg["sparse_window"], cfg["max_seq_len"], cfg["rope_theta"]
        )
        self.ffn_norm = RMSNorm(cfg["d_model"])
        self.moe = NodeBoundMoE(cfg["d_model"], cfg["d_ffn"], cfg["n_routed_experts"], cfg["top_k"])

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.moe(self.ffn_norm(x))
        return x


class AetherOmni2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"], padding_idx=cfg["pad_id"])
        self.blocks = nn.ModuleList([AO2Block(cfg, i) for i in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["d_model"])
        self.lm_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.mtp_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.mtp_head.weight = self.tok_emb.weight

    def forward(self, input_ids, targets_t1=None, targets_t2=None):
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        logits_t1 = self.lm_head(x)
        logits_t2 = self.mtp_head(F.gelu(self.mtp_proj(x)))
        loss = None
        if targets_t1 is not None:
            ce1 = F.cross_entropy(logits_t1.view(-1, cfg["vocab_size"]),
                                  targets_t1.view(-1), ignore_index=cfg["pad_id"])
            loss = cfg["mtp_alpha"] * ce1
            if targets_t2 is not None:
                ce2 = F.cross_entropy(logits_t2.view(-1, cfg["vocab_size"]),
                                      targets_t2.view(-1), ignore_index=cfg["pad_id"])
                loss = loss + cfg["mtp_beta"] * ce2
        return logits_t1, logits_t2, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new=150, temperature=0.85, top_k=40, eos_id=2):
        self.eval()
        for _ in range(max_new):
            idx = input_ids[:, -self.cfg["max_seq_len"]:]
            logits, _, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            input_ids = torch.cat([input_ids, nxt], dim=1)
            if nxt.item() == eos_id:
                break
        self.train()
        return input_ids


# ──────────────────────────────────────────────────────────────
#  2. LOAD CHECKPOINT & TOKENIZER
# ──────────────────────────────────────────────────────────────

MODEL_DIR = r"d:\Athere\model\v2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 64)
print("  LOADING AO-2 POC MODEL")
print("=" * 64)

ckpt = torch.load(os.path.join(MODEL_DIR, "ao2_model.pt"),
                   map_location=device, weights_only=False)
cfg = ckpt["config"]

print(f"  Config: {json.dumps(cfg, indent=4)}")

model = AetherOmni2(cfg).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"\n  Model loaded on {device}")

tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
PAD_ID = tokenizer.token_to_id("<pad>")
BOS_ID = tokenizer.token_to_id("<bos>")
EOS_ID = tokenizer.token_to_id("<eos>")
print(f"  Tokenizer loaded (vocab={tokenizer.get_vocab_size()})")


# ──────────────────────────────────────────────────────────────
#  3. TEST UTILITIES
# ──────────────────────────────────────────────────────────────

def generate_text(prompt, max_tokens=150, temperature=0.85, top_k=40):
    enc = tokenizer.encode(prompt)
    ids = torch.tensor([[BOS_ID] + enc.ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new=max_tokens, temperature=temperature,
                         top_k=top_k, eos_id=EOS_ID)
    return tokenizer.decode(out[0].tolist())

@torch.no_grad()
def compute_perplexity(texts, max_len=256):
    model.eval()
    total_loss, total_toks = 0.0, 0
    for t in texts:
        enc = tokenizer.encode(t)
        ids = [BOS_ID] + enc.ids + [EOS_ID]
        if len(ids) < 4:
            continue
        ids = ids[:max_len + 1]
        x  = torch.tensor([ids[:-1]], device=device)
        t1 = torch.tensor([ids[1:]], device=device)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg["vocab_size"]),
                               t1.view(-1), ignore_index=PAD_ID)
        n = len(ids) - 1
        total_loss += loss.item() * n
        total_toks += n
    return math.exp(total_loss / max(total_toks, 1))

@torch.no_grad()
def get_top_predictions(prompt, n=10):
    """Show top-n next-token predictions for a prompt."""
    enc = tokenizer.encode(prompt)
    ids = torch.tensor([[BOS_ID] + enc.ids], dtype=torch.long, device=device)
    logits, mtp_logits, _ = model(ids)

    # Next token (t+1) predictions
    probs_t1 = F.softmax(logits[0, -1, :], dim=-1)
    top_vals, top_ids = torch.topk(probs_t1, n)

    # Skip token (t+2) predictions
    probs_t2 = F.softmax(mtp_logits[0, -1, :], dim=-1)
    top_vals2, top_ids2 = torch.topk(probs_t2, n)

    return (
        [(tokenizer.decode([tid.item()]), tv.item()) for tid, tv in zip(top_ids, top_vals)],
        [(tokenizer.decode([tid.item()]), tv.item()) for tid, tv in zip(top_ids2, top_vals2)],
    )

@torch.no_grad()
def measure_throughput(seq_len=128, n_runs=50):
    """Measure tokens/second throughput."""
    x = torch.randint(1, cfg["vocab_size"], (1, seq_len), device=device)
    # Warmup
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return (n_runs * seq_len) / elapsed


# ──────────────────────────────────────────────────────────────
#  4. RUN TESTS
# ──────────────────────────────────────────────────────────────

print("\n" + "=" * 64)
print("  TEST 1: TRAINING LOSS ANALYSIS")
print("=" * 64)
losses = ckpt["loss_log"]
n = len(losses)
print(f"  Total training steps : {n}")
print(f"  Starting loss        : {losses[0]:.4f}")
print(f"  Final loss           : {losses[-1]:.4f}")
print(f"  Best loss            : {min(losses):.4f}")
print(f"  Loss reduction       : {((losses[0] - losses[-1]) / losses[0] * 100):.1f}%")

# Check loss is trending down
q1 = sum(losses[:n//4]) / (n//4)
q4 = sum(losses[3*n//4:]) / (n - 3*n//4)
trending_down = q4 < q1
print(f"  Q1 avg loss          : {q1:.4f}")
print(f"  Q4 avg loss          : {q4:.4f}")
print(f"  Trending down        : {'YES' if trending_down else 'NO'}")


print("\n" + "=" * 64)
print("  TEST 2: ARCHITECTURE VERIFICATION")
print("=" * 64)

# Verify MLA latent compression
print(f"\n  [MLA Latent Compression]")
for i in range(cfg["n_layers"]):
    blk = model.blocks[i]
    layer_type = "GLOBAL" if i % 4 == 3 else "SPARSE"
    w_dkv = blk.attn.W_DKV.weight.shape
    w_uk  = blk.attn.W_UK.weight.shape
    print(f"    Layer {i} ({layer_type:6s}): W_DKV {list(w_dkv)}  W_UK {list(w_uk)}")
compress_ratio = cfg["d_model"] / cfg["d_latent_kv"]
print(f"    KV compression ratio: {compress_ratio:.0f}x")

# Verify MoE routing
print(f"\n  [MoE Expert Routing]")
test_input = torch.randn(1, 16, cfg["d_model"], device=device)
for i in range(cfg["n_layers"]):
    moe = model.blocks[i].moe
    router_logits = moe.router(test_input)
    probs = F.softmax(router_logits, dim=-1)
    topk_w, topk_i = torch.topk(probs, k=cfg["top_k"], dim=-1)
    active_experts = topk_i[0, 0].tolist()
    print(f"    Layer {i}: routed experts={active_experts}, "
          f"weights={[f'{w:.3f}' for w in topk_w[0,0].tolist()]}, "
          f"shared=always-on")

# Verify weight tying
print(f"\n  [Weight Tying]")
emb_ptr = id(model.tok_emb.weight.data)
lm_ptr  = id(model.lm_head.weight.data)
mtp_ptr = id(model.mtp_head.weight.data)
print(f"    tok_emb & lm_head share weights : {emb_ptr == lm_ptr}")
print(f"    tok_emb & mtp_head share weights: {emb_ptr == mtp_ptr}")

# Verify QK-Norm
print(f"\n  [QK-Norm]")
for i in range(cfg["n_layers"]):
    q_norm = model.blocks[i].attn.q_norm
    k_norm = model.blocks[i].attn.k_norm
    print(f"    Layer {i}: q_norm dim={q_norm.weight.shape[0]}, "
          f"k_norm dim={k_norm.weight.shape[0]}")


print("\n" + "=" * 64)
print("  TEST 3: FORWARD PASS VERIFICATION")
print("=" * 64)

test_ids = torch.randint(1, cfg["vocab_size"], (2, 64), device=device)
target_t1 = torch.randint(1, cfg["vocab_size"], (2, 64), device=device)
target_t2 = torch.randint(1, cfg["vocab_size"], (2, 64), device=device)

logits_t1, logits_t2, loss = model(test_ids, target_t1, target_t2)
print(f"  Input shape      : {list(test_ids.shape)}")
print(f"  Logits t+1 shape : {list(logits_t1.shape)}")
print(f"  Logits t+2 shape : {list(logits_t2.shape)}")
print(f"  MTP Loss         : {loss.item():.4f}")
print(f"  Logits finite    : {torch.isfinite(logits_t1).all().item()}")
print(f"  Logits t2 finite : {torch.isfinite(logits_t2).all().item()}")

# Test variable sequence lengths
for seq_len in [16, 64, 128, 256]:
    x = torch.randint(1, cfg["vocab_size"], (1, seq_len), device=device)
    out, _, _ = model(x)
    assert out.shape == (1, seq_len, cfg["vocab_size"]), f"Shape mismatch at len={seq_len}"
    print(f"  seq_len={seq_len:4d} -> output {list(out.shape)} OK")


print("\n" + "=" * 64)
print("  TEST 4: TEXT GENERATION (Coding Prompts)")
print("=" * 64)

code_prompts = [
    "### Instruction:\nWrite a Python function to reverse a linked list\n### Response:\n",
    "### Instruction:\nWrite a function to check if a string is a palindrome\n### Response:\n",
    "def fibonacci(n):\n",
    "### Instruction:\nImplement binary search in Python\n### Response:\n",
    "for i in range(10):\n",
]

for p in code_prompts:
    print(f"\n  PROMPT: {p.strip()[:70]}")
    print(f"  {'.' * 60}")
    out = generate_text(p, max_tokens=80, temperature=0.8)
    # Clean output for display
    display = out.replace(p, "").strip()[:300]
    print(f"  OUTPUT: {display}")


print("\n" + "=" * 64)
print("  TEST 5: TEXT GENERATION (Cybersecurity Prompts)")
print("=" * 64)

cyber_prompts = [
    "### Instruction:\nExplain what SQL injection is\n### Response:\n",
    "### Instruction:\nWhat is a buffer overflow attack?\n### Response:\n",
    "### Instruction:\nDescribe how a firewall works\n### Response:\n",
    "### Instruction:\nWhat is phishing and how to prevent it?\n### Response:\n",
    "### Instruction:\nExplain cross-site scripting (XSS)\n### Response:\n",
]

for p in cyber_prompts:
    print(f"\n  PROMPT: {p.strip()[:70]}")
    print(f"  {'.' * 60}")
    out = generate_text(p, max_tokens=80, temperature=0.8)
    display = out.replace(p, "").strip()[:300]
    print(f"  OUTPUT: {display}")


print("\n" + "=" * 64)
print("  TEST 6: TOP-K NEXT-TOKEN PREDICTIONS")
print("=" * 64)

pred_prompts = [
    "def hello",
    "### Instruction:\nExplain",
    "import os\nprint(",
    "SELECT * FROM users WHERE",
]

for p in pred_prompts:
    t1_preds, t2_preds = get_top_predictions(p, n=5)
    print(f"\n  Prompt: '{p.strip()[:50]}'")
    print(f"    t+1 predictions: {[(tok, f'{prob:.3f}') for tok, prob in t1_preds]}")
    print(f"    t+2 predictions: {[(tok, f'{prob:.3f}') for tok, prob in t2_preds]}")


print("\n" + "=" * 64)
print("  TEST 7: MTP (Multi-Token Prediction) VERIFICATION")
print("=" * 64)

# Verify that MTP head produces different predictions than LM head
test_prompt = "### Instruction:\nWrite a sorting algorithm\n### Response:\n"
enc = tokenizer.encode(test_prompt)
ids = torch.tensor([[BOS_ID] + enc.ids], dtype=torch.long, device=device)

with torch.no_grad():
    logits_t1, logits_t2, _ = model(ids)

pred_t1 = logits_t1[0, -1].argmax().item()
pred_t2 = logits_t2[0, -1].argmax().item()
tok_t1 = tokenizer.decode([pred_t1])
tok_t2 = tokenizer.decode([pred_t2])

print(f"  Prompt: '{test_prompt.strip()[:60]}'")
print(f"  LM  head (t+1) predicts: '{tok_t1}' (id={pred_t1})")
print(f"  MTP head (t+2) predicts: '{tok_t2}' (id={pred_t2})")
print(f"  Heads predict different tokens: {pred_t1 != pred_t2}")

# Verify MTP logit distributions differ
kl_div = F.kl_div(
    F.log_softmax(logits_t1[0, -1], dim=-1),
    F.softmax(logits_t2[0, -1], dim=-1),
    reduction="sum"
)
print(f"  KL divergence between heads: {kl_div.item():.4f}")
print(f"  Heads have distinct distributions: {kl_div.item() > 0.01}")


print("\n" + "=" * 64)
print("  TEST 8: THROUGHPUT BENCHMARK")
print("=" * 64)

for slen in [32, 64, 128, 256]:
    tps = measure_throughput(seq_len=slen, n_runs=30)
    print(f"  seq_len={slen:4d}:  {tps:,.0f} tokens/sec")


print("\n" + "=" * 64)
print("  TEST 9: PERPLEXITY ON SAMPLE TEXT")
print("=" * 64)

eval_texts = [
    "def add(a, b):\n    return a + b",
    "A firewall is a network security device that monitors incoming and outgoing network traffic.",
    "SQL injection is a code injection technique used to attack data-driven applications.",
    "### Instruction:\nWrite hello world in Python\n### Response:\nprint('Hello, World!')",
    "for i in range(10):\n    print(i)",
    "Phishing is a type of social engineering attack used to steal user data.",
    "import numpy as np\nx = np.array([1, 2, 3])",
    "A buffer overflow occurs when data exceeds the buffer boundary and overwrites adjacent memory.",
]

ppl = compute_perplexity(eval_texts)
print(f"  Perplexity on eval samples: {ppl:.2f}")
print(f"  (Lower = better. Random baseline ~ {cfg['vocab_size']})")


print("\n" + "=" * 64)
print("  TEST 10: SPARSE vs GLOBAL ATTENTION BEHAVIOR")
print("=" * 64)

x_test = torch.randn(1, 128, cfg["d_model"], device=device)
for i in range(cfg["n_layers"]):
    attn_layer = model.blocks[i].attn
    layer_type = "GLOBAL" if attn_layer.is_global else "SPARSE"

    # Get attention pattern shape (not weights, just verify masking)
    Q = attn_layer.W_Q(x_test).view(1, 128, cfg["n_heads"], cfg["d_head"]).transpose(1, 2)
    c_kv = attn_layer.W_DKV(x_test)
    K = attn_layer.W_UK(c_kv).view(1, 128, cfg["n_heads"], cfg["d_head"]).transpose(1, 2)
    Q, K = attn_layer.q_norm(Q), attn_layer.k_norm(K)
    cos, sin = attn_layer.rope(128, device)
    Q, K = apply_rope(Q, K, cos, sin)

    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * attn_layer.scale
    pos = torch.arange(128, device=device)
    causal = pos.unsqueeze(0) > pos.unsqueeze(1)
    if not attn_layer.is_global:
        window_mask = pos.unsqueeze(1) < (pos.unsqueeze(0) - attn_layer.window + 1)
        causal = causal | window_mask

    # Count how many positions each token attends to (on average)
    valid = (~causal).float()
    avg_attend = valid.sum(dim=-1).mean().item()
    max_attend = valid.sum(dim=-1).max().item()

    print(f"  Layer {i} ({layer_type:6s}): avg positions attended = {avg_attend:.1f}, "
          f"max = {max_attend:.0f} / 128")


# ──────────────────────────────────────────────────────────────
#  SUMMARY
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  ALL TESTS COMPLETE")
print("=" * 64)
print(f"""
  Model           : Aether-Omni-2 (AO-2) POC
  Parameters       : {sum(p.numel() for p in model.parameters()):,}
  Unique params    : {sum(p.numel() for p in set(model.parameters())):,}
  Device           : {device}
  Checkpoint       : {MODEL_DIR}
  Training steps   : {len(losses)}
  Final train loss : {losses[-1]:.4f}
  Eval perplexity  : {ppl:.2f}
""")
