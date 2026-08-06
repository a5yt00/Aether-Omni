# Run Aether-Omni-2 End-to-End Benchmark Suite
import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from tokenizers import Tokenizer

from ao2_benchmark.core import AO2BenchmarkRunner
from ao2_benchmark.report import generate_terminal_report, generate_markdown_report

# ──────────────────────────────────────────────────────────────
#  REBUILD ARCHITECTURE  (matching the v1 checkpoint specifications)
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
            ce1 = F.cross_entropy(logits_t1.view(-1, self.cfg["vocab_size"]),
                                  targets_t1.view(-1), ignore_index=self.cfg["pad_id"])
            loss = self.cfg["mtp_alpha"] * ce1
            if targets_t2 is not None:
                ce2 = F.cross_entropy(logits_t2.view(-1, self.cfg["vocab_size"]),
                                      targets_t2.view(-1), ignore_index=self.cfg["pad_id"])
                loss = loss + self.cfg["mtp_beta"] * ce2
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
#  RUNNER SCRIPT
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Aether-Omni-2 End-to-End Benchmark & Scoring Tool")
    parser.add_argument("--checkpoint", type=str, default=r"d:\Athere\model\v1",
                        help="Path to the model checkpoint and tokenizer folder")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference ('cpu' or 'cuda')")
    parser.add_argument("--output-json", type=str, default="benchmark_results.json",
                        help="Path to save raw benchmark results as JSON")
    parser.add_argument("--output-md", type=str, 
                        default=r"C:\Users\Antony\.gemini\antigravity\brain\a7687ef4-59bd-4ae9-912b-341e8120dfa0\benchmark_report.md",
                        help="Path to save formatted markdown report")
    args = parser.parse_args()
    
    print(f"Loading checkpoint and configurations from: {args.checkpoint}")
    ckpt_path = os.path.join(args.checkpoint, "ao2_model.pt")
    tok_path = os.path.join(args.checkpoint, "tokenizer.json")
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"Tokenizer not found at: {tok_path}")
        
    device = torch.device(args.device)
    print(f"Executing on device: {device}")
    
    # Load model state and config
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    
    model = AetherOmni2(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    tokenizer = Tokenizer.from_file(tok_path)
    
    # Run benchmark suite
    runner = AO2BenchmarkRunner(model, tokenizer, device=device.type)
    results = runner.run_all()
    
    # Save JSON results
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved raw JSON results to: {args.output_json}")
    
    # Save Markdown report
    md_content = generate_markdown_report(results, args.checkpoint)
    
    # Ensure parent directory of output_md exists
    parent_dir = os.path.dirname(args.output_md)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)
        
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved Markdown report to: {args.output_md}")
    
    # Print terminal report
    generate_terminal_report(results)
    
    # Auto-update comparative charts across all versions
    try:
        print("\nUpdating global benchmark comparison charts...")
        import subprocess
        subprocess.run([sys.executable, "update_benchmark_charts.py"], check=True)
    except Exception as e:
        print(f"Warning: could not update comparison charts: {e}")

if __name__ == "__main__":
    main()
