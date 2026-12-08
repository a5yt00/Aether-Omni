"""
Aether-Omni-2 Max-Resource Kaggle Trainer (394M / 167M active):
Upgraded from src/ao2_kaggle.py for maximum throughput and multi-session token scaling on Kaggle.

Key upgrades over ao2_kaggle.py:
1. Fast Model Engine:
   - NodeBoundMoE eliminates 384+ `aten::nonzero()` GPU->CPU syncs per micro-batch:
     uses zero-sync `F.grouped_mm` on SM>=80 BF16, and 1-sync sorted `index_select` + `index_add_`
     on Kaggle T4 FP16.
   - MultiHeadLatentAttention caches sliding-window masks once and uses `is_causal=True` when T <= window.
   - Pre-slices hidden_states before `lm_head` and `mtp_head` (avoids wasted 32k-vocab projections).
   - Exports standard `hf/` safetensors (`experts.{i}.w_gate/w_up/w_down`) 100% compatible with load_hf() & GGUF.
2. Async Pinned Data Pipeline:
   - Background pinned-memory prefetcher for memmap pretraining shards (zero main-thread I/O stall).
   - Pre-tokenized SFT caching (eliminates per-step Arrow decoding & CPU tokenization).
   - Periodic DDP stop-check (every 10 steps instead of every step).
3. Multi-Ten-Billion-Token Cognitive-Core Mix + Rolling Shard Support:
   - Upgraded pretrain mix (DCLM, FineWeb-Edu, Nemotron-CC, FinePDFs, OPC/Code, FineMath/MegaMath).
   - Upgraded SFT mix (SmolTalk, Tulu-3 instruction-following, OpenMathInstruct-2, OpenThoughts).
"""

import argparse
import glob
import json
import math
import os
import queue
import shutil
import sys
import threading
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from configuration_aether_omni import AetherOmniConfig  # noqa: E402
from modeling_aether_omni import AetherOmniForCausalLM  # noqa: E402

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>"]
MODEL = dict(
    vocab_size=32768,
    d_model=768,
    n_heads=12,
    d_head=64,
    d_latent_kv=256,
    n_layers=16,
    n_routed_experts=8,
    moe_top_k=2,
    d_ffn=1024,
    max_seq_len=1024,
    sparse_window=256,
)
MAX_CHARS = 100_000


# ──────────────────────────────────────────────────────────────
#  OPTIMIZED MODEL (drop-in compatible with AetherOmniConfig & hf/)
# ──────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_len = max_len
        self._table = None

    def forward(self, seq_len: int, device: torch.device):
        if self._table is None or self._table[0] != device or self._table[1].shape[2] < seq_len:
            t = torch.arange(max(seq_len, self.max_len), device=device, dtype=torch.float32)
            emb = torch.cat([torch.outer(t, self.inv_freq.float().to(device))] * 2, dim=-1)
            self._table = (device, emb.cos()[None, None], emb.sin()[None, None])
        return self._table[1][:, :, :seq_len], self._table[2][:, :, :seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class MultiHeadLatentAttentionFast(nn.Module):
    def __init__(self, config: AetherOmniConfig, layer_idx: int):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.is_global = (layer_idx % 4 == 3)
        self.window = config.sparse_window
        self.max_seq_len = config.max_seq_len

        self.W_Q = nn.Linear(config.d_model, config.n_heads * config.d_head, bias=False)
        self.W_DKV = nn.Linear(config.d_model, config.d_latent_kv, bias=False)
        self.W_UK = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)
        self.W_UV = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)
        self.W_O = nn.Linear(config.n_heads * config.d_head, config.d_model, bias=False)

        self.q_norm = RMSNorm(config.d_head)
        self.k_norm = RMSNorm(config.d_head)
        self.rope = RotaryEmbedding(config.d_head, config.max_seq_len, config.rope_theta)
        self._window_mask = None

    def _get_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if self._window_mask is None or self._window_mask[0] != device or self._window_mask[1].shape[-1] < seq_len:
            L = max(seq_len, self.max_seq_len)
            q = torch.arange(L, device=device)[:, None]
            k = torch.arange(L, device=device)[None, :]
            self._window_mask = (device, ((k <= q) & (k > q - self.window))[None, None])
        return self._window_mask[1][:, :, :seq_len, :seq_len]

    def forward(self, x: torch.Tensor, attention_mask=None, cache=None) -> torch.Tensor:
        B, T, _ = x.shape
        past = cache["k"].shape[2] if cache else 0
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        c_kv = self.W_DKV(x)
        K = self.W_UK(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_UV(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q, K = self.q_norm(Q), self.k_norm(K)
        cos, sin = self.rope(past + T, x.device)
        Q, K = apply_rope(Q, K, cos[:, :, past:], sin[:, :, past:])

        if cache is not None:
            if past:
                K, V = torch.cat([cache["k"], K], 2), torch.cat([cache["v"], V], 2)
            cache["k"], cache["v"] = K, V

        if past:
            assert T == 1, "cached decoding takes one token per step"
            if not self.is_global:
                K, V = K[:, :, -self.window :], V[:, :, -self.window :]
            out = F.scaled_dot_product_attention(Q, K, V)
        elif attention_mask is None and (self.is_global or T <= self.window):
            out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        else:
            if self.is_global:
                q = torch.arange(T, device=x.device)[:, None]
                k = torch.arange(T, device=x.device)[None, :]
                allowed = (k <= q)[None, None]
            else:
                allowed = self._get_window_mask(T, x.device)
            if attention_mask is not None:
                allowed = allowed & attention_mask[:, None, None, :].bool()
                allowed = allowed | torch.eye(T, dtype=torch.bool, device=x.device)
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=allowed)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_O(out)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NodeBoundMoEFast(nn.Module):
    def __init__(self, config: AetherOmniConfig):
        super().__init__()
        self.top_k = config.moe_top_k
        self.n_experts = config.n_routed_experts
        self.shared = SwiGLUExpert(config.d_model, config.d_ffn)
        self.router = nn.Linear(config.d_model, config.n_routed_experts, bias=False)
        self.w_gate = nn.Parameter(torch.empty(config.n_routed_experts, config.d_model, config.d_ffn))
        self.w_up = nn.Parameter(torch.empty(config.n_routed_experts, config.d_model, config.d_ffn))
        self.w_down = nn.Parameter(torch.empty(config.n_routed_experts, config.d_ffn, config.d_model))

    def _can_grouped_mm(self, x: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and hasattr(F, "grouped_mm")
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        shared_out = self.shared(x)

        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)

        n_e = probs.size(-1)
        if self.training:
            frac_routed = F.one_hot(topk_i, n_e).float().sum(-2).mean((0, 1)) / self.top_k
            self.aux_loss = n_e * (frac_routed * probs.mean((0, 1))).sum()
        else:
            self.aux_loss = probs.new_zeros(())

        flat_x = x.reshape(-1, D)
        flat_i = topk_i.reshape(-1)
        flat_w = topk_w.reshape(-1)

        if flat_x.shape[0] == 1 and not self.training:
            out = x.new_zeros((1, D))
            for e, w in zip(flat_i.tolist(), flat_w):
                h = F.silu(flat_x @ self.w_gate[e]) * (flat_x @ self.w_up[e])
                out = out + w * (h @ self.w_down[e])
            return shared_out + out.view(B, T, D)

        order = torch.argsort(flat_i)
        tok_idx = torch.div(order, self.top_k, rounding_mode="floor")
        x_sorted = flat_x.index_select(0, tok_idx).contiguous()
        w_sorted = flat_w.index_select(0, order).unsqueeze(-1)
        counts = torch.bincount(flat_i, minlength=self.n_experts)

        if self._can_grouped_mm(x_sorted):
            offs = counts.cumsum(0, dtype=torch.int32)
            g = F.grouped_mm(x_sorted, self.w_gate.to(x_sorted.dtype), offs=offs)
            u = F.grouped_mm(x_sorted, self.w_up.to(x_sorted.dtype), offs=offs)
            o = F.grouped_mm(F.silu(g) * u, self.w_down.to(x_sorted.dtype), offs=offs) * w_sorted.to(x_sorted.dtype)
        else:
            # 1 sync per MoE layer (counts.tolist()) instead of 24+ nonzero() syncs in baseline.
            count_list = counts.tolist()
            wg = self.w_gate.to(x_sorted.dtype)
            wu = self.w_up.to(x_sorted.dtype)
            wd = self.w_down.to(x_sorted.dtype)
            chunks = []
            pos = 0
            for ei, cnt in enumerate(count_list):
                if cnt == 0:
                    continue
                xs = x_sorted[pos : pos + cnt]
                chunks.append((F.silu(xs @ wg[ei]) * (xs @ wu[ei])) @ wd[ei])
                pos += cnt
            o = torch.cat(chunks, dim=0) * w_sorted.to(x_sorted.dtype)

        flat_out = torch.zeros_like(flat_x)
        flat_out.index_add_(0, tok_idx, o.to(flat_out.dtype))
        return shared_out + flat_out.view(B, T, D)


class AO2BlockFast(nn.Module):
    def __init__(self, config: AetherOmniConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = MultiHeadLatentAttentionFast(config, layer_idx)
        self.ffn_norm = RMSNorm(config.d_model)
        self.moe = NodeBoundMoEFast(config)

    def forward(self, x: torch.Tensor, attention_mask=None, cache=None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), attention_mask=attention_mask, cache=cache)
        x = x + self.moe(self.ffn_norm(x))
        return x


class AetherOmniModelFast(PreTrainedModel):
    config_class = AetherOmniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def __init__(self, config: AetherOmniConfig):
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
        self.blocks = nn.ModuleList([AO2BlockFast(config, i) for i in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, NodeBoundMoEFast):
            for e in range(module.n_experts):
                nn.init.xavier_uniform_(module.w_gate.data[e].T)
                nn.init.xavier_uniform_(module.w_up.data[e].T)
                nn.init.xavier_uniform_(module.w_down.data[e].T)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, past_key_values=None):
        hidden_states = self.tok_emb(input_ids) if input_ids is not None else inputs_embeds
        for i, blk in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    blk, hidden_states, attention_mask, use_reentrant=False
                )
            else:
                hidden_states = blk(
                    hidden_states,
                    attention_mask=attention_mask,
                    cache=None if past_key_values is None else past_key_values[i],
                )
        return self.final_norm(hidden_states)


class AetherOmniForCausalLMFast(PreTrainedModel):
    config_class = AetherOmniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _tied_weights_keys = {
        "lm_head.weight": "model.tok_emb.weight",
        "mtp_head.weight": "model.tok_emb.weight",
    }

    def __init__(self, config: AetherOmniConfig):
        super().__init__(config)
        self.model = AetherOmniModelFast(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.mtp_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.mtp_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.tie_weights()
        self.post_init()

    def tie_weights(self, *args, **kwargs):
        self.lm_head.weight = self.model.tok_emb.weight
        self.mtp_head.weight = self.model.tok_emb.weight

    def _init_weights(self, module):
        self.model._init_weights(module)

    def to_baseline_state_dict(self) -> dict:
        """Convert fast stacked expert weights into standard hf_model state_dict layout."""
        sd = {}
        raw_sd = self.state_dict()
        for k, v in raw_sd.items():
            if not any(k.endswith(suf) for suf in (".moe.w_gate", ".moe.w_up", ".moe.w_down")):
                sd[k] = v
        for li in range(self.config.n_layers):
            prefix = f"model.blocks.{li}.moe"
            for ei in range(self.config.n_routed_experts):
                sd[f"{prefix}.experts.{ei}.w_gate.weight"] = raw_sd[f"{prefix}.w_gate"][ei].t().contiguous()
                sd[f"{prefix}.experts.{ei}.w_up.weight"] = raw_sd[f"{prefix}.w_up"][ei].t().contiguous()
                sd[f"{prefix}.experts.{ei}.w_down.weight"] = raw_sd[f"{prefix}.w_down"][ei].t().contiguous()
        return sd

    def load_from_baseline_state_dict(self, sd: dict):
        new_sd = {k: v for k, v in sd.items() if ".moe.experts." not in k}
        for li in range(self.config.n_layers):
            prefix = f"model.blocks.{li}.moe"
            new_sd[f"{prefix}.w_gate"] = torch.stack(
                [sd[f"{prefix}.experts.{ei}.w_gate.weight"].t().contiguous() for ei in range(self.config.n_routed_experts)],
                dim=0,
            )
            new_sd[f"{prefix}.w_up"] = torch.stack(
                [sd[f"{prefix}.experts.{ei}.w_up.weight"].t().contiguous() for ei in range(self.config.n_routed_experts)],
                dim=0,
            )
            new_sd[f"{prefix}.w_down"] = torch.stack(
                [sd[f"{prefix}.experts.{ei}.w_down.weight"].t().contiguous() for ei in range(self.config.n_routed_experts)],
                dim=0,
            )
        missing, unexpected = self.load_state_dict(new_sd, strict=False)
        assert set(missing) <= {"lm_head.weight", "mtp_head.weight"} and not unexpected, (missing, unexpected)
        self.tie_weights()

    def export_hf(self, folder: str):
        """Export standard hf_model safetensors + config loadable by ao2_kaggle.load_hf / export_gguf."""
        base = AetherOmniForCausalLM(self.config)
        missing, unexpected = base.load_state_dict(self.to_baseline_state_dict(), strict=False)
        assert set(missing) <= {"lm_head.weight", "mtp_head.weight"} and not unexpected, (missing, unexpected)
        base.tie_weights()
        base.save_pretrained(folder)

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None, past_key_values=None):
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
        )
        if labels is None:
            return CausalLMOutputWithPast(loss=None, logits=self.lm_head(hidden_states), past_key_values=past_key_values)

        labels = labels.masked_fill(labels == self.config.pad_token_id, -100)
        shift_logits = self.lm_head(hidden_states[..., :-1, :])
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(shift_logits.reshape(-1, self.config.vocab_size), labels[..., 1:].reshape(-1))

        if hidden_states.shape[1] > 2:
            mtp_logits = self.mtp_head(F.gelu(self.mtp_proj(hidden_states[..., :-2, :])))
            mtp_loss = loss_fct(mtp_logits.reshape(-1, self.config.vocab_size), labels[..., 2:].reshape(-1))
            loss = self.config.mtp_alpha * loss + self.config.mtp_beta * mtp_loss
        loss = loss + self.config.router_aux_coef * sum(b.moe.aux_loss for b in self.model.blocks)
        return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=past_key_values)


# ──────────────────────────────────────────────────────────────
#  TOKENIZER & COGNITIVE-CORE DATA MIX
# ──────────────────────────────────────────────────────────────
def new_tokenizer():
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def bpe_trainer(vocab):
    return trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )


# Cognitive-Core multi-trillion pool (scaled proportionally across sessions):
# (repo, config, share, (score_col, min_val) or None)
NEM = "nvidia/Nemotron-Pretraining-Specialized-v1"
MIX = [
    # ~50% reasoning-dense & filtered web text
    ("mlfoundations/dclm-baseline-1.0", None, 0.20, None),
    ("HuggingFaceFW/fineweb-edu", "default", 0.15, ("int_score", 4)),
    (NEM, "Nemotron-Pretraining-Wiki-Rewrite", 0.05, None),
    (NEM, "Nemotron-Pretraining-RQA", 0.05, None),
    (NEM, "Nemotron-Pretraining-InfiniByte-Reasoning", 0.05, None),
    # ~20% long-form technical PDFs & textbooks (RAG/reading grounding)
    ("HuggingFaceFW/finepdfs-edu", "eng_Latn", 0.10, None),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10, None),
    # ~18% code & algorithmic corpora
    ("OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", 0.06, None),
    ("OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", 0.06, None),
    (NEM, "Nemotron-Pretraining-Scientific-Coding", 0.06, None),
    # ~12% math & formal derivations
    ("HuggingFaceTB/finemath", "finemath-4plus", 0.06, None),
    (NEM, "Nemotron-Pretraining-Math-Textbooks", 0.06, None),
]


def rss():
    try:
        import psutil
        return f"{psutil.Process().memory_info().rss / 1e9:.1f}GB RAM"
    except ImportError:
        return "RAM ?"


def open_source(repo, cfg, filt):
    from datasets import load_dataset
    s = load_dataset(repo, cfg, split="train", streaming=True)
    cols = s.column_names or ["text"]
    if "text" not in cols:
        for alt in ("content", "code", "document"):
            if alt in cols:
                s = s.rename_column(alt, "text")
                break
    if filt:
        s = s.filter(lambda r, k=filt[0], m=filt[1]: r[k] is not None and r[k] >= m)
    return s.select_columns(["text"])


def isolated(fn, *args):
    import multiprocessing
    p = multiprocessing.get_context("spawn").Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode:
        raise RuntimeError(f"{fn.__name__}{args[:1]} exited with code {p.exitcode}")


def prep_tokenizer(tp):
    def sample():
        for repo, cfg, share, filt in MIX:
            try:
                print(f"tokenizer sample: {cfg or repo} ({rss()})", flush=True)
                # ponytail: 100k docs x 2k chars; 200k x 4k OOM-killed BPE merges on Colab's 12.7GB VM
                for r, _ in zip(open_source(repo, cfg, filt), range(int(100_000 * share))):
                    if r["text"]:
                        yield r["text"][:2000]
            except Exception as e:
                print(f"  [skip tok source {repo}] {e}", flush=True)
    tok = new_tokenizer()
    tok.train_from_iterator(sample(), bpe_trainer(MODEL["vocab_size"]))
    tok.save(tp)


def _hf_sync_file(repo_id: str, local_path: str, repo_path: str):
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=local_path, path_in_repo=repo_path, repo_id=repo_id)


def write_shards(
    ds,
    out,
    tokens,
    shard_tokens,
    deadline,
    tok,
    batch=1000,
    sync_repo=None,
    repo_prefix=None,
    prune_uploaded=False,
    max_shards_turn=0,
):
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"shards": 0, "tokens": 0, "stream": None}
    if st["stream"]:
        ds.load_state_dict(st["stream"])
    eos, texts, f, written, turn_shards = tok.token_to_id("<eos>"), [], None, 0, 0

    def flush():
        nonlocal f, written
        if f is None:
            f, written = open(os.path.join(out, f"train_{st['shards']:04d}.bin.tmp"), "wb"), 0
        for e in tok.encode_batch(texts):
            f.write(np.array(e.ids + [eos], np.uint16).tobytes())
            written += len(e.ids) + 1
        texts.clear()

    def close_shard():
        nonlocal f, turn_shards
        f.close()
        f = None
        shard_name = f"train_{st['shards']:04d}.bin"
        name = os.path.join(out, shard_name)
        os.replace(name + ".tmp", name)
        st.update(shards=st["shards"] + 1, tokens=st["tokens"] + written, stream=ds.state_dict())
        json.dump(st, open(sp + ".tmp", "w"))
        os.replace(sp + ".tmp", sp)
        turn_shards += 1
        print(f"  shard {st['shards']} done, {st['tokens'] / 1e9:.3f}B tokens ({rss()})", flush=True)
        if sync_repo and repo_prefix:
            _hf_sync_file(sync_repo, name, f"{repo_prefix}/{shard_name}")
            _hf_sync_file(sync_repo, sp, f"{repo_prefix}/state.json")
            print(f"  uploaded {repo_prefix}/{shard_name} to {sync_repo}", flush=True)
            if prune_uploaded and os.path.exists(name):
                os.remove(name)

    for row in ds:
        if not row["text"]:
            continue
        texts.append(row["text"][:MAX_CHARS])
        if len(texts) < batch:
            continue
        flush()
        if written >= shard_tokens or st["tokens"] + written >= tokens:
            close_shard()
            if st["tokens"] >= tokens or time.time() > deadline or (max_shards_turn and turn_shards >= max_shards_turn):
                break
    else:
        if texts:
            flush()
        if f is not None:
            close_shard()
        print(f"  source exhausted at {st['tokens'] / 1e9:.3f}B of {tokens / 1e9:.2f}B budget", flush=True)
        st["tokens"] = max(st["tokens"], tokens)
    if f is not None:
        f.close()
        os.remove(f.name)
    if st["tokens"] >= tokens:
        done_path = os.path.join(out, "DONE")
        open(done_path, "w").close()
        if sync_repo and repo_prefix:
            _hf_sync_file(sync_repo, done_path, f"{repo_prefix}/DONE")


def prep_source(i, sub, tokens, shard_tokens, deadline, tp, sync_repo=None, prune_uploaded=False, max_shards_turn=0):
    import datasets
    datasets.config.STREAMING_READ_MAX_RETRIES = 60
    datasets.config.STREAMING_READ_RETRY_INTERVAL = 10
    repo, cfg, _, filt = MIX[i]
    write_shards(
        open_source(repo, cfg, filt),
        sub,
        tokens,
        shard_tokens,
        deadline,
        Tokenizer.from_file(tp),
        sync_repo=sync_repo,
        repo_prefix=f"data/{i:02d}",
        prune_uploaded=prune_uploaded,
        max_shards_turn=max_shards_turn,
    )


def prep(a):
    import datasets
    datasets.config.STREAMING_READ_MAX_RETRIES = 60
    datasets.config.STREAMING_READ_RETRY_INTERVAL = 10
    os.makedirs(a.out, exist_ok=True)
    deadline, tp = time.time() + a.hours * 3600, os.path.join(a.out, "tokenizer.json")
    run = isolated if getattr(a, "isolate", True) else (lambda fn, *args: fn(*args))
    sync_repo = getattr(a, "sync_repo", None)
    prune_uploaded = getattr(a, "prune_uploaded", False)
    shards_per_cycle = getattr(a, "shards_per_cycle", 0)
    src_ids = (
        [int(x) for x in a.sources.split(",") if x.strip()]
        if getattr(a, "sources", None)
        else list(range(len(MIX)))
    )

    if not os.path.exists(tp):
        run(prep_tokenizer, tp)
        if sync_repo:
            _hf_sync_file(sync_repo, tp, "data/tokenizer.json")
            print(f"uploaded data/tokenizer.json to {sync_repo}", flush=True)

    while time.time() <= deadline:
        progressed = False
        for i in src_ids:
            repo, cfg, share, _ = MIX[i]
            sub = os.path.join(a.out, f"{i:02d}")
            if os.path.exists(os.path.join(sub, "DONE")):
                continue
            progressed = True
            print(f"source {i}: {cfg or repo}, budget {share * a.tokens / 1e9:.2f}B tokens", flush=True)
            try:
                run(
                    prep_source,
                    i,
                    sub,
                    share * a.tokens,
                    a.shard_tokens,
                    deadline,
                    tp,
                    sync_repo,
                    prune_uploaded,
                    shards_per_cycle,
                )
            except Exception as e:
                print(f"  [WARN] source {i} ({repo}) failed/skipped: {e}", flush=True)
            if time.time() > deadline:
                break
        if not progressed or not shards_per_cycle:
            break

    if all(os.path.exists(os.path.join(a.out, f"{i:02d}", "DONE")) for i in range(len(MIX))):
        done_path = os.path.join(a.out, "DONE")
        open(done_path, "w").close()
        if sync_repo:
            _hf_sync_file(sync_repo, done_path, "data/DONE")
        print("prep done", flush=True)
    else:
        print("prep paused; rerun to resume", flush=True)


# ──────────────────────────────────────────────────────────────
#  ASYNC PINNED PREFETCHING & PRE-TOKENIZED SFT
# ──────────────────────────────────────────────────────────────
def load_data(path):
    files = sorted(glob.glob(os.path.join(path, "**", "train_*.bin"), recursive=True)) if os.path.isdir(path) else [path]
    if not files:
        raise FileNotFoundError(f"No train_*.bin shards found in {path}")
    return [np.memmap(f, np.uint16, "r") for f in files]


class AsyncPretrainLoader:
    """Background producer sampling memmap shards into pinned CPU memory."""

    def __init__(self, data, bs: int, T: int, seed: int, rank: int, world: int, start_micro: int = 0):
        self.data = data
        self.sizes = torch.tensor([max(len(d) - T, 0) for d in data], dtype=torch.float)
        assert self.sizes.sum() > 0, "Shards shorter than sequence length T"
        self.bs = bs
        self.T = T
        self.seed = seed
        self.rank = rank
        self.world = world
        self.micro_idx = start_micro
        self.q = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        pin = torch.cuda.is_available()
        while not self.stop_event.is_set():
            g = torch.Generator().manual_seed((self.seed * 1_000_003 + self.micro_idx) * self.world + self.rank)
            self.micro_idx += 1
            rows = []
            for s in torch.multinomial(self.sizes, self.bs, replacement=True, generator=g).tolist():
                i = int(torch.randint(len(self.data[s]) - self.T, (1,), generator=g))
                rows.append(torch.from_numpy(self.data[s][i : i + self.T].astype(np.int64)))
            x = torch.stack(rows)
            if pin:
                x = x.pin_memory()
            while not self.stop_event.is_set():
                try:
                    self.q.put(x, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self, dev: str):
        x = self.q.get().to(dev, non_blocking=True)
        return x, x

    def close(self):
        self.stop_event.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=1.0)


def encode_chat(tok, msgs, T):
    ids, lab = [], []
    for m in msgs:
        role = m.get("role") or ("user" if m.get("from") in ("human", "user") else "assistant")
        content = m.get("content") if "content" in m else m.get("value", "")
        head = tok.encode(f"<|im_start|>{role}\n").ids
        body = tok.encode(f"{content}<|im_end|>\n").ids
        ids += head + body
        lab += [-100] * len(head) + (body if role == "assistant" else [-100] * len(body))
    return ids[:T], lab[:T]


# Upgraded SFT mix: chat + instruction/formatting following + math + long-form reasoning
SFT_MIX = [
    ("HuggingFaceTB/smol-smoltalk", "train", 0.35),
    ("allenai/tulu-3-sft-mixture", "train", 0.30),
    ("nvidia/OpenMathInstruct-2", "train_1M", 0.25),
    ("open-thoughts/OpenThoughts-114k", "train", 0.10),
]


def _extract_msgs(row):
    sys_msg = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    if row.get("messages"):
        return sys_msg + list(row["messages"])
    if row.get("conversations"):
        return sys_msg + list(row["conversations"])
    if "problem" in row and "generated_solution" in row:
        return [{"role": "user", "content": row["problem"]}, {"role": "assistant", "content": row["generated_solution"]}]
    if "instruction" in row and "output" in row:
        return [{"role": "user", "content": row["instruction"]}, {"role": "assistant", "content": row["output"]}]
    return None


class AsyncSFTLoader:
    """Pre-tokenizes capped SFT pools once so GPU training never stalls on Arrow/BPE."""

    def __init__(self, tok, bs: int, T: int, seed: int, rank: int, world: int, max_per_source: int = 80_000):
        from datasets import load_dataset
        self.bs = bs
        self.seed = seed
        self.rank = rank
        self.world = world
        self.micro_idx = 0
        self.pools = []
        self.weights = []

        for repo, split, share in SFT_MIX:
            try:
                ds = load_dataset(repo, split=split)
            except Exception as e:
                if rank == 0:
                    print(f"  [WARN] SFT source {repo} skipped: {e}", flush=True)
                continue
            n_take = min(len(ds), max_per_source)
            rows = []
            for row in ds.select(range(n_take)):
                msgs = _extract_msgs(row)
                if not msgs:
                    continue
                ids, lab = encode_chat(tok, msgs, 10**9)
                if len(ids) <= T and any(l != -100 for l in lab):
                    rows.append((ids, lab))
            if rows:
                self.pools.append(rows)
                self.weights.append(share)
                if rank == 0:
                    print(f"  SFT pre-tokenized {repo}: {len(rows):,} conversations", flush=True)

        assert self.pools, "No SFT sources loaded"
        self.w_tensor = torch.tensor(self.weights, dtype=torch.float)
        self.q = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        pin = torch.cuda.is_available()
        while not self.stop_event.is_set():
            g = torch.Generator().manual_seed((self.seed * 1_000_003 + self.micro_idx) * self.world + self.rank)
            self.micro_idx += 1
            batch = []
            for _ in range(self.bs):
                p_idx = int(torch.multinomial(self.w_tensor, 1, generator=g).item())
                pool = self.pools[p_idx]
                r_idx = int(torch.randint(len(pool), (1,), generator=g).item())
                batch.append(pool[r_idx])
            L = max(len(r[0]) for r in batch)
            x = torch.tensor([r[0] + [0] * (L - len(r[0])) for r in batch], dtype=torch.long)
            y = torch.tensor([r[1] + [-100] * (L - len(r[1])) for r in batch], dtype=torch.long)
            if pin:
                x, y = x.pin_memory(), y.pin_memory()
            while not self.stop_event.is_set():
                try:
                    self.q.put((x, y), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self, dev: str):
        x, y = self.q.get()
        return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

    def close(self):
        self.stop_event.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=1.0)


# ──────────────────────────────────────────────────────────────
#  TRAINING LOOP
# ──────────────────────────────────────────────────────────────
def lr_at(step, total, peak):
    warm, decay = min(200, max(1, total // 10)), int(total * 0.8)
    if step < warm:
        return peak * (step + 1) / warm
    return peak if step < decay else peak * (total - step) / max(1, total - decay)


def build(tok):
    cfg = AetherOmniConfig(**MODEL, pad_token_id=0, bos_token_id=1, eos_token_id=2, unk_token_id=3)
    assert tok.get_vocab_size() == cfg.vocab_size
    return AetherOmniForCausalLMFast(cfg)


def tok_path(a):
    if a.tok:
        return a.tok
    p = a.data or a.resume or a.init
    return os.path.join(p if os.path.isdir(p) else os.path.dirname(p), "tokenizer.json")


def train(a):
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tp = tok_path(a)
    tok = Tokenizer.from_file(tp)
    raw = build(tok)
    step, ck = 0, None
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location="cpu")
        sd = ck["model"]
        if any(".moe.experts." in k for k in sd):
            raw.load_from_baseline_state_dict(sd)
        else:
            raw.load_state_dict(sd)
    raw.to(dev)
    raw.model.gradient_checkpointing = True

    params = [p for p in raw.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=(dev == "cuda"),
    )
    use_bf16 = dev == "cuda" and getattr(a, "bf16", False) and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and not use_bf16))
    if a.resume:
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
    del ck
    model = torch.nn.parallel.DistributedDataParallel(raw, device_ids=[torch.cuda.current_device()]) if ddp else raw

    if a.mode == "pretrain":
        data = load_data(a.data)
        total = a.steps or int(a.tokens // (a.bs * a.T * a.accum * world))
        loader = AsyncPretrainLoader(data, a.bs, a.T, a.seed, rank, world, start_micro=step * a.accum)
    else:
        if ddp and rank:
            dist.barrier()
        total = a.steps or 4000
        loader = AsyncSFTLoader(tok, a.bs, a.T, a.seed, rank, world)
        if ddp and not rank:
            dist.barrier()

    def save():
        if rank:
            return
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, "ckpt.pt")
        torch.save(
            {"model": raw.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step},
            p + ".tmp",
        )
        os.replace(p + ".tmp", p)
        if os.path.abspath(tp) != os.path.abspath(os.path.join(a.out, "tokenizer.json")):
            shutil.copy(tp, a.out)

    if rank == 0:
        print(
            f"{a.mode}: {sum(p.numel() for p in params) / 1e6:.0f}M params, step {step}/{total}, "
            f"{a.bs * a.T * a.accum * world:,} tok/step, dtype={amp_dtype if dev == 'cuda' else 'fp32'}",
            flush=True,
        )
    t0 = tlog = time.time()
    first = last = None
    try:
        while step < total:
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, total, a.lr)
            for micro in range(a.accum):
                x, y = loader.next_batch(dev)
                if ddp:
                    model.require_backward_grad_sync = (micro == a.accum - 1)
                with torch.autocast(dev, dtype=amp_dtype, enabled=(dev == "cuda")):
                    loss = model(input_ids=x, labels=y).loss / a.accum
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            check_stop = (step % 10 == 0) or (step % a.save_every == 0) or (step == total)
            if check_stop:
                last = loss.item() * a.accum
                first = first if first is not None else last
                if rank == 0 and step % 10 == 0:
                    dt, tlog = time.time() - tlog, time.time()
                    print(
                        f"step {step}/{total} loss {last:.3f} lr {lr_at(step, total, a.lr):.2e} "
                        f"tok/s {10 * a.bs * a.T * a.accum * world / dt:,.0f}",
                        flush=True,
                    )
                stop = torch.tensor(int(time.time() - t0 > a.hours * 3600), device=dev)
                if ddp:
                    dist.broadcast(stop, 0)
                if step % a.save_every == 0 or stop.item() or step == total:
                    save()
                if stop.item():
                    break
    finally:
        loader.close()

    if rank == 0:
        if step == total:
            raw.export_hf(os.path.join(a.out, "hf"))
            print("done", flush=True)
        else:
            print(f"time limit at step {step}/{total}: resume with --resume {a.out}/ckpt.pt", flush=True)
    if ddp:
        dist.destroy_process_group()
    return first, last


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    tok = new_tokenizer()
    tok.train_from_iterator(["hello world hi there user assistant"] * 50, bpe_trainer(300))
    tok.save(os.path.join(d, "tokenizer.json"))
    MODEL.update(
        vocab_size=tok.get_vocab_size(),
        d_model=64,
        n_heads=4,
        d_head=16,
        d_latent_kv=32,
        n_layers=4,
        n_routed_experts=4,
        d_ffn=64,
        max_seq_len=64,
        sparse_window=8,
    )
    data = os.path.join(d, "train.bin")
    np.tile(np.arange(10, 42, dtype=np.uint16), 500).tofile(data)
    base = ["pretrain", "--data", data, "--bs", "4", "--T", "64", "--accum", "1", "--lr", "3e-3", "--out", d]
    first, last = train(parser().parse_args(base + ["--steps", "40"]))
    assert last < first / 2, (first, last)
    # Verify exported hf/ folder loads cleanly with standard AetherOmniForCausalLM
    from safetensors.torch import load_file
    hf_dir = os.path.join(d, "hf")
    std = AetherOmniForCausalLM(AetherOmniConfig.from_pretrained(hf_dir))
    sd = load_file(os.path.join(hf_dir, "model.safetensors"))
    missing, unexpected = std.load_state_dict(sd, strict=False)
    assert set(missing) <= {"lm_head.weight", "mtp_head.weight"} and not unexpected
    del sd, std
    # Verify resume from ckpt.pt
    train(parser().parse_args(base + ["--steps", "50", "--resume", os.path.join(d, "ckpt.pt")]))
    assert torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu")["step"] == 50
    shutil.rmtree(d, ignore_errors=True)
    print(f"selftest ok: loss {first:.2f} -> {last:.2f}, hf export + resume ok")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prep", "pretrain", "sft", "selftest"])
    p.add_argument("--data")
    p.add_argument("--tok")
    p.add_argument("--resume")
    p.add_argument("--init")
    p.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle") else "out")
    p.add_argument("--tokens", type=float, default=15e9)
    p.add_argument("--shard_tokens", type=float, default=2.5e8)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--accum", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hours", type=float, default=11.5)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--sync_repo", default=None)
    p.add_argument("--prune_uploaded", action="store_true")
    p.add_argument("--sources", default=None)
    p.add_argument("--shards_per_cycle", type=int, default=0)
    return p


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args()
    if a.lr is None:
        a.lr = 3e-4 if a.mode == "sft" else 1e-3
    if a.mode == "sft" and a.accum == 64:
        a.accum = 16
    {"prep": prep, "pretrain": train, "sft": train, "selftest": lambda _: selftest()}[a.mode](a)
