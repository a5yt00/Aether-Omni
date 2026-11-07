import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union, List, Dict
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
try:
    from .configuration_aether_omni import AetherOmniConfig
except ImportError:
    from configuration_aether_omni import AetherOmniConfig

# ──────────────────────────────────────────────────────────────
#  RMSNORM & ROTARY EMBEDDING (RoPE)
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

    def forward(self, seq_len: int, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freq = torch.outer(t, self.inv_freq)
        emb = torch.cat([freq, freq], dim=-1)
        return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


# ──────────────────────────────────────────────────────────────
#  MULTI-HEAD LATENT ATTENTION (MLA)
# ──────────────────────────────────────────────────────────────
class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: AetherOmniConfig, layer_idx: int):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.is_global = (layer_idx % 4 == 3)
        self.window = config.sparse_window

        self.W_Q = nn.Linear(config.d_model, config.n_heads * config.d_head, bias=False)
        self.W_DKV = nn.Linear(config.d_model, config.d_latent_kv, bias=False)
        self.W_UK = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)
        self.W_UV = nn.Linear(config.d_latent_kv, config.n_heads * config.d_head, bias=False)
        self.W_O = nn.Linear(config.n_heads * config.d_head, config.d_model, bias=False)

        self.q_norm = RMSNorm(config.d_head)
        self.k_norm = RMSNorm(config.d_head)
        self.rope = RotaryEmbedding(config.d_head, config.max_seq_len, config.rope_theta)
        self.scale = 1.0 / math.sqrt(config.d_head)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        c_kv = self.W_DKV(x)
        K = self.W_UK(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_UV(c_kv).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q, K = self.q_norm(Q), self.k_norm(K)
        cos, sin = self.rope(T, x.device)
        Q, K = apply_rope(Q, K, cos[:T], sin[:T])

        if self.is_global and attention_mask is None:
            out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        else:
            q = torch.arange(T, device=x.device)[:, None]
            k = torch.arange(T, device=x.device)[None, :]
            allowed = k <= q
            if not self.is_global:
                allowed = allowed & (k > q - self.window)  # sliding window (old mask was a no-op)
            allowed = allowed[None, None]
            if attention_mask is not None:  # 2D (B, T) padding mask, 1 = keep
                allowed = allowed & attention_mask[:, None, None, :].bool()
                allowed = allowed | torch.eye(T, dtype=torch.bool, device=x.device)  # no all-masked rows -> no NaN
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=allowed)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_O(out)


# ──────────────────────────────────────────────────────────────
#  SWIGLU EXPERT & NODE-BOUND MoE
# ──────────────────────────────────────────────────────────────
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NodeBoundMoE(nn.Module):
    def __init__(self, config: AetherOmniConfig):
        super().__init__()
        self.top_k = config.top_k
        self.shared = SwiGLUExpert(config.d_model, config.d_ffn)
        self.experts = nn.ModuleList([
            SwiGLUExpert(config.d_model, config.d_ffn) for _ in range(config.n_routed_experts)
        ])
        self.router = nn.Linear(config.d_model, config.n_routed_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        shared_out = self.shared(x)

        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)

        # Switch-style load balance loss (~1.0 when balanced); read by AetherOmniForCausalLM.
        n_e = probs.size(-1)
        frac_routed = F.one_hot(topk_i, n_e).float().sum(-2).mean((0, 1)) / self.top_k
        self.aux_loss = n_e * (frac_routed * probs.mean((0, 1))).sum()

        flat_x = x.reshape(-1, D)
        flat_out = torch.zeros_like(flat_x)
        flat_i = topk_i.reshape(-1, self.top_k)
        flat_w = topk_w.reshape(-1, self.top_k)

        # No "skip empty expert" branch: every expert stays in the graph (DDP needs it) and no GPU sync.
        for ei, expert in enumerate(self.experts):
            mask = (flat_i == ei).any(dim=-1)
            w = (flat_w * (flat_i == ei).float()).sum(dim=-1)
            flat_out[mask] += expert(flat_x[mask]) * w[mask].unsqueeze(-1)

        return shared_out + flat_out.view(B, T, D)


# ──────────────────────────────────────────────────────────────
#  TRANSFORMER BLOCK
# ──────────────────────────────────────────────────────────────
class AO2Block(nn.Module):
    def __init__(self, config: AetherOmniConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = MultiHeadLatentAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.d_model)
        self.moe = NodeBoundMoE(config)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), attention_mask=attention_mask)
        x = x + self.moe(self.ffn_norm(x))
        return x


# ──────────────────────────────────────────────────────────────
#  BASE MODEL & CAUSAL MODEL WRAPPER
# ──────────────────────────────────────────────────────────────
class AetherOmniPreTrainedModel(PreTrainedModel):
    config_class = AetherOmniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class AetherOmniModel(AetherOmniPreTrainedModel):
    def __init__(self, config: AetherOmniConfig):
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
        self.blocks = nn.ModuleList([
            AO2Block(config, i) for i in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(config.d_model)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.tok_emb

    def set_input_embeddings(self, value):
        self.tok_emb = value

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            hidden_states = self.tok_emb(input_ids)
        elif inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            raise ValueError("You must specify either input_ids or inputs_embeds")

        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    blk, hidden_states, attention_mask, use_reentrant=False
                )
            else:
                hidden_states = blk(hidden_states, attention_mask=attention_mask)

        return self.final_norm(hidden_states)


class AetherOmniForCausalLM(AetherOmniPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {
        "lm_head.weight": "model.tok_emb.weight",
        "mtp_head.weight": "model.tok_emb.weight"
    }

    def __init__(self, config: AetherOmniConfig):
        super().__init__(config)
        self.model = AetherOmniModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # MTP Heads
        self.mtp_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.mtp_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying
        self.tie_weights()

        self.post_init()
        # config.top_k is the MoE router's top-k; HF would otherwise read it as a sampling top_k.
        if getattr(self, "generation_config", None) is not None:
            from transformers import GenerationConfig
            self.generation_config.top_k = GenerationConfig().top_k

    def tie_weights(self, *args, **kwargs):
        self.lm_head.weight = self.model.tok_emb.weight
        self.mtp_head.weight = self.model.tok_emb.weight

    def get_input_embeddings(self):
        return self.model.tok_emb

    def set_input_embeddings(self, value):
        self.model.tok_emb = value
        self.lm_head.weight = value.weight
        self.mtp_head.weight = value.weight

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings
        self.model.tok_emb.weight = new_embeddings.weight
        self.mtp_head.weight = new_embeddings.weight

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # HF convention: -100 is ignored; pad is ignored too.
            labels = labels.masked_fill(labels == self.config.pad_token_id, -100)
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
            
            # Optional MTP loss calculation if targets are supplied
            # In standard Hugging Face pipeline, labels is shift target for next-token prediction
            # We can calculate MTP loss if sequence length is sufficient
            if input_ids is not None and input_ids.shape[1] > 2:
                mtp_logits = self.mtp_head(F.gelu(self.mtp_proj(hidden_states)))
                # shift for t+2 prediction
                shift_mtp_logits = mtp_logits[..., :-2, :].contiguous()
                shift_mtp_labels = labels[..., 2:].contiguous()
                mtp_loss = loss_fct(shift_mtp_logits.view(-1, self.config.vocab_size), shift_mtp_labels.view(-1))
                loss = self.config.mtp_alpha * loss + self.config.mtp_beta * mtp_loss
            loss = loss + self.config.router_aux_coef * sum(b.moe.aux_loss for b in self.model.blocks)

        if not return_dict:
            output = (logits,) + (hidden_states,)
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # Disable past_key_values for simple generation loop without KV caching implementation
        return {"input_ids": input_ids}

    def _reorder_cache(self, past_key_values, beam_idx):
        return past_key_values


# Register custom model auto class
try:
    from transformers import AutoModelForCausalLM
    AutoModelForCausalLM.register(AetherOmniConfig, AetherOmniForCausalLM)
except Exception:
    pass
