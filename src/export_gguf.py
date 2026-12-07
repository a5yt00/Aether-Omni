"""Export an Aether-Omni-2 hf/ folder to GGUF so llama.cpp (and Ollama) can run it.

No llama.cpp changes: Aether maps onto llama.cpp's built-in `exaone-moe` architecture.
  - MLA folds exactly into plain attention: K = W_UK @ W_DKV x, V = W_UV @ W_DKV x.
  - per-head QK RMSNorm before NEOX RoPE, softmax top-k renormalized MoE, always-on shared
    SwiGLU expert, tied output: all identical.
  - exaone-moe skips RoPE on its non-sliding layers, so every layer is marked sliding
    (pattern 0) with window = --window. Exact while the conversation is <= 256 tokens (Aether's
    training window); beyond that the 4 global layers also see only `--window` tokens.
  - the MTP head is not exported (llama.cpp does plain next-token decoding).

usage: python src/export_gguf.py models/aether-sft --dtype f32 --out models/aether-sft/aether2-394m-sft-f32.gguf
naming: aether2-<params>-<stage>-<precision>.gguf; Ollama tags aether2:<params>-<precision>, aether2 = f32
quantize: tools/llama.cpp/llama-quantize.exe <f16.gguf> aether2-394m-sft-q8_0.gguf Q8_0
"""
import argparse, json, os, sys
import numpy as np
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ao2_kaggle import load_hf  # noqa: E402

ARCH = "exaone-moe"
CHATML = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
          "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def export(folder, out=None, window=None, dtype="f16"):
    m = load_hf(folder)  # strict load: every tensor checked against the file
    c = m.config
    sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    # matrices in f16 (or f32 for an exact reference); norms and router always stay f32
    f16 = (lambda x: x.astype(np.float16)) if dtype == "f16" else (lambda x: x.astype(np.float32))
    out = out or os.path.join(folder, f"aether-{dtype}.gguf")

    w = gguf.GGUFWriter(out, ARCH)
    w.add_name("Aether-Omni-2")
    # label the precision so tools (Ollama, llama.cpp) show F32/F16 instead of "unknown"
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if dtype == "f16" else gguf.LlamaFileType.ALL_F32)
    w.add_context_length(c.max_seq_len)
    w.add_embedding_length(c.d_model)
    w.add_block_count(c.n_layers)
    w.add_feed_forward_length(c.d_ffn)
    w.add_head_count(c.n_heads)
    w.add_head_count_kv(c.n_heads)
    w.add_key_length(c.d_head)
    w.add_value_length(c.d_head)
    w.add_rope_dimension_count(c.d_head)
    w.add_rope_freq_base(c.rope_theta)
    w.add_layer_norm_rms_eps(1e-6)  # every RMSNorm in Aether uses eps=1e-6
    w.add_expert_count(c.n_routed_experts)
    w.add_expert_used_count(c.moe_top_k)
    w.add_expert_shared_count(1)
    w.add_expert_feed_forward_length(c.d_ffn)
    w.add_expert_shared_feed_forward_length(c.d_ffn)
    w.add_uint32(f"{ARCH}.expert_gating_func", 1)  # 1 = softmax
    w.add_bool(f"{ARCH}.expert_weights_norm", True)  # renormalize the top-k weights
    w.add_float32(f"{ARCH}.expert_weights_scale", 1.0)
    w.add_uint32(f"{ARCH}.leading_dense_block_count", 0)
    w.add_uint32(f"{ARCH}.attention.sliding_window", window or c.max_seq_len)
    w.add_uint32(f"{ARCH}.attention.sliding_window_pattern", 0)  # 0 = every layer sliding -> every layer RoPE

    tj = json.load(open(os.path.join(folder, "tokenizer.json"), encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    assert len(vocab) == c.vocab_size, (len(vocab), c.vocab_size)
    tokens = [""] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    specials = {x["content"]: x["id"] for x in tj["added_tokens"]}
    w.add_tokenizer_model("gpt2")  # byte-level BPE
    w.add_tokenizer_pre("gpt-2")   # tokenizers' ByteLevel pre-tokenizer = GPT-2 split regex
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.CONTROL if i in specials.values() else gguf.TokenType.NORMAL
                       for i in range(len(tokens))])
    w.add_token_merges([mg if isinstance(mg, str) else " ".join(mg) for mg in tj["model"]["merges"]])
    w.add_bos_token_id(specials["<bos>"])
    w.add_eos_token_id(specials["<|im_end|>"])  # chat replies end with <|im_end|>
    w.add_pad_token_id(specials["<pad>"])
    w.add_unk_token_id(specials["<unk>"])
    w.add_add_bos_token(False)  # Aether was trained/fine-tuned without a leading <bos> in chats
    w.add_chat_template(CHATML)

    w.add_tensor("token_embd.weight", f16(sd["model.tok_emb.weight"]))
    # Aether's lm_head IS the embedding (tied); exaone-moe requires an explicit output.weight, so write a copy
    w.add_tensor("output.weight", f16(sd["model.tok_emb.weight"]))
    w.add_tensor("output_norm.weight", sd["model.final_norm.weight"])
    for i in range(c.n_layers):
        p, b = f"model.blocks.{i}.", f"blk.{i}."
        dkv = sd[p + "attn.W_DKV.weight"]  # (d_latent_kv, d_model)
        w.add_tensor(b + "attn_norm.weight", sd[p + "attn_norm.weight"])
        w.add_tensor(b + "attn_q.weight", f16(sd[p + "attn.W_Q.weight"]))
        w.add_tensor(b + "attn_k.weight", f16(sd[p + "attn.W_UK.weight"] @ dkv))  # MLA folded, exact
        w.add_tensor(b + "attn_v.weight", f16(sd[p + "attn.W_UV.weight"] @ dkv))
        w.add_tensor(b + "attn_output.weight", f16(sd[p + "attn.W_O.weight"]))
        w.add_tensor(b + "attn_q_norm.weight", sd[p + "attn.q_norm.weight"])
        w.add_tensor(b + "attn_k_norm.weight", sd[p + "attn.k_norm.weight"])
        w.add_tensor(b + "ffn_norm.weight", sd[p + "ffn_norm.weight"])
        w.add_tensor(b + "ffn_gate_inp.weight", sd[p + "moe.router.weight"])
        for ours, theirs in (("w_gate", "gate"), ("w_up", "up"), ("w_down", "down")):
            w.add_tensor(b + f"ffn_{theirs}_exps.weight", f16(np.stack(
                [sd[p + f"moe.experts.{e}.{ours}.weight"] for e in range(c.n_routed_experts)])))
            w.add_tensor(b + f"ffn_{theirs}_shexp.weight", f16(sd[p + f"moe.shared.{ours}.weight"]))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({os.path.getsize(out) / 1e9:.2f} GB)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="hf/ export folder with config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--out")
    ap.add_argument("--window", type=int, help="attention window for every layer (default: max_seq_len)")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="f32 = exact reference for checking")
    a = ap.parse_args()
    export(a.folder, a.out, a.window, a.dtype)
