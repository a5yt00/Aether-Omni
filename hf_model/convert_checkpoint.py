import torch
import os
import shutil
import json
from configuration_aether_omni import AetherOmniConfig
from modeling_aether_omni import AetherOmniForCausalLM

CKPT_DIR = r"d:\Athere\model\v1"
OUTPUT_DIR = r"d:\Athere\hf_model"

print("=" * 60)
print("  CONVERTING CHECKPOINT TO HUGGINGFACE FORMAT")
print("=" * 60)

# 1. Load original checkpoint
ckpt_path = os.path.join(CKPT_DIR, "ao2_model.pt")
print(f"Loading original checkpoint from {ckpt_path}...")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

# 2. Extract config and instantiate HF Config
orig_cfg = ckpt["config"]
print("Original Config:")
for k, v in orig_cfg.items():
    print(f"  {k}: {v}")

hf_config = AetherOmniConfig(
    vocab_size=orig_cfg["vocab_size"],
    d_model=orig_cfg["d_model"],
    n_heads=orig_cfg["n_heads"],
    d_head=orig_cfg["d_head"],
    d_latent_kv=orig_cfg["d_latent_kv"],
    n_layers=orig_cfg["n_layers"],
    n_routed_experts=orig_cfg["n_routed_experts"],
    top_k=orig_cfg["top_k"],
    d_ffn=orig_cfg["d_ffn"],
    max_seq_len=orig_cfg["max_seq_len"],
    sparse_window=orig_cfg["sparse_window"],
    rope_theta=orig_cfg["rope_theta"],
    mtp_alpha=orig_cfg["mtp_alpha"],
    mtp_beta=orig_cfg["mtp_beta"],
    pad_token_id=orig_cfg.get("pad_id", 0),
)

# Save configuration
os.makedirs(OUTPUT_DIR, exist_ok=True)
hf_config.save_pretrained(OUTPUT_DIR)
print(f"Saved HF Config to {os.path.join(OUTPUT_DIR, 'config.json')}")

# 3. Instantiate HF Model
print("Instantiating HuggingFace model...")
hf_model = AetherOmniForCausalLM(hf_config)

# 4. Map state dict keys
print("Mapping state dict weights...")
orig_sd = ckpt["model_state_dict"]
hf_sd = hf_model.state_dict()

mapped_sd = {}
for orig_key, tensor in orig_sd.items():
    # Mapping logic
    if orig_key.startswith("blocks."):
        # e.g., blocks.0.attn.W_Q.weight -> model.blocks.0.attn.W_Q.weight
        hf_key = "model." + orig_key
    elif orig_key == "tok_emb.weight":
        hf_key = "model.tok_emb.weight"
    elif orig_key == "final_norm.weight":
        hf_key = "model.final_norm.weight"
    else:
        # e.g., lm_head.weight, mtp_proj.weight, mtp_head.weight
        hf_key = orig_key

    # Verification
    if hf_key not in hf_sd:
        print(f"  [Warning] mapped key '{hf_key}' not found in HF model state dict!")
        continue
    
    if hf_sd[hf_key].shape != tensor.shape:
        print(f"  [Error] Shape mismatch for {hf_key}! HF {list(hf_sd[hf_key].shape)} vs Orig {list(tensor.shape)}")
        continue
        
    mapped_sd[hf_key] = tensor

# Load mapped weights to verify correctness
hf_model.load_state_dict(mapped_sd)
print("State dict loaded successfully into HF model structure!")

# 5. Save model weights
hf_model.save_pretrained(OUTPUT_DIR)
print(f"Saved HF Model weights to {OUTPUT_DIR}")

# 6. Copy tokenizer files and create tokenizer_config.json
orig_tok_path = os.path.join(CKPT_DIR, "tokenizer.json")
dst_tok_path = os.path.join(OUTPUT_DIR, "tokenizer.json")
shutil.copy(orig_tok_path, dst_tok_path)
print(f"Copied tokenizer.json to {dst_tok_path}")

# Create tokenizer_config.json for AutoTokenizer
tokenizer_config = {
    "add_bos_token": True,
    "add_eos_token": False,
    "bos_token": "<bos>",
    "clean_up_tokenization_spaces": True,
    "eos_token": "<eos>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
    "tokenizer_class": "PreTrainedTokenizerFast",
    "model_max_length": orig_cfg["max_seq_len"]
}
with open(os.path.join(OUTPUT_DIR, "tokenizer_config.json"), "w", encoding="utf-8") as f:
    json.dump(tokenizer_config, f, indent=2)
print("Saved tokenizer_config.json")

# Create special_tokens_map.json
special_tokens_map = {
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "pad_token": "<pad>",
    "unk_token": "<unk>"
}
with open(os.path.join(OUTPUT_DIR, "special_tokens_map.json"), "w", encoding="utf-8") as f:
    json.dump(special_tokens_map, f, indent=2)
print("Saved special_tokens_map.json")

print("\nConversion successfully completed!")
