def calc_params(vocab_size=4096, d_model=512, n_heads=16, d_head=32, d_latent_kv=128, n_layers=16, n_routed_experts=8, d_ffn=1024):
    # Embeddings
    tok_emb = vocab_size * d_model
    
    # Layer params
    attn_w_q = d_model * (n_heads * d_head)
    attn_w_dkv = d_model * d_latent_kv
    attn_w_uk = d_latent_kv * (n_heads * d_head)
    attn_w_uv = d_latent_kv * (n_heads * d_head)
    attn_w_o = (n_heads * d_head) * d_model
    
    attn_total = attn_w_q + attn_w_dkv + attn_w_uk + attn_w_uv + attn_w_o
    
    # MoE
    # SwiGLU: w_gate (d_model -> d_ffn), w_up (d_model -> d_ffn), w_down (d_ffn -> d_model)
    expert_params = (d_model * d_ffn) + (d_model * d_ffn) + (d_ffn * d_model)
    moe_total = expert_params * (1 + n_routed_experts) # shared + routed
    moe_router = d_model * n_routed_experts
    
    layer_total = attn_total + moe_total + moe_router + (3 * d_model) # norms
    
    # Model top
    mtp_proj = d_model * d_model
    # lm_head and mtp_head share tok_emb.weight, so they add 0 unique parameters
    
    total_unique = tok_emb + (n_layers * layer_total) + mtp_proj
    return total_unique

print(f"d_ffn=1024: {calc_params(d_ffn=1024):,}")
print(f"d_ffn=1050: {calc_params(d_ffn=1050):,}")
print(f"d_ffn=1060: {calc_params(d_ffn=1060):,}")
print(f"d_ffn=1066: {calc_params(d_ffn=1066):,}")
print(f"d_ffn=1070: {calc_params(d_ffn=1070):,}")
print(f"d_ffn=1080: {calc_params(d_ffn=1080):,}")
print(f"d_ffn=1090: {calc_params(d_ffn=1090):,}")
