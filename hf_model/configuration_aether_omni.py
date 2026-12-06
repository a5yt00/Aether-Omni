from transformers import PretrainedConfig

class AetherOmniConfig(PretrainedConfig):
    model_type = "aether_omni"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=4096,
        d_model=64,
        n_heads=4,
        d_head=16,
        d_latent_kv=16,
        n_layers=4,
        n_routed_experts=4,
        moe_top_k=2,
        d_ffn=128,
        max_seq_len=256,
        sparse_window=64,
        rope_theta=10000.0,
        mtp_alpha=1.0,
        mtp_beta=0.5,
        router_aux_coef=0.01,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        unk_token_id=3,
        tie_word_embeddings=True,  # lm_head/mtp_head share tok_emb; without this, loaders "re-init" them and wipe it
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_latent_kv = d_latent_kv
        self.n_layers = n_layers
        self.n_routed_experts = n_routed_experts
        # Experts per token. Not "top_k": transformers treats that name as a sampling setting and
        # refuses to save a config that carries one. Old configs/checkpoints saying top_k still load.
        self.moe_top_k = kwargs.pop("top_k", moe_top_k)
        self.d_ffn = d_ffn
        self.max_seq_len = max_seq_len
        self.sparse_window = sparse_window
        self.rope_theta = rope_theta
        self.mtp_alpha = mtp_alpha
        self.mtp_beta = mtp_beta
        self.router_aux_coef = router_aux_coef
        
        # Hugging Face standard attributes
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads
        self.hidden_size = d_model
        
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

# Register for auto classes
try:
    from transformers import AutoConfig
    AutoConfig.register("aether_omni", AetherOmniConfig)
except Exception:
    pass
