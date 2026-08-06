# Scoring Engine for Aether-Omni-2 Benchmark
import math

def calculate_aether_score(
    # Quality metrics
    ppl_t1,
    syntax_rate,               # float: 0.0 to 1.0
    keyword_coverage,          # float: 0.0 to 1.0
    functional_pass_rate,      # float: 0.0 to 1.0
    secure_remediation_rate,   # float: 0.0 to 1.0
    # Efficiency metrics
    throughput_tokens_sec,
    ttft_ms,
    kv_savings_pct,            # float: 0.0 to 100.0
    device_type,               # "cpu" or "cuda"
    # Speculative metrics
    spec_accept_rate,          # float: 0.0 to 1.0
    spec_speedup,              # float: e.g. 1.25
    # Gating metrics
    mean_gating_entropy,
    n_routed_experts
):
    # 1. QUALITY SCORE (S_quality) - max 100
    s_ppl = 100.0 * math.exp(-0.003 * max(0.0, ppl_t1 - 1.0))
    s_ppl = max(0.0, min(100.0, s_ppl))
    
    s_syntax = syntax_rate * 100.0
    s_keyword = keyword_coverage * 100.0
    s_functional = functional_pass_rate * 100.0
    s_remediation = secure_remediation_rate * 100.0
    
    # Weight Quality: 20% Perplexity, 20% Syntax, 20% Keyword, 20% Functional, 20% Remediation
    s_quality = (0.20 * s_ppl) + (0.20 * s_syntax) + (0.20 * s_keyword) + (0.20 * s_functional) + (0.20 * s_remediation)
    
    # 2. EFFICIENCY SCORE (S_efficiency) - max 100
    target_tps = 15000.0 if device_type == "cuda" else 500.0
    s_throughput = (throughput_tokens_sec / target_tps) * 100.0
    s_throughput = max(0.0, min(100.0, s_throughput))
    
    s_ttft = 100.0 - (ttft_ms - 2.0)
    s_ttft = max(0.0, min(100.0, s_ttft))
    
    s_kv = kv_savings_pct
    
    s_efficiency = (0.40 * s_throughput) + (0.30 * s_ttft) + (0.30 * s_kv)
    
    # 3. SPECULATIVE DECODING SCORE (S_speculation) - max 100
    s_accept = spec_accept_rate * 100.0
    s_speedup = max(0.0, min(100.0, (spec_speedup - 1.0) * 100.0 * 2.0))
    
    s_speculation = (0.50 * s_accept) + (0.50 * s_speedup)
    
    # 4. GATING SCORE (S_gating) - max 100
    max_entropy = math.log2(max(1, n_routed_experts))
    s_gating = (mean_gating_entropy / max_entropy * 100.0) if max_entropy > 0 else 100.0
    s_gating = max(0.0, min(100.0, s_gating))
    
    # 5. COMPOSITE AETHER SCORE (Max 1000)
    aether_score = (4.0 * s_quality) + (3.0 * s_efficiency) + (2.0 * s_speculation) + (1.0 * s_gating)
    
    return {
        "aether_score": aether_score,
        "quality_breakdown": {
            "perplexity_score": s_ppl,
            "syntax_score": s_syntax,
            "keyword_score": s_keyword,
            "functional_score": s_functional,
            "remediation_score": s_remediation,
            "aggregate_quality": s_quality
        },
        "efficiency_breakdown": {
            "throughput_score": s_throughput,
            "ttft_score": s_ttft,
            "kv_score": s_kv,
            "aggregate_efficiency": s_efficiency
        },
        "speculation_breakdown": {
            "acceptance_score": s_accept,
            "speedup_score": s_speedup,
            "aggregate_speculation": s_speculation
        },
        "gating_breakdown": {
            "gating_score": s_gating
        }
    }
