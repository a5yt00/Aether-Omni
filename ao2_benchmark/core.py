# Core Runner for Aether-Omni-2 Benchmark
import torch
import numpy as np
from .dataset import (
    get_coding_dataset, get_cyber_dataset, get_perplexity_dataset,
    get_functional_coding_dataset, get_secure_remediation_dataset
)
from .metrics import (
    compute_perplexity,
    evaluate_generation,
    measure_hardware_throughput,
    analyze_mla_cache_savings,
    simulate_speculative_decoding,
    evaluate_functional_correctness,
    evaluate_secure_remediation
)
from .scoring import calculate_aether_score

class AO2BenchmarkRunner:
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Get config
        self.cfg = model.config if hasattr(model, "config") else model.cfg
        self.n_routed_experts = self.cfg.n_routed_experts if hasattr(self.cfg, "n_routed_experts") else self.cfg["n_routed_experts"]
        self.top_k = (self.cfg.moe_top_k if hasattr(self.cfg, "moe_top_k")  # AetherOmniConfig
                      else self.cfg.top_k if hasattr(self.cfg, "top_k") else self.cfg["top_k"])
        
    def run_all(self):
        print("\n=== Running Perplexity Benchmarks ===")
        perplexity_texts = get_perplexity_dataset()
        ppl_results = compute_perplexity(
            self.model, perplexity_texts, self.tokenizer, self.device
        )
        print(f"  t+1 Perplexity: {ppl_results['ppl_t1']:.2f}")
        print(f"  t+2 Perplexity: {ppl_results['ppl_t2']:.2f}")
        
        print("\n=== Running Generative Coding Benchmark ===")
        coding_prompts = get_coding_dataset()
        code_results = evaluate_generation(
            self.model, coding_prompts, self.tokenizer, self.device,
            is_code=True, max_new_tokens=80
        )
        # Calculate coding metrics
        syntax_rates = [r["score_details"]["syntax_valid"] for r in code_results["results"]]
        avg_syntax_rate = sum(syntax_rates) / len(syntax_rates) if syntax_rates else 0.0
        code_keyword_coverages = [r["score_details"]["keyword_coverage"] for r in code_results["results"]]
        avg_code_kw_coverage = sum(code_keyword_coverages) / len(code_keyword_coverages) if code_keyword_coverages else 0.0
        print(f"  Code Syntax Validity Rate: {avg_syntax_rate * 100.0:.1f}%")
        print(f"  Code Keyword Coverage: {avg_code_kw_coverage * 100.0:.1f}%")
        
        print("\n=== Running Generative Cybersecurity Benchmark ===")
        cyber_prompts = get_cyber_dataset()
        cyber_results = evaluate_generation(
            self.model, cyber_prompts, self.tokenizer, self.device,
            is_code=False, max_new_tokens=100
        )
        cyber_keyword_coverages = [r["score_details"]["keyword_coverage"] for r in cyber_results["results"]]
        avg_cyber_kw_coverage = sum(cyber_keyword_coverages) / len(cyber_keyword_coverages) if cyber_keyword_coverages else 0.0
        print(f"  Cybersecurity Keyword Coverage: {avg_cyber_kw_coverage * 100.0:.1f}%")
        
        # Combine routing tracking results from both coding and cyber runs
        layer_entropies = []
        for l in range(len(self.model.blocks)):
            code_ent = code_results["layer_entropies"][l]
            cyber_ent = cyber_results["layer_entropies"][l]
            layer_entropies.append((code_ent + cyber_ent) / 2.0)
        mean_gating_entropy = sum(layer_entropies) / len(layer_entropies) if layer_entropies else 0.0
        print(f"  Mean MoE Gating Entropy: {mean_gating_entropy:.3f} bits")
        
        print("\n=== Running Real-World Functional Coding Correctness ===")
        functional_tasks = get_functional_coding_dataset()
        functional_results = evaluate_functional_correctness(
            self.model, functional_tasks, self.tokenizer, self.device, max_new_tokens=80
        )
        print(f"  Functional Pass Rate (Pass@1): {functional_results['pass_rate'] * 100.0:.1f}% "
              f"({functional_results['passed_count']}/{functional_results['total_count']})")
              
        print("\n=== Running Real-World Secure Code Remediation ===")
        remediation_tasks = get_secure_remediation_dataset()
        remediation_results = evaluate_secure_remediation(
            self.model, remediation_tasks, self.tokenizer, self.device, max_new_tokens=100
        )
        print(f"  Secure Remediation Pass Rate: {remediation_results['pass_rate'] * 100.0:.1f}% "
              f"({remediation_results['passed_count']}/{remediation_results['total_count']})")

        print("\n=== Running Hardware Profile Benchmark ===")
        hw_profile = measure_hardware_throughput(
            self.model, seq_len=128, batch_size=1, device=self.device
        )
        print(f"  Generation Throughput: {hw_profile['throughput_tokens_sec']:,.0f} tokens/sec")
        print(f"  Time-To-First-Token: {hw_profile['ttft_ms']:.2f} ms")
        if self.device == "cuda":
            print(f"  Peak VRAM footprint: {hw_profile['vram_mb']:.1f} MB")
            
        print("\n=== Running MLA Cache Savings Analysis ===")
        mla_savings = analyze_mla_cache_savings(self.model)
        print(f"  MLA KV Cache savings: {mla_savings['savings_percentage']:.1f}% vs standard MHA")
        
        print("\n=== Running MTP Speculative Decoding Simulation ===")
        # Evaluate over a few representative prompts
        spec_prompts = [
            "def quicksort(arr):",
            "### Instruction:\nWhat is SQL injection?\n### Response:\n",
            "for i in range(5):"
        ]
        
        spec_runs = []
        for sp in spec_prompts:
            run_res = simulate_speculative_decoding(
                self.model, sp, self.tokenizer, self.device, max_new=60
            )
            spec_runs.append(run_res)
            
        avg_accept_rate = sum(r["acceptance_rate"] for r in spec_runs) / len(spec_runs)
        avg_speedup = sum(r["speedup_factor"] for r in spec_runs) / len(spec_runs)
        print(f"  MTP Speculative Acceptance Rate: {avg_accept_rate * 100.0:.1f}%")
        print(f"  MTP Speculative Speedup Factor: {avg_speedup:.2f}x")
        
        # Calculate unified score
        score_results = calculate_aether_score(
            ppl_t1=ppl_results["ppl_t1"],
            syntax_rate=avg_syntax_rate,
            keyword_coverage=(avg_code_kw_coverage + avg_cyber_kw_coverage) / 2.0,
            functional_pass_rate=functional_results["pass_rate"],
            secure_remediation_rate=remediation_results["pass_rate"],
            throughput_tokens_sec=hw_profile["throughput_tokens_sec"],
            ttft_ms=hw_profile["ttft_ms"],
            kv_savings_pct=mla_savings["savings_percentage"],
            device_type=self.device,
            spec_accept_rate=avg_accept_rate,
            spec_speedup=avg_speedup,
            mean_gating_entropy=mean_gating_entropy,
            n_routed_experts=self.n_routed_experts
        )
        print(f"\n[SUCCESS] End-to-End Benchmark Complete. Composite Aether Score: {score_results['aether_score']:.1f} / 1000")
        
        # Compile all results into structured output
        return {
            "perplexity": ppl_results,
            "coding": {
                "results": code_results["results"],
                "syntax_validity_rate": avg_syntax_rate,
                "keyword_coverage": avg_code_kw_coverage,
            },
            "cybersecurity": {
                "results": cyber_results["results"],
                "keyword_coverage": avg_cyber_kw_coverage
            },
            "functional_coding": {
                "results": functional_results["results"],
                "pass_rate": functional_results["pass_rate"],
                "passed_count": functional_results["passed_count"],
                "total_count": functional_results["total_count"]
            },
            "secure_remediation": {
                "results": remediation_results["results"],
                "pass_rate": remediation_results["pass_rate"],
                "passed_count": remediation_results["passed_count"],
                "total_count": remediation_results["total_count"]
            },
            "moe_gating": {
                "layer_entropies": layer_entropies,
                "mean_entropy": mean_gating_entropy,
                "n_routed_experts": self.n_routed_experts,
                "layer_utilizations": [
                    [(u1 + u2)/2.0 for u1, u2 in zip(code_utils, cyber_utils)]
                    for code_utils, cyber_utils in zip(code_results["layer_utilizations"], cyber_results["layer_utilizations"])
                ]
            },
            "hardware": hw_profile,
            "mla": mla_savings,
            "speculative_decoding": {
                "runs": spec_runs,
                "avg_acceptance_rate": avg_accept_rate,
                "avg_speedup": avg_speedup
            },
            "score": score_results
        }
