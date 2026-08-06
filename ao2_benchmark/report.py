# Reporting and Formatting Engine for Aether-Omni-2 Benchmark
import json
import math

def generate_terminal_report(results):
    score = results["score"]
    aether = score["aether_score"]
    
    print("\n" + "=" * 60)
    print(f"        AETHER-OMNI-2 END-TO-END BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"  Composite Aether Score : {aether:6.1f} / 1000.0")
    print("-" * 60)
    print("  1. QUALITY SCORE (Weight 4.0)               : {:.1f} / 100.0".format(score["quality_breakdown"]["aggregate_quality"]))
    print("     - Perplexity Score                       : {:.1f}".format(score["quality_breakdown"]["perplexity_score"]))
    print("     - Code Syntax Validity Rate              : {:.1f}%".format(results["coding"]["syntax_validity_rate"] * 100))
    print("     - Cybersecurity Keyword Coverage         : {:.1f}%".format(results["cybersecurity"]["keyword_coverage"] * 100))
    print("     - Functional Code Pass Rate              : {:.1f}%".format(results["functional_coding"]["pass_rate"] * 100))
    print("     - Secure Remediation Pass Rate           : {:.1f}%".format(results["secure_remediation"]["pass_rate"] * 100))
    print("-" * 60)
    print("  2. EFFICIENCY SCORE (Weight 3.0)            : {:.1f} / 100.0".format(score["efficiency_breakdown"]["aggregate_efficiency"]))
    print("     - Generation Throughput                  : {:.1f} tokens/sec".format(results["hardware"]["throughput_tokens_sec"]))
    print("     - Time-To-First-Token (TTFT)             : {:.2f} ms".format(results["hardware"]["ttft_ms"]))
    print("     - MLA KV Cache Memory Savings            : {:.1f}%".format(results["mla"]["savings_percentage"]))
    print("-" * 60)
    print("  3. SPECULATION SCORE (Weight 2.0)           : {:.1f} / 100.0".format(score["speculation_breakdown"]["aggregate_speculation"]))
    print("     - MTP Speculative Acceptance Rate        : {:.1f}%".format(results["speculative_decoding"]["avg_acceptance_rate"] * 100))
    print("     - MTP Speculative Speedup Factor         : {:.2f}x".format(results["speculative_decoding"]["avg_speedup"]))
    print("-" * 60)
    print("  4. GATING SCORE (Weight 1.0)                : {:.1f} / 100.0".format(score["gating_breakdown"]["gating_score"]))
    print("     - Mean MoE Expert Gating Entropy         : {:.3f} bits".format(results["moe_gating"]["mean_entropy"]))
    print("=" * 60)

def generate_markdown_report(results, model_path):
    score = results["score"]
    aether = score["aether_score"]
    
    # Format MoE entropy table
    gating_rows = ""
    for i, entropy in enumerate(results["moe_gating"]["layer_entropies"]):
        utils = results["moe_gating"]["layer_utilizations"][i]
        util_str = ", ".join(f"Exp {j}: {u*100:.0f}%" for j, u in enumerate(utils))
        gating_rows += f"| Layer {i} | {entropy:.3f} bits | {util_str} |\n"
        
    # Format detailed outputs for a few samples
    coding_samples = ""
    for r in results["coding"]["results"][:2]:
        coding_samples += f"**Prompt**: `{r['prompt'].strip()}`\n\n"
        coding_samples += f"**Output**:\n```python\n{r['output'].strip()}\n```\n"
        coding_samples += f"* Tokens: {r['tokens_generated']} | Match Coverage: {r['score_details']['keyword_coverage']*100:.0f}% | Syntax Valid: {r['score_details']['syntax_valid']}\n\n---\n\n"
        
    cyber_samples = ""
    for r in results["cybersecurity"]["results"][:2]:
        cyber_samples += f"**Prompt**: `{r['prompt'].strip()}`\n\n"
        cyber_samples += f"**Output**:\n{r['output'].strip()}\n\n"
        cyber_samples += f"* Tokens: {r['tokens_generated']} | Concept Coverage: {r['score_details']['keyword_coverage']*100:.0f}% | Matches: {', '.join(r['score_details']['matched_keywords'])}\n\n---\n\n"

    func_samples = ""
    for r in results["functional_coding"]["results"][:2]:
        func_samples += f"**Task**: `{r['instruction'].strip()}`\n\n"
        func_samples += f"**Output**:\n```python\n{r['output'].strip()}\n```\n"
        func_samples += f"* Passed: {r['passed']} | Error: {r['error_message'] or 'None'}\n\n---\n\n"

    remed_samples = ""
    for r in results["secure_remediation"]["results"][:2]:
        remed_samples += f"**Task**: `{r['instruction'].strip()}`\n\n"
        remed_samples += f"**Output**:\n```python\n{r['output'].strip()}\n```\n"
        remed_samples += f"* Passed Remediation: {r['passed']} | Failed Checks: {', '.join(r['failed_checks']) if r['failed_checks'] else 'None'}\n\n---\n\n"

    md_content = f"""# Aether-Omni-2 Benchmark & Evaluation Report

This report summarizes the end-to-end benchmark results and diagnostic scores for the model located at:
`{model_path}`

## Unified Benchmark Score

> [!IMPORTANT]
> **Composite Aether Score: {aether:.1f} / 1000.0**
> 
> * **Quality Score**: {score["quality_breakdown"]["aggregate_quality"]:.1f} / 100.0 (Weight 4.0)
> * **Efficiency Score**: {score["efficiency_breakdown"]["aggregate_efficiency"]:.1f} / 100.0 (Weight 3.0)
> * **Speculative Decoding Score**: {score["speculation_breakdown"]["aggregate_speculation"]:.1f} / 100.0 (Weight 2.0)
> * **Gating Score**: {score["gating_breakdown"]["gating_score"]:.1f} / 100.0 (Weight 1.0)

---

## 1. Task & Language Quality

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Held-out Perplexity (t+1) | {results["perplexity"]["ppl_t1"]:.2f} | {score["quality_breakdown"]["perplexity_score"]:.1f} |
| Coding Syntax Validity Rate | {results["coding"]["syntax_validity_rate"] * 100.0:.1f}% | {score["quality_breakdown"]["syntax_score"]:.1f} |
| Domain Keyword Coverage | {results["cybersecurity"]["keyword_coverage"] * 100.0:.1f}% | {score["quality_breakdown"]["keyword_score"]:.1f} |
| Real-World Functional Correctness | {results["functional_coding"]["pass_rate"] * 100.0:.1f}% ({results["functional_coding"]["passed_count"]}/{results["functional_coding"]["total_count"]}) | {score["quality_breakdown"]["functional_score"]:.1f} |
| Real-World Secure Remediation | {results["secure_remediation"]["pass_rate"] * 100.0:.1f}% ({results["secure_remediation"]["passed_count"]}/{results["secure_remediation"]["total_count"]}) | {score["quality_breakdown"]["remediation_score"]:.1f} |

---

## 2. Computational & Resource Efficiency

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Inference Throughput | {results["hardware"]["throughput_tokens_sec"]:,.0f} tokens/sec | {score["efficiency_breakdown"]["throughput_score"]:.1f} |
| Time to First Token (TTFT) | {results["hardware"]["ttft_ms"]:.2f} ms | {score["efficiency_breakdown"]["ttft_score"]:.1f} |
| MLA KV-Cache Savings | {results["mla"]["savings_percentage"]:.1f}% | {score["efficiency_breakdown"]["kv_score"]:.1f} |

* **Standard MHA KV Footprint**: {results["mla"]["mha_bytes_per_token"]} bytes/token (FP16)
* **AO-2 MLA Compressed Footprint**: {results["mla"]["mla_bytes_per_token"]} bytes/token (FP16)
* **KV Memory Compression Ratio**: {results["mla"]["compression_ratio"]:.2f}x

---

## 3. MTP Speculative Decoding Analysis

Repurposing the model's parallel Multi-Token Prediction (MTP) head ($x_{{t+2}}$) as a native speculative draft generator yields the following performance:

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Draft Token Acceptance Rate | {results["speculative_decoding"]["avg_acceptance_rate"] * 100.0:.1f}% | {score["speculation_breakdown"]["acceptance_score"]:.1f} |
| Speculative Speedup Factor | {results["speculative_decoding"]["avg_speedup"]:.2f}x | {score["speculation_breakdown"]["speedup_score"]:.1f} |

```mermaid
sequenceDiagram
    participant User
    participant LM as LM Head (t+1)
    participant MTP as MTP Head (t+2)
    participant Base as Base Model Verifier
    
    Note over LM, MTP: Step t: Forward Pass on x_1..t
    LM->>User: Emit Verified Token y_t+1
    MTP->>User: Propose Draft Token y_t+2
    Note over User, Base: Step t+1: Forward Pass on x_1..t+1
    Base->>Base: Evaluate P_LM(y_t+2 | x_1..t+1)
    alt y_t+2 accepted
        Base->>User: Accept y_t+2 (Verified)
        Base->>User: Propose new draft y_t+3
    else y_t+2 rejected
        Base->>User: Discard y_t+2, sample fallback y'_t+2
    end
```

---

## 4. MoE Gating & Routing Health

To prevent expert collapse, the localized router must utilize routed experts dynamically. 

* **Average Local Routing Entropy**: {results["moe_gating"]["mean_entropy"]:.3f} bits
* **Max Theoretical Entropy (Balanced)**: {math.log2(results["moe_gating"]["n_routed_experts"]) if results["moe_gating"]["n_routed_experts"] > 0 else 0.0:.3f} bits

### Per-Layer Gating Analysis

| Layer | Expert Routing Entropy | Local Expert Utilizations |
|---|---|---|
{gating_rows}

---

## Appendix: Generation Previews

### Coding Outputs
{coding_samples}

### Cybersecurity Outputs
{cyber_samples}

### Real-World Functional Correctness Preview
{func_samples}

### Real-World Secure Remediation Preview
{remed_samples}
"""
    return md_content
