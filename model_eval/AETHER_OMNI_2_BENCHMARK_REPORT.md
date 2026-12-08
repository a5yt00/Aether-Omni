# Aether-Omni-2 (394M) — Comprehensive Quality, Architecture & Training Audit Report

**Evaluation Date:** December 7, 2026  
**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (7.96 GB VRAM, `sm_120`), PyTorch `2.11.0+cu128`  
**Evaluated Checkpoint:** [`models/aether-sft`](file:///D:/Athere/models/aether-sft) (`Aether-Omni-2`, `393.9M` total / `167.4M` active parameters, full `float32` weights)  
**Benchmark Harness:** [`model_eval/eval_suite.py`](file:///D:/Athere/model_eval/eval_suite.py) & [`model_eval/tasks.py`](file:///D:/Athere/model_eval/tasks.py) (raw data in [`model_eval/eval_results.json`](file:///D:/Athere/model_eval/eval_results.json))

---

## 1. Executive Summary

- **Strongest capability — Concise Python Coding (`8/12`, 66.7% Pass@1) & Decode Speed (`36.2 tok/s`):** Aether-Omni-2 passes 8 of 12 unit-tested Python tasks cleanly in `float32` and decodes faster than `SmolLM2-360M` (`29.0 tok/s`) thanks to its sparse MoE (`167.4M` active params/token).
- **Healthy custom architecture:** All 8 routed experts remain balanced across all 16 layers (`2.961 / 3.000` bits mean gating entropy, `5.8%` minimum expert share), the `t+2` Multi-Token Prediction (MTP) head shows `61.3%` agreement with the `t+1` LM head, and incremental KV caching matches full forward logits to `2.10e-05` max diff beyond the `256`-token sliding window.
- **Primary quality gaps vs same-size baselines (`SmolLM2-360M` 77.3%, `Qwen2.5-0.5B` 63.6% vs Aether 31.8%):** Aether trails on tokenizer-agnostic language modeling (`0.659` BPB vs `0.422`–`0.468`), strict instruction following (`0/6`), secure code remediation & cybersecurity QA (`0/8`), and multi-step arithmetic/factuality (`3/10` math, `3/8` general).
- **Training & prefill bottlenecks identified:** While no intentional slowdowns (`sleep`/throttling) exist in the codebase, `NodeBoundMoE.forward` in [`hf_model/modeling_aether_omni.py`](file:///D:/Athere/hf_model/modeling_aether_omni.py) triggers hidden `aten::nonzero()` GPU→CPU syncs via boolean indexing (`flat_x[mask]`), contributing both to training overhead and Aether's `117.8 ms` 128-token TTFT (vs `31.2`–`39.0 ms` on baselines).

---

## 2. Side-by-Side Comparison Against Same-Size Models

All models were evaluated deterministically with **greedy decoding (`temperature=0.0`)** under each model's native chat template (`ChatML` via `ao2_kaggle.reply_to` for Aether-2; `apply_chat_template` for HuggingFace baselines).

| Model | Precision | Total / Active Params | Overall (44) | Coding Pass@1 (12) | Math Exact (10) | General QA (8) | Cyber & SecFix (8) | Instruction (6) | BPB ↓ | Distinct-2 ↑ | Decode tok/s ↑ | TTFT (128t) ↓ | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aether-2 394M** | `float32` (TF32) | 393.9M / 167.4M | **14/44 (31.8%)** | 8/12 (66.7%) | 3/10 (30.0%) | 3/8 (37.5%) | 0/8 (0.0%) | 0/6 (0.0%) | 0.659 | 0.829 | 36.2 | 117.8 ms | 1,583 MB |
| **SmolLM2-360M-Instruct** | `bfloat16` | 361.8M / 361.8M | **34/44 (77.3%)** | **11/12 (91.7%)** | **7/10 (70.0%)** | **7/8 (87.5%)** | 3/8 (37.5%) | **6/6 (100.0%)** | 0.468 | **0.959** | 29.0 | 39.0 ms | 733 MB |
| **Qwen2.5-0.5B-Instruct** | `bfloat16` | 494.0M / 494.0M | **28/44 (63.6%)** | 4/12 (33.3%)\* | 6/10 (60.0%) | **7/8 (87.5%)** | **6/8 (75.0%)** | 5/6 (83.3%) | **0.422** | 0.956 | **36.6** | **31.2 ms** | 1,054 MB |
| **Llama-3.2-1B-Instruct** *(larger ref)* | 4-bit `bnb` | 1235.8M / 1235.8M | **36/44 (81.8%)** | 10/12 (83.3%) | 8/10 (80.0%) | 8/8 (100.0%) | 5/8 (62.5%) | 5/6 (83.3%) | 0.480 | 0.941 | 42.2 | 38.9 ms | 1,146 MB |

> **\*Methodology Note on `Qwen2.5-0.5B-Instruct` Coding (`4/12`):** Under the uniform `max_new=160` cap, `Qwen2.5-0.5B` wrote multi-line docstrings and trailing `print(...)` usage examples inside its code blocks. Six tasks truncated mid-line/mid-string (`SyntaxError`) and one (`code_count_vowels`) failed on `print` in the restricted `exec` sandbox (`math_linear` also truncated mid-LaTeX derivation at `max_new=140`). Conversely, Aether-2 writes short, direct functions without docstrings, so none of its coding failures were caused by truncation.

---

## 3. Aether-Omni-2 Architectural & Functional Diagnostics

Measured directly on [`models/aether-sft`](file:///D:/Athere/models/aether-sft) over the held-out validation set (`BPB_TEXTS`) and synthetic long-context verification:

| Diagnostic | Measured Result | Interpretation |
|---|---:|---|
| **Total / Active Parameters** | `393,931,520` / `167,439,104` | 42.5% active per token (1 shared + top-2 of 8 routed experts) |
| **MoE Mean Gating Entropy** | `2.961 / 3.000 bits` | Near-uniform routing across all 16 layers (`2.926`–`2.987` bits) |
| **MoE Minimum Expert Share** | `5.78%` | Healthy; zero dead or collapsed experts |
| **LM Head (`t+1`) PPL / Top-1 Acc** | `9.93` / `59.16%` | Strong next-token modeling on domain coding/cyber text |
| **MTP Head (`t+2`) PPL / Top-1 Acc** | `24.05` / `47.66%` | MTP head learned genuine 2-step lookahead representations |
| **MTP-to-LM Draft Agreement** | `61.33%` | Strong speculative drafting potential (`p2 == p1[1:]`) |
| **KV-Cache Consistency (`T=300 > 256`)** | `2.10e-05` max diff | Incremental decode matches full forward across sliding-window boundary |
| **MLA Theoretical KV Footprint** | `8,192 B/tok` vs `49,152 B/tok` | **83.3% theoretical savings** (`d_latent_kv=256`); runtime cache stores post-RoPE K/V (`49,152 B/tok`) |

<details>
<summary>Per-layer MoE gating entropy (all 16 layers)</summary>

`[2.942, 2.964, 2.972, 2.978, 2.960, 2.926, 2.969, 2.987, 2.963, 2.972, 2.956, 2.936, 2.964, 2.959, 2.985, 2.945]` bits (max theoretical = `3.000` bits).

</details>

---

## 4. Category-by-Category Quality Breakdown (Aether-2 394M)

### A. Python Coding — `8/12` (66.7% Pass@1)
- **Passed (8):** `code_add`, `code_palindrome`, `code_factorial`, `code_count_vowels`, `code_sum_list`, `code_is_prime`, `code_binary_search`, `code_max_subarray`.
- **Failed (4):**
  - `code_reverse_list`: Returned a slice copy `lst[::-1]` instead of reversing in-place.
  - `code_fibonacci`: Hardcoded wrong base case `elif n == 2: return 2` and called `fibonacci(n-1) + fibonacci(n-2)` twice.
  - `code_two_sum`: Incomplete/incorrect dictionary logic (`SyntaxError` on unclosed `[`).
  - `code_valid_parens`: Checked character validity instead of stack matching.

### B. Math & Quantitative Reasoning — `3/10` (30.0% Exact)
- **Passed (3):** `math_mul` (`9 * 8 = 72`), `math_train` (`60 * 3 = 180`), `math_area` (`7 * 12 = 84`).
- **Failed (7):** Exhibits step-by-step arithmetic errors and repetition loops:
  - `math_add`: Repeated `7 + 7 + 7 + ...` on `12 + 7`.
  - `math_linear`: Correctly wrote `2x + 4 - 4 = 10 - 4`, then evaluated `10 - 4` as `8` (`2x = 8 -> x = 8`).
  - `math_avg`: Summed `10 + 20 + 30 = 35 + 30 = 55`.
  - `math_mod`: Computed `$35 ÷ $4 = 7.5`.

### C. General Knowledge & Factuality — `3/8` (37.5%)
- **Passed (3):** Capital of France (`Paris`), largest planet (`Jupiter`), photosynthesis gas (`carbon dioxide`).
- **Failed (5):** Hallucinates outside its SFT coverage:
  - `gen_romeo`: *"The play 'Latin America' is a classic play written by Leonardo da Vinci."*
  - `gen_gold`: *"The chemical symbol for gold is gold."*
  - `gen_water`: *"278.15 degrees Fahrenheit."*
  - `gen_http404`: Described 404 as *"the HTTP protocol that is used to send and receive data"*.
  - `gen_binary`: Computed `13 / 2 = 7 remainder 1`.

### D. Cybersecurity QA & Secure Remediation — `0/8` (0.0%)
- **Code Remediation (`0/4`):** On `sec_sqli_fix`, `sec_rce_fix`, `sec_xss_fix`, and `sec_hash_fix`, Aether repeated the **original vulnerable code verbatim** (`os.system`, `hashlib.md5`, unescaped `f'<h1>Hello {name}</h1>'`, unparameterized SQL f-string) while claiming in the surrounding prose that it applied the fix (e.g., claiming `subprocess.run` with `shell=False` above an `os.system` body).
- **Cybersecurity QA (`0/4`):** Produced repetitive, tautological explanations (`"malicious code, such as SQL injection, to execute malicious code..."`) and factually confused **cryptographic hashing** with **public-key encryption** (`cyber_enc_hash`: *"cryptographic hashing involves using a public key to encrypt data"*).

### E. Instruction Following & Formatting — `0/6` (0.0%)
- `inst_json`: Output a Python `validate_json` function instead of a raw JSON object.
- `inst_bullets`: Output a numbered list `1.`–`18.` instead of 3 markdown `- ` bullets.
- `inst_csv`: Output a numbered list `1.`–`25.` instead of `1,2,3,4,5`.
- `inst_oneword`: Answered `"No."` to *"Is 7 a prime number?"*.
- `inst_sql_all`: Hallucinated `WHERE clause WHERE id = 'id'` when explicitly instructed *no WHERE clause*.
- `inst_upper`: Output `"Hello, hello world!"` (mixed case + extra word).

---

## 5. Training Code Audit — Performance Bottlenecks Found

No intentional slowdowns (`time.sleep`, artificial throttling, or debug waits) were found anywhere in the repository. However, auditing the training pipelines revealed the following unintentional bottlenecks:

### Active End-to-End Kaggle Pipeline ([`src/ao2_kaggle.py`](file:///D:/Athere/src/ao2_kaggle.py) & [`hf_model/modeling_aether_omni.py`](file:///D:/Athere/hf_model/modeling_aether_omni.py))
1. **Hidden GPU↔CPU Syncs in `NodeBoundMoE.forward` ([`modeling_aether_omni.py#L172-L176`](file:///D:/Athere/hf_model/modeling_aether_omni.py#L172-L176)):**
   Boolean mask indexing (`flat_x[mask]`, `w[mask]`, `flat_out[mask]`) internally triggers `aten::nonzero()`, forcing a CUDA stream synchronization per indexed tensor across 16 layers × 8 experts (doubled under gradient checkpointing). This also explains Aether's `117.8 ms` prefill TTFT vs `31.2`–`39.0 ms` on baselines.
2. **Per-Forward Sparse Attention Mask Allocation ([`modeling_aether_omni.py#L105-L115`](file:///D:/Athere/hf_model/modeling_aether_omni.py#L105-L115)):**
   Rebuilds `(1, 1, T, T)` boolean sliding-window masks from `torch.arange` on every forward/recompute pass for 12 of 16 layers and passes `attn_mask` to `F.scaled_dot_product_attention`, bypassing the `is_causal=True` fast path.
3. **Synchronous, Un-Pinned Data Loading ([`ao2_kaggle.py#L212-L240`](file:///D:/Athere/src/ao2_kaggle.py#L212-L240), [`#L324-L326`](file:///D:/Athere/src/ao2_kaggle.py#L324-L326)):**
   `pretrain_batch` and `sft_batch` run synchronously on the main Python thread between micro-batches without `DataLoader` workers or `pin_memory()`. `sft_batch` re-indexes Arrow rows and runs `encode_chat()` tokenization from scratch on CPU every micro-batch.
4. **Full-Sequence Vocab Projections Before Slicing ([`modeling_aether_omni.py#L327-L349`](file:///D:/Athere/hf_model/modeling_aether_omni.py#L327-L349)):**
   Projects all `T` tokens through `lm_head` and `mtp_head` (`32,768` vocab) before slicing `[:-1]` / `[:-2]` and calling `.contiguous()`.
5. **Per-Step Rank Sync ([`ao2_kaggle.py#L342-L345`](file:///D:/Athere/src/ao2_kaggle.py#L342-L345)):**
   Calls `dist.broadcast(stop, 0)` + `stop.item()` on every optimizer step.

### Older Local-Loss & POC Scripts ([`src/ao2_1_5b_colab.py`](file:///D:/Athere/src/ao2_1_5b_colab.py), [`src/ao2_1_5b_local_loss.py`](file:///D:/Athere/src/ao2_1_5b_local_loss.py), [`src/ao2_poc.py`](file:///D:/Athere/src/ao2_poc.py))
- `ao2_1_5b_colab.py` / `ao2_1_5b_local_loss.py`: Synchronous per-step CPU↔GPU block and optimizer state swapping + `torch.cuda.empty_cache()` 8× per step (the docstring's async CUDA stream prefetching is unimplemented, and `hidden_buffers` is unused); `ao2_1_5b_local_loss.py` wraps `tok_emb` in `torch.no_grad()`, preventing embedding weight updates, and omits MoE `aux_loss`.
- `ao2_poc.py`: Uses manual $O(T^2)$ attention instead of SDPA, `DataLoader(..., num_workers=0)` without `pin_memory`, per-micro-batch `loss.item()`, `nn.DataParallel`, and resets `model.gradient_checkpointing = False` on the `DataParallel` wrapper instead of `raw_model`.

---

## 6. Cognitive-Core (In-Context RAG & Reasoning) Evaluation

Because [`src/ao2_kaggle.py`](file:///D:/Athere/src/ao2_kaggle.py#L44-L45) explicitly frames Aether-2's pretraining mix as a **Cognitive Core** (*"spend capacity on HOW to think, not on memorized trivia; facts come from retrieval at inference"*), we ran an additional 8-task suite ([`model_eval/eval_cognitive_core.py`](file:///D:/Athere/model_eval/eval_cognitive_core.py), [`cognitive_core_results.json`](file:///D:/Athere/model_eval/cognitive_core_results.json)) providing all facts directly in the prompt context:

| Model | Keyword Score (8) | Genuine Manual Pass | Notable Behavior |
|---|---:|---:|---|
| **Aether-2 394M** | 2/8 (25.0%) | **0/8** | Both `rag_abstain` and `logic_syllogism` were keyword false-positives (`rag_abstain` concluded `\boxed{64}` GPUs; `logic_syllogism` copied Premise 1 then concluded *"runs the firmware version of Device R-19"*). On `rag_gold`, even with `symbol Au` in context, it output `symbol for gold is "Li"`. |
| **SmolLM2-360M** | 5/8 (62.5%) | **5/8** | Correctly extracted `Au / 79`, solved multi-hop `TLS 1.3`, abstained cleanly (`"Not stated in context."`), and spotted `ZeroDivisionError` on empty list. |
| **Qwen2.5-0.5B** | **6/8 (75.0%)** | **6/8** | Solved 2-hop `TLS 1.3`, ordering (`Dave`), `Au / 79`, `Shakespeare / 1597`, and `ZeroDivisionError`; missed abstention (`16` GPUs) and truncated `SafeDB` class wrapper. |

---

## 7. Recommended Next Steps

1. **Speed up prefill & training:** Replace boolean-mask indexing in `NodeBoundMoE.forward` with sorted `index_select` + `index_add_` (or `F.grouped_mm` on `sm >= 80` BF16), cache the sliding-window mask buffer, slice `hidden_states` before `lm_head`/`mtp_head`, and pre-tokenize SFT data with pinned `DataLoader` workers.
2. **Close the SFT quality gaps:**
   - Add **negative/formatting-constraint pairs** (JSON-only, bullet counts, no-`WHERE` SQL, yes/no) to fix the `0/6` instruction score and counting loops.
   - Add **code-editing / diff-style remediation pairs** (`vulnerable -> fixed`) so the model modifies input code instead of echoing it verbatim (`0/4` remediation).
   - Increase **multi-step arithmetic & factual QA** data share (`OpenMathInstruct-2` + concise factual QA) and scale pretraining beyond 1.2B tokens to close the `0.659` vs `0.422`–`0.468` BPB gap.
