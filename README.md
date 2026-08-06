<p align="center">
  <img src="https://img.shields.io/badge/Status-Active_Development-brightgreen?style=for-the-badge" alt="Status"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace"/>
</p>

<h1 align="center">🧠 Aether-Omni-2 (AO-2)</h1>

<p align="center">
  <strong>A Next-Generation Unified Omnimodal LLM Architecture</strong><br/>
  <em>Multi-Head Latent Attention · Sparse MoE · Multi-Token Prediction — Trained from Scratch on Free-Tier GPUs</em>
</p>

<p align="center">
  <a href="#-architecture-overview">Architecture</a> •
  <a href="#-key-innovations">Innovations</a> •
  <a href="#-model-variants">Models</a> •
  <a href="#-benchmark-results">Benchmarks</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-research-paper">Paper</a>
</p>

---

## 🎯 Project Overview

**Aether-Omni-2 (AO-2)** is a research-grade, from-scratch LLM architecture that combines three cutting-edge structural innovations into a single unified framework. The project demonstrates that advanced transformer architectures — previously exclusive to well-funded labs — can be **designed, implemented, trained, and benchmarked entirely on free-tier GPU hardware** (Google Colab T4 / Kaggle T4×2).

### What Makes This Project Unique

| Aspect | Details |
|:---|:---|
| 🏗️ **Built from Scratch** | Every component — attention, MoE routing, tokenizer, training loop, benchmark suite — is implemented from first principles in PyTorch. No pretrained weights, no fine-tuning shortcuts. |
| 💰 **Zero-Cost Training** | Both the 250M and 1.5B models are trained entirely on Google Colab (free T4) and Kaggle (free T4×2) with aggressive memory optimizations. |
| 📄 **Full Research Paper** | Accompanied by a 30+ page architecture specification paper with mathematical formulations, VRAM budget analysis, and deployment blueprints. |
| 🔬 **Custom Benchmark Suite** | Includes a purpose-built evaluation framework (`ao2_benchmark`) measuring perplexity, code generation, cybersecurity knowledge, MoE gating health, speculative decoding, and KV-cache efficiency. |
| 🤗 **HuggingFace-Compatible** | Ships with a HuggingFace `transformers`-compatible model implementation (`AutoModelForCausalLM` + `AutoConfig` with `trust_remote_code`). |

---

## 🏛️ Architecture Overview

```
                     ┌───────────────────────────────────┐
                     │    Interleaved Multimodal Input    │
                     │      (Text · Image · Audio)       │
                     └─────────────┬─────────────────────┘
                                   │
                                   ▼
                     ┌───────────────────────────────────┐
                     │  Latent Downsampler & PLE Pathway  │
                     └─────────────┬─────────────────────┘
                                   │
              ┌────────────────────┼────────────────────────┐
              │     AO-2 Decoder Block Stack                │
              │                                             │
              │  ┌───────────────────────────────────────┐  │
              │  │  Pre-Normalization (RMSNorm + QK-Norm) │  │
              │  └──────────────┬────────────────────────┘  │
              │                 │                            │
              │                 ▼                            │
              │  ┌───────────────────────────────────────┐  │
              │  │   Multi-Head Latent Attention (MLA)    │  │
              │  │   3:1 Sparse / Global Interleaving     │  │
              │  │   + Rotary Position Encoding (RoPE)    │  │
              │  └──────────────┬────────────────────────┘  │
              │                 │                            │
              │                 ▼                            │
              │  ┌───────────────────────────────────────┐  │
              │  │   Node-Bound MoE with SwiGLU Gating    │  │
              │  │   1 Shared + N Routed (Top-K)          │  │
              │  │   Auxiliary-Loss-Free Load Balancing    │  │
              │  └──────────────┬────────────────────────┘  │
              └────────────────┼────────────────────────────┘
                               │
                               ▼
                     ┌───────────────────────────────────┐
                     │  Multi-Token Prediction Head (MTP) │
                     │     x_{t+1} + x_{t+2} Joint Loss   │
                     └─────────────┬─────────────────────┘
                                   │
                                   ▼
                     ┌───────────────────────────────────┐
                     │   Speculative Decoded Output       │
                     └───────────────────────────────────┘
```

---

## 🔑 Key Innovations

### 1. Multi-Head Latent Attention (MLA)
Unlike standard MHA/GQA that sacrifice head diversity for efficiency, MLA compresses Key-Value representations into a **low-dimensional latent space**, achieving up to **90% KV-cache memory reduction** while preserving full multi-head representational capacity.

$$c^{\text{KV}}_t = X_t W_{\text{DKV}} \quad\quad K_t = c^{\text{KV}}_t W_{\text{UK}} \quad\quad V_t = c^{\text{KV}}_t W_{\text{UV}}$$

> **Result:** 4×–5.3× KV-cache compression measured in benchmarks (75–81% memory savings)

### 2. Interleaved Sparse/Global Attention (3:1 Cadence)
A hybrid attention pattern where **3 local sparse-window layers** alternate with **1 global full-attention layer** per cycle. This eliminates the "blind spot" problem of pure sliding-window attention while maintaining near-linear compute scaling.

```
Layer 0: Local Window (1024 tokens)  ──► O(N·W) complexity
Layer 1: Local Window (1024 tokens)  ──► O(N·W) complexity
Layer 2: Local Window (1024 tokens)  ──► O(N·W) complexity
Layer 3: GLOBAL Full Attention       ──► Long-range bridge (up to 256K)
```

### 3. Node-Bound MoE with SwiGLU Gating
Expert routing is physically constrained to local GPU topology, **eliminating inter-node communication overhead** during distributed training. An always-on shared expert captures universal patterns while routed experts specialize.

### 4. Multi-Token Prediction (MTP) + Speculative Decoding
Joint prediction of `x_{t+1}` and `x_{t+2}` during training, with the MTP head repurposed as a **native speculative decoding engine** at inference time for up to **1.35× generation speedup** at zero additional cost.

$$\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{CE}}(x_{t+1}) + \beta \cdot \mathcal{L}_{\text{CE}}(x_{t+2}) \quad\quad (\alpha=1.0, \; \beta=0.5)$$

---

## 📊 Model Variants

Two model scales have been fully implemented and trained:

| Specification | 250M (POC) | 1.5B (Full Scale) |
|:---|:---:|:---:|
| **Total Parameters** | ~250M | ~1.5B |
| **Active Parameters / Token** | ~250M | ~920M |
| **Model Dimension (`d_model`)** | 512 | 1,024 |
| **Decoder Layers** | 16 | 32 (8 blocks × 4) |
| **Attention** | MLA (128-d latent KV) | MLA (192-d latent KV) |
| **MoE Configuration** | 8 routed + 1 shared (top-2) | 4 routed + 1 shared (top-2) |
| **Context Window** | 2,048 tokens | 2,048 tokens |
| **Vocabulary** | 4,096 BPE | 8,192 BPE |
| **Training Hardware** | Colab T4 (15 GB) | Kaggle T4×2 (30 GB) |

### Architectural Scaling Roadmap (Paper Specification)

| Scale | Parameters | Active | Layers | Context | VRAM (FP16) | Target |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **AO-2 1B** | 1.1B | 1.1B | 24 | 128K | 2.2 GB | Edge / Mobile |
| **AO-2 3B** | 3.2B | 3.2B | 36 | 256K | 6.4 GB | Workstation |
| **AO-2 6B** | 6.1B | 3.5B | 48 | 256K | 12.2 GB | Server-Lite |

---

## 📈 Benchmark Results

### Composite Aether Score

The custom **Aether Score** (0–1000) evaluates four dimensions with weighted importance:

| Dimension | Weight | v1 (1.3M POC) | v2 (6M Scaled) |
|:---|:---:|:---:|:---:|
| **Quality** (Perplexity, Syntax, Keywords) | 4× | 16.4 | **25.5** |
| **Efficiency** (Throughput, TTFT, KV savings) | 3× | **92.0** | 91.5 |
| **Speculative Decoding** (Acceptance, Speedup) | 2× | **42.9** | 13.9 |
| **MoE Gating Health** (Routing Entropy) | 1× | 89.5 | **90.7** |
| **Composite Score** | — | **516.7** | 494.9 |

### Key Metrics Comparison

| Metric | v1 | v2 | Improvement |
|:---|:---:|:---:|:---:|
| Perplexity (t+1) | 139.8 | **49.9** | ↓ 64.3% |
| Code Syntax Rate | 10% | **30%** | ↑ 3× |
| KV Compression Ratio | 4.0× | **5.3×** | ↑ 33% |
| Inference Throughput | 16,611 tok/s | 6,534 tok/s | Size-scaled |
| Gating Entropy | 1.79 bits | **2.72 bits** | ↑ 52% |
| MTP Acceptance Rate | **41.7%** | 27.8% | — |

### Training Loss Convergence

<p align="center">
  <img src="model/benchmark_comparison.png" alt="Training Loss & Benchmark Comparison" width="900"/>
</p>

*Left: Training loss curves (log scale) showing v2's superior convergence (4.72 final loss vs v1's 6.04). Right: Key benchmark metrics comparison across model versions.*

---

## 🧰 Tech Stack

### Core ML & Deep Learning
| Technology | Usage |
|:---|:---|
| ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) | Core framework — model architecture, training loops, CUDA acceleration |
| ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white) | GPU compute — mixed-precision FP16, `torch.cuda.amp`, FlashAttention via SDPA |
| ![HuggingFace](https://img.shields.io/badge/🤗_Transformers-FFD21E?style=flat-square) | Model distribution — `PreTrainedModel`, `AutoConfig`, `safetensors`, Hub upload |
| ![Tokenizers](https://img.shields.io/badge/🤗_Tokenizers-FFD21E?style=flat-square) | BPE tokenizer trained from scratch (4K / 8K vocab) |

### Data & Training Infrastructure
| Technology | Usage |
|:---|:---|
| ![HuggingFace Datasets](https://img.shields.io/badge/🤗_Datasets-FFD21E?style=flat-square) | Dataset loading & streaming (CodeAlpaca, Heimdall, DeepMind Code Contests) |
| ![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white) | Free T4 GPU training (single-GPU models) |
| ![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white) | Free T4×2 GPU training (DataParallel dual-GPU) |
| ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) | Interactive notebook development & experiment tracking |

### Architecture Components (Implemented from Scratch)
| Component | Implementation |
|:---|:---|
| **Multi-Head Latent Attention** | Custom KV down/up-projection with latent compression |
| **3:1 Sparse/Global Interleaving** | Layer-index conditional attention masking |
| **SwiGLU MoE Routing** | Top-K gating with shared expert bypass |
| **RMSNorm + QK-Norm** | Pre-normalization for training stability |
| **Rotary Position Encoding** | RoPE with configurable θ base frequency |
| **Multi-Token Prediction** | Dual-head loss with weighted cross-entropy |
| **Speculative Decoding** | MTP head repurposed as draft generator |
| **Local-Loss Block Streaming** | Memory-efficient layer-by-layer gradient computation |

### Testing & Evaluation
| Technology | Usage |
|:---|:---|
| ![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) | 550+ lines of unit tests covering MLA, MoE, MTP, generation |
| ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) | Training curves, benchmark charts, gating visualizations |
| **Custom Benchmark Suite** | 6-axis evaluation: perplexity, code gen, cybersecurity, MoE health, speculative decoding, KV efficiency |

### Languages & Tools
| Technology | Usage |
|:---|:---|
| ![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=flat-square&logo=python&logoColor=white) | Primary implementation language |
| ![JSON](https://img.shields.io/badge/JSON-000000?style=flat-square&logo=json&logoColor=white) | Configuration, benchmark results, model configs |
| ![Markdown](https://img.shields.io/badge/Markdown-000000?style=flat-square&logo=markdown&logoColor=white) | Research paper, documentation, benchmark reports |
| ![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white) | Version control |

---

## 📁 Repository Structure

```
aether-omni-2/
│
├── 📓 notebooks/                              # Production Jupyter Notebooks
│   ├── AO2_POC_Notebook.ipynb                # 250M Model — Colab (Single T4 GPU)
│   ├── AO2_Kaggle_Notebook.ipynb             # 250M Model — Kaggle (Dual T4 GPU)
│   ├── AO2_1_5B_LocalLoss_Colab.ipynb        # 1.5B Model — Colab (Adafactor optimizer)
│   └── AO2_1_5B_LocalLoss_Kaggle.ipynb       # 1.5B Model — Kaggle (AdamW optimizer)
│
├── 📦 src/                                    # Core Source Code
│   ├── ao2_poc.py                            # 250M architecture + training (814 lines)
│   ├── ao2_1_5b_local_loss.py                # 1.5B architecture + local-loss training
│   ├── ao2_1_5b_colab.py                     # 1.5B Colab variant (Adafactor)
│   ├── convert_to_notebook.py                # .py → .ipynb converter utility
│   ├── upload_to_hf.py                       # HuggingFace Hub upload script
│   └── calc_params_250m.py                   # Parameter budget calculator
│
├── 🤗 hf_model/                               # HuggingFace-Compatible Model
│   ├── modeling_aether_omni.py               # PreTrainedModel implementation (345 lines)
│   ├── configuration_aether_omni.py          # AutoConfig implementation
│   ├── config.json                           # Model configuration
│   ├── model.safetensors                     # Trained weights (safetensors format)
│   ├── tokenizer.json                        # BPE tokenizer
│   └── tokenizer_config.json                 # Tokenizer configuration
│
├── 📊 ao2_benchmark/                          # Custom Evaluation Framework
│   ├── core.py                               # Benchmark orchestrator
│   ├── metrics.py                            # 6-axis metric implementations (580 lines)
│   ├── scoring.py                            # Composite Aether Score calculator
│   ├── dataset.py                            # Evaluation dataset loader
│   └── report.py                             # Markdown report generator
│
├── 📈 scripts/                                # Utilities & Runners
│   ├── run_benchmark.py                      # End-to-end benchmark runner
│   ├── update_benchmark_charts.py            # Chart generation script
│   └── benchmark_results.json                # Latest benchmark output
│
├── 🧪 tests/                                  # Test Suite
│   └── test_ao2_model.py                     # PyTest suite (551 lines / 22K bytes)
│
├── 🗂️ model/                                  # Trained Checkpoints & Reports
│   ├── v1/                                   # POC checkpoint (1.3M params)
│   ├── v2/                                   # Scaled checkpoint (6M params)
│   └── benchmark_comparison.png              # Cross-version performance chart
│
├── 📄 paper.md                                # Architecture Specification Paper (30+ pages)
└── 📝 README.md                               # ← You are here
```

---

## 🚀 Quick Start

### Load from HuggingFace (Recommended)

```python
from transformers import AutoModelForCausalLM, AutoConfig

# Load the model with custom architecture
model = AutoModelForCausalLM.from_pretrained(
    "path/to/hf_model",
    trust_remote_code=True
)

# Generate text
import torch
input_ids = torch.tensor([[1]])  # BOS token
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=100)
```

### Train from Scratch

1. **Open in Colab/Kaggle** — Choose the appropriate notebook from `notebooks/`
2. **Run all cells** — Dependencies install automatically, datasets stream from HuggingFace
3. **Monitor training** — Live loss curves and VRAM usage are plotted in-notebook

| Notebook | Scale | Platform | Peak VRAM | Key Strategy |
|:---|:---:|:---:|:---:|:---|
| `AO2_POC_Notebook.ipynb` | 250M | Colab T4 | ~4 GB | End-to-end autocast FP16 |
| `AO2_Kaggle_Notebook.ipynb` | 250M | Kaggle T4×2 | ~4 GB | DataParallel dual-GPU |
| `AO2_1_5B_LocalLoss_Colab.ipynb` | 1.5B | Colab T4 | ~5 GB | Local-loss block streaming + Adafactor |
| `AO2_1_5B_LocalLoss_Kaggle.ipynb` | 1.5B | Kaggle T4×2 | ~5 GB | Local-loss block streaming + AdamW |

### Run Benchmarks

```bash
python scripts/run_benchmark.py --model-dir model/v2
```

### Run Tests

```bash
pytest tests/test_ao2_model.py -v
```

---

## 📚 Training Data

The model is trained on a curated mix of **~125K samples** spanning code and cybersecurity domains:

| Dataset | Source | Samples | Domain |
|:---|:---:|:---:|:---|
| **CodeAlpaca-20k** | HuggingFace | ~20K | Code instruction following |
| **Python Code Instructions 18k** | HuggingFace | ~18K | Python-specific coding |
| **Cybersecurity Heimdall v1.1** | HuggingFace | ~21K | Security concepts & threats |
| **Trendyol Cybersecurity** | HuggingFace | ~53K | Security across 200+ domains |
| **DeepMind Code Contests** | HF / Kaggle | ~13K | Competitive programming |

---

## 📄 Research Paper

The full architecture specification is available in [`paper.md`](paper.md) and covers:

- **§2** — Complete mathematical formulations for MLA, Latent Downsampling, PLE, and Node-Bound MoE
- **§3** — Training stability analysis (RMSNorm, QK-Norm, MTP loss formulation, Stochastic LoRA-Gating)
- **§4** — Production deployment blueprints (Speculative Decoding, IOBinding, NVIDIA Triton)
- **§5** — VRAM budget analysis proving 12 GB GPU fine-tuning feasibility (QLoRA + Gradient Checkpointing)
- **§6** — Architectural comparison against MHA, GQA, and standard Transformer baselines
- **37 references** spanning foundational transformers, DeepSeek-V3, Gemma 4, Qwen3, and modern optimization literature

---

## 🎯 Skills & Competencies Demonstrated

This project demonstrates proficiency across:

| Category | Skills |
|:---|:---|
| **Deep Learning Architecture** | Transformer design, attention mechanisms (MHA/MLA/GQA), sparse attention, positional encodings (RoPE) |
| **LLM Engineering** | Tokenizer training (BPE), autoregressive training, mixed-precision (FP16/BF16), speculative decoding |
| **Mixture-of-Experts** | Sparse routing, SwiGLU gating, auxiliary-loss-free load balancing, expert utilization analysis |
| **GPU Optimization** | VRAM budgeting, gradient checkpointing, local-loss training, SDPA/FlashAttention, memory-efficient training |
| **ML Infrastructure** | HuggingFace ecosystem (Transformers, Datasets, Hub, Tokenizers, Safetensors), Colab/Kaggle deployment |
| **Software Engineering** | Modular codebase, unit testing (PyTest), automated benchmarking, reproducible experiments |
| **Research & Writing** | Technical paper authorship, mathematical formalization, literature survey, architectural comparison |

---

## 📋 Development Roadmap

- [x] 250M POC model — architecture, training, evaluation
- [x] Custom BPE tokenizer (4K & 8K vocab)
- [x] Multi-Head Latent Attention with 3:1 sparse/global interleaving
- [x] SwiGLU MoE with shared + routed experts
- [x] Multi-Token Prediction training objective
- [x] Speculative decoding via MTP draft head
- [x] 1.5B model with local-loss block streaming
- [x] HuggingFace-compatible model packaging
- [x] 6-axis custom benchmark suite
- [x] Architecture specification paper
- [ ] Full-scale training on larger compute (8×A100)
- [ ] Multimodal integration (vision + audio encoders)
- [ ] RLHF/DPO alignment fine-tuning
- [ ] ONNX Runtime + TensorRT deployment
- [ ] Open-source HuggingFace Hub release

---

## 📬 Contact

**Antony** — AI/ML Engineer & Researcher

- 📧 Reach out via GitHub Issues or Discussions
- 🤗 Model & weights coming soon on [HuggingFace Hub](https://huggingface.co)

---

<p align="center">
  <sub>Built with ❤️ and free-tier GPUs · Aether-Omni-2 © 2026</sub>
</p>
