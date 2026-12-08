<p align="center">
  <img src="https://img.shields.io/badge/Status-Active_Development-brightgreen?style=for-the-badge" alt="Status"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/TypeScript-5.0+-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript"/>
  <img src="https://img.shields.io/badge/Node.js-18+-339933?style=for-the-badge&logo=nodedotjs&logoColor=white" alt="Node.js"/>
  <img src="https://img.shields.io/badge/Google_Colab-T4_GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab"/>
</p>

<h1 align="center">💻 OpenCodeCLI</h1>

<p align="center">
  <strong>Zero-Cost Terminal AI Coding Assistant with Google Colab LLM Backend</strong><br/>
  <em>Agentic File Editing · Sub-Agent Delegation · Custom Skills · OpenAI-Compatible Endpoint</em>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

---

## 🎯 Overview

**OpenCodeCLI** is an open-source, terminal-based AI pair programmer that provides agentic coding capabilities — file reading, code generation, refactoring, and shell execution — completely **free of cost**.

It bridges a local Node.js/TypeScript terminal CLI with open-source coding LLMs (such as **Qwen 2.5 Coder 7B / 14B**) running on free Google Colab GPUs over encrypted Cloudflare Tunnels.

---

## 🔥 Key Features

- 🛠️ **Agentic Workspace Tooling**: Directly reads, edits, creates, and refactors project files in your local workspace.
- ⚡ **Zero API Cost**: Leverages free Google Colab T4 GPU compute to serve models with zero monthly subscription or per-token fees.
- 🌐 **Cloudflare Tunnel Integration**: Automatically establishes secure, encrypted HTTPS endpoints between Colab and your local CLI.
- 🧠 **OpenAI-Compatible Server**: Serves models via an OpenAI-compatible REST API, making it easy to swap backends or connect other tools.
- 🤖 **Sub-Agent Delegation**: Spawn specialized background sub-agents for isolated research, file indexing, and bulk code generation.
- ⚙️ **Custom Skills & Memory**: Extend assistant capabilities with custom skill files and persistent project conversation memory.

---

## 🏛️ Architecture

```
                       ┌───────────────────────────────┐
                       │     OpenCodeCLI Terminal      │
                       │    (Local Node.js Engine)     │
                       └───────────────┬───────────────┘
                                       │
                         Secure Cloudflare HTTPS Tunnel
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │   Google Colab LLM Server     │
                       │   (OpenAI-Compatible API)     │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │     Qwen 2.5 Coder Model      │
                       │   (VLLM / Llama.cpp Engine)   │
                       └───────────────────────────────┘
```

---

## 🧰 Tech Stack

- **CLI Client**: TypeScript / Node.js
- **Backend Server**: Python (FastAPI / vLLM / Llama.cpp inside Jupyter Notebook)
- **Model**: Qwen 2.5 Coder 7B / 14B (or any open-source GGUF model)
- **Infrastructure**: Google Colab (Free T4 GPU) & Cloudflare Tunnels
- **Protocol**: OpenAI ChatCompletions API standard (`/v1/chat/completions`)

---

## 📁 Repository Structure

```
OpenCodeCLI/
├── 📁 OpenCodeCLI/                     # TypeScript CLI source code
│   ├── 📁 src/                         # Core agent logic, tool declarations, UI
│   └── 📄 package.json                 # Node.js dependencies & scripts
├── 📓 OpenCode_LLM_Server_Final.ipynb  # Google Colab GPU backend notebook
├── 📄 README.md                        # Documentation
└── 📄 .gitignore                       # Git exclusion rules
```

---

## 🚀 Quick Start

### Step 1: Start the Free GPU Backend (Colab)
1. Open `OpenCode_LLM_Server_Final.ipynb` in **Google Colab**.
2. Enable **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`).
3. Run all cells. Copy the generated **Cloudflare Tunnel URL** (e.g. `https://xxx.trycloudflare.com`).

### Step 2: Run the Local CLI
```bash
# Clone the repository
git clone https://github.com/a5yt00/OpenCodeCLI.git
cd OpenCodeCLI/OpenCodeCLI

# Install dependencies
npm install

# Start the interactive coding CLI
npm start -- --endpoint https://xxx.trycloudflare.com
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
