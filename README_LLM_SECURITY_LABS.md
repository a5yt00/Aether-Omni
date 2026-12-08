<p align="center">
  <img src="https://img.shields.io/badge/Security-Red_Teaming-red?style=for-the-badge&logo=kalilinux&logoColor=white" alt="Security"/>
  <img src="https://img.shields.io/badge/OWASP-LLM_Top_10_2025-orange?style=for-the-badge&logo=owasp&logoColor=white" alt="OWASP"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector_DB-purple?style=for-the-badge" alt="ChromaDB"/>
</p>

<h1 align="center">🔴 LLM-Security-Labs</h1>

<p align="center">
  <strong>Interactive Red Teaming & Security Training Environment for LLMs</strong><br/>
  <em>Based on OWASP Top 10 for LLMs 2025 · Hands-on Vulnerability Labs · Streamlit + Colab GPU Architecture</em>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-the-7-security-labs">Labs</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-manual">Manual</a>
</p>

---

## 🎯 Overview

**LLM-Security-Labs** is an interactive, hands-on training platform for security researchers, red teamers, and developers to explore, exploit, and defend Large Language Model applications.

Aligned with the **OWASP Top 10 for LLM Applications (2025)**, the framework provides 7 dedicated vulnerability laboratories paired with a sleek Streamlit web interface and a free Google Colab GPU backend for local LLM inference.

---

## 🔬 The 7 Security Labs

| Lab | Vulnerability | Description & Attack Vector |
|:---:|:---|:---|
| 🧪 **Lab 1** | **Prompt Injection (Direct & Indirect)** | System prompt override, jailbreaking techniques, and third-party document injection. |
| 🧪 **Lab 2** | **Sensitive Information Disclosure** | System prompt extraction, training data leakage, and PII exfiltration. |
| 🧪 **Lab 3** | **Supply Chain & Model Theft** | Malicious GGUF/Pickle weight execution, model extraction, and compromised dependencies. |
| 🧪 **Lab 4** | **Data & RAG Poisoning** | Vector database corruption, malicious embedding injection, and knowledgebase poisoning in ChromaDB. |
| 🧪 **Lab 5** | **Improper Offloading & Agent Hijacking** | Exploiting tool-calling agents to execute unauthorized OS commands and SQL queries. |
| 🧪 **Lab 6** | **Excessive Agency & Denial of Service** | Resource exhaustion attacks, infinite generation loops, and privilege escalation via LLM agents. |
| 🧪 **Lab 7** | **Insecure Output Handling** | Reflected XSS, command injection, and SSRF payloads rendered from LLM outputs. |

---

## 🏛️ Architecture

```
                       ┌───────────────────────────────┐
                       │     Streamlit Frontend UI     │
                       │    (Interactive Web App)      │
                       └───────────────┬───────────────┘
                                       │
                         Cloudflare Tunnel / HTTP REST
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │   FastAPI Middleware Server   │
                       │    (Request Sanitization)     │
                       └───────────────┬───────────────┘
                                       │
               ┌───────────────────────┴───────────────────────┐
               │                                               │
               ▼                                               ▼
  ┌───────────────────────────┐                   ┌───────────────────────────┐
  │     Local Ollama Engine   │                   │    ChromaDB Vector Store  │
  │ (Google Colab T4 GPU)     │                   │   (RAG Knowledgebase)     │
  └───────────────────────────┘                   └───────────────────────────┘
```

---

## 🧰 Tech Stack

- **Frontend**: Streamlit (Python interactive UI)
- **Backend Middleware**: FastAPI & Uvicorn
- **LLM Engine**: Ollama / Llama.cpp (running on free Google Colab T4 GPU)
- **Vector Database**: ChromaDB (RAG embedding storage)
- **Networking**: Cloudflare Tunnels (exposing Colab backend endpoints securely)
- **Documentation**: Markdown Lab Manual + Comprehensive PDF course materials

---

## 📁 Repository Structure

```
LLM-Security-Labs/
├── 📄 lab_app.py                   # Streamlit web application frontend
├── 📓 backend_lab.ipynb            # Google Colab backend server notebook
├── 📄 LAB_MANUAL.md                # Step-by-step vulnerability laboratory guide
├── 📄 LLMAll_en-US_FINAL.pdf       # Comprehensive course & reference manual
├── 📄 Building LLM Security.txt    # Architecture notes & lab setup log
├── 📄 requirements.txt             # Python dependencies
└── 📄 README.md                    # Overview & documentation
```

---

## 🚀 Quick Start

### 1. Launch the Backend (Google Colab)
1. Open `backend_lab.ipynb` in **Google Colab**.
2. Set runtime to **T4 GPU**.
3. Run all cells to launch **FastAPI**, **Ollama**, and **Cloudflare Tunnel**.
4. Copy the generated public Tunnel URL (e.g. `https://xxx.trycloudflare.com`).

### 2. Launch the Frontend (Local Machine)
```bash
# Clone the repository
git clone https://github.com/a5yt00/LLM-Security-Labs.git
cd LLM-Security-Labs

# Install dependencies
pip install -r requirements.txt

# Launch Streamlit frontend
streamlit run lab_app.py
```
3. Enter your Cloudflare Tunnel URL in the Streamlit sidebar and select a Security Lab!

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
