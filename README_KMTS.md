<p align="center">
  <img src="https://img.shields.io/badge/Status-Production_Ready-brightgreen?style=for-the-badge" alt="Status"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/TypeScript-5.0+-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Docker-Multi--Container-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
</p>

<h1 align="center">📈 KMTS — Multi-Agent Algorithmic Trading Platform</h1>

<p align="center">
  <strong>Production-Ready Autonomous Trading with Deep Learning & Swarm Debate Consensus</strong><br/>
  <em>Tsinghua Kronos Financial Model · Fyers API Integration · Multi-Agent Debate Engine · Docker Deployment</em>
</p>

<p align="center">
  <a href="#-architecture">Architecture</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-agent-roles">Agent Roles</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

---

## 🎯 Overview

**KMTS** (Kronos Multi-Agent Trading System) is an enterprise-grade, autonomous algorithmic trading platform that coordinates specialized AI agent threads to execute data-driven trading strategies. 

By integrating local **deep learning financial foundation models (Tsinghua Kronos)** with a **Swarm Debate consensus mechanism** and real-time broker execution APIs (**Fyers API**), KMTS achieves high-frequency signal generation while enforcing strict risk boundaries.

---

## 🏛️ Architecture

```
                               ┌────────────────────────────────┐
                               │  Real-Time Market Data Stream  │
                               │      (Fyers WebSocket API)     │
                               └───────────────┬────────────────┘
                                               │
                                               ▼
                               ┌────────────────────────────────┐
                               │  Tsinghua Kronos DL Engine     │
                               │   (PyTorch Local Inference)    │
                               └───────────────┬────────────────┘
                                               │
               ┌───────────────────────────────┼───────────────────────────────┐
               │                               │                               │
               ▼                               ▼                               ▼
    ┌────────────────────┐          ┌────────────────────┐          ┌────────────────────┐
    │    Quant Agent     │          │  Sentiment Agent   │          │     Risk Agent     │
    │ (Technical Signal) │          │ (News & Orderbook) │          │ (Drawdown Control) │
    └─────────┬──────────┘          └─────────┬──────────┘          └─────────┬──────────┘
              │                               │                               │
              └───────────────────────┬───────┴───────────────────────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │   Swarm Debate Consensus  │
                        │    (LLM Agreement Engine) │
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │     Trader Execution      │
                        │   (Fyers Order Routing)   │
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │  Prometheus + Dashboard   │
                        │    Live System Audit      │
                        └───────────────────────────┘
```

---

## 🔥 Key Features

- 🤖 **Multi-Agent Swarm Debate**: Autonomous debate protocol between Quant, Sentiment, Risk, and Execution agents to eliminate single-point model hallucination.
- 🧠 **Kronos Deep Learning Model**: Local PyTorch inference on financial time-series data for trend forecasting without external API latencies.
- ⚡ **Fyers Broker API Integration**: Direct order placement, position tracking, stop-loss triggers, and WebSocket market data streaming.
- 🛡️ **Autonomous Risk Guardrails**: Real-time position sizing, hard stop-loss enforcement, and maximum drawdown circuit breakers.
- 🐳 **Docker Multi-Container Deployment**: Fully containerized stack with `docker-compose`, LiteLLM proxy aggregator, and systemd service scripts.
- 📊 **Real-time Monitoring**: Built-in dashboard and telemetry export for PnL, latency, and agent debate history.

---

## 🧰 Tech Stack

| Component | Technology | Description |
|:---|:---|:---|
| **Core Logic** | Python 3.10+ & TypeScript | Async engine, agent execution, broker APIs |
| **Deep Learning** | PyTorch & Tsinghua Kronos | Local financial time-series prediction |
| **Agent Orchestration** | LiteLLM & Custom Swarm Debate | Multi-LLM debate & decision consensus |
| **Broker API** | Fyers API v3 | Live market data & order routing |
| **Containerization** | Docker & Docker Compose | Multi-service deployment & isolation |
| **Database** | SQLite / PostgreSQL | Trade logging, agent memories, telemetry |

---

## 👥 Agent Roles & Consensus

| Agent | Responsibilities |
|:---|:---|
| 📐 **Quant Agent** | Computes technical indicators, chart patterns, and Kronos model signal probabilities. |
| 📰 **Sentiment Agent** | Analyzes market sentiment, orderbook depth, and news momentum. |
| 🛡️ **Risk Manager** | Evaluates portfolio risk, leverage, max drawdown, and position size limits. Veto power over trade signals. |
| 💼 **Execution Trader** | Formulates optimal limit/market orders and executes via Fyers API. |

---

## 📁 Repository Structure

```
KMTS/
├── 📁 app/
│   ├── 📁 agents/           # Quant, Risk, Trader, Sentiment Agent threads
│   ├── 📁 models/           # Kronos DL PyTorch model integration
│   ├── 📁 database/         # Trade logs & audit database schemas
│   ├── 📁 dashboard/        # Real-time monitoring UI
│   └── 📁 tools/            # Fyers API wrapper & technical indicators
├── 📁 config/               # System & risk configuration files
├── 📁 freellmapi/           # Node.js LLM proxy aggregator
├── 📁 infra/                # Systemd service & deployment scripts
├── 📁 scripts/              # Backtesting & utility scripts
├── 📁 tests/                # Test suite for risk and trade logic
├── 📄 main.py               # Application entry point
├── 📄 docker-compose.yml    # Multi-container orchestration
├── 📄 Dockerfile            # Production Docker build image
└── 📄 README.md             # Documentation
```

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.10+
- Fyers Broker API credentials

### Running with Docker

```bash
# Clone the repository
git clone https://github.com/a5yt00/KMTS.git
cd KMTS

# Configure environment variables
cp config.yaml.example config.yaml
# Edit config.yaml with your Fyers API keys

# Start multi-agent trading system
docker-compose up --build -d
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
