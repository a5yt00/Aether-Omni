<p align="center">
  <img src="https://img.shields.io/badge/Security-Red_Teaming-red?style=for-the-badge&logo=kalilinux&logoColor=white" alt="Security"/>
  <img src="https://img.shields.io/badge/CTF-Capture_The_Flag-orange?style=for-the-badge&logo=hackthebox&logoColor=white" alt="CTF"/>
  <img src="https://img.shields.io/badge/Docker-Containers-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
  <img src="https://img.shields.io/badge/Bash-Automation-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white" alt="Bash"/>
</p>

<h1 align="center">🚩 RedTeam_CTF — Cyber Range & Honeypot Platform</h1>

<p align="center">
  <strong>Multi-Tiered Capture The Flag (CTF) Challenges & Honeypot Infrastructure</strong><br/>
  <em>Web · Binary Exploitation · Reverse Engineering · Cryptography · Honeypots · Automated Deployment</em>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-challenge-tiers">Challenge Tiers</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-deployment">Deployment</a>
</p>

---

## 🎯 Overview

**RedTeam_CTF** is a comprehensive, production-grade Cyber Range platform featuring multi-tiered CTF challenges, honeypot telemetry nodes, and automated orchestration scripts.

Designed for hands-on red team exercises and penetration testing training, the platform spans Web, Cryptography, Reverse Engineering, Binary Exploitation, Steganography, Forensics, Privilege Escalation, and SSH Key Hunting.

---

## ⚔️ Challenge Tiers

| Tier | Category | Highlights & Attack Vectors |
|:---:|:---|:---|
| 🟢 **Tier 0** | Beginner / Warmup | Web basics, intro cryptography, honeypot telemetry traps. |
| 🟡 **Tier 1** | Intermediate | Steganography, OS forensics, Linux privilege escalation, crypto ciphers. |
| 🟠 **Tier 2** | Advanced | Binary exploitation (buffer overflows, format strings), reverse engineering, SSH key hunting. |
| 🔴 **Tier 3** | Expert | Network protocol exploitation, advanced Honeypots, kernel privilege escalation. |
| 💀 **Tier 4** | Master | Root-level enterprise challenges & honeypot orchestration. |

---

## 🧰 Tech Stack

- **Infrastructure**: Docker & Docker Compose (isolated containerized challenges)
- **Deployment Automation**: Python (`deploy.py`) & Bash (`setup_ctf_master.sh`)
- **Challenge Frameworks**: CTFd / Custom Scoreboard & Platform Board
- **Security Tools**: GDB, Pwntools, Radare2/Ghidra, Wireshark, Volatility

---

## 📁 Repository Structure

```
RedTeam_CTF/
├── 📁 Platform/                  # Core CTF platform & challenge engines
├── 📁 Platform-Board/            # Scoreboard UI & team management
├── 📁 Platform-Infra/            # Docker networking & gateway infrastructure
├── 📁 T0-*/                      # Tier 0 challenges (Web, Crypto, Honeypots)
├── 📁 T1-*/                      # Tier 1 challenges (Forensics, PrivEsc, Stego)
├── 📁 T2-*/                      # Tier 2 challenges (Binary, Reverse, SSHKeyHunt)
├── 📁 T3-*/                      # Tier 3 challenges (Network, Binary, PrivEsc)
├── 📁 T4-*/                      # Tier 4 challenges (Root Challenges, Master Honeypots)
├── 📄 deploy.py                  # Python deployment automation script
├── 📄 setup_ctf_master.sh        # Master Bash setup & provisioning script
└── 📄 README.md                  # Documentation
```

---

## 🚀 Quick Start & Deployment

```bash
# Clone the repository
git clone https://github.com/a5yt00/RedTeam_CTF.git
cd RedTeam_CTF

# Provision the master CTF environment
sudo bash setup_ctf_master.sh

# Deploy CTF challenge nodes via Python manager
python3 deploy.py --tier all --action start
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
