<p align="center">
  <img src="https://img.shields.io/badge/Security-Android_Auditing-green?style=for-the-badge&logo=android&logoColor=white" alt="Android Security"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License"/>
</p>

<h1 align="center">📱 Android00 — Android Security Auditing Framework</h1>

<p align="center">
  <strong>Automated Static & Dynamic Vulnerability Analysis for Android Applications</strong><br/>
  <em>APK Decompilation · Manifest Security Audits · Script Generator · Automated Testing</em>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-repository-structure">Structure</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

---

## 🎯 Overview

**Android00** (`androidaudit`) is a Python-based security auditing framework designed to streamline static and dynamic security assessments of Android applications (APKs). 

The toolkit automates manifest analysis, permission checks, exported component identification, hardcoded secret scanning, and dynamic Frida test script generation.

---

## 🔥 Key Features

- 📜 **Manifest Security Audits**: Parses `AndroidManifest.xml` to flag misconfigured `android:exported` components, debuggable flags, and risky permissions.
- 🔑 **Hardcoded Secret Scanner**: Scans APK assets, resources, and decompiled Smali/Java code for exposed API keys, tokens, and private URLs.
- 🛠️ **Automated Script Generator**: `gen_scripts.py` dynamically creates Frida hook scripts and ADB commands tailored to target APK binaries.
- 🧪 **Structured Audit Suites**: Includes comprehensive test suites, project constraint definitions, and audit execution plans.

---

## 🧰 Tech Stack

- **Core Engine**: Python 3.10+
- **Analysis Tools**: APKTool, Dex2Jar, Jadx, Androguard
- **Dynamic Hooking**: Frida & ADB (Android Debug Bridge)
- **Configuration**: Pyproject.toml, Poetry / Pipenv setup scripts

---

## 📁 Repository Structure

```
Android00/
├── 📁 androidaudit/              # Core security auditing Python package
├── 📁 test/                      # Test APK targets and sample binaries
├── 📁 tests/                     # Unit & integration tests
├── 📄 gen_scripts.py             # Frida & ADB audit script generator
├── 📄 setup_env_.sh              # Environment setup & dependency script
├── 📄 pyproject.toml             # Python package configuration
├── 📄 Plan.md                    # Project development roadmap & architecture
├── 📄 techstack.md               # Technical specification document
├── 📄 Constraints.md             # Security testing rules & boundary conditions
└── 📄 README.md                  # Documentation
```

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/a5yt00/Android00.git
cd Android00

# Run environment setup
bash setup_env_.sh

# Generate security audit scripts for a target APK
python gen_scripts.py --apk path/to/target.apk
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
