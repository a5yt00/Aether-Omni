# Contributing to Aether-Omni-2

Thank you for your interest in contributing to the Aether-Omni-2 project! This document provides guidelines for contributing.

## How to Contribute

### Reporting Issues
- Use GitHub Issues to report bugs or request features
- Include reproduction steps, expected behavior, and actual behavior
- Attach relevant logs, screenshots, or benchmark outputs

### Pull Requests
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes with descriptive messages
4. Run the test suite: `pytest tests/test_ao2_model.py -v`
5. Submit a Pull Request with a clear description

### Development Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/aether-omni-2.git
cd aether-omni-2

# Install dependencies
pip install torch datasets tokenizers accelerate matplotlib tqdm pytest

# Run tests
pytest tests/test_ao2_model.py -v

# Run benchmarks
python scripts/run_benchmark.py --model-dir model/v2
```

### Code Style
- Follow PEP 8 for Python code
- Add docstrings to all classes and public functions
- Include type hints where possible
- Keep line length under 120 characters

### Areas for Contribution
- **Training Optimization** — Memory efficiency improvements, new optimizers
- **Benchmark Extensions** — New evaluation tasks, multilingual support
- **Architecture Variants** — Alternative attention patterns, routing strategies
- **Documentation** — Tutorials, architecture explainers, deployment guides
- **Testing** — Additional unit tests, integration tests, edge case coverage

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
