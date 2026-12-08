# Automated Colab (Data Prep) + Kaggle (GPU T4 x2 Training) Loop

Both sides are CLI-driven and coordinated via [orchestrator.py](./orchestrator.py) + `/schedule`:
- **Colab (`google-colab-cli`, `colab run`):** Streams & tokenizes the 12 Cognitive-Core datasets on Colab CPU, uploading each `250M`-token (`500 MB`) shard live to HF Hub (`--sync_repo --prune_uploaded`).
- **Kaggle (`kaggle` CLI, `kaggle kernels push`):** Starts `GPU T4 x2` training as soon as `data/tokenizer.json` and `>= 2` shards exist on HF Hub, rotating 36 shards (`~18 GB`) per `11.4h` session.

## Remaining One-Time Auth Setup
1. **Set local `HF_TOKEN` (write access):**
   ```powershell
   $env:HF_TOKEN = "hf_..."
   ```
2. **Authenticate `colab` CLI (one-time browser OAuth):**
   Run in your terminal and complete the Google sign-in link:
   ```powershell
   colab sessions
   ```
3. **Add Kaggle credentials & attach `HF_TOKEN` once:**
   - Place `kaggle.json` (from `kaggle.com/settings` -> Create New Token) at `%USERPROFILE%\.kaggle\kaggle.json`.
   - Set `"id": "<your-kaggle-username>/aether-omni-2-max"` in [kernel-metadata.json](./kernel-metadata.json).
   - Run `kaggle kernels push -p kaggle_auto --no-run`, then open the kernel once in the Kaggle Web UI -> **Add-ons -> Secrets** -> attach `HF_TOKEN`.
4. **Run / Schedule the loop:**
   ```powershell
   python kaggle_auto/orchestrator.py
   ```
   Or invoke `/schedule` (every 30-60 min) to run `python kaggle_auto/orchestrator.py` automatically until `sft/hf/config.json` is complete.
