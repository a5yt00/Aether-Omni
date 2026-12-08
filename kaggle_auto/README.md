# Automated Colab (Data Prep) -> HF Hub -> Kaggle (GPU T4 x2 Training)

## Architecture
- **Google Colab ([AO2_Colab_Prep.ipynb](../AO2_Colab_Prep.ipynb)):** Streams & tokenizes the Cognitive-Core datasets on CPU, uploading each `250M`-token (`500 MB`) shard live to your private HF Hub repo (`--sync_repo --prune_uploaded`).
- **Kaggle ([AO2_Kaggle_Max.ipynb](../AO2_Kaggle_Max.ipynb)):** Starts pretraining on `GPU T4 x2` as soon as `data/tokenizer.json` and `>= 2` shards exist on HF Hub, rotating 36 shards (`~18 GB`) per 11.4h session.
- **Local Orchestrator ([orchestrator.py](./orchestrator.py)):** Checks HF Hub and Kaggle kernel status, and automatically triggers `kaggle kernels push` for the next 11.4h session whenever the previous one completes.

## One-Time Setup
1. **Push repo changes to GitHub** (`src/ao2_kaggle_max.py`, notebooks).
2. **Install Kaggle CLI & add token:**
   ```powershell
   pip install kaggle
   ```
   Download `kaggle.json` from `kaggle.com/settings` -> **Create New Token** and place it at `%USERPROFILE%\.kaggle\kaggle.json`.
3. **Set your kernel ID** in [kernel-metadata.json](./kernel-metadata.json) (`"id": "<your-kaggle-username>/aether-omni-2-max"`).
4. **Attach `HF_TOKEN` once in the Kaggle UI:**
   Run `kaggle kernels push -p kaggle_auto --no-run` (or import `AO2_Kaggle_Max.ipynb` in Kaggle), open the notebook in the Kaggle Web UI -> **Add-ons -> Secrets** -> attach `HF_TOKEN` (write access). Subsequent CLI pushes keep this secret attached.
5. **Start Colab prep** by opening [AO2_Colab_Prep.ipynb](../AO2_Colab_Prep.ipynb) in Colab, adding `HF_TOKEN` in Colab Secrets, and clicking **Runtime -> Run all**.
6. **Automate Kaggle monitoring** locally using `/schedule` (e.g. every 30-60 minutes) to run:
   ```powershell
   python kaggle_auto/orchestrator.py
   ```
   (Set `$env:HF_TOKEN` locally so `orchestrator.py` can read shard counts and detect `sft/hf/config.json` completion.)
