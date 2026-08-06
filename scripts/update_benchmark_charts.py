# Auto-updating Benchmark Comparison Chart for Aether-Omni-2
import os
import sys
import json
import torch
import matplotlib.pyplot as plt
import numpy as np

# Force UTF-8 encoding
sys.stdout.reconfigure(encoding='utf-8')

# Paths
MODEL_DIR = r"d:\Athere\model"
ARTIFACTS_DIR = r"C:\Users\Antony\.gemini\antigravity\brain\a7687ef4-59bd-4ae9-912b-341e8120dfa0"

def collect_data():
    versions = []
    # Find all v* directories in model folder
    for item in os.listdir(MODEL_DIR):
        dir_path = os.path.join(MODEL_DIR, item)
        if os.path.isdir(dir_path) and item.startswith("v"):
            results_path = os.path.join(dir_path, "benchmark_results.json")
            ckpt_path = os.path.join(dir_path, "ao2_model.pt")
            
            if os.path.exists(results_path) and os.path.exists(ckpt_path):
                try:
                    # Load results
                    with open(results_path, "r", encoding="utf-8") as f:
                        results = json.load(f)
                    
                    # Load checkpoint (loss log only, map to CPU)
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    loss_log = ckpt.get("loss_log", [])
                    
                    versions.append({
                        "name": item,
                        "results": results,
                        "loss_log": loss_log
                    })
                except Exception as e:
                    print(f"Error loading {item}: {e}")
                    
    # Sort versions by name (v1, v2, v3...)
    versions.sort(key=lambda x: [int(c) if c.isdigit() else c for c in x["name"]])
    return versions

def plot_comparison(versions):
    if not versions:
        print("No benchmark versions found to plot.")
        return
        
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Colors for versions
    colors = ['#a6c8e0', '#0f4c81', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # 1. Plot Loss Curves
    has_loss = False
    for idx, ver in enumerate(versions):
        losses = ver["loss_log"]
        if losses:
            has_loss = True
            window = max(1, len(losses) // 80)
            smooth = [sum(losses[max(0, i-window):i+1])/len(losses[max(0, i-window):i+1]) for i in range(len(losses))]
            
            # Plot smoothed line
            color = colors[idx % len(colors)]
            ax1.plot(smooth, color=color, linewidth=2.2, label=f"{ver['name']} loss")
            # Draw final loss value text
            ax1.text(len(smooth)-1, smooth[-1], f" {ver['name']}: {losses[-1]:.2f}", 
                     color=color, fontweight='bold', va='center')
                     
    if has_loss:
        ax1.set_title("Training Loss Comparison (Smoothed)", fontsize=13, fontweight='bold', pad=15)
        ax1.set_xlabel("Steps", fontsize=11)
        ax1.set_ylabel("Loss (Log Scale)", fontsize=11)
        ax1.set_yscale("log")
        ax1.legend(frameon=True, facecolor="white", edgecolor="none")
    else:
        ax1.text(0.5, 0.5, "No loss log data found", ha='center', va='center')
        
    # 2. Plot Grouped Bar Chart of Key Metrics
    categories = ["t+1 Perplexity\n(Lower = Better)", "Gating Entropy\n(Higher = Better)", "Code Syntax Rate (%)\n(Higher = Better)"]
    x = np.arange(len(categories))
    width = 0.8 / len(versions)
    
    for idx, ver in enumerate(versions):
        score = ver["results"]["score"]
        results = ver["results"]
        
        ppl = results["perplexity"]["ppl_t1"]
        entropy = results["moe_gating"]["mean_entropy"]
        syntax = results["coding"]["syntax_validity_rate"] * 100.0
        
        metrics = [ppl, entropy, syntax]
        offset = (idx - len(versions)/2 + 0.5) * width
        
        color = colors[idx % len(colors)]
        rects = ax2.bar(x + offset, metrics, width, label=f"{ver['name']} ({score['aether_score']:.0f} pts)", color=color)
        
        # Add labels
        for rect in rects:
            height = rect.get_height()
            ax2.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, fontweight='bold')
                        
    ax2.set_title("Benchmark Performance Matrix", fontsize=13, fontweight='bold', pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=10)
    ax2.set_ylabel("Metric Value / Score", fontsize=11)
    ax2.legend(frameon=True, facecolor="white", edgecolor="none")
    
    plt.tight_layout()
    
    # Save to model folder
    local_out = os.path.join(MODEL_DIR, "benchmark_comparison.png")
    plt.savefig(local_out, dpi=150)
    print(f"Saved local comparison chart to: {local_out}")
    
    # Save to artifacts folder
    artifact_out = os.path.join(ARTIFACTS_DIR, "benchmark_comparison.png")
    plt.savefig(artifact_out, dpi=150)
    print(f"Saved artifact comparison chart to: {artifact_out}")

def main():
    versions = collect_data()
    plot_comparison(versions)

if __name__ == "__main__":
    main()
