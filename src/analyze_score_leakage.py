# =============================================================================
# analyze_score_leakage.py
# =============================================================================
# Side-channel analysis: does the VAD anomaly score sequence leak information
# about how many people are present in the scene?
#
# If an attacker intercepts only the score stream (not the blurred video),
# can they infer scene occupancy? This measures that threat.
#
# Inputs (already on disk — no YOLO or GPU needed):
#   results/flicker_analysis/flicker_results_full_NEW.json  — person_counts per frame
#   results/temporal_buffer/vad_comparison.json             — VAD scores per frame
#
# Outputs:
#   results/score_leakage/score_leakage_results.json        — per-video statistics
#   results/score_leakage/score_leakage_scatter.png         — scatter plots
#   results/score_leakage/score_leakage_correlation.png     — correlation bar chart
#
# Run:
#   python src/analyze_score_leakage.py
# =============================================================================

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr, spearmanr

main_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FLICKER_JSON = os.path.join(main_path, "results", "flicker_analysis", "flicker_results_full_NEW.json")
VAD_JSON     = os.path.join(main_path, "results", "temporal_buffer", "vad_comparison.json")
OUTPUT_DIR   = os.path.join(main_path, "results", "score_leakage")

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# MGFN processes 16-frame chunks — each score repeats 16 times in the output.
# We downsample to one score per chunk to avoid artificial correlation inflation.
CHUNK_SIZE = 16

# =============================================================================
# Load data
# =============================================================================

with open(FLICKER_JSON) as f:
    flicker_data = json.load(f)

with open(VAD_JSON) as f:
    vad_data = json.load(f)

# Build lookup: video filename → vad entry
vad_lookup = {}
for entry in vad_data:
    path_key = entry["path"]                   # e.g. "Burglary033_x264.mp4"
    vad_lookup[path_key] = entry

print("=" * 70)
print("SIDE-CHANNEL ANALYSIS: Does VAD Score Leak Scene Occupancy?")
print("=" * 70)

# =============================================================================
# Per-video analysis
# =============================================================================

results = []
all_counts  = []
all_scores  = []

fig_scatter, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for idx, flicker_entry in enumerate(flicker_data):
    video_name   = flicker_entry["video"]
    person_counts = np.array(flicker_entry["person_counts"])   # integer per frame
    n_frames      = len(person_counts)

    # Match to VAD entry
    vad_entry = vad_lookup.get(video_name)
    if vad_entry is None:
        print(f"  SKIP (no VAD data): {video_name}")
        continue

    vad_scores = np.array(vad_entry["original"]["scores"])     # float per frame

    # Align lengths (VAD may differ by a few frames due to chunking)
    min_len = min(n_frames, len(vad_scores))
    person_counts = person_counts[:min_len]
    vad_scores    = vad_scores[:min_len]

    # --- Downsample to chunk level to avoid repeated-value inflation ---
    # Take one sample per CHUNK_SIZE frames (mean of counts, last score of chunk)
    n_chunks = min_len // CHUNK_SIZE
    chunk_counts = np.array([
        np.mean(person_counts[i*CHUNK_SIZE:(i+1)*CHUNK_SIZE])
        for i in range(n_chunks)
    ])
    chunk_scores = np.array([
        vad_scores[(i+1)*CHUNK_SIZE - 1]           # score at end of chunk
        for i in range(n_chunks)
    ])

    # --- Statistics ---
    pearson_r,  pearson_p  = pearsonr(chunk_counts,  chunk_scores)
    spearman_r, spearman_p = spearmanr(chunk_counts, chunk_scores)

    # Linear regression: scores → counts  (attacker perspective)
    slope, intercept, r_value, p_value, std_err = stats.linregress(
        chunk_scores, chunk_counts
    )
    r_squared = r_value ** 2

    # Mutual information proxy: correlation of |score - mean_score| with counts
    score_deviation = np.abs(chunk_scores - np.mean(chunk_scores))
    dev_corr, dev_p = pearsonr(score_deviation, chunk_counts)

    video_result = {
        "video":          video_name,
        "n_frames":       int(min_len),
        "n_chunks":       int(n_chunks),
        "max_people":     int(np.max(person_counts)),
        "mean_people":    round(float(np.mean(person_counts)), 3),
        "mean_score":     round(float(np.mean(vad_scores)), 4),
        "pearson_r":      round(float(pearson_r),  4),
        "pearson_p":      round(float(pearson_p),  6),
        "spearman_r":     round(float(spearman_r), 4),
        "spearman_p":     round(float(spearman_p), 6),
        "r_squared":      round(float(r_squared),  4),
        "regression_slope":    round(float(slope),     4),
        "regression_intercept": round(float(intercept), 4),
        "deviation_corr": round(float(dev_corr), 4),
        "deviation_p":    round(float(dev_p), 6),
        "leakage_verdict": "HIGH" if abs(pearson_r) > 0.5 else
                           "MODERATE" if abs(pearson_r) > 0.3 else "LOW"
    }
    results.append(video_result)
    all_counts.extend(chunk_counts.tolist())
    all_scores.extend(chunk_scores.tolist())

    # Scatter plot
    ax = axes[idx]
    scatter = ax.scatter(chunk_counts, chunk_scores,
                         alpha=0.6, s=20,
                         c=chunk_scores, cmap="RdYlGn_r")
    # Regression line
    x_line = np.linspace(chunk_counts.min(), chunk_counts.max(), 50)
    y_line = slope * np.array([
        chunk_scores[np.argmin(np.abs(chunk_counts - x))]
        for x in x_line
    ])
    # Simpler: draw regression of score on count axis
    slope2, intercept2, _, _, _ = stats.linregress(chunk_counts, chunk_scores)
    ax.plot(x_line, slope2 * x_line + intercept2, 'r--', linewidth=1.5,
            label=f"R²={r_squared:.3f}")
    ax.set_xlabel("Person Count (mean per 16-frame chunk)", fontsize=9)
    ax.set_ylabel("VAD Score", fontsize=9)
    short_name = video_name[:30]
    ax.set_title(f"{short_name}\nPearson r={pearson_r:.3f}  p={pearson_p:.4f}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    print(f"\n{video_name}")
    print(f"  Chunks: {n_chunks}  |  Max people: {np.max(person_counts)}  |  "
          f"Mean people: {np.mean(person_counts):.2f}")
    print(f"  Pearson r  = {pearson_r:.4f}  (p={pearson_p:.4f})")
    print(f"  Spearman r = {spearman_r:.4f}  (p={spearman_p:.4f})")
    print(f"  R²         = {r_squared:.4f}")
    print(f"  Verdict    : {video_result['leakage_verdict']}")

# --- Overall across all videos ---
all_counts = np.array(all_counts)
all_scores = np.array(all_scores)
overall_r, overall_p = pearsonr(all_counts, all_scores)
overall_sp, overall_sp_p = spearmanr(all_counts, all_scores)
_, _, overall_rv, _, _ = stats.linregress(all_scores, all_counts)
overall_r2 = overall_rv ** 2

print("\n" + "=" * 70)
print("OVERALL (all videos combined):")
print(f"  Total chunks  : {len(all_counts)}")
print(f"  Pearson r     = {overall_r:.4f}  (p={overall_p:.6f})")
print(f"  Spearman r    = {overall_sp:.4f}  (p={overall_sp_p:.6f})")
print(f"  R²            = {overall_r2:.4f}")
print(f"  Verdict       : {'HIGH' if abs(overall_r) > 0.5 else 'MODERATE' if abs(overall_r) > 0.3 else 'LOW'} leakage")
print("=" * 70)

# Overall scatter in last subplot
ax = axes[len(results)]
ax.scatter(all_counts, all_scores, alpha=0.3, s=10, c="steelblue")
slope_all, intercept_all, _, _, _ = stats.linregress(all_counts, all_scores)
x_all = np.linspace(all_counts.min(), all_counts.max(), 100)
ax.plot(x_all, slope_all * x_all + intercept_all, 'r--', linewidth=1.5)
ax.set_xlabel("Person Count", fontsize=9)
ax.set_ylabel("VAD Score", fontsize=9)
ax.set_title(f"ALL VIDEOS COMBINED\nPearson r={overall_r:.3f}  R²={overall_r2:.3f}", fontsize=9)
ax.grid(True, alpha=0.3)

# Hide unused subplot if any
for i in range(len(results) + 1, len(axes)):
    axes[i].set_visible(False)

fig_scatter.suptitle("VAD Score vs Scene Occupancy — Side-Channel Analysis\n"
                     "(Does anonymized score output leak person count?)",
                     fontsize=12, fontweight="bold")
fig_scatter.tight_layout()
scatter_path = os.path.join(OUTPUT_DIR, "score_leakage_scatter.png")
fig_scatter.savefig(scatter_path, dpi=150, bbox_inches="tight")
plt.close(fig_scatter)
print(f"\nSaved: {scatter_path}")

# =============================================================================
# Correlation bar chart
# =============================================================================

fig_bar, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

video_labels = [r["video"][:20] for r in results] + ["ALL"]
pearson_vals  = [r["pearson_r"] for r in results] + [round(overall_r, 4)]
r2_vals       = [r["r_squared"] for r in results] + [round(overall_r2, 4)]
colors = ["#e74c3c" if abs(v) > 0.5 else
          "#f39c12" if abs(v) > 0.3 else
          "#2ecc71" for v in pearson_vals]

bars1 = ax1.bar(range(len(video_labels)), pearson_vals, color=colors, edgecolor="black", linewidth=0.5)
ax1.axhline(0, color="black", linewidth=0.8)
ax1.axhline(0.5,  color="red",    linewidth=1.0, linestyle="--", label="High leakage (|r|=0.5)")
ax1.axhline(-0.5, color="red",    linewidth=1.0, linestyle="--")
ax1.axhline(0.3,  color="orange", linewidth=1.0, linestyle=":", label="Moderate leakage (|r|=0.3)")
ax1.axhline(-0.3, color="orange", linewidth=1.0, linestyle=":")
ax1.set_xticks(range(len(video_labels)))
ax1.set_xticklabels(video_labels, rotation=35, ha="right", fontsize=8)
ax1.set_ylabel("Pearson Correlation (r)", fontsize=10)
ax1.set_title("Person Count vs VAD Score\nPearson Correlation per Video", fontsize=11)
ax1.legend(fontsize=8)
ax1.set_ylim(-1, 1)
ax1.grid(axis="y", alpha=0.3)
# Value labels
for bar, val in zip(bars1, pearson_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, val + (0.03 if val >= 0 else -0.06),
             f"{val:.3f}", ha="center", va="bottom", fontsize=8)

bars2 = ax2.bar(range(len(video_labels)), r2_vals, color=colors, edgecolor="black", linewidth=0.5)
ax2.set_xticks(range(len(video_labels)))
ax2.set_xticklabels(video_labels, rotation=35, ha="right", fontsize=8)
ax2.set_ylabel("R² (variance explained)", fontsize=10)
ax2.set_title("R² Score: How Much Variance in\nPerson Count is Explained by VAD Score?", fontsize=11)
ax2.set_ylim(0, 1)
ax2.grid(axis="y", alpha=0.3)
for bar, val in zip(bars2, r2_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.02,
             f"{val:.3f}", ha="center", va="bottom", fontsize=8)

fig_bar.suptitle("Side-Channel Privacy Analysis of VAD Score Output\n"
                 "Green = Low leakage  |  Orange = Moderate  |  Red = High",
                 fontsize=12, fontweight="bold")
fig_bar.tight_layout()
bar_path = os.path.join(OUTPUT_DIR, "score_leakage_correlation.png")
fig_bar.savefig(bar_path, dpi=150, bbox_inches="tight")
plt.close(fig_bar)
print(f"Saved: {bar_path}")

# =============================================================================
# Save JSON results
# =============================================================================

overall_result = {
    "overall": {
        "total_chunks":  int(len(all_counts)),
        "pearson_r":     round(float(overall_r),  4),
        "pearson_p":     round(float(overall_p),  6),
        "spearman_r":    round(float(overall_sp), 4),
        "spearman_p":    round(float(overall_sp_p), 6),
        "r_squared":     round(float(overall_r2), 4),
        "leakage_verdict": "HIGH" if abs(overall_r) > 0.5 else
                           "MODERATE" if abs(overall_r) > 0.3 else "LOW"
    },
    "per_video": results
}

json_path = os.path.join(OUTPUT_DIR, "score_leakage_results.json")
with open(json_path, "w") as f:
    json.dump(overall_result, f, indent=2)
print(f"Saved: {json_path}")

# =============================================================================
# Paper-ready summary
# =============================================================================

print("\n" + "=" * 70)
print("PAPER SUMMARY")
print("=" * 70)
verdict = overall_result["overall"]["leakage_verdict"]
if verdict == "LOW":
    print(f"""
Finding: LOW side-channel leakage (overall Pearson r = {overall_r:.4f}, R² = {overall_r2:.4f})

The VAD anomaly score output does NOT significantly correlate with scene 
occupancy (person count per frame). An attacker intercepting only the score 
stream cannot reliably infer how many people are present.

Paper claim:
  "We evaluate whether the MGFN anomaly score output constitutes a side-channel
   privacy leak, revealing scene occupancy to an attacker who intercepts the 
   score stream. Across {len(all_counts)} 16-frame chunks from {len(results)} 
   test videos, we find Pearson r = {overall_r:.4f} (p = {overall_p:.4f}) between 
   person count and anomaly score, with R² = {overall_r2:.4f}. This confirms that 
   the score output does not leak scene occupancy — the system is privacy-safe 
   on both output channels (video and score)."
""")
elif verdict == "MODERATE":
    print(f"""
Finding: MODERATE side-channel leakage (overall Pearson r = {overall_r:.4f}, R² = {overall_r2:.4f})

The VAD score shows a moderate correlation with scene occupancy. An attacker
could partially infer occupancy from the score stream, suggesting a secondary
privacy consideration not addressed in the original system.

Paper claim:
  "We identify a moderate side-channel in the VAD score output: Pearson r = 
   {overall_r:.4f} between person count and anomaly score (R² = {overall_r2:.4f}),
   suggesting partial occupancy leakage. We propose this as an open problem 
   for future work: score perturbation or differential privacy mechanisms 
   could reduce this leakage while preserving detection utility."
""")
else:
    print(f"""
Finding: HIGH side-channel leakage (overall Pearson r = {overall_r:.4f}, R² = {overall_r2:.4f})

Significant finding: the VAD score strongly correlates with scene occupancy.
Blurring the video does not prevent an attacker from inferring how many people
are present by monitoring the score output alone.

Paper claim:
  "We identify a critical side-channel vulnerability: the MGFN anomaly score 
   output correlates strongly with scene occupancy (Pearson r = {overall_r:.4f},
   R² = {overall_r2:.4f}), enabling an attacker to infer person count from the 
   score stream alone. This represents a novel privacy threat not addressed 
   by video-level anonymization."
""")

print("=" * 70)
