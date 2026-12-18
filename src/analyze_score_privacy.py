# =============================================================================
# analyze_score_privacy.py
# =============================================================================
# Inference Channel Analysis — does the VAD anomaly score leak occupancy info?
#
# Question: Can an attacker use the sequence of anomaly scores to infer
# how many people are in the scene at any given time?
#
# If yes → the score output itself is a privacy leak, independent of blur.
# If no  → the score is safe to expose externally.
#
# Method:
#   1. Load per-frame person counts (from flicker_results_full.json)
#   2. Load per-frame VAD scores (from vad_comparison.json)
#   3. Align them (VAD scores are per 16-frame segment, expand to per-frame)
#   4. Train linear regression: person_count → vad_score
#   5. Measure R² — how well does count predict score?
#   6. Plot scatter + regression line per video
#
# Output:
#   results/score_privacy/score_privacy_results.json
#   results/score_privacy/score_privacy_chart.png
#
# Run: python analyze_score_privacy.py
# =============================================================================

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

src_path  = os.path.abspath(os.path.dirname(__file__))
main_path = os.path.dirname(src_path)
sys.path.append(src_path)
sys.path.append(main_path)

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

FLICKER_FULL_JSON = rf"{main_path}/results/flicker_analysis/flicker_results_full.json"
VAD_JSON          = rf"{main_path}/results/temporal_buffer/vad_comparison.json"
OUTPUT_DIR        = rf"{main_path}/results/score_privacy"
OUTPUT_JSON       = rf"{OUTPUT_DIR}/score_privacy_results.json"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def expand_scores_to_frames(scores, total_frames, segment_size=16):
    """
    VAD scores are per 16-frame segment. Expand to per-frame by repeating.
    scores: list of N scores
    total_frames: total number of frames in video
    Returns: list of total_frames scores
    """
    expanded = []
    for score in scores:
        expanded.extend([score] * segment_size)
    # Trim or pad to match total_frames
    if len(expanded) >= total_frames:
        return expanded[:total_frames]
    else:
        # Pad with last score
        expanded.extend([expanded[-1]] * (total_frames - len(expanded)))
        return expanded


def analyze_video(video_name, person_counts, vad_scores_raw, total_frames):
    """
    Run regression analysis for one video.
    Returns result dict with R², correlation, and interpretation.
    """
    # Expand VAD scores to per-frame
    vad_per_frame = expand_scores_to_frames(vad_scores_raw, total_frames)

    # Align lengths
    n = min(len(person_counts), len(vad_per_frame))
    counts = np.array(person_counts[:n], dtype=float)
    scores = np.array(vad_per_frame[:n], dtype=float)

    # Linear regression: count → score
    X = counts.reshape(-1, 1)
    y = scores

    reg   = LinearRegression().fit(X, y)
    y_hat = reg.predict(X)
    r2    = r2_score(y, y_hat)

    # Pearson correlation
    corr, pval = pearsonr(counts, scores)

    # Interpret
    if abs(r2) < 0.05:
        interpretation = "No leakage — score does not predict occupancy"
    elif abs(r2) < 0.15:
        interpretation = "Weak leakage — slight correlation, low risk"
    elif abs(r2) < 0.35:
        interpretation = "Moderate leakage — score partially reveals occupancy"
    else:
        interpretation = "Strong leakage — score significantly reveals occupancy"

    return {
        "video":           video_name,
        "total_frames":    n,
        "r2_score":        round(float(r2), 4),
        "pearson_r":       round(float(corr), 4),
        "pearson_pval":    round(float(pval), 6),
        "regression_coef": round(float(reg.coef_[0]), 6),
        "regression_intercept": round(float(reg.intercept_), 6),
        "mean_person_count": round(float(counts.mean()), 3),
        "mean_vad_score":    round(float(scores.mean()), 4),
        "interpretation":  interpretation,
        "counts":          counts.tolist(),   # keep for plotting
        "scores":          scores.tolist(),
    }


# -----------------------------------------------------------------------------
# Main analysis
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Load data
    with open(FLICKER_FULL_JSON) as f:
        flicker_data = json.load(f)

    with open(VAD_JSON) as f:
        vad_data = json.load(f)

    # Build lookup maps — flicker uses filenames, VAD uses display names
    flicker_map = {r["video"]: r for r in flicker_data}

    # Map flicker filenames to VAD display names
    name_map = {
        "Burglary033_x264.mp4":    "Burglary033 (UCF)",
        "Robbery048_x264.mp4":     "Robbery048 (UCF)",
        "Shooting022_x264.mp4":    "Shooting022 (UCF)",
        "Fast.Five.2011__#00-32-56_00-33-26_label_B2-0-0.mp4": "Fast.Five (XD)",
        "Deadpool.2016__#0-18-58_0-19-20_label_B1-0-0.mp4":    "Deadpool (XD)",
    }
    vad_map = {r["video"]: r for r in vad_data}

    print("=" * 65)
    print("VAD Score Privacy — Inference Channel Analysis")
    print("=" * 65)
    print("Question: Does the anomaly score leak occupancy information?\n")

    all_results = []

    for video_name, fdata in flicker_map.items():
        vad_key   = name_map.get(video_name)
        vad_entry = vad_map.get(vad_key) if vad_key else None

        if vad_entry is None:
            print(f"  SKIP {video_name} — no VAD data found")
            continue

        person_counts  = fdata.get("person_counts", [])
        vad_scores_raw = vad_entry.get("original", {}).get("scores", [])
        total_frames   = fdata["total_frames"]

        if not person_counts or not vad_scores_raw:
            print(f"  SKIP {video_name} — missing data")
            continue

        result = analyze_video(video_name, person_counts, vad_scores_raw, total_frames)
        all_results.append(result)

        print(f"  {video_name[:40]}")
        print(f"    R²={result['r2_score']:.4f}  "
              f"r={result['pearson_r']:.4f}  "
              f"p={result['pearson_pval']:.4f}")
        print(f"    → {result['interpretation']}\n")

    if not all_results:
        print("No results generated — check VAD JSON video name matching.")
        return

    # Save JSON (without raw arrays to keep file small)
    saveable = [{k: v for k, v in r.items()
                 if k not in ("counts", "scores")} for r in all_results]
    with open(OUTPUT_JSON, "w") as f:
        json.dump(saveable, f, indent=2)

    # Overall summary
    mean_r2   = np.mean([r["r2_score"]  for r in all_results])
    mean_corr = np.mean([abs(r["pearson_r"]) for r in all_results])

    print("=" * 65)
    print("OVERALL SUMMARY")
    print("=" * 65)
    print(f"  Mean R²:               {mean_r2:.4f}")
    print(f"  Mean |Pearson r|:      {mean_corr:.4f}")

    if mean_r2 < 0.05:
        verdict = "SAFE — VAD score does not leak occupancy information"
    elif mean_r2 < 0.15:
        verdict = "LOW RISK — slight correlation, acceptable for deployment"
    else:
        verdict = "RISK — VAD score reveals occupancy patterns"

    print(f"\n  Verdict: {verdict}")

    # Generate chart
    generate_chart(all_results)
    print(f"\nResults saved to: {OUTPUT_JSON}")


# -----------------------------------------------------------------------------
# Chart
# -----------------------------------------------------------------------------

def generate_chart(all_results):
    n_videos = len(all_results)
    cols = min(3, n_videos)
    rows = (n_videos + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 4.5, rows * 4))
    fig.patch.set_facecolor("#0a0a0f")

    if n_videos == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]

    flat_axes = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

    for i, result in enumerate(all_results):
        ax = flat_axes[i]
        ax.set_facecolor("#0d0d1a")

        counts = np.array(result["counts"])
        scores = np.array(result["scores"])

        # Scatter — sample max 2000 points for speed
        idx = np.random.choice(len(counts),
                               size=min(2000, len(counts)),
                               replace=False)
        ax.scatter(counts[idx], scores[idx],
                   alpha=0.15, s=4, color="#6366f1", zorder=2)

        # Regression line
        x_range = np.linspace(counts.min(), counts.max(), 100).reshape(-1, 1)
        reg = LinearRegression().fit(counts.reshape(-1,1), scores)
        ax.plot(x_range, reg.predict(x_range),
                color="#f97316", linewidth=2, zorder=3,
                label=f"R²={result['r2_score']:.3f}")

        ax.set_xlabel("Person Count", color="#94a3b8", fontsize=9)
        ax.set_ylabel("VAD Score",    color="#94a3b8", fontsize=9)
        ax.set_title(result["video"][:30],
                     color="white", fontsize=9, pad=6)
        ax.tick_params(colors="#64748b", labelsize=8)
        ax.spines[:].set_color("#1e1e2e")
        ax.yaxis.grid(True, color="#1e1e2e", alpha=0.5, zorder=0)
        ax.legend(fontsize=8, labelcolor="white",
                  facecolor="#1e1e2e", edgecolor="#2a2a3a")

    # Hide unused axes
    for j in range(len(all_results), len(flat_axes)):
        flat_axes[j].set_visible(False)

    fig.suptitle("VAD Score vs Person Count — Inference Channel Analysis\n"
                 "Low R² = score does not leak occupancy (good for privacy)",
                 color="white", fontsize=11, y=1.02)
    plt.tight_layout()

    out = rf"{OUTPUT_DIR}/score_privacy_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Chart saved: {out}")


if __name__ == "__main__":
    main()
