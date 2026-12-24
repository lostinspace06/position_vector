# =============================================================================
# analyze_privacy_efficiency.py
# =============================================================================
# Computes "privacy efficiency" = exposed frames eliminated per ms of overhead.
# Combines flicker reduction AND overhead into one unified metric.
#
# Input:  results/tracker_comparison/tracker_results.json
# Output: results/paper_extras/privacy_efficiency_results.json
#         results/paper_extras/privacy_efficiency_chart.png
# =============================================================================

import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

main_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(main_path, "results", "paper_extras")
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

with open(os.path.join(main_path, "results", "tracker_comparison", "tracker_results.json")) as f:
    tracker_data = json.load(f)

print("=" * 65)
print("PRIVACY EFFICIENCY ANALYSIS")
print("Metric: exposed frames eliminated per ms of overhead added")
print("=" * 65)

# ── Aggregate across all videos ───────────────────────────────────────────────
methods = ["Original LA3D", "DeepSORT", "Our Buffer"]

totals = {m: {"exposed": 0, "total_ms": 0, "frames": 0} for m in methods}
per_video = []

for entry in tracker_data:
    video   = entry["video"]
    n_frames = entry["frames"]
    orig_ms  = entry["results"]["Original LA3D"]["mean_ms_frame"]

    row = {"video": video, "frames": n_frames}
    for m in methods:
        r = entry["results"][m]
        totals[m]["exposed"]   += r["exposed_frames"]
        totals[m]["total_ms"]  += r["mean_ms_frame"] * n_frames   # total ms across all frames
        totals[m]["frames"]    += n_frames
        row[m] = r
    per_video.append(row)

# Mean ms/frame across all videos (weighted by frame count)
for m in methods:
    totals[m]["mean_ms"] = totals[m]["total_ms"] / totals[m]["frames"]

orig_exposed = totals["Original LA3D"]["exposed"]
orig_ms      = totals["Original LA3D"]["mean_ms"]

results_out = []
print(f"\n{'Method':<22} {'Exposed':>8} {'Eliminated':>11} {'Overhead ms':>12} {'Frames/ms':>11} {'Efficiency Ratio':>17}")
print("-" * 75)

for m in methods:
    exposed    = totals[m]["exposed"]
    mean_ms    = totals[m]["mean_ms"]
    eliminated = orig_exposed - exposed
    overhead   = mean_ms - orig_ms

    if overhead <= 0:
        efficiency = float("inf")
        eff_str = "baseline"
    else:
        efficiency = eliminated / overhead

    results_out.append({
        "method":           m,
        "total_exposed":    int(exposed),
        "frames_eliminated": int(eliminated),
        "mean_ms_frame":    round(mean_ms, 3),
        "overhead_ms":      round(overhead, 3),
        "efficiency_frames_per_ms": round(efficiency, 2) if overhead > 0 else None,
    })

    eff_disp = f"{efficiency:.1f}" if overhead > 0 else "—"
    print(f"{m:<22} {exposed:>8} {eliminated:>11} {overhead:>+11.2f}ms {eff_disp:>11} {'frames/ms':>17}")

print("-" * 75)

# Key ratio
our_eff   = next(r["efficiency_frames_per_ms"] for r in results_out if r["method"] == "Our Buffer")
deep_eff  = next(r["efficiency_frames_per_ms"] for r in results_out if r["method"] == "DeepSORT")
ratio     = our_eff / deep_eff if deep_eff else float("inf")

print(f"\nOur Buffer efficiency : {our_eff:.1f} frames eliminated per ms")
print(f"DeepSORT efficiency   : {deep_eff:.1f} frames eliminated per ms")
print(f"Efficiency ratio      : {ratio:.1f}× more efficient than DeepSORT")

# ── Chart ─────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

labels   = ["Original\nLA3D", "DeepSORT", "Our\nBuffer"]
exposed  = [r["total_exposed"] for r in results_out]
overhead = [max(r["overhead_ms"], 0) for r in results_out]
colors   = ["#e74c3c", "#f39c12", "#2ecc71"]

# Left: exposed frames
bars1 = ax1.bar(labels, exposed, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
ax1.set_ylabel("Total Exposed Frames (all videos)", fontsize=11)
ax1.set_title("Biometric Exposure\n(lower = better)", fontsize=11)
ax1.grid(axis="y", alpha=0.3)
for bar, val in zip(bars1, exposed):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.3, str(val),
             ha="center", va="bottom", fontsize=12, fontweight="bold")

# Right: overhead
bars2 = ax2.bar(labels, overhead, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
ax2.set_ylabel("Mean Overhead per Frame (ms)", fontsize=11)
ax2.set_title("Processing Overhead\n(lower = better)", fontsize=11)
ax2.grid(axis="y", alpha=0.3)
for bar, val, r in zip(bars2, overhead, results_out):
    label = f"+{val:.1f}ms" if val > 0 else "baseline"
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.2, label,
             ha="center", va="bottom", fontsize=11, fontweight="bold")
    if val > 0:
        eff = r["efficiency_frames_per_ms"]
        ax2.text(bar.get_x() + bar.get_width()/2, val/2,
                 f"{eff:.1f}\nframes/ms",
                 ha="center", va="center", fontsize=9, color="white", fontweight="bold")

fig.suptitle(f"Privacy Efficiency: Our Buffer = {our_eff:.1f} frames/ms  vs  "
             f"DeepSORT = {deep_eff:.1f} frames/ms\n"
             f"({ratio:.0f}× more efficient at the same privacy task)",
             fontsize=11, fontweight="bold")
fig.tight_layout()

chart_path = os.path.join(OUTPUT_DIR, "privacy_efficiency_chart.png")
fig.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {chart_path}")

json_path = os.path.join(OUTPUT_DIR, "privacy_efficiency_results.json")
with open(json_path, "w") as f:
    json.dump({"methods": results_out, "efficiency_ratio": round(ratio, 1)}, f, indent=2)
print(f"Saved: {json_path}")
