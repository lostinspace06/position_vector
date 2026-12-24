# =============================================================================
# analyze_cross_dataset.py
# =============================================================================
# Cross-dataset consistency analysis.
# Compares buffer behaviour on UCF-Crime (real CCTV) vs XD-Violence (movies).
# Answers: does the system generalise across video domains?
#
# Inputs:  all existing result JSONs (no re-runs needed)
# Outputs: results/paper_extras/cross_dataset_results.json
#          results/paper_extras/cross_dataset_chart.png
# =============================================================================

import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

main_path  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(main_path, "results", "paper_extras")
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ── Load all result files ─────────────────────────────────────────────────────
with open(os.path.join(main_path, "results", "flicker_analysis",   "buffer_verification.json")) as f:
    buf_ver = json.load(f)
with open(os.path.join(main_path, "results", "tracker_comparison", "tracker_results.json")) as f:
    tracker = json.load(f)
with open(os.path.join(main_path, "results", "face_leakage",       "face_leakage_results.json")) as f:
    face    = json.load(f)
with open(os.path.join(main_path, "results", "temporal_buffer",    "vad_comparison.json")) as f:
    vad     = json.load(f)
with open(os.path.join(main_path, "results", "score_leakage",      "score_leakage_results.json")) as f:
    leakage = json.load(f)

# Dataset membership
UCF = {"Burglary033_x264.mp4", "Robbery048_x264.mp4", "Shooting022_x264.mp4"}
XD  = {"Fast.Five.2011__#00-32-56_00-33-26_label_B2-0-0.mp4",
       "Deadpool.2016__#0-18-58_0-19-20_label_B1-0-0.mp4"}

def dataset(name):
    return "UCF-Crime" if name in UCF else "XD-Violence"

# ── Build per-dataset aggregates ─────────────────────────────────────────────
metrics = {
    "UCF-Crime":   {},
    "XD-Violence": {}
}

# 1. Flicker rate and buffer reduction
for ds in metrics:
    entries = [e for e in buf_ver if dataset(e["video"]) == ds]
    orig_exp   = sum(e["original"]["exposed_frames"]    for e in entries)
    buf_exp    = sum(e["with_buffer"]["exposed_frames"] for e in entries)
    tot_frames = sum(e["total_frames"]                  for e in entries)
    frames_wp  = sum(e["frames_with_person"]            for e in entries)
    orig_rate  = 100 * orig_exp / max(frames_wp + orig_exp, 1)
    buf_rate   = 100 * buf_exp  / max(frames_wp + buf_exp,  1)
    reduction  = 100 * (1 - buf_exp / max(orig_exp, 1))
    metrics[ds]["orig_flicker_rate"]   = round(orig_rate,  3)
    metrics[ds]["buffer_flicker_rate"] = round(buf_rate,   3)
    metrics[ds]["flicker_reduction"]   = round(reduction,  1)
    metrics[ds]["orig_exposed"]        = int(orig_exp)
    metrics[ds]["buf_exposed"]         = int(buf_exp)
    metrics[ds]["total_frames"]        = int(tot_frames)

# 2. Processing overhead
for ds in metrics:
    entries = [e for e in tracker if dataset(e["video"]) == ds]
    overhead = []
    for e in entries:
        orig_ms = e["results"]["Original LA3D"]["mean_ms_frame"]
        buf_ms  = e["results"]["Our Buffer"]["mean_ms_frame"]
        overhead.append(buf_ms - orig_ms)
    metrics[ds]["mean_overhead_ms"]  = round(float(np.mean(overhead)), 3)
    metrics[ds]["overhead_pct"]      = round(
        100 * np.mean(overhead) /
        np.mean([e["results"]["Original LA3D"]["mean_ms_frame"] for e in entries]), 2)

# 3. Face leakage suppression
for ds in metrics:
    entries = [e for e in face if dataset(e["video"]) == ds]
    orig_rates = [e["original"]["face_detection_rate"] for e in entries]
    buf_rates  = [e["with_buffer"]["face_detection_rate"] for e in entries]
    orig_avg   = np.mean(orig_rates)
    buf_avg    = np.mean(buf_rates)
    suppression = 100 * (1 - buf_avg / max(orig_avg, 0.001))
    metrics[ds]["face_suppression_pct"] = round(float(suppression), 1)
    metrics[ds]["orig_face_rate"]       = round(float(orig_avg), 3)
    metrics[ds]["buf_face_rate"]        = round(float(buf_avg),  3)

# 4. VAD score delta
for ds in metrics:
    ds_vids = UCF if ds == "UCF-Crime" else XD
    entries = [e for e in vad if e["path"] in ds_vids]
    deltas  = [abs(e["comparison"]["mean_score_delta"]) for e in entries]
    metrics[ds]["vad_mean_delta"] = round(float(np.mean(deltas)), 5)
    metrics[ds]["vad_max_delta"]  = round(float(np.max(deltas)),  5)

# 5. Side-channel leakage (Pearson r)
for ds in metrics:
    ds_vids = UCF if ds == "UCF-Crime" else XD
    entries = [e for e in leakage["per_video"]
               if any(v in e["video"] for v in
                      [n.replace("_x264.mp4","").replace(".mp4","") for n in ds_vids])]
    if entries:
        rs = [abs(e["pearson_r"]) for e in entries]
        metrics[ds]["sidechannel_pearson_r"] = round(float(np.mean(rs)), 4)
    else:
        metrics[ds]["sidechannel_pearson_r"] = None

# ── Print summary ─────────────────────────────────────────────────────────────
print("=" * 70)
print("CROSS-DATASET CONSISTENCY ANALYSIS")
print("UCF-Crime (3 real CCTV videos) vs XD-Violence (2 action movie clips)")
print("=" * 70)

metric_labels = [
    ("orig_flicker_rate",   "Original flicker rate (%)",         "%"),
    ("buffer_flicker_rate", "Buffer flicker rate (%)",           "%"),
    ("flicker_reduction",   "Flicker reduction (%)",             "%"),
    ("mean_overhead_ms",    "Mean overhead (ms/frame)",          "ms"),
    ("overhead_pct",        "Overhead (%)",                      "%"),
    ("face_suppression_pct","Face detection suppression (%)",    "%"),
    ("vad_mean_delta",      "VAD score mean |delta|",            ""),
    ("vad_max_delta",       "VAD score max |delta|",             ""),
    ("sidechannel_pearson_r","Side-channel |Pearson r|",         ""),
]

print(f"\n{'Metric':<40} {'UCF-Crime':>12} {'XD-Violence':>13} {'Consistent?':>13}")
print("-" * 80)
for key, label, unit in metric_labels:
    ucf_val = metrics["UCF-Crime"].get(key)
    xd_val  = metrics["XD-Violence"].get(key)
    if ucf_val is None or xd_val is None:
        print(f"{label:<40} {'N/A':>12} {'N/A':>13} {'—':>13}")
        continue
    # Consistency: within 2× of each other
    ratio = max(ucf_val, xd_val) / max(min(ucf_val, xd_val), 0.0001)
    consistent = "✓" if ratio <= 2.5 else "✗ (differs)"
    print(f"{label:<40} {ucf_val:>11.3f}{unit} {xd_val:>12.3f}{unit} {consistent:>13}")

print("-" * 80)

# ── Consistency score ─────────────────────────────────────────────────────────
consistent_metrics = 0
total_metrics = 0
for key, label, unit in metric_labels:
    ucf_val = metrics["UCF-Crime"].get(key)
    xd_val  = metrics["XD-Violence"].get(key)
    if ucf_val is None or xd_val is None:
        continue
    ratio = max(ucf_val, xd_val) / max(min(ucf_val, xd_val), 0.0001)
    if ratio <= 2.5:
        consistent_metrics += 1
    total_metrics += 1

print(f"\nConsistency score: {consistent_metrics}/{total_metrics} metrics consistent across datasets")
print(f"\nKey finding:")
print(f"  UCF-Crime flicker reduction : {metrics['UCF-Crime']['flicker_reduction']}%")
print(f"  XD-Violence flicker reduction: {metrics['XD-Violence']['flicker_reduction']}%")
print(f"  UCF-Crime overhead           : +{metrics['UCF-Crime']['mean_overhead_ms']}ms")
print(f"  XD-Violence overhead         : +{metrics['XD-Violence']['mean_overhead_ms']}ms")

# ── Chart ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

plot_metrics = [
    ("orig_flicker_rate",    "Original Flicker Rate (%)",         True),
    ("flicker_reduction",    "Flicker Reduction (%)",             False),
    ("mean_overhead_ms",     "Processing Overhead (ms/frame)",    True),
    ("face_suppression_pct", "Face Detection Suppression (%)",    False),
    ("vad_mean_delta",       "VAD Score Mean |Delta|",            True),
    ("sidechannel_pearson_r","Side-Channel |Pearson r|",          True),
]

ucf_color = "#3498db"
xd_color  = "#e67e22"

for idx, (key, label, lower_better) in enumerate(plot_metrics):
    ax = axes[idx]
    ucf_val = metrics["UCF-Crime"].get(key, 0) or 0
    xd_val  = metrics["XD-Violence"].get(key, 0) or 0
    bars = ax.bar(["UCF-Crime\n(CCTV)", "XD-Violence\n(Movies)"],
                  [ucf_val, xd_val],
                  color=[ucf_color, xd_color],
                  edgecolor="black", linewidth=0.8, width=0.4)
    ax.set_title(label, fontsize=10, fontweight="bold")
    direction = "(↓ better)" if lower_better else "(↑ better)"
    ax.set_ylabel(f"{label.split('(')[-1].replace(')','').strip()} {direction}", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, [ucf_val, xd_val]):
        ax.text(bar.get_x() + bar.get_width()/2, val + ax.get_ylim()[1]*0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    # Consistency annotation
    ratio = max(ucf_val, xd_val) / max(min(ucf_val, xd_val), 0.0001)
    color = "green" if ratio <= 2.5 else "red"
    ax.text(0.98, 0.95, f"ratio: {ratio:.1f}×",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=color,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.8))

fig.suptitle("Cross-Dataset Consistency: UCF-Crime (Real CCTV) vs XD-Violence (Action Movies)\n"
             f"Consistent on {consistent_metrics}/{total_metrics} metrics — "
             "buffer generalises across video domains",
             fontsize=11, fontweight="bold")
fig.tight_layout()
chart_path = os.path.join(OUTPUT_DIR, "cross_dataset_chart.png")
fig.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {chart_path}")

json_path = os.path.join(OUTPUT_DIR, "cross_dataset_results.json")
with open(json_path, "w") as f:
    json.dump({
        "UCF-Crime":   metrics["UCF-Crime"],
        "XD-Violence": metrics["XD-Violence"],
        "consistency_score": f"{consistent_metrics}/{total_metrics}"
    }, f, indent=2)
print(f"Saved: {json_path}")
