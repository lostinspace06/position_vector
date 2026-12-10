# =============================================================================
# measure_face_leakage.py
# =============================================================================
# Measures face detection rate on anonymized output frames.
#
# Stronger privacy metric than flicker count:
#   - Flicker count: "was this frame technically unblurred?"
#   - Face leakage:  "can a face detector actually find a face in the output?"
#
# Runs OpenCV Haar cascade face detector on:
#   1. Original frames (baseline — how many faces before anonymization)
#   2. Anonymized without buffer (how many faces leak through flicker)
#   3. Anonymized with buffer    (how many faces remain after our fix)
#
# Output:
#   results/face_leakage/face_leakage_results.json
#   results/face_leakage/face_leakage_chart.png
#
# Run: python measure_face_leakage.py
# Expected time: ~20 minutes
# =============================================================================

import os
import sys
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

src_path  = os.path.abspath(os.path.dirname(__file__))
main_path = os.path.dirname(src_path)
sys.path.append(src_path)
sys.path.append(main_path)

import utilities as util
from anony_interface import ANInference
from config import config as cfg

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

VIDEOS = [
    rf"{main_path}/data/UCF_Crime/Burglary033_x264.mp4",
    rf"{main_path}/data/UCF_Crime/Robbery048_x264.mp4",
    rf"{main_path}/data/UCF_Crime/Shooting022_x264.mp4",
    rf"{main_path}/data/XD_Violence/Fast.Five.2011__#00-32-56_00-33-26_label_B2-0-0.mp4",
    rf"{main_path}/data/XD_Violence/Deadpool.2016__#0-18-58_0-19-20_label_B1-0-0.mp4",
]

INPUT_SIZE  = (320, 240)
OUTPUT_DIR  = rf"{main_path}/results/face_leakage"
OUTPUT_JSON = rf"{OUTPUT_DIR}/face_leakage_results.json"

DETECTOR_KWARGS = {
    "classes":       [cfg.object_detection_classid_mapper_dict["person"]],
    "detection_thr": 0.15,
    "imgsz":         list(INPUT_SIZE),
    "device":        "cuda"
}
ANONY_KWARGS = {
    "alpha_mask_scale": 1.0,
    "alpha_dim_scale":  0.5,
    "color_format":     "bgr"
}

# -----------------------------------------------------------------------------
# Face detector — OpenCV Haar cascade
# -----------------------------------------------------------------------------

def load_face_detector():
    """Load OpenCV Haar cascade face detector."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
    return detector


def count_faces_in_frame(frame_bgr, face_detector):
    """
    Count number of faces detected in a single BGR frame.
    Returns integer count.
    """
    gray   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces  = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(20, 20),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return len(faces) if len(faces) > 0 else 0


# -----------------------------------------------------------------------------
# Process one video
# -----------------------------------------------------------------------------

def process_video(video_path, face_detector):
    name = Path(video_path).name
    print(f"\n{'='*60}")
    print(f"Video: {name}")
    print(f"{'='*60}")

    # Load frames
    frames, meta = util.videofile_loader(
        video_path, start_sec=0, clip_duration=None,
        fps=None, target_resolution=INPUT_SIZE[::-1]
    )
    print(f"Loaded {len(frames)} frames\n")

    # ── Pass 1: Count faces in original unblurred frames ─────────────────
    print("  Pass 1: Original frames (no anonymization)...")
    orig_face_frames = 0
    orig_face_total  = 0
    for frame in tqdm(frames, desc="  Original  ", unit="frame", ncols=65):
        n = count_faces_in_frame(frame, face_detector)
        if n > 0:
            orig_face_frames += 1
            orig_face_total  += n

    # ── Pass 2: Anonymize WITHOUT buffer, count remaining faces ───────────
    print("\n  Pass 2: Anonymized WITHOUT buffer...")
    an_off = ANInference(
        "adaptive_blur",
        kwargs_detector_method=DETECTOR_KWARGS,
        kwargs_anony_method=ANONY_KWARGS,
        use_temporal_buffer=False
    )
    _, frames_off = an_off.inference(frames)

    off_face_frames = 0
    off_face_total  = 0
    for frame in tqdm(frames_off, desc="  No buffer", unit="frame", ncols=65):
        n = count_faces_in_frame(frame, face_detector)
        if n > 0:
            off_face_frames += 1
            off_face_total  += n

    # ── Pass 3: Anonymize WITH buffer, count remaining faces ──────────────
    print("\n  Pass 3: Anonymized WITH buffer...")
    an_on = ANInference(
        "adaptive_blur",
        kwargs_detector_method=DETECTOR_KWARGS,
        kwargs_anony_method=ANONY_KWARGS,
        use_temporal_buffer=True
    )
    _, frames_on = an_on.inference(frames)

    on_face_frames = 0
    on_face_total  = 0
    for frame in tqdm(frames_on, desc="  With buf ", unit="frame", ncols=65):
        n = count_faces_in_frame(frame, face_detector)
        if n > 0:
            on_face_frames += 1
            on_face_total  += n

    # ── Compute rates ─────────────────────────────────────────────────────
    total = len(frames)

    orig_rate = round(100.0 * orig_face_frames / max(total, 1), 3)
    off_rate  = round(100.0 * off_face_frames  / max(total, 1), 3)
    on_rate   = round(100.0 * on_face_frames   / max(total, 1), 3)

    # Suppression = how much anonymization reduced face detection vs original
    off_suppression = round(100.0 * (orig_face_frames - off_face_frames) /
                            max(orig_face_frames, 1), 1)
    on_suppression  = round(100.0 * (orig_face_frames - on_face_frames) /
                            max(orig_face_frames, 1), 1)

    result = {
        "video":        name,
        "total_frames": total,
        "original": {
            "face_detected_frames": orig_face_frames,
            "face_detection_rate":  orig_rate,
            "total_face_count":     orig_face_total,
        },
        "without_buffer": {
            "face_detected_frames": off_face_frames,
            "face_detection_rate":  off_rate,
            "total_face_count":     off_face_total,
            "suppression_pct":      off_suppression,
        },
        "with_buffer": {
            "face_detected_frames": on_face_frames,
            "face_detection_rate":  on_rate,
            "total_face_count":     on_face_total,
            "suppression_pct":      on_suppression,
        },
    }

    print(f"\n  {'Metric':<30} {'Original':>10} {'No Buffer':>11} {'With Buffer':>12}")
    print(f"  {'-'*65}")
    print(f"  {'Frames with face detected':<30} {orig_face_frames:>10} "
          f"{off_face_frames:>11} {on_face_frames:>12}")
    print(f"  {'Face detection rate':<30} {orig_rate:>9.2f}% "
          f"{off_rate:>10.2f}% {on_rate:>11.2f}%")
    print(f"  {'Face suppression':<30} {'—':>10} "
          f"{off_suppression:>10.1f}% {on_suppression:>11.1f}%")

    return result


# -----------------------------------------------------------------------------
# Final table + chart
# -----------------------------------------------------------------------------

def print_final_table(all_results):
    print(f"\n{'='*80}")
    print("FACE LEAKAGE — FINAL TABLE")
    print(f"{'='*80}")
    print(f"  {'Video':<38} {'Orig%':>7} {'NoBuf%':>8} {'Buf%':>7} {'Suppression':>12}")
    print("-" * 80)

    total_orig = 0
    total_off  = 0
    total_on   = 0
    total_frm  = 0

    for r in all_results:
        name    = r["video"][:36]
        orig_r  = r["original"]["face_detection_rate"]
        off_r   = r["without_buffer"]["face_detection_rate"]
        on_r    = r["with_buffer"]["face_detection_rate"]
        supp    = r["with_buffer"]["suppression_pct"]
        print(f"  {name:<38} {orig_r:>6.2f}% {off_r:>7.2f}% "
              f"{on_r:>6.2f}% {supp:>11.1f}%")
        total_orig += r["original"]["face_detected_frames"]
        total_off  += r["without_buffer"]["face_detected_frames"]
        total_on   += r["with_buffer"]["face_detected_frames"]
        total_frm  += r["total_frames"]

    print("-" * 80)
    orig_rate = round(100.0 * total_orig / max(total_frm, 1), 2)
    off_rate  = round(100.0 * total_off  / max(total_frm, 1), 2)
    on_rate   = round(100.0 * total_on   / max(total_frm, 1), 2)
    supp      = round(100.0 * (total_orig - total_on) / max(total_orig, 1), 1)
    print(f"  {'TOTAL':<38} {orig_rate:>6.2f}% {off_rate:>7.2f}% "
          f"{on_rate:>6.2f}% {supp:>11.1f}%")
    print(f"{'='*80}")
    print(f"\nBuffer reduces face detection rate from {off_rate}% to {on_rate}%")
    print(f"Overall face suppression with buffer: {supp}%")


def generate_chart(all_results):
    names     = [r["video"][:20] + "..." for r in all_results]
    orig_vals = [r["original"]["face_detection_rate"]       for r in all_results]
    off_vals  = [r["without_buffer"]["face_detection_rate"] for r in all_results]
    on_vals   = [r["with_buffer"]["face_detection_rate"]    for r in all_results]

    x     = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    ax.bar(x - width, orig_vals, width, label="Original (no anon)",
           color="#ef4444", alpha=0.9, zorder=3)
    ax.bar(x,          off_vals, width, label="Anonymized (no buffer)",
           color="#f97316", alpha=0.9, zorder=3)
    ax.bar(x + width,  on_vals,  width, label="Anonymized (with buffer)",
           color="#22c55e", alpha=0.9, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, color="white")
    ax.set_ylabel("Face Detection Rate (%)", color="#94a3b8", fontsize=11)
    ax.set_title("Face Detection Rate on Anonymized Output\n"
                 "(lower = better privacy — fewer faces identifiable)",
                 color="white", fontsize=11, pad=12)
    ax.legend(fontsize=9, labelcolor="white",
              facecolor="#1e1e2e", edgecolor="#2a2a3a")
    ax.tick_params(colors="#94a3b8")
    ax.spines[:].set_color("#1e1e2e")
    ax.yaxis.grid(True, color="#1e1e2e", zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = rf"{OUTPUT_DIR}/face_leakage_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nChart saved: {out}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("LA3D — Face Detection Leakage Measurement")
    print("=" * 60)

    print("\nLoading face detector...")
    face_detector = load_face_detector()
    print("Face detector ready (OpenCV Haar cascade).")

    all_results = []

    for video_path in VIDEOS:
        if not Path(video_path).exists():
            print(f"\nSKIP (not found): {video_path}")
            continue

        result = process_video(video_path, face_detector)
        all_results.append(result)

        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)

    print_final_table(all_results)
    generate_chart(all_results)

    print(f"\nResults saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
