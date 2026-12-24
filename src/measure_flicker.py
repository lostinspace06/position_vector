# =============================================================================
# measure_flicker.py
# =============================================================================
# Measures temporal inconsistency (mask flickering) in LA3D's anonymization.
#
# What it does:
#   - Runs YOLO detection on every frame of a video
#   - Records per-frame detection result (person found or not)
#   - Counts flicker events: frames where detection drops out between
#     two frames that DO have detections (isolated gaps = flicker)
#   - Saves results to JSON + prints summary table
#
# Run:
#   cd src
#   python measure_flicker.py
# =============================================================================

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm

src_path = os.path.abspath(os.path.dirname(__file__))
main_path = os.path.dirname(src_path)
sys.path.append(src_path)
sys.path.append(main_path)

import utilities as util
from detector_interface import PerFrameObjectDetector
from config import config as cfg

print("=" * 80, flush=True)
print("LA3D Flicker Measurement — imports loaded OK", flush=True)
print("=" * 80, flush=True)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

VIDEOS = [
    rf"{main_path}/data/UCF_Crime/Burglary033_x264.mp4",
    rf"{main_path}/data/UCF_Crime/Robbery048_x264.mp4",
    rf"{main_path}/data/UCF_Crime/Shooting022_x264.mp4",
    rf"{main_path}/data/XD_Violence/Fast.Five.2011__#00-32-56_00-33-26_label_B2-0-0.mp4",
    rf"{main_path}/data/XD_Violence/Deadpool.2016__#0-18-58_0-19-20_label_B1-0-0.mp4",
]

INPUT_SIZE   = (320, 240)   # W x H  — matches paper default
DETECT_THR   = 0.15         # paper default confidence threshold
OUTPUT_DIR   = rf"{main_path}/results/flicker_analysis"
OUTPUT_JSON  = rf"{OUTPUT_DIR}/flicker_results.json"

# A flicker event of gap_size G means: G consecutive frames with no detection,
# sandwiched between frames that DO have detections.
# We count gap sizes 1, 2, 3, 4, 5 separately.
MAX_GAP_SIZE = 5

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def load_detector():
    """Load YOLO detector — same config as the main pipeline."""
    detector = PerFrameObjectDetector(
        detector_name="yolo",
        detector_name_="yolo",
        seg_type="instant",
        classes=[cfg.object_detection_classid_mapper_dict["person"]],
        detection_thr=DETECT_THR,
        imgsz=list(INPUT_SIZE),
        device="cuda"
    )
    detector.load_detector()
    return detector


def run_detection_on_video(video_path: str, detector) -> dict:
    """
    Run per-frame detection on a video and return detection log.

    Returns dict:
        {
          "video": str,
          "total_frames": int,
          "detection_sequence": [True/False per frame],
          "person_counts": [int per frame],
          "frame_times_ms": [float per frame]
        }
    """
    print(f"\n  Loading: {Path(video_path).name}")
    frames, meta = util.videofile_loader(
        video_path,
        start_sec=0,
        clip_duration=None,
        fps=None,
        target_resolution=INPUT_SIZE[::-1]   # (H, W) — videofile_loader expects H x W
    )
    print(f"  Frames loaded: {len(frames)}  |  FPS: {meta['fps']}")

    detection_sequence = []
    person_counts      = []
    frame_times_ms     = []

    pbar = tqdm(frames, desc=f"  {Path(video_path).name[:40]}", unit="frame", ncols=90, dynamic_ncols=False)
    for frame in pbar:
        t0 = time.perf_counter()
        _, masks = detector.get_detection(frame)
        elapsed = (time.perf_counter() - t0) * 1000.0   # ms

        n_people = 0 if masks is None else masks.shape[1]
        detected = n_people > 0

        detection_sequence.append(detected)
        person_counts.append(n_people)
        frame_times_ms.append(round(elapsed, 3))

        pbar.set_postfix({"people": n_people, "ms": f"{elapsed:.0f}"})

    return {
        "video": Path(video_path).name,
        "total_frames": len(frames),
        "fps": meta["fps"],
        "detection_sequence": detection_sequence,
        "person_counts": person_counts,
        "frame_times_ms": frame_times_ms,
    }


def count_flicker_events(detection_sequence: list) -> dict:
    """
    Count flicker events of each gap size.

    A gap of size G at position i means:
        detection_sequence[i-1] == True
        detection_sequence[i]   == False
        ...
        detection_sequence[i+G-1] == False
        detection_sequence[i+G]  == True

    i.e. exactly G consecutive missed detections sandwiched between detections.

    Returns dict mapping gap_size → count.
    """
    counts = {g: 0 for g in range(1, MAX_GAP_SIZE + 1)}
    n = len(detection_sequence)
    i = 1  # start at 1 so we can check i-1

    while i < n - 1:
        if detection_sequence[i - 1] and not detection_sequence[i]:
            # Start of a gap — measure how long
            gap_start = i
            while i < n and not detection_sequence[i]:
                i += 1
            gap_end = i   # first True after the gap (or end of sequence)
            gap_size = gap_end - gap_start

            # Only count if gap is closed (person reappears within MAX_GAP_SIZE)
            if gap_size <= MAX_GAP_SIZE and gap_end < n:
                counts[gap_size] += 1
        else:
            i += 1

    return counts


def analyze(log: dict) -> dict:
    """Compute all flicker statistics from a detection log."""
    seq   = log["detection_sequence"]
    n     = log["total_frames"]
    times = log["frame_times_ms"]

    flicker_counts = count_flicker_events(seq)
    total_flicker_frames = sum(gap_size * count for gap_size, count in flicker_counts.items())
    total_flicker_events = sum(flicker_counts.values())

    frames_with_person   = sum(seq)
    frames_without       = n - frames_with_person

    # Flicker rate: exposed frames as % of frames where a person was present at some point
    # (i.e. frames where anonymization was expected but failed)
    flicker_rate_pct = round(100.0 * total_flicker_frames / max(frames_with_person + total_flicker_frames, 1), 3)

    return {
        "video":                  log["video"],
        "total_frames":           n,
        "fps":                    log["fps"],
        "frames_with_person":     frames_with_person,
        "frames_without_person":  frames_without,
        "flicker_events_by_gap":  flicker_counts,
        "total_flicker_events":   total_flicker_events,
        "total_exposed_frames":   total_flicker_frames,
        "flicker_rate_pct":       flicker_rate_pct,
        "avg_frame_time_ms":      round(float(np.mean(times)), 3),
        "detection_sequence":     seq,         # keep for plots later
        "person_counts":          log["person_counts"],  # NEW: integer count per frame
    }


def print_summary(results: list):
    """Print a clean summary table to console."""
    print("\n" + "=" * 80)
    print("FLICKER ANALYSIS RESULTS")
    print("=" * 80)
    header = f"{'Video':<50} {'Frames':>7} {'W/Person':>9} {'Events':>7} {'Exposed':>8} {'Rate%':>7}"
    print(header)
    print("-" * 80)

    for r in results:
        name = r["video"][:48]
        print(
            f"{name:<50} "
            f"{r['total_frames']:>7} "
            f"{r['frames_with_person']:>9} "
            f"{r['total_flicker_events']:>7} "
            f"{r['total_exposed_frames']:>8} "
            f"{r['flicker_rate_pct']:>6.2f}%"
        )

    print("-" * 80)

    # Totals
    total_frames   = sum(r["total_frames"] for r in results)
    total_exposed  = sum(r["total_exposed_frames"] for r in results)
    total_events   = sum(r["total_flicker_events"] for r in results)
    frames_wperson = sum(r["frames_with_person"] for r in results)
    overall_rate   = round(100.0 * total_exposed / max(frames_wperson + total_exposed, 1), 3)

    print(
        f"{'TOTAL':<50} "
        f"{total_frames:>7} "
        f"{frames_wperson:>9} "
        f"{total_events:>7} "
        f"{total_exposed:>8} "
        f"{overall_rate:>6.2f}%"
    )
    print("=" * 80)

    # Per-gap-size breakdown
    print("\nFlicker events broken down by gap size:")
    print(f"  {'Gap size':>10}  {'Total events':>14}")
    print(f"  {'-'*10}  {'-'*14}")
    all_gap_counts = {g: 0 for g in range(1, MAX_GAP_SIZE + 1)}
    for r in results:
        for g, c in r["flicker_events_by_gap"].items():
            all_gap_counts[g] += c
    for g, c in all_gap_counts.items():
        label = f"{g} frame{'s' if g > 1 else ''}"
        print(f"  {label:>10}  {c:>14}")
    print()

    # Interpretation
    print("Interpretation:")
    if total_exposed == 0:
        print("  ✓ No flicker detected. YOLO maintained stable detections across all videos.")
        print("  → Consider testing with higher confidence threshold (--thr 0.5) to stress-test.")
    elif overall_rate < 1.0:
        print(f"  ⚠  Low flicker rate ({overall_rate:.2f}%). Flicker exists but is rare.")
        print(f"  → {total_exposed} frames where a person's face/body was briefly exposed.")
        print(f"  → In a 30fps deployment, this is {total_exposed/30:.1f} seconds of biometric leakage.")
    else:
        print(f"  ✗ Significant flicker detected ({overall_rate:.2f}%).")
        print(f"  → {total_exposed} frames with biometric leakage across {total_events} events.")
        print(f"  → This clearly demonstrates the need for a temporal consistency buffer.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LA3D Flicker Measurement")
    print(f"Detection threshold : {DETECT_THR}")
    print(f"Input resolution    : {INPUT_SIZE[0]}x{INPUT_SIZE[1]}")
    print(f"Output              : {OUTPUT_JSON}")
    print("=" * 80)

    # Load detector once
    print("\nLoading YOLO detector...")
    detector = load_detector()
    print("Detector ready.")

    all_results = []

    for video_path in VIDEOS:
        if not Path(video_path).exists():
            print(f"\n  SKIP (file not found): {video_path}")
            continue

        print(f"\nProcessing: {Path(video_path).name}")
        log     = run_detection_on_video(video_path, detector)
        result  = analyze(log)
        all_results.append(result)

        # Save incrementally
        with open(OUTPUT_JSON, "w") as f:
            # Don't save detection_sequence to keep file readable — save separately
            # Keep person_counts for side-channel analysis
            saveable = [{k: v for k, v in r.items() if k != "detection_sequence"} for r in all_results]
            json.dump(saveable, f, indent=2)

    # Save full results including sequences
    full_output = rf"{OUTPUT_DIR}/flicker_results_full.json"
    with open(full_output, "w") as f:
        json.dump(all_results, f, indent=2)

    print_summary(all_results)

    print(f"\nResults saved to:")
    print(f"  {OUTPUT_JSON}  (summary)")
    print(f"  {full_output}  (full, includes per-frame sequence)")


if __name__ == "__main__":
    main()
