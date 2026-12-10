# =============================================================================
# compare_trackers.py
# =============================================================================
# Compares our Temporal Consistency Buffer against DeepSORT on all 5 videos.
#
# Key claim being tested:
#   Our method achieves comparable privacy protection to DeepSORT
#   at significantly lower processing overhead.
#
# Measures per method per video:
#   - Exposed frames (flicker reduction / privacy)
#   - Processing time per frame (latency / overhead)
#   - Flicker rate percentage
#
# Output:
#   results/tracker_comparison/tracker_results.json
#   results/tracker_comparison/tracker_chart.png
#
# Run: python compare_trackers.py
# Expected time: ~60 minutes (2 passes × 5 videos)
# =============================================================================

import os
import sys
import json
import time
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
from detector_interface import PerFrameObjectDetector
from temporal_buffer import TemporalConsistencyBuffer
from anony_interface import _masks_to_boxes_np
from config import config as cfg
from deep_sort_realtime.deepsort_tracker import DeepSort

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
DETECT_THR  = 0.15
MAX_MISSING = 3
OUTPUT_DIR  = rf"{main_path}/results/tracker_comparison"
OUTPUT_JSON = rf"{OUTPUT_DIR}/tracker_results.json"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def count_flicker(seq, max_gap=MAX_MISSING):
    """Count flicker events and exposed frames in a detection sequence."""
    events, exposed = 0, 0
    n = len(seq)
    i = 1
    while i < n - 1:
        if seq[i-1] and not seq[i]:
            gap_start = i
            while i < n and not seq[i]:
                i += 1
            gap_size = i - gap_start
            if gap_size <= max_gap and i < n:
                events  += 1
                exposed += gap_size
        else:
            i += 1
    return events, exposed


def yolo_to_deepsort_detections(masks, boxes, frame):
    """
    Convert YOLO detections to DeepSORT input format.
    DeepSORT expects: list of ([x1,y1,w,h], confidence, class_id)
    """
    detections = []
    if masks is None or len(boxes) == 0:
        return detections

    for box in boxes:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        w = x2 - x1
        h = y2 - y1
        if w > 0 and h > 0:
            # DeepSORT format: ([left, top, width, height], confidence, class)
            detections.append(([x1, y1, w, h], 0.9, "person"))

    return detections


# -----------------------------------------------------------------------------
# Run original LA3D (no tracker, no buffer)
# -----------------------------------------------------------------------------

def run_original(frames, detector):
    """Run original LA3D — no buffer, no tracker."""
    det_seq = []
    timings = []

    pbar = tqdm(frames, desc="  Original LA3D        ", unit="frame", ncols=75)
    for frame in pbar:
        t0 = time.perf_counter()
        _, masks = detector.get_detection(frame)
        elapsed = (time.perf_counter() - t0) * 1000.0

        detected = masks is not None and masks.shape[1] > 0
        det_seq.append(detected)
        timings.append(elapsed)
        pbar.set_postfix({"det": detected})

    return det_seq, det_seq, timings   # raw == buffered (no coverage)


# -----------------------------------------------------------------------------
# Run DeepSORT
# -----------------------------------------------------------------------------

def run_deepsort(frames, detector):
    """
    Run DeepSORT tracker as temporal consistency method.
    When DeepSORT maintains a track for someone YOLO missed,
    we count that frame as covered.
    """
    tracker = DeepSort(
        max_age=MAX_MISSING,        # expire track after N missed frames
        n_init=1,                   # confirm track after 1 detection
        max_iou_distance=0.7,
        embedder="mobilenet",       # lightweight appearance embedder
        half=True,                  # fp16 for speed
        bgr=True                    # our frames are BGR
    )

    det_seq  = []
    buf_seq  = []
    timings  = []

    pbar = tqdm(frames, desc="  DeepSORT             ", unit="frame", ncols=75)
    for frame in pbar:
        t0 = time.perf_counter()

        # YOLO detection
        _, masks = detector.get_detection(frame)
        detected = masks is not None and masks.shape[1] > 0
        det_seq.append(detected)

        # Convert to DeepSORT format
        if detected:
            boxes = _masks_to_boxes_np(masks[0])
            ds_dets = yolo_to_deepsort_detections(masks, boxes, frame)
        else:
            ds_dets = []

        # Update DeepSORT tracker
        tracks = tracker.update_tracks(ds_dets, frame=frame)

        # DeepSORT covers a frame if any track is confirmed
        # (even if YOLO missed — DeepSORT maintains the track)
        any_confirmed = any(t.is_confirmed() for t in tracks)
        buf_seq.append(any_confirmed)

        elapsed = (time.perf_counter() - t0) * 1000.0
        timings.append(elapsed)
        pbar.set_postfix({"det": detected, "tracks": len(tracks)})

    return det_seq, buf_seq, timings


# -----------------------------------------------------------------------------
# Run our buffer
# -----------------------------------------------------------------------------

def run_our_buffer(frames, detector):
    """Run our Temporal Consistency Buffer."""
    buffer = TemporalConsistencyBuffer(
        max_missing_frames=MAX_MISSING,
        iou_threshold=0.4
    )

    det_seq  = []
    buf_seq  = []
    timings  = []

    pbar = tqdm(frames, desc="  Our Buffer           ", unit="frame", ncols=75)
    for frame in pbar:
        t0 = time.perf_counter()

        _, masks = detector.get_detection(frame)
        detected = masks is not None and masks.shape[1] > 0
        det_seq.append(detected)

        if detected:
            boxes      = _masks_to_boxes_np(masks[0])
            yolo_masks = masks[0]
        else:
            boxes      = np.zeros((0, 4), dtype=int)
            yolo_masks = None

        fallbacks = buffer.update(boxes, yolo_masks, frame.shape, frame)
        covered   = detected or len(fallbacks) > 0
        buf_seq.append(covered)

        elapsed = (time.perf_counter() - t0) * 1000.0
        timings.append(elapsed)
        pbar.set_postfix({"det": detected, "fb": len(fallbacks)})

    return det_seq, buf_seq, timings


# -----------------------------------------------------------------------------
# Process one video
# -----------------------------------------------------------------------------

def process_video(video_path, detector):
    name = Path(video_path).name
    print(f"\n{'='*65}")
    print(f"Video: {name}")
    print(f"{'='*65}")

    frames, meta = util.videofile_loader(
        video_path, start_sec=0, clip_duration=None,
        fps=None, target_resolution=INPUT_SIZE[::-1]
    )
    print(f"Loaded {len(frames)} frames at {meta['fps']} fps\n")

    methods = [
        ("Original LA3D", run_original),
        ("DeepSORT",       run_deepsort),
        ("Our Buffer",     run_our_buffer),
    ]

    video_results = {}
    raw_seq       = None

    for method_name, run_fn in methods:
        det_seq, buf_seq, timings = run_fn(frames, detector)

        if raw_seq is None:
            raw_seq = det_seq

        frames_with_person          = sum(raw_seq)
        orig_events, orig_exposed   = count_flicker(raw_seq)
        buf_events,  buf_exposed    = count_flicker(buf_seq)

        denom     = max(frames_with_person + orig_exposed, 1)
        orig_rate = round(100.0 * orig_exposed / denom, 3)
        buf_rate  = round(100.0 * buf_exposed  / denom, 3)
        reduction = round(100.0 * (orig_exposed - buf_exposed) /
                          max(orig_exposed, 1), 1) if orig_exposed > 0 else 100.0
        mean_time = round(float(np.mean(timings)), 3)
        overhead  = round(mean_time - float(np.mean(timings[:1])), 3) \
                    if method_name != "Original LA3D" else 0.0

        video_results[method_name] = {
            "exposed_frames":    buf_exposed,
            "flicker_events":    buf_events,
            "flicker_rate_pct":  buf_rate,
            "reduction_pct":     reduction,
            "mean_ms_frame":     mean_time,
        }

        print(f"  {method_name:<22} exposed={buf_exposed:>3}  "
              f"rate={buf_rate:.2f}%  "
              f"reduction={reduction:.1f}%  "
              f"time={mean_time:.1f}ms")

    # Store original baseline for reference
    _, orig_exposed = count_flicker(raw_seq)
    video_results["__original__"] = {"exposed_frames": orig_exposed}

    return {
        "video":   name,
        "fps":     meta["fps"],
        "frames":  len(frames),
        "results": video_results,
    }


# -----------------------------------------------------------------------------
# Final table + chart
# -----------------------------------------------------------------------------

def print_final_table(all_videos):
    method_names = ["Original LA3D", "DeepSORT", "Our Buffer"]

    print(f"\n{'='*85}")
    print("TRACKER COMPARISON — FINAL TABLE")
    print(f"{'='*85}")
    print(f"  {'Method':<22} {'Exposed':>8} {'Rate%':>7} {'Reduction%':>12} {'ms/frame':>10}")
    print("-" * 85)

    totals = {m: {"exposed": 0, "orig": 0, "times": []} for m in method_names}

    for vdata in all_videos:
        orig_exposed = vdata["results"]["__original__"]["exposed_frames"]
        for m in method_names:
            if m not in vdata["results"]:
                continue
            r = vdata["results"][m]
            totals[m]["exposed"] += r["exposed_frames"]
            totals[m]["orig"]    += orig_exposed
            totals[m]["times"].append(r["mean_ms_frame"])

    for m in method_names:
        t         = totals[m]
        exposed   = t["exposed"]
        reduction = round(100.0*(t["orig"]-exposed)/max(t["orig"],1), 1)
        total_f   = sum(vd["frames"] for vd in all_videos)
        rate      = round(100.0*exposed/max(total_f,1), 2)
        mean_time = round(float(np.mean(t["times"])), 1)
        marker    = " ◄" if m == "Our Buffer" else ""
        print(f"  {m:<22} {exposed:>8} {rate:>6.2f}% "
              f"{reduction:>11.1f}% {mean_time:>9.1f}ms{marker}")

    print(f"{'='*85}")

    # Compute overhead vs original
    orig_time = round(float(np.mean(totals["Original LA3D"]["times"])), 1)
    ds_time   = round(float(np.mean(totals["DeepSORT"]["times"])), 1)
    our_time  = round(float(np.mean(totals["Our Buffer"]["times"])), 1)

    print(f"\nOverhead vs Original LA3D:")
    print(f"  DeepSORT  : +{round(ds_time-orig_time,1)} ms/frame "
          f"(+{round(100*(ds_time-orig_time)/orig_time,1)}%)")
    print(f"  Our Buffer: +{round(our_time-orig_time,1)} ms/frame "
          f"(+{round(100*(our_time-orig_time)/orig_time,1)}%)")
    print(f"\nOur buffer adds "
          f"{round((ds_time-orig_time)/(our_time-orig_time+0.001),1)}× "
          f"less overhead than DeepSORT.")


def generate_chart(all_videos):
    """Two-panel bar chart: exposed frames + processing time."""
    method_names  = ["Original\nLA3D", "DeepSORT", "Our\nBuffer"]
    method_keys   = ["Original LA3D",  "DeepSORT", "Our Buffer"]
    colors        = ["#94a3b8",        "#f97316",  "#22c55e"]

    exposed_vals = []
    time_vals    = []

    for mk in method_keys:
        exp   = sum(vd["results"].get(mk, {}).get("exposed_frames", 0)
                    for vd in all_videos)
        times = [vd["results"][mk]["mean_ms_frame"]
                 for vd in all_videos if mk in vd["results"]]
        exposed_vals.append(exp)
        time_vals.append(round(float(np.mean(times)), 1) if times else 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#0a0a0f")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0a0a0f")
        ax.spines[:].set_color("#1e1e2e")
        ax.tick_params(colors="#94a3b8")
        ax.yaxis.grid(True, color="#1e1e2e", zorder=0)
        ax.set_axisbelow(True)
        for lbl in ax.get_xticklabels():
            lbl.set_color("white")

    # Panel 1 — Exposed frames
    bars1 = ax1.bar(method_names, exposed_vals, color=colors,
                    width=0.5, edgecolor="none", zorder=3)
    for bar, val in zip(bars1, exposed_vals):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 str(val), ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color="white")
    ax1.set_ylabel("Exposed Frames", color="#94a3b8", fontsize=11)
    ax1.set_title("Privacy — Exposed Frames\n(lower is better)",
                  color="white", fontsize=11, pad=12)

    # Panel 2 — Processing time
    bars2 = ax2.bar(method_names, time_vals, color=colors,
                    width=0.5, edgecolor="none", zorder=3)
    for bar, val in zip(bars2, time_vals):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f"{val}ms", ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color="white")
    ax2.set_ylabel("Mean ms/frame", color="#94a3b8", fontsize=11)
    ax2.set_title("Latency — Processing Time\n(lower is better)",
                  color="white", fontsize=11, pad=12)

    fig.suptitle("Temporal Consistency: Our Buffer vs DeepSORT",
                 color="white", fontsize=13, y=1.02)
    plt.tight_layout()

    out = rf"{OUTPUT_DIR}/tracker_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Chart saved: {out}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("LA3D — Tracker Comparison (Our Buffer vs DeepSORT)")
    print(f"Detection threshold : {DETECT_THR}")
    print(f"Max missing frames  : {MAX_MISSING}")
    print(f"Videos              : {len(VIDEOS)}")
    print("=" * 65)

    print("\nLoading YOLO detector...")
    detector = PerFrameObjectDetector(
        detector_name="yolo",
        seg_type="instant",
        classes=[cfg.object_detection_classid_mapper_dict["person"]],
        detection_thr=DETECT_THR,
        imgsz=list(INPUT_SIZE),
        device="cuda"
    )
    detector.load_detector()
    print("Detector ready.\n")

    all_results = []

    for video_path in VIDEOS:
        if not Path(video_path).exists():
            print(f"SKIP (not found): {video_path}")
            continue

        result = process_video(video_path, detector)
        all_results.append(result)

        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)

    print_final_table(all_results)
    generate_chart(all_results)

    print(f"\nResults saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
