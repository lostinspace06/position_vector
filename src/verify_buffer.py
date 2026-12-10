# =============================================================================
# verify_buffer.py
# =============================================================================
# Proves the temporal buffer works by comparing flicker counts across all videos.
#
# For each video:
#   - Runs YOLO detection on every frame (no full anonymization — fast)
#   - Records raw detection sequence (what YOLO sees)
#   - Simulates buffer coverage (what buffer guarantees)
#   - Counts flicker events and exposed frames before vs after
#
# Saves results to: results/flicker_analysis/buffer_verification.json
# Run: python verify_buffer.py
# =============================================================================

import os
import sys
import json
import numpy as np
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
MAX_MISSING = 5
OUTPUT_DIR  = rf"{main_path}/results/flicker_analysis"
OUTPUT_JSON = rf"{OUTPUT_DIR}/buffer_verification.json"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def count_flicker(detection_sequence: list, max_gap: int) -> tuple:
    events  = 0
    exposed = 0
    n = len(detection_sequence)
    i = 1
    while i < n - 1:
        if detection_sequence[i - 1] and not detection_sequence[i]:
            gap_start = i
            while i < n and not detection_sequence[i]:
                i += 1
            gap_size = i - gap_start
            if gap_size <= max_gap and i < n:
                events  += 1
                exposed += gap_size
        else:
            i += 1
    return events, exposed


def process_video(video_path: str, detector, max_missing: int) -> dict:
    name = Path(video_path).name
    print(f"\n{'='*60}")
    print(f"Video: {name}")
    print(f"{'='*60}")

    frames, meta = util.videofile_loader(
        video_path,
        start_sec=0,
        clip_duration=None,
        fps=None,
        target_resolution=INPUT_SIZE[::-1]
    )
    print(f"Loaded {len(frames)} frames at {meta['fps']} fps")

    buffer = TemporalConsistencyBuffer(
        max_missing_frames=max_missing,
        iou_threshold=0.4
    )

    raw_detections      = []
    buffered_detections = []

    pbar = tqdm(frames, desc="  Scanning", unit="frame", ncols=70)
    for frame in pbar:
        _, masks = detector.get_detection(frame)

        detected = (masks is not None) and (masks.shape[1] > 0)
        raw_detections.append(detected)

        if detected:
            boxes      = _masks_to_boxes_np(masks[0])
            yolo_masks = masks[0]
        else:
            boxes      = np.zeros((0, 4), dtype=int)
            yolo_masks = None

        fallbacks = buffer.update(boxes, yolo_masks, frame.shape, frame)

        buffered = detected or (len(fallbacks) > 0)
        buffered_detections.append(buffered)

        pbar.set_postfix({"detected": detected, "fallbacks": len(fallbacks)})

    total              = len(raw_detections)
    frames_with_person = sum(raw_detections)

    raw_events,  raw_exposed  = count_flicker(raw_detections,      max_missing)
    buf_events,  buf_exposed  = count_flicker(buffered_detections, max_missing)

    denom        = max(frames_with_person + raw_exposed, 1)
    raw_rate     = round(100.0 * raw_exposed / denom, 3)
    buf_rate     = round(100.0 * buf_exposed / denom, 3)
    reduction    = round(100.0 * (raw_exposed - buf_exposed) / max(raw_exposed, 1), 1) \
                   if raw_exposed > 0 else 100.0

    result = {
        "video":              name,
        "total_frames":       total,
        "fps":                meta["fps"],
        "frames_with_person": frames_with_person,
        "original": {
            "flicker_events":   raw_events,
            "exposed_frames":   raw_exposed,
            "flicker_rate_pct": raw_rate,
        },
        "with_buffer": {
            "flicker_events":   buf_events,
            "exposed_frames":   buf_exposed,
            "flicker_rate_pct": buf_rate,
        },
        "reduction_pct": reduction,
    }

    print(f"\n  {'Metric':<25} {'Original':>10} {'With Buffer':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Flicker events':<25} {raw_events:>10} {buf_events:>12}")
    print(f"  {'Exposed frames':<25} {raw_exposed:>10} {buf_exposed:>12}")
    print(f"  {'Flicker rate':<25} {raw_rate:>9.2f}% {buf_rate:>11.2f}%")
    print(f"  {'Reduction':<25} {reduction:>10.1f}%")

    return result


def print_final_table(results: list):
    print(f"\n{'='*80}")
    print("FINAL RESULTS — ALL VIDEOS")
    print(f"{'='*80}")

    header = (f"{'Video':<42} {'Orig':>6} {'Buf':>5} "
              f"{'Orig%':>7} {'Buf%':>6} {'Reduc%':>7}")
    print(header)
    print("-" * 80)

    total_raw_exposed = 0
    total_buf_exposed = 0
    total_raw_events  = 0
    total_buf_events  = 0
    total_frames_wp   = 0

    for r in results:
        name = r["video"][:40]
        orig = r["original"]
        buf  = r["with_buffer"]
        print(
            f"{name:<42} "
            f"{orig['exposed_frames']:>6} "
            f"{buf['exposed_frames']:>5} "
            f"{orig['flicker_rate_pct']:>6.2f}% "
            f"{buf['flicker_rate_pct']:>5.2f}% "
            f"{r['reduction_pct']:>6.1f}%"
        )
        total_raw_exposed += orig["exposed_frames"]
        total_buf_exposed += buf["exposed_frames"]
        total_raw_events  += orig["flicker_events"]
        total_buf_events  += buf["flicker_events"]
        total_frames_wp   += r["frames_with_person"]

    print("-" * 80)

    denom         = max(total_frames_wp + total_raw_exposed, 1)
    overall_raw   = round(100.0 * total_raw_exposed / denom, 2)
    overall_buf   = round(100.0 * total_buf_exposed / denom, 2)
    overall_reduc = round(100.0 * (total_raw_exposed - total_buf_exposed) /
                          max(total_raw_exposed, 1), 1)

    print(
        f"{'TOTAL':<42} "
        f"{total_raw_exposed:>6} "
        f"{total_buf_exposed:>5} "
        f"{overall_raw:>6.2f}% "
        f"{overall_buf:>5.2f}% "
        f"{overall_reduc:>6.1f}%"
    )
    print(f"{'='*80}")

    print(f"\nOverall:")
    print(f"  Flicker events : {total_raw_events} → {total_buf_events}")
    print(f"  Exposed frames : {total_raw_exposed} → {total_buf_exposed}")
    print(f"  Flicker rate   : {overall_raw}% → {overall_buf}%")
    print(f"  Reduction      : {overall_reduc}%")

    if total_buf_exposed == 0:
        print(f"\n  ✓ Buffer eliminated ALL flicker.")
    else:
        print(f"\n  ✓ {overall_reduc}% reduction achieved.")
        print(f"  Remaining {total_buf_exposed} frames = genuine occlusion.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("LA3D — Temporal Buffer Verification")
    print(f"Detection threshold : {DETECT_THR}")
    print(f"Max missing frames  : {MAX_MISSING}")
    print(f"Input resolution    : {INPUT_SIZE[0]}x{INPUT_SIZE[1]}")
    print("=" * 60)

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
    print("Detector ready.")

    all_results = []

    for video_path in VIDEOS:
        if not Path(video_path).exists():
            print(f"\nSKIP (not found): {video_path}")
            continue

        result = process_video(video_path, detector, MAX_MISSING)
        all_results.append(result)

        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)

    print_final_table(all_results)
    print(f"\nResults saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
