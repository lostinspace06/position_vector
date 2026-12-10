# =============================================================================
# compare_baselines.py
# =============================================================================
# Ablation study for the Temporal Consistency Buffer.
#
# Compares four methods on all 5 test videos:
#
#   1. Original LA3D    — no buffer at all (baseline)
#   2. Baseline A       — last mask, no shift
#                         When YOLO misses, paste last known mask at same position.
#                         No velocity. No prediction. Tests: does velocity matter?
#   3. Baseline B       — bounding box blur, no mask
#                         When YOLO misses, blur entire bbox rectangle.
#                         No segmentation mask. Tests: does mask propagation matter?
#   4. Full buffer      — our complete method
#                         Velocity + mask propagation + confidence decay + optical flow
#
# Output:
#   results/ablation/ablation_results.json
#   results/ablation/ablation_table.png
#
# Run: python compare_baselines.py
# Expected time: ~60 minutes (4 passes × 5 videos)
# =============================================================================

import os
import sys
import json
import time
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
from detector_interface import PerFrameObjectDetector
from temporal_buffer import TemporalConsistencyBuffer
from anony_interface import _masks_to_boxes_np, ANInference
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
MAX_MISSING = 3
OUTPUT_DIR  = rf"{main_path}/results/ablation"
OUTPUT_JSON = rf"{OUTPUT_DIR}/ablation_results.json"

# -----------------------------------------------------------------------------
# Baseline A — Last mask, no shift
# -----------------------------------------------------------------------------

class LastMaskBuffer:
    """
    Simplest possible fallback: when YOLO misses someone,
    paste their last known segmentation mask at the SAME position.
    No velocity. No shift. No confidence decay.
    Just freeze the blur in place.
    """

    def __init__(self, max_missing_frames=3, iou_threshold=0.4):
        self.max_missing = max_missing_frames
        self.iou_thr     = iou_threshold
        self._buffer     = {}
        self._next_id    = 0

    def update(self, new_boxes, new_masks, frame_shape):
        H, W = frame_shape[0], frame_shape[1]

        if new_boxes is None or len(new_boxes) == 0:
            new_boxes = np.zeros((0, 4), dtype=int)
            new_masks = None
        else:
            new_boxes = np.array(new_boxes, dtype=int)

        matched_track_ids  = set()
        matched_detect_ids = set()

        # Match detections to existing tracks (IoU)
        for tid, entry in self._buffer.items():
            best_iou  = 0.0
            best_didx = -1
            for didx, box in enumerate(new_boxes):
                if didx in matched_detect_ids:
                    continue
                iou = self._iou(entry["bbox"], box)
                if iou > best_iou:
                    best_iou  = iou
                    best_didx = didx

            if best_iou >= self.iou_thr and best_didx >= 0:
                new_bbox = new_boxes[best_didx].tolist()
                self._buffer[tid]["bbox"]           = new_bbox
                self._buffer[tid]["frames_missing"] = 0
                if new_masks is not None and best_didx < len(new_masks):
                    self._buffer[tid]["mask"] = new_masks[best_didx].astype(bool)
                matched_track_ids.add(tid)
                matched_detect_ids.add(best_didx)

        # New unmatched detections
        for didx, box in enumerate(new_boxes):
            if didx not in matched_detect_ids:
                entry = {
                    "bbox":           box.tolist(),
                    "frames_missing": 0,
                    "mask":           None,
                }
                if new_masks is not None and didx < len(new_masks):
                    entry["mask"] = new_masks[didx].astype(bool)
                self._buffer[self._next_id] = entry
                self._next_id += 1

        # Handle missed persons — NO shift, just reuse last mask at same position
        fallbacks = []
        expired   = []

        for tid, entry in self._buffer.items():
            if tid in matched_track_ids:
                continue

            entry["frames_missing"] += 1

            if entry["frames_missing"] > self.max_missing:
                expired.append(tid)
                continue

            if entry["mask"] is not None and entry["mask"].any():
                # Return mask at SAME position — no shift
                fallbacks.append({
                    "mask":       entry["mask"],
                    "confidence": 1.0,          # no confidence decay either
                    "bbox":       entry["bbox"],
                    "method":     "last_mask_no_shift"
                })

        for tid in expired:
            del self._buffer[tid]

        return fallbacks

    def reset(self):
        self._buffer  = {}
        self._next_id = 0

    @staticmethod
    def _iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1 = int(box_b[0]), int(box_b[1])
        bx2, by2 = int(box_b[2]), int(box_b[3])
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0:
            return 0.0
        area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
        area_b = max(0, bx2-bx1) * max(0, by2-by1)
        union  = area_a + area_b - inter
        return inter / union if union > 0 else 0.0


# -----------------------------------------------------------------------------
# Baseline B — Bounding box blur, no mask
# -----------------------------------------------------------------------------

class BBoxBuffer:
    """
    When YOLO misses someone, blur the entire bounding box rectangle.
    No segmentation mask — just the rectangle.
    No velocity — box stays at last known position.
    No confidence decay.
    Tests: does mask propagation (vs rectangle) actually matter?
    """

    def __init__(self, max_missing_frames=3, iou_threshold=0.4):
        self.max_missing = max_missing_frames
        self.iou_thr     = iou_threshold
        self._buffer     = {}
        self._next_id    = 0

    def update(self, new_boxes, new_masks, frame_shape):
        H, W = frame_shape[0], frame_shape[1]

        if new_boxes is None or len(new_boxes) == 0:
            new_boxes = np.zeros((0, 4), dtype=int)
        else:
            new_boxes = np.array(new_boxes, dtype=int)

        matched_track_ids  = set()
        matched_detect_ids = set()

        for tid, entry in self._buffer.items():
            best_iou  = 0.0
            best_didx = -1
            for didx, box in enumerate(new_boxes):
                if didx in matched_detect_ids:
                    continue
                iou = self._iou(entry["bbox"], box)
                if iou > best_iou:
                    best_iou  = iou
                    best_didx = didx

            if best_iou >= self.iou_thr and best_didx >= 0:
                self._buffer[tid]["bbox"]           = new_boxes[best_didx].tolist()
                self._buffer[tid]["frames_missing"] = 0
                matched_track_ids.add(tid)
                matched_detect_ids.add(best_didx)

        for didx, box in enumerate(new_boxes):
            if didx not in matched_detect_ids:
                self._buffer[self._next_id] = {
                    "bbox":           box.tolist(),
                    "frames_missing": 0,
                }
                self._next_id += 1

        # Handle missed persons — blur entire bbox rectangle, no mask
        fallbacks = []
        expired   = []

        for tid, entry in self._buffer.items():
            if tid in matched_track_ids:
                continue

            entry["frames_missing"] += 1

            if entry["frames_missing"] > self.max_missing:
                expired.append(tid)
                continue

            x1, y1, x2, y2 = entry["bbox"]
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(W-1, x2); y2 = min(H-1, y2)

            if x2 > x1 and y2 > y1:
                # Create a full-rectangle mask (all True inside bbox)
                rect_mask = np.zeros((H, W), dtype=bool)
                rect_mask[y1:y2, x1:x2] = True

                fallbacks.append({
                    "mask":       rect_mask,
                    "confidence": 1.0,
                    "bbox":       entry["bbox"],
                    "method":     "bbox_blur_no_mask"
                })

        for tid in expired:
            del self._buffer[tid]

        return fallbacks

    def reset(self):
        self._buffer  = {}
        self._next_id = 0

    @staticmethod
    def _iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1 = int(box_b[0]), int(box_b[1])
        bx2, by2 = int(box_b[2]), int(box_b[3])
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0:
            return 0.0
        area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
        area_b = max(0, bx2-bx1) * max(0, by2-by1)
        union  = area_a + area_b - inter
        return inter / union if union > 0 else 0.0


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def count_flicker(seq, max_gap=MAX_MISSING):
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


def run_variant(frames, detector, buffer_obj, variant_name):
    """
    Run one buffer variant on a list of frames.
    Returns (detection_sequence, timing_ms_per_frame).
    """
    if buffer_obj is not None:
        buffer_obj.reset()

    det_seq  = []
    buf_seq  = []
    timings  = []

    pbar = tqdm(frames, desc=f"  {variant_name:<22}", unit="frame", ncols=75)
    for frame in pbar:
        t0 = time.perf_counter()

        _, masks = detector.get_detection(frame)
        detected = masks is not None and masks.shape[1] > 0
        det_seq.append(detected)

        if buffer_obj is None:
            # Original LA3D — no buffer
            buf_seq.append(detected)
        else:
            if detected:
                boxes      = _masks_to_boxes_np(masks[0])
                yolo_masks = masks[0]
            else:
                boxes      = np.zeros((0, 4), dtype=int)
                yolo_masks = None

            # Different call signature for different buffer types
            if isinstance(buffer_obj, TemporalConsistencyBuffer):
                fallbacks = buffer_obj.update(boxes, yolo_masks, frame.shape, frame)
            else:
                fallbacks = buffer_obj.update(boxes, yolo_masks, frame.shape)

            covered = detected or len(fallbacks) > 0
            buf_seq.append(covered)

        elapsed = (time.perf_counter() - t0) * 1000.0
        timings.append(elapsed)
        pbar.set_postfix({"det": detected})

    return det_seq, buf_seq, timings


# -----------------------------------------------------------------------------
# Main processing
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

    variants = [
        ("Original LA3D",           None),
        ("Baseline A: Last mask",   LastMaskBuffer(MAX_MISSING, 0.4)),
        ("Baseline B: BBox blur",   BBoxBuffer(MAX_MISSING, 0.4)),
        ("Ours: Full buffer",       TemporalConsistencyBuffer(MAX_MISSING, 0.4)),
    ]

    results = {}
    raw_seq = None

    for variant_name, buffer_obj in variants:
        det_seq, buf_seq, timings = run_variant(
            frames, detector, buffer_obj, variant_name
        )

        if raw_seq is None:
            raw_seq = det_seq  # same for all variants

        frames_with_person = sum(raw_seq)
        raw_events, raw_exposed = count_flicker(raw_seq)
        buf_events, buf_exposed = count_flicker(buf_seq)

        denom     = max(frames_with_person + raw_exposed, 1)
        raw_rate  = round(100.0 * raw_exposed / denom, 3)
        buf_rate  = round(100.0 * buf_exposed / denom, 3)
        reduction = round(100.0 * (raw_exposed - buf_exposed) / max(raw_exposed, 1), 1) \
                    if raw_exposed > 0 else 100.0
        mean_time = round(float(np.mean(timings)), 3)

        results[variant_name] = {
            "exposed_frames":   buf_exposed,
            "flicker_events":   buf_events,
            "flicker_rate_pct": buf_rate,
            "reduction_pct":    reduction,
            "mean_ms_frame":    mean_time,
        }

        print(f"  {variant_name:<30} exposed={buf_exposed:>3}  "
              f"rate={buf_rate:.2f}%  "
              f"reduction={reduction:.1f}%  "
              f"time={mean_time:.1f}ms")

    # Original numbers for reference
    results["__original__"] = {
        "exposed_frames":   count_flicker(raw_seq)[1],
        "flicker_rate_pct": round(100.0 * count_flicker(raw_seq)[1] /
                            max(sum(raw_seq) + count_flicker(raw_seq)[1], 1), 3),
    }

    return {
        "video":   name,
        "fps":     meta["fps"],
        "frames":  len(frames),
        "results": results,
    }


def print_final_table(all_videos):
    """Print clean ablation table across all videos."""
    variant_names = [
        "Original LA3D",
        "Baseline A: Last mask",
        "Baseline B: BBox blur",
        "Ours: Full buffer",
    ]

    print(f"\n{'='*90}")
    print("ABLATION STUDY — FINAL TABLE")
    print(f"{'='*90}")
    print(f"{'Method':<30} {'Exposed':>8} {'Rate%':>7} {'Reduction%':>12} {'ms/frame':>10}")
    print("-" * 90)

    # Aggregate across videos
    totals = {v: {"exposed": 0, "frames_wp": 0, "orig_exposed": 0, "times": []}
              for v in variant_names}

    for vdata in all_videos:
        orig_exposed = vdata["results"]["__original__"]["exposed_frames"]
        orig_wp      = vdata["frames"]

        for vname in variant_names:
            if vname not in vdata["results"]:
                continue
            r = vdata["results"][vname]
            totals[vname]["exposed"]      += r["exposed_frames"]
            totals[vname]["orig_exposed"] += orig_exposed
            totals[vname]["frames_wp"]    += orig_wp
            totals[vname]["times"].append(r["mean_ms_frame"])

    for vname in variant_names:
        t          = totals[vname]
        exposed    = t["exposed"]
        orig_exp   = t["orig_exposed"]
        reduction  = round(100.0 * (orig_exp - exposed) / max(orig_exp, 1), 1)
        denom      = max(t["frames_wp"], 1)
        rate       = round(100.0 * exposed / denom, 2)
        mean_time  = round(float(np.mean(t["times"])), 1)

        marker = " ◄" if vname == "Ours: Full buffer" else ""
        print(f"  {vname:<28} {exposed:>8} {rate:>6.2f}% {reduction:>11.1f}% {mean_time:>9.1f}ms{marker}")

    print(f"{'='*90}")
    print("\nBaseline A tests: does velocity prediction matter?")
    print("Baseline B tests: does segmentation mask (vs rectangle) matter?")
    print("Full buffer combines both — expected best on all metrics.\n")


def generate_chart(all_videos):
    """Bar chart comparing exposed frames across all variants."""
    variant_names = [
        "Original",
        "Baseline A\n(last mask)",
        "Baseline B\n(bbox blur)",
        "Ours\n(full buffer)",
    ]

    variant_keys = [
        "Original LA3D",
        "Baseline A: Last mask",
        "Baseline B: BBox blur",
        "Ours: Full buffer",
    ]

    colors = ["#94a3b8", "#f97316", "#eab308", "#22c55e"]

    # Aggregate exposed frames per variant
    totals = {k: 0 for k in variant_keys}
    orig_total = 0

    for vdata in all_videos:
        orig_total += vdata["results"]["__original__"]["exposed_frames"]
        for k in variant_keys:
            if k in vdata["results"]:
                totals[k] += vdata["results"][k]["exposed_frames"]

    # Use original for "Original LA3D"
    totals["Original LA3D"] = orig_total

    values = [totals[k] for k in variant_keys]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    bars = ax.bar(variant_names, values, color=colors, width=0.5,
                  edgecolor="none", zorder=3)

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1.5,
                str(val),
                ha="center", va="bottom",
                fontsize=12, fontweight="bold",
                color="white")

    ax.set_ylabel("Exposed Frames", color="#94a3b8", fontsize=11)
    ax.set_title("Ablation Study — Exposed Frames per Method\n"
                 "(lower is better)",
                 color="white", fontsize=12, pad=16)

    ax.tick_params(colors="#94a3b8")
    ax.spines[:].set_color("#1e1e2e")
    ax.yaxis.grid(True, color="#1e1e2e", zorder=0)
    ax.set_axisbelow(True)

    for label in ax.get_xticklabels():
        label.set_color("white")
        label.set_fontsize(11)

    plt.tight_layout()
    out = rf"{OUTPUT_DIR}/ablation_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Chart saved: {out}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("LA3D — Ablation Study")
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

        # Save incrementally
        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)

    print_final_table(all_results)
    generate_chart(all_results)

    print(f"\nResults saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
