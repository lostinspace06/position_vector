# =============================================================================
# temporal_buffer.py
# =============================================================================
# Temporal Consistency Buffer — Mask Propagation + Confidence Decay
#                             + Sparse Optical Flow Fallback
#
# Solves mask flickering in LA3D: when YOLO misses a person for 1-N frames,
# the buffer propagates their segmentation mask to the predicted position.
#
# Three prediction methods in priority order:
#   1. Linear velocity  — fast, works well for slow/steady motion (< max_shift)
#   2. Sparse optical flow — Lucas-Kanade on bbox corner points, used when
#                            linear velocity overshoots (>= max_shift)
#   3. Skip             — if both fail (no trackable points, out of frame)
#
# Three blur roles:
#   Velocity     → from bounding box center displacement (WHERE to shift)
#   Mask         → segmentation mask shifted by velocity (WHAT SHAPE to blur)
#   Confidence   → decays with frames_missing (HOW STRONGLY to blur)
#
# Used by: ConventionalImageAnonymizer.get_anonymized() in anony_interface.py
# =============================================================================

import cv2
import numpy as np


# Confidence decay per missing frame
CONFIDENCE_DECAY = 0.15
# Minimum blur kernel size (must be odd, >= 1)
MIN_KERNEL       = 3
# Max shift as fraction of frame width before triggering optical flow fallback
MAX_SHIFT_FRAC   = 0.20


class TemporalConsistencyBuffer:
    """
    Maintains a short-term memory of detected persons across frames.

    On normal detection:
      - Updates bbox, velocity, segmentation mask, grayscale crop
      - Resets confidence to 1.0

    On missed detection:
      - Primary: shift mask by linear velocity (fast, accurate for steady motion)
      - Fallback: if shift > MAX_SHIFT_FRAC × W, try sparse optical flow
      - Skip: if optical flow also fails
      - Confidence decays each missing frame — blur kernel scales down
      - Expires after max_missing_frames consecutive misses
    """

    def __init__(self, max_missing_frames: int = 3, iou_threshold: float = 0.4):
        """
        Args:
            max_missing_frames: Frames before a missing person is expired.
            iou_threshold:      Min IoU to match detection to existing track.
        """
        self.max_missing = max_missing_frames
        self.iou_thr     = iou_threshold
        self._buffer     = {}   # person_id → entry dict
        self._next_id    = 0

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def update(self, new_boxes: np.ndarray, new_masks,
               frame_shape: tuple, current_frame: np.ndarray = None) -> list:
        """
        Update buffer with new detections for the current frame.

        Args:
            new_boxes:     np.ndarray [N, 4] (x1,y1,x2,y2). Empty/None if none.
            new_masks:     np.ndarray [N, H, W] boolean masks. None if none.
            frame_shape:   (H, W, ...) of current frame.
            current_frame: Raw BGR frame (used for optical flow fallback).
                           If None, optical flow fallback is disabled.

        Returns:
            fallbacks: list of dicts per missed person still in buffer:
                {
                  "mask":       np.ndarray [H, W] bool — shifted person mask
                  "confidence": float in (0, 1]         — blur strength scalar
                  "bbox":       [x1, y1, x2, y2]        — predicted bbox
                }
        """
        H, W = frame_shape[0], frame_shape[1]

        # Convert current frame to grayscale once for optical flow
        curr_gray = None
        if current_frame is not None:
            curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY) \
                if len(current_frame.shape) == 3 else current_frame.copy()

        # Normalise inputs
        if new_boxes is None or len(new_boxes) == 0:
            new_boxes = np.zeros((0, 4), dtype=int)
            new_masks = None
        else:
            new_boxes = np.array(new_boxes, dtype=int)

        # ── 1. Match new detections to existing tracked persons (IoU) ────────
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
                prev_bbox = entry["bbox"]
                new_bbox  = new_boxes[best_didx].tolist()

                # Velocity from bbox center displacement
                prev_cx = (prev_bbox[0] + prev_bbox[2]) / 2
                prev_cy = (prev_bbox[1] + prev_bbox[3]) / 2
                new_cx  = (new_bbox[0]  + new_bbox[2])  / 2
                new_cy  = (new_bbox[1]  + new_bbox[3])  / 2

                self._buffer[tid]["bbox"]           = new_bbox
                self._buffer[tid]["velocity"]       = [new_cx - prev_cx,
                                                       new_cy - prev_cy]
                self._buffer[tid]["frames_missing"] = 0
                self._buffer[tid]["confidence"]     = 1.0

                # Store fresh segmentation mask
                if new_masks is not None and best_didx < len(new_masks):
                    self._buffer[tid]["mask"] = new_masks[best_didx].astype(bool)

                # Store grayscale bbox crop for optical flow (from raw frame)
                if curr_gray is not None:
                    self._buffer[tid]["prev_gray"] = self._extract_gray_crop(
                        curr_gray, new_bbox, W, H
                    )
                    self._buffer[tid]["prev_bbox"] = new_bbox

                matched_track_ids.add(tid)
                matched_detect_ids.add(best_didx)

        # ── 2. Add new unmatched detections as new tracked persons ────────────
        for didx, box in enumerate(new_boxes):
            if didx not in matched_detect_ids:
                entry = {
                    "bbox":           box.tolist(),
                    "velocity":       [0.0, 0.0],
                    "frames_missing": 0,
                    "confidence":     1.0,
                    "mask":           None,
                    "prev_gray":      None,
                    "prev_bbox":      box.tolist(),
                }
                if new_masks is not None and didx < len(new_masks):
                    entry["mask"] = new_masks[didx].astype(bool)
                if curr_gray is not None:
                    entry["prev_gray"] = self._extract_gray_crop(
                        curr_gray, box.tolist(), W, H
                    )
                self._buffer[self._next_id] = entry
                self._next_id += 1

        # ── 3. Handle unmatched (missed) tracked persons ──────────────────────
        fallbacks = []
        expired   = []

        for tid, entry in self._buffer.items():
            if tid in matched_track_ids:
                continue

            entry["frames_missing"] += 1

            if entry["frames_missing"] > self.max_missing:
                expired.append(tid)
                continue

            if entry["mask"] is None:
                continue

            # Confidence for this frame
            confidence = max(
                1.0 - CONFIDENCE_DECAY * entry["frames_missing"],
                0.05
            )
            entry["confidence"] = confidence

            # ── Attempt 1: Linear velocity prediction ────────────────────────
            vx, vy = entry["velocity"]
            shift_x = int(round(vx * entry["frames_missing"]))
            shift_y = int(round(vy * entry["frames_missing"]))
            max_shift = int(MAX_SHIFT_FRAC * W)
            actual_shift = (shift_x ** 2 + shift_y ** 2) ** 0.5

            if actual_shift <= max_shift:
                # Linear velocity is reliable — use it
                shifted_mask = self._shift_mask(entry["mask"], shift_x, shift_y, W, H)
                method_used  = "linear"
            else:
                # ── Attempt 2: Sparse optical flow fallback ──────────────────
                shifted_mask = None
                method_used  = "skipped"

                if (curr_gray is not None and
                        entry.get("prev_gray") is not None and
                        entry.get("prev_bbox") is not None):

                    of_vx, of_vy, of_ok = self._optical_flow_velocity(
                        entry["prev_gray"],
                        curr_gray,
                        entry["prev_bbox"],
                        W, H
                    )

                    if of_ok:
                        # Optical flow gave a reliable vector
                        of_shift_x = int(round(of_vx * entry["frames_missing"]))
                        of_shift_y = int(round(of_vy * entry["frames_missing"]))
                        of_shift   = (of_shift_x ** 2 + of_shift_y ** 2) ** 0.5

                        # Only use optical flow if it's more conservative than
                        # the original linear prediction (i.e. not also overshooting)
                        if of_shift <= 1.5 * max_shift:
                            shifted_mask = self._shift_mask(
                                entry["mask"], of_shift_x, of_shift_y, W, H
                            )
                            # Update stored velocity with optical flow estimate
                            entry["velocity"] = [of_vx, of_vy]
                            method_used = "optical_flow"

                if shifted_mask is None:
                    # Both methods failed — skip this fallback
                    continue

            # Update stored mask for next frame
            entry["mask"] = shifted_mask

            # Update bbox to match shifted mask
            predicted_bbox = self._mask_to_bbox(shifted_mask, W, H)
            if predicted_bbox is not None:
                entry["bbox"] = predicted_bbox

            if shifted_mask.any():
                fallbacks.append({
                    "mask":        shifted_mask,
                    "confidence":  confidence,
                    "bbox":        entry["bbox"],
                    "method":      method_used,   # for debugging/logging
                })

        # ── 4. Remove expired tracks ──────────────────────────────────────────
        for tid in expired:
            del self._buffer[tid]

        return fallbacks

    def reset(self):
        """Clear the buffer. Call between videos."""
        self._buffer  = {}
        self._next_id = 0

    @property
    def tracked_count(self) -> int:
        return len(self._buffer)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _optical_flow_velocity(prev_gray_crop: np.ndarray,
                               curr_gray_full: np.ndarray,
                               prev_bbox: list,
                               W: int, H: int):
        """
        Compute velocity using Lucas-Kanade sparse optical flow.

        Tracks corner points from the previous frame's bbox region in the
        current frame. Returns the median motion vector.

        Args:
            prev_gray_crop: Grayscale crop of the bbox from previous frame.
            curr_gray_full: Full grayscale frame (current).
            prev_bbox:      [x1, y1, x2, y2] of person in previous frame.
            W, H:           Frame dimensions.

        Returns:
            (vx, vy, success): velocity in pixels/frame, and whether it worked.
        """
        x1, y1, x2, y2 = [int(v) for v in prev_bbox]

        # Clamp bbox to frame
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W - 1, x2); y2 = min(H - 1, y2)

        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return 0.0, 0.0, False

        # Detect good features to track in previous bbox crop
        # Use the full prev gray if crop not available at original coords
        try:
            # Extract the region from a placeholder for goodFeaturesToTrack
            pts = cv2.goodFeaturesToTrack(
                prev_gray_crop,
                maxCorners=20,
                qualityLevel=0.2,
                minDistance=3,
                blockSize=5
            )
        except Exception:
            return 0.0, 0.0, False

        if pts is None or len(pts) < 3:
            return 0.0, 0.0, False

        # Translate points from crop coords to full frame coords
        pts_full = pts.copy()
        pts_full[:, 0, 0] += x1   # shift x
        pts_full[:, 0, 1] += y1   # shift y

        # Need previous full frame gray — approximate from crop by creating
        # a padded full-frame version (fast, avoids storing full frame)
        # We reconstruct prev_full_gray as a zeros frame with the crop pasted in
        prev_full_approx = np.zeros((H, W), dtype=np.uint8)
        crop_h = min(prev_gray_crop.shape[0], y2 - y1)
        crop_w = min(prev_gray_crop.shape[1], x2 - x1)
        prev_full_approx[y1:y1 + crop_h, x1:x1 + crop_w] = \
            prev_gray_crop[:crop_h, :crop_w]

        # Run Lucas-Kanade optical flow
        try:
            pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_full_approx,
                curr_gray_full,
                pts_full,
                None,
                winSize=(15, 15),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
            )
        except Exception:
            return 0.0, 0.0, False

        if pts_next is None or status is None:
            return 0.0, 0.0, False

        # Keep only successfully tracked points
        good_prev = pts_full[status.flatten() == 1]
        good_next = pts_next[status.flatten() == 1]

        if len(good_prev) < 2:
            return 0.0, 0.0, False

        # Median motion vector — robust to outliers
        motion = good_next.reshape(-1, 2) - good_prev.reshape(-1, 2)
        vx = float(np.median(motion[:, 0]))
        vy = float(np.median(motion[:, 1]))

        return vx, vy, True

    @staticmethod
    def _extract_gray_crop(gray_frame: np.ndarray, bbox: list,
                           W: int, H: int) -> np.ndarray:
        """Extract a grayscale crop from the bounding box region."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W - 1, x2); y2 = min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((10, 10), dtype=np.uint8)
        return gray_frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _shift_mask(mask: np.ndarray, shift_x: int, shift_y: int,
                    W: int, H: int) -> np.ndarray:
        """Translate a boolean mask by (shift_x, shift_y) pixels."""
        result = np.zeros_like(mask, dtype=bool)

        src_y1 = max(0, -shift_y);  src_y2 = min(H, H - shift_y)
        src_x1 = max(0, -shift_x);  src_x2 = min(W, W - shift_x)
        dst_y1 = max(0,  shift_y);  dst_y2 = min(H, H + shift_y)
        dst_x1 = max(0,  shift_x);  dst_x2 = min(W, W + shift_x)

        if src_y2 > src_y1 and src_x2 > src_x1 and dst_y2 > dst_y1 and dst_x2 > dst_x1:
            h_copy = min(src_y2 - src_y1, dst_y2 - dst_y1)
            w_copy = min(src_x2 - src_x1, dst_x2 - dst_x1)
            result[dst_y1:dst_y1 + h_copy,
                   dst_x1:dst_x1 + w_copy] = mask[src_y1:src_y1 + h_copy,
                                                   src_x1:src_x1 + w_copy]
        return result

    @staticmethod
    def _mask_to_bbox(mask: np.ndarray, W: int, H: int):
        """Compute bounding box of a boolean mask."""
        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1 = int(np.clip(xs.min(), 0, W - 1))
        y1 = int(np.clip(ys.min(), 0, H - 1))
        x2 = int(np.clip(xs.max(), 0, W - 1))
        y2 = int(np.clip(ys.max(), 0, H - 1))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    @staticmethod
    def _iou(box_a: list, box_b) -> float:
        """IoU between two [x1,y1,x2,y2] boxes."""
        ax1, ay1, ax2, ay2 = box_a
        bx1 = int(box_b[0]); by1 = int(box_b[1])
        bx2 = int(box_b[2]); by2 = int(box_b[3])

        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union  = area_a + area_b - inter

        return inter / union if union > 0 else 0.0
