# =============================================================================
# app.py — LA3D Web Demo
# =============================================================================
# Flask web app for LA3D + Temporal Buffer demo.
#
# Upload a video → processes with adaptive blur + temporal buffer + MGFN VAD
# → shows anonymized output video + anomaly score chart in browser.
#
# Run:
#   conda activate la3d
#   cd c:\Users\ASUS\LA3D
#   python app.py
#
# Then open: http://localhost:5000
# =============================================================================

import os
import sys
import uuid
import cv2
import numpy as np
import threading
import time
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, Response, jsonify

# Add src to path
src_path  = os.path.join(os.path.dirname(__file__), "src")
main_path = os.path.dirname(__file__)
sys.path.insert(0, src_path)
sys.path.insert(0, main_path)

import utilities as util
from anony_interface import ANInference
from ad_interface import ADInference
from config import config as cfg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Flask setup
# -----------------------------------------------------------------------------

app = Flask(__name__, template_folder="templates")

UPLOAD_FOLDER    = os.path.join(main_path, "web_uploads")
RESULTS_FOLDER   = os.path.join(main_path, "web_results")
ALLOWED_EXT      = {"mp4", "avi", "mov", "mkv"}

Path(UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
Path(RESULTS_FOLDER).mkdir(parents=True, exist_ok=True)

# Pipeline config
INPUT_SIZE      = (320, 240)
DETECT_THR      = 0.15
AD_MODEL        = "mgfn"
AD_SRC_UCF      = "ucf"
AD_SRC_XD       = "xd"
AD_THR          = 0.5

DETECTOR_KWARGS = {
    "classes":       [cfg.object_detection_classid_mapper_dict["person"]],
    "detection_thr": DETECT_THR,
    "imgsz":         list(INPUT_SIZE),
    "device":        "cuda"
}
ANONY_KWARGS = {
    "alpha_mask_scale": 1.0,
    "alpha_dim_scale":  0.5,
    "color_format":     "bgr"
}

# -----------------------------------------------------------------------------
# Webcam state — shared between stream thread and VAD thread
# -----------------------------------------------------------------------------

class WebcamState:
    def __init__(self):
        self.lock           = threading.Lock()
        self.latest_frame   = None   # latest JPEG bytes for MJPEG stream
        self.vad_score      = 0.0    # latest VAD score
        self.vad_alert      = False  # above threshold?
        self.frame_buffer   = []     # accumulates frames for VAD chunk
        self.running        = False
        self.cap            = None
        self.an_engine      = None
        self.ad_engine      = None

wc = WebcamState()


def webcam_anonymize_loop():
    """
    Runs in a background thread.
    Grabs frames from webcam, anonymizes each one with YOLO + temporal buffer,
    encodes as JPEG for the browser stream.
    Every 16 frames, computes a VAD score on the accumulated anonymized frames.
    """
    wc.cap = cv2.VideoCapture(0)
    if not wc.cap.isOpened():
        wc.cap = cv2.VideoCapture(1)  # try index 1 if 0 fails

    if not wc.cap.isOpened():
        wc.running = False
        return

    # Load anonymization engine once
    wc.an_engine = ANInference(
        "adaptive_blur",
        kwargs_detector_method=DETECTOR_KWARGS,
        kwargs_anony_method=ANONY_KWARGS,
        use_temporal_buffer=True
    )

    # Load VAD engine once (UCF model — works for general scenes)
    wc.ad_engine = ADInference(
        ad_method=AD_MODEL,
        ad_model_src="ucf",
        device="cuda",
        ad_thr=AD_THR
    )

    anon_buffer = []   # RGB anonymized frames for VAD
    CHUNK_SIZE  = 16   # how many frames before computing VAD score

    while wc.running:
        ret, frame = wc.cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # Resize to standard input size
        frame = cv2.resize(frame, INPUT_SIZE)

        # Anonymize single frame
        _, anon_list = wc.an_engine.inference([frame])
        anon_frame   = anon_list[0] if anon_list else frame

        # Convert to RGB for VAD buffer
        rgb_frame = cv2.cvtColor(anon_frame, cv2.COLOR_BGR2RGB)
        anon_buffer.append(rgb_frame)

        # Every CHUNK_SIZE frames, compute VAD score in background
        if len(anon_buffer) >= CHUNK_SIZE:
            chunk = anon_buffer[-CHUNK_SIZE:]
            anon_buffer = anon_buffer[-CHUNK_SIZE:]  # keep last chunk only

            def compute_vad(frames):
                try:
                    ok, scores = wc.ad_engine.get_ad_status_offline(frames)
                    if ok and scores is not None and len(scores) > 0:
                        score = float(np.mean(scores))
                        with wc.lock:
                            wc.vad_score = round(score, 3)
                            wc.vad_alert = score >= AD_THR
                except Exception as e:
                    print(f"[VAD ERROR] {e}")

            t = threading.Thread(target=compute_vad, args=(chunk,), daemon=True)
            t.start()

        # Overlay VAD score on frame
        score_text  = f"Anomaly Score: {wc.vad_score:.3f}"
        alert_color = (0, 0, 220) if wc.vad_alert else (0, 200, 0)  # BGR

        cv2.rectangle(anon_frame, (0, 0), (frame.shape[1], 38), (20, 20, 30), -1)
        cv2.putText(anon_frame, score_text, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, alert_color, 2, cv2.LINE_AA)

        if wc.vad_alert:
            cv2.rectangle(anon_frame, (2, 2), (frame.shape[1]-2, frame.shape[0]-2),
                          (0, 0, 220), 3)
            cv2.putText(anon_frame, "ANOMALY DETECTED", (10, frame.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2, cv2.LINE_AA)

        # Encode as JPEG
        _, jpeg = cv2.imencode(".jpg", anon_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with wc.lock:
            wc.latest_frame = jpeg.tobytes()

    if wc.cap:
        wc.cap.release()
    wc.cap = None


def gen_frames():
    """Generator that yields MJPEG frames for the browser."""
    while wc.running:
        with wc.lock:
            frame = wc.latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.05)   # ~20fps cap on browser end

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def detect_dataset(filename):
    """Auto-detect UCF or XD dataset from filename."""
    name = filename.lower()
    if any(x in name for x in ["burglary", "robbery", "shooting", "ucf"]):
        return "ucf"
    return "xd"


def process_video(input_path: str, job_id: str, dataset: str) -> dict:
    """
    Full pipeline: anonymize + VAD.
    Returns dict with output paths and stats.
    """
    out_dir = os.path.join(RESULTS_FOLDER, job_id)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load frames ───────────────────────────────────────────
    frames, meta = util.videofile_loader(
        input_path,
        start_sec=0,
        clip_duration=None,
        fps=None,
        target_resolution=INPUT_SIZE[::-1]
    )
    fps        = meta["fps"]
    n_frames   = len(frames)

    # ── Anonymize with temporal buffer ────────────────────────
    an_engine = ANInference(
        "adaptive_blur",
        kwargs_detector_method=DETECTOR_KWARGS,
        kwargs_anony_method=ANONY_KWARGS,
        use_temporal_buffer=True
    )
    _, anon_frames = an_engine.inference(frames)

    # ── VAD ───────────────────────────────────────────────────
    ad_engine = ADInference(
        ad_method=AD_MODEL,
        ad_model_src=dataset,
        device="cuda",
        ad_thr=AD_THR
    )

    rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in anon_frames]
    ad_ok, ad_scores = ad_engine.get_ad_status_offline(rgb_frames)

    if not ad_ok or ad_scores is None:
        ad_scores = np.zeros(n_frames)

    # ── Overlay VAD score on each frame ──────────────────────
    labeled_frames = []
    for i, frame in enumerate(rgb_frames[:len(ad_scores)]):
        frame = ad_engine.add_ad_status_to_frame(frame, ad_scores[i])
        labeled_frames.append(frame)

    # ── Save output video ─────────────────────────────────────
    out_video_name = "output.mp4"
    util.save_video(labeled_frames, fps, "output", out_dir)

    # ── Save score chart ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(ad_scores, color="#3498db", linewidth=1.2, label="Anomaly Score")
    ax.axhline(AD_THR, color="#e74c3c", linestyle="--", linewidth=1.0,
               label=f"Threshold ({AD_THR})")
    ax.fill_between(range(len(ad_scores)), ad_scores, AD_THR,
                    where=[s >= AD_THR for s in ad_scores],
                    alpha=0.3, color="#e74c3c", label="Anomaly Detected")
    ax.set_xlabel("Frame", fontsize=10)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("MGFN Anomaly Detection Score", fontsize=11)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    chart_path = os.path.join(out_dir, "score_chart.png")
    fig.savefig(chart_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ── Compute stats ─────────────────────────────────────────
    mean_score  = float(np.mean(ad_scores))
    max_score   = float(np.max(ad_scores))
    alert_pct   = float(100 * np.sum(ad_scores >= AD_THR) / max(len(ad_scores), 1))
    anomaly_det = max_score >= AD_THR

    return {
        "job_id":       job_id,
        "video_file":   out_video_name,
        "chart_file":   "score_chart.png",
        "n_frames":     n_frames,
        "fps":          fps,
        "mean_score":   round(mean_score, 4),
        "max_score":    round(max_score, 4),
        "alert_pct":    round(alert_pct, 1),
        "anomaly":      anomaly_det,
        "dataset":      dataset,
    }


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    if "video" not in request.files:
        return redirect(url_for("index"))

    file    = request.files["video"]
    dataset = request.form.get("dataset", "auto")

    if file.filename == "" or not allowed_file(file.filename):
        return render_template("index.html", error="Please upload a valid video file (mp4, avi, mov, mkv).")

    # Save uploaded file
    job_id   = str(uuid.uuid4())[:8]
    filename = f"{job_id}_{file.filename}"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    # Auto detect dataset if not specified
    if dataset == "auto":
        dataset = detect_dataset(file.filename)

    # Process
    try:
        result = process_video(save_path, job_id, dataset)
    except Exception as e:
        return render_template("index.html", error=f"Processing failed: {str(e)}")

    return render_template("result.html", result=result)


@app.route("/results/<job_id>/<filename>")
def serve_result(job_id, filename):
    out_dir = os.path.join(RESULTS_FOLDER, job_id)
    return send_from_directory(out_dir, filename)


# -----------------------------------------------------------------------------
# Webcam routes
# -----------------------------------------------------------------------------

@app.route("/webcam")
def webcam():
    return render_template("webcam.html")


@app.route("/webcam/start")
def webcam_start():
    if not wc.running:
        wc.running = True
        t = threading.Thread(target=webcam_anonymize_loop, daemon=True)
        t.start()
    return jsonify({"status": "started"})


@app.route("/webcam/stop")
def webcam_stop():
    wc.running = False
    return jsonify({"status": "stopped"})


@app.route("/webcam/stream")
def webcam_stream():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/webcam/score")
def webcam_score():
    with wc.lock:
        return jsonify({
            "score": wc.vad_score,
            "alert": wc.vad_alert,
            "running": wc.running
        })


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("LA3D Web Demo")
    print("Open in Chrome: http://localhost:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)
