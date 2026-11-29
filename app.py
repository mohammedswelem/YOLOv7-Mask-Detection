import atexit
import base64
import sys
import threading
import time
import webbrowser

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.plots import plot_one_box
from utils.torch_utils import select_device

app = Flask(__name__)

# ── Global State ────────────────────────────────────────────────────────────
camera = None
camera_index = None
model = None
device = None
half = False
stride = 0
imgsz = 640
names = []
detection_active = False
camera_error = None
conf_thres = 0.7

stats = {
    "fps": 0.0,
    "with_mask": 0,
    "without_mask": 0,
    "incorrect": 0,
    "total_detections": 0,
    "inference_ms": 0.0,
}

state_lock = threading.Lock()
model_lock = threading.Lock()
camera_lock = threading.Lock()

# BGR colors mapped by class name so bounding boxes match the UI theme
CLASS_COLORS = {
    "with_mask": (220, 255, 0),            # Neon Cyan-Green
    "without_mask": (68, 23, 255),         # Crimson Red
    "mask_weared_incorrect": (0, 171, 255) # Amber
}


def get_class_color(class_name: str):
    """Return BGR color for a given class name."""
    return CLASS_COLORS.get(class_name.lower(), (255, 229, 0))


def load_model():
    """Load YOLOv7 mask detection model safely across PyTorch versions."""
    global model, device, half, stride, imgsz, names
    orig_torch_load = torch.load
    try:
        device = select_device("")
        half = device.type != "cpu"

        # PyTorch 2.6+ defaults torch.load(..., weights_only=True), which rejects
        # legacy YOLOv7 checkpoints. Wrap locally so original model code stays untouched.
        def _trusted_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_torch_load(*args, **kwargs)

        torch.load = _trusted_load
        model = attempt_load("mask-model.pt", map_location=device)

        stride = int(model.stride.max())
        imgsz = check_img_size(640, s=stride)
        if half:
            model.half()

        names = model.module.names if hasattr(model, "module") else model.names
        if device.type != "cpu":
            model(
                torch.zeros(1, 3, imgsz, imgsz)
                .to(device)
                .type_as(next(model.parameters()))
            )
        print(f"[OK] Model loaded on {device.type.upper()} (classes: {names})")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return False
    finally:
        torch.load = orig_torch_load


def release_camera():
    """Safely release the active camera handle."""
    global camera, camera_index
    with camera_lock:
        if camera is not None:
            try:
                camera.release()
            except Exception:
                pass
            camera = None
            camera_index = None


def try_open_camera():
    """Try to open a connected webcam and verify a frame can be read."""
    global camera, camera_index, camera_error
    release_camera()
    camera_error = None

    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    with camera_lock:
        for idx in [0, 1, 2]:
            for backend in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, backend)
                    if cap is not None and cap.isOpened():
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        ret, test_frame = cap.read()
                        if ret and test_frame is not None and test_frame.size > 0:
                            camera = cap
                            camera_index = idx
                            print(f"[OK] Camera opened on index {idx}.")
                            return True
                except Exception:
                    pass
                if cap is not None:
                    cap.release()

    camera_error = (
        "No camera detected. Check your webcam connection or Windows camera "
        "privacy settings, then click Retry Camera — or test using Image Upload."
    )
    print(f"[WARNING] {camera_error}")
    return False


def run_inference(frame):
    """Run YOLOv7 inference on a BGR numpy frame and return (annotated_frame, counts, ms)."""
    t_start = time.time()
    img = letterbox(frame, imgsz, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img_tensor = torch.from_numpy(img).to(device)
    img_tensor = img_tensor.half() if half else img_tensor.float()
    img_tensor /= 255.0
    if img_tensor.ndimension() == 3:
        img_tensor = img_tensor.unsqueeze(0)

    with model_lock:
        with torch.no_grad():
            pred = model(img_tensor)[0]
    pred = non_max_suppression(pred, conf_thres, 0.45)

    counts = {"with_mask": 0, "without_mask": 0, "incorrect": 0}
    annotated = frame.copy()

    for det in pred:
        if len(det):
            det[:, :4] = scale_coords(
                img_tensor.shape[2:], det[:, :4], annotated.shape
            ).round()
            for *xyxy, conf, cls in reversed(det):
                cls_id = int(cls)
                cls_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
                label = f"{cls_name} {conf:.0%}"
                color = get_class_color(cls_name)
                plot_one_box(xyxy, annotated, label=label, color=color, line_thickness=2)

                lower_name = cls_name.lower()
                if "without" in lower_name:
                    counts["without_mask"] += 1
                elif "incorrect" in lower_name:
                    counts["incorrect"] += 1
                elif "with" in lower_name:
                    counts["with_mask"] += 1

    elapsed_ms = round((time.time() - t_start) * 1000.0, 1)
    return annotated, counts, elapsed_ms


def update_stats(counts, inference_ms, fps_value=None):
    """Thread-safely update live telemetry counters."""
    with state_lock:
        stats["with_mask"] = counts["with_mask"]
        stats["without_mask"] = counts["without_mask"]
        stats["incorrect"] = counts["incorrect"]
        stats["total_detections"] = sum(counts.values())
        stats["inference_ms"] = inference_ms
        if fps_value is not None:
            stats["fps"] = round(fps_value, 1)


def generate_frames():
    """Yield MJPEG frames while detection is active."""
    global detection_active, camera_error
    prev_time = time.time()
    fps_counter = 0
    failed_reads = 0

    while True:
        if not detection_active:
            time.sleep(0.1)
            continue

        with camera_lock:
            cam_ok = camera is not None and camera.isOpened()
            if cam_ok:
                success, frame = camera.read()
            else:
                success, frame = False, None

        if not cam_ok or not success or frame is None:
            failed_reads += 1
            if failed_reads >= 15:
                detection_active = False
                release_camera()
                camera_error = (
                    "Camera stream lost or disconnected. Reconnect your webcam "
                    "and click Retry Camera."
                )
                with state_lock:
                    stats["fps"] = 0.0
                failed_reads = 0
            time.sleep(0.05)
            continue

        failed_reads = 0
        annotated, counts, inf_ms = run_inference(frame)

        fps_counter += 1
        elapsed = time.time() - prev_time
        fps_value = None
        if elapsed >= 1.0:
            fps_value = fps_counter / elapsed
            fps_counter = 0
            prev_time = time.time()

        update_stats(counts, inf_ms, fps_value)

        ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )


# ── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/start", methods=["POST"])
def start_detection():
    global detection_active
    with camera_lock:
        cam_ready = camera is not None and camera.isOpened()

    if not cam_ready:
        if not try_open_camera():
            return jsonify({"status": "error", "message": camera_error}), 400

    detection_active = True
    return jsonify({"status": "ok", "message": "Detection started"})


@app.route("/stop", methods=["POST"])
def stop_detection():
    global detection_active
    detection_active = False
    with state_lock:
        stats["fps"] = 0.0
        stats["with_mask"] = 0
        stats["without_mask"] = 0
        stats["incorrect"] = 0
        stats["total_detections"] = 0
        stats["inference_ms"] = 0.0
    return jsonify({"status": "ok", "message": "Detection stopped"})


@app.route("/retry_camera", methods=["POST"])
def retry_camera():
    ok = try_open_camera()
    if ok:
        return jsonify({
            "status": "connected",
            "camera_index": camera_index,
            "message": f"Camera connected on index {camera_index}.",
        })
    return jsonify({"status": "disconnected", "error": camera_error}), 200


@app.route("/camera_status")
def camera_status():
    with camera_lock:
        connected = camera is not None and camera.isOpened()
    return jsonify({
        "status": "connected" if connected else "disconnected",
        "camera_index": camera_index if connected else None,
        "error": None if connected else camera_error,
        "device": device.type.upper() if device is not None else "CPU",
    })


@app.route("/stats")
def get_stats():
    with camera_lock:
        connected = camera is not None and camera.isOpened()
    with state_lock:
        payload = dict(stats)
    payload["active"] = detection_active
    payload["camera_connected"] = connected
    payload["camera_error"] = None if connected else camera_error
    payload["device"] = device.type.upper() if device is not None else "CPU"
    return jsonify(payload)


@app.route("/set_conf", methods=["POST"])
def set_confidence():
    global conf_thres
    data = request.get_json(silent=True) or {}
    val = float(data.get("confidence", 0.7))
    conf_thres = max(0.05, min(0.99, val))
    return jsonify({"status": "ok", "confidence": conf_thres})


@app.route("/detect_image", methods=["POST"])
def detect_image():
    """Run mask detection on an uploaded image file (useful when no camera is present)."""
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400

    file = request.files["image"]
    raw = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"status": "error", "message": "Invalid or unsupported image file."}), 400

    annotated, counts, inf_ms = run_inference(frame)
    update_stats(counts, inf_ms, fps_value=0.0)

    ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return jsonify({"status": "error", "message": "Failed to encode output image."}), 500

    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return jsonify({
        "status": "ok",
        "image": f"data:image/jpeg;base64,{encoded}",
        "counts": counts,
        "total": sum(counts.values()),
        "inference_ms": inf_ms,
    })


atexit.register(release_camera)


if __name__ == "__main__":
    print("=" * 52)
    print("  YOLOv7 Face Mask Detection - Web UI")
    print("  By Mohammed Swelem")
    print("=" * 52)
    print()
    print("[*] Loading YOLOv7 model...")
    if not load_model():
        print("[ERROR] Could not load model. Exiting.")
        sys.exit(1)

    print("[*] Checking for connected cameras...")
    try_open_camera()
    print()
    print("[*] Web UI ready at: http://127.0.0.1:5000")
    print("[*] Press Ctrl+C to stop the server.")
    print()

    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
