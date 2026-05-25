import sys
import os
import math
import cv2
from ultralytics import YOLO


# ── Setup ──

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "best.pt")

# Class names — 
CLASS_NAMES = ['With Helmet', 'Without Helmet']

# Box colors (BGR format for OpenCV)
COLOR_GREEN  = (0, 200, 0)    # green  = helmet worn
COLOR_RED    = (0, 0, 255)    # red    = no helmet
COLOR_ORANGE = (0, 165, 255)  # orange = corner accent

# Minimum confidence to show a detection (0.0 – 1.0)
MIN_CONFIDENCE = 0.30

# YOLO inference image size
INFER_SIZE_IMAGE = 416   # balanced quality/speed for images
INFER_SIZE_VIDEO = 320   # smaller = faster for video frames

# Max dimension for video frames before inference (downscale large videos)
MAX_VIDEO_DIM = 720

# Process every Nth frame in video mode (1 = every frame, 2 = every other frame, etc.)
# Higher value = much faster processing, slightly lower temporal accuracy
FRAME_SKIP = 4

# Corner-rect arm length as a fraction of the shorter box side
CORNER_RATIO = 0.20


# ── Drawing Helpers ────

def draw_corner_rect(image, x1, y1, x2, y2, color, thickness=2):
    """Draw four L-shaped corners instead of a full rectangle (cvzone-style)."""
    arm = max(8, int(min(x2 - x1, y2 - y1) * CORNER_RATIO))
    pts = [
        # top-left
        ((x1, y1 + arm), (x1, y1), (x1 + arm, y1)),
        # top-right
        ((x2 - arm, y1), (x2, y1), (x2, y1 + arm)),
        # bottom-right
        ((x2, y2 - arm), (x2, y2), (x2 - arm, y2)),
        # bottom-left
        ((x1 + arm, y2), (x1, y2), (x1, y2 - arm)),
    ]
    for p1, corner, p2 in pts:
        cv2.line(image, p1, corner, color, thickness)
        cv2.line(image, corner, p2, color, thickness)


def draw_label(image, text, x, y, bg_color, text_color=(255, 255, 255),
               font_scale=0.55, thickness=1):
    """Draw a filled label rectangle with text above the bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    rx1 = x
    ry1 = max(0, y - th - baseline - pad * 2)
    rx2 = x + tw + pad * 2
    ry2 = max(th + baseline + pad * 2, y)
    cv2.rectangle(image, (rx1, ry1), (rx2, ry2), bg_color, cv2.FILLED)
    cv2.putText(image, text, (rx1 + pad, ry2 - baseline - pad),
                font, font_scale, text_color, thickness, cv2.LINE_AA)


# ── Load Model ───

def load_model():
    """Load the YOLOv8 model from disk and fuse layers for speed."""
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}", file=sys.stderr)
        sys.exit(1)
    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    model.fuse()  # fuse Conv+BatchNorm layers → fewer ops per inference
    return model


# ── Draw Detections 

def draw_detections(image, results):
    """
    Draw bounding boxes and labels on the image for every detection found.
    Green = helmet worn  |  Red = no helmet
    """
    helmet_count = 0
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = math.ceil(box.conf[0] * 100) / 100
            class_id   = int(box.cls[0])
            label      = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class {class_id}"

            if confidence < MIN_CONFIDENCE:
                continue
                
            if class_id == 0:
                helmet_count += 1

            color = COLOR_GREEN if class_id == 0 else COLOR_RED

            # Orange corner rectangle (decorative) + colored box outline
            draw_corner_rect(image, x1, y1, x2, y2, COLOR_ORANGE, thickness=3)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)

            # Label above the box
            draw_label(image, f"{label}  {confidence:.2f}", x1, y1, color)

    return image, helmet_count


# ── Image Detection 

def process_image(model, input_path, output_path):
    """Run detection on one image and save the annotated result."""
    image = cv2.imread(input_path)
    if image is None:
        print(f"[ERROR] Could not read image: {input_path}", file=sys.stderr)
        sys.exit(2)

    results = model(image, imgsz=INFER_SIZE_IMAGE, verbose=False)
    image, helmet_count = draw_detections(image, results)
    
    print(f"[HELMET_COUNT] {helmet_count}", flush=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not cv2.imwrite(output_path, image):
        print(f"[ERROR] Could not save output image: {output_path}", file=sys.stderr)
        sys.exit(3)

    print(f"[OK] Image saved → {output_path}")


# ── Video Detection 

def process_video(model, input_path, output_path):
    """
    Run detection frame-by-frame on a video and save the annotated output.

    Performance tricks:
      - Skips every FRAME_SKIP-1 frames (processes every Nth frame)
      - Uses smaller inference size (INFER_SIZE_VIDEO) for speed
      - Carries forward the last detection result for skipped frames
      - Uses FFmpeg ultrafast preset for quick H.264 re-encoding
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {input_path}", file=sys.stderr)
        sys.exit(2)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Downscale large videos for speed — output will match this smaller size
    scale = 1.0
    out_w, out_h = width, height
    if max(width, height) > MAX_VIDEO_DIM:
        scale = MAX_VIDEO_DIM / max(width, height)
        out_w = int(width * scale)
        out_h = int(height * scale)
        # Make dimensions even (required by most codecs)
        out_w = out_w if out_w % 2 == 0 else out_w + 1
        out_h = out_h if out_h % 2 == 0 else out_h + 1
        print(f"[INFO] Downscaling {width}x{height} → {out_w}x{out_h} for speed")

    print(f"[INFO] Video: {width}x{height} @ {fps:.1f}fps  ({total_frames} frames)")
    print(f"[INFO] Processing every {FRAME_SKIP} frame(s) for speed…")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    temp_output = output_path.replace(".mp4", "_raw.mp4")

    writer = cv2.VideoWriter(
        temp_output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )

    frame_count   = 0
    last_results  = []   # carry forward detections for skipped frames
    max_helmet_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Resize frame if video is large
        if scale < 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        # Only run YOLO inference on every Nth frame
        if frame_count % FRAME_SKIP == 0:
            last_results = model(frame, imgsz=INFER_SIZE_VIDEO, verbose=False)

        annotated, helmet_count = draw_detections(frame.copy(), last_results)
        if helmet_count > max_helmet_count:
            max_helmet_count = helmet_count
            
        writer.write(annotated)
        frame_count += 1

        # Print progress every 50 frames
        if frame_count % 50 == 0:
            pct = (frame_count / total_frames * 100) if total_frames > 0 else 0
            print(f"[INFO] Progress: {frame_count}/{total_frames} frames ({pct:.0f}%)")

    cap.release()
    writer.release()
    print(f"[INFO] Raw video written ({frame_count} frames). Re-encoding for browser…")
    print(f"[HELMET_COUNT] {max_helmet_count}", flush=True)

    if _re_encode_for_browser(temp_output, output_path):
        try:
            os.remove(temp_output)
        except OSError:
            pass
        print(f"[OK] Video saved (H.264 ultrafast) → {output_path}")
    else:
        print("[WARN] FFmpeg not found — output may not play in all browsers.")
        os.replace(temp_output, output_path)
        print(f"[OK] Video saved (mp4v fallback) → {output_path}")


def _re_encode_for_browser(input_path, output_path):
    """Re-encode video as H.264 using FFmpeg ultrafast preset. Returns True on success."""
    import subprocess
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", input_path,
                "-vcodec", "libx264",
                "-preset", "ultrafast",   # ← fastest encoding, bigger file but much quicker
                "-crf", "28",             # ← quality (18=high, 28=acceptable, 35=low)
                "-acodec", "aac",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",  # ← allows streaming before full download
                output_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,  # 10 minutes max
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False
    except subprocess.TimeoutExpired:
        print("[WARN] FFmpeg timed out after 10 minutes.", file=sys.stderr)
        return False


# ── Webcam Frame Detection 

def process_frame(model, input_path, output_path):
    """Process a single webcam-captured frame (same pipeline as image)."""
    process_image(model, input_path, output_path)


# ── Entry Point 

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage: python my_script.py <input_path> <output_path> [image|video|frame]",
            file=sys.stderr,
        )
        sys.exit(1)

    input_path  = sys.argv[1]
    output_path = sys.argv[2]
    mode        = sys.argv[3].lower() if len(sys.argv) > 3 else "image"

    print(f"[INFO] Mode:   {mode}")
    print(f"[INFO] Input:  {input_path}")
    print(f"[INFO] Output: {output_path}")

    model = load_model()
    print("[INFO] Model loaded — running detection…")

    if mode == "video":
        process_video(model, input_path, output_path)
    elif mode in ("frame", "webcam"):
        process_frame(model, input_path, output_path)
    else:
        process_image(model, input_path, output_path)
