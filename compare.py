#!/usr/bin/env python3
"""
Side-by-side comparison of SAM 3 and YOLOv7 detections on a single image.

Usage:
    python3 compare.py /path/to/image.jpg
    python3 compare.py /path/to/image.jpg --output /path/to/result.jpg
    python3 compare.py /path/to/image.jpg --confidence 0.3
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

CLASSES = ["pallet", "cart", "box_trailer", "curtain_trailer", "container", "airbag"]

SAM_COLOR = (0, 200, 0)   # green (BGR)
YOLO_COLOR = (230, 100, 0) # blue (BGR)

YOLO_SRC = "/home/navflex/catkin_ws/src/yolov7-ros/src"
YOLO_WEIGHTS = "/home/navflex/catkin_ws/src/yolov7-ros/weights/yolov7-full-20250409.pt"


def run_sam3(image_path, confidence, prompts=None):
    """Run SAM 3 concept detection. If prompts is None, queries all known classes."""
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    pil_img = Image.open(image_path).convert("RGB")
    W, H = pil_img.size

    query_classes = prompts if prompts else CLASSES
    detections = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(pil_img)
        for cls_name in query_classes:
            try:
                output = processor.set_text_prompt(state=state, prompt=cls_name)
            except Exception as e:
                print(f"  [!] SAM3 failed on '{cls_name}': {e}")
                continue

            boxes = output.get("boxes")
            scores = output.get("scores")
            if boxes is None or len(boxes) == 0 or scores is None:
                continue

            boxes_np = boxes.cpu().float().numpy()
            scores_np = scores.cpu().float().numpy()
            for box, score in zip(boxes_np, scores_np):
                s = float(score)
                if s >= confidence:
                    detections.append((cls_name, s, box[:4].tolist()))

    # Free VRAM before YOLO loads
    del model, processor
    torch.cuda.empty_cache()

    return detections


def run_yolo(image_path, weights, confidence):
    """Run YOLOv7 inference."""
    if YOLO_SRC not in sys.path:
        sys.path.insert(0, YOLO_SRC)

    # YOLOv7 checkpoints contain numpy objects; allow them in torch.load
    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})

    # yolov7's attempt_download lowercases the path (utils/google_utils.py:21),
    # which breaks loading from any path containing uppercase letters. Patch it out
    # since we always pass an explicit local weights file.
    from models import experimental
    experimental.attempt_download = lambda *a, **kw: None
    from models.experimental import attempt_load
    from utils.datasets import letterbox
    from utils.general import non_max_suppression, scale_coords

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = attempt_load(weights, map_location=device)
    torch.load = _orig_load  # restore
    model.eval()
    stride = int(model.stride.max())
    names = model.names if hasattr(model, "names") else CLASSES

    img0 = cv2.imread(str(image_path))
    img = letterbox(img0, new_shape=640, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    with torch.no_grad():
        pred = model(img)[0]
    pred = non_max_suppression(pred, conf_thres=confidence, iou_thres=0.45)

    detections = []
    det = pred[0]
    if det is not None and len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape)
        for *xyxy, conf, cls in det:
            cls_id = int(cls)
            cls_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
            detections.append((cls_name, float(conf), [float(v) for v in xyxy]))

    del model
    torch.cuda.empty_cache()

    return detections


def draw_boxes(img, detections, color, thickness=2):
    """Draw bounding boxes with small confidence labels."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.35
    for cls_name, score, box in detections:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = f"{score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, label, (x1 + 1, y1 - 2), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_legend(img, detections, color, title):
    """Draw a compact legend in the top-left corner."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Count per class
    counts = {}
    for cls_name, score, _ in detections:
        counts[cls_name] = counts.get(cls_name, 0) + 1
    parts = [f"{title}:"] + [f"{cls} x{n}" for cls, n in counts.items()]
    text = "  ".join(parts)
    (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
    cv2.rectangle(img, (4, 4), (tw + 10, th + 10), (0, 0, 0), -1)
    cv2.putText(img, text, (6, th + 6), font, 0.45, color, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description="Compare SAM 3 vs YOLOv7 detections")
    ap.add_argument("image", help="Input image path")
    ap.add_argument("--prompt", default=None,
                    help="SAM 3 text prompts (comma-separated). Default: all known classes")
    ap.add_argument("--weights", default=YOLO_WEIGHTS, help="YOLOv7 weights path")
    ap.add_argument("--confidence", type=float, default=0.25, help="Detection threshold")
    ap.add_argument("--output", default=None, help="Output path (default: <image>_compare.jpg)")
    args = ap.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = image_path.parent / f"{image_path.stem}_compare.jpg"

    img = cv2.imread(str(image_path))
    H, W = img.shape[:2]

    # --- SAM 3 ---
    prompts = None
    if args.prompt:
        prompts = [t.strip() for t in args.prompt.split(",") if t.strip()]
        print(f"SAM 3 prompts: {prompts}")
    print("Running SAM 3...")
    sam_dets = run_sam3(image_path, args.confidence, prompts)
    print(f"  {len(sam_dets)} detections:")
    for cls, score, _ in sam_dets:
        print(f"    {cls}: {score:.3f}")

    # --- YOLOv7 ---
    print("\nRunning YOLOv7...")
    yolo_dets = run_yolo(image_path, args.weights, args.confidence)
    print(f"  {len(yolo_dets)} detections:")
    for cls, score, _ in yolo_dets:
        print(f"    {cls}: {score:.3f}")

    # --- Visualization ---
    img_sam = img.copy()
    img_yolo = img.copy()

    draw_boxes(img_sam, sam_dets, SAM_COLOR)
    draw_boxes(img_yolo, yolo_dets, YOLO_COLOR)
    draw_legend(img_sam, sam_dets, SAM_COLOR, "SAM3")
    draw_legend(img_yolo, yolo_dets, YOLO_COLOR, "YOLOv7")

    # Side by side with thin separator
    sep = np.ones((H, 3, 3), dtype=np.uint8) * 80
    canvas = np.hstack([img_sam, sep, img_yolo])

    cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"\nSaved comparison to: {output_path}")


if __name__ == "__main__":
    main()
