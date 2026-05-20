#!/usr/bin/env python3
"""
Auto-label a folder of images for iterative YOLO dataset building.

Two labeler backends:
  - sam:  Meta SAM 3 concept detection (zero-shot, needs --prompt)
  - yolo: YOLOv7 inference using existing .pt weights

Output is a FLAT staging directory you can review with labelImg.
Run review.py to open the staging dir in labelImg, then finalize.py
to split into train/val and emit data.yaml.

Usage:
    # Round 1: SAM 3 bootstrap (no existing YOLO yet)
    python3 label.py --images /data/round1 --output /staging/round1 \\
        --labeler sam --prompt "pallet,cart,container"

    # Round 2+: use last YOLO weights (faster, domain-tuned)
    python3 label.py --images /data/round2 --output /staging/round2 \\
        --labeler yolo --weights /path/to/yolov7-best.pt

First-time SAM setup (once):
    hf auth login   # requires access to facebook/sam3
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Must match yolov7-ros/class_labels/custom_w_airbag.txt (0-indexed).
CLASSES = ["pallet", "cart", "box_trailer", "curtain_trailer", "container", "airbag"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

YOLO_SRC = "/home/navflex/catkin_ws/src/yolov7-ros/src"


def find_images(path):
    return sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in IMG_EXTS)


def parse_prompt(text):
    """'pallet, box_trailer' -> {'pallet': 0, 'box trailer': 2}"""
    mapping = {}
    for raw in text.split(","):
        term = raw.strip().lower().replace("_", " ")
        if not term:
            continue
        for i, cls in enumerate(CLASSES):
            if term == cls.replace("_", " "):
                mapping[term] = i
                break
        else:
            print(f"  [!] '{raw.strip()}' not in known classes: {CLASSES}")
    return mapping


def xyxy_to_yolo(x1, y1, x2, y2, W, H):
    """Pixel xyxy -> normalized YOLO cxcywh."""
    cx = (x1 + x2) / 2 / W
    cy = (y1 + y2) / 2 / H
    w = abs(x2 - x1) / W
    h = abs(y2 - y1) / H
    return tuple(max(0.0, min(1.0, v)) for v in (cx, cy, w, h))


def mask_to_bbox(mask_np):
    """Tight bbox from binary mask. Returns (x1, y1, x2, y2) or None."""
    ys, xs = np.where(mask_np)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


# ---- SAM 3 backend --------------------------------------------------------

def load_sam3():
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    return model, processor


def detect_sam3(processor, pil_img, class_map, confidence, use_mask_bbox):
    """Return list of (class_id, x1, y1, x2, y2) in pixel space."""
    results = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(pil_img)
        for term, class_id in class_map.items():
            try:
                output = processor.set_text_prompt(state=state, prompt=term)
            except Exception as e:
                print(f"  [!] SAM failed on '{term}': {e}")
                continue
            boxes = output.get("boxes")
            scores = output.get("scores")
            masks = output.get("masks")
            if boxes is None or len(boxes) == 0 or scores is None:
                continue
            boxes_np = boxes.cpu().float().numpy()
            scores_np = scores.cpu().float().numpy()
            masks_np = masks.cpu().float().numpy() if (use_mask_bbox and masks is not None) else None

            for det_idx, (box, score) in enumerate(zip(boxes_np, scores_np)):
                score_val = float(score) if np.ndim(score) == 0 else float(score[0])
                if score_val < confidence:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                if masks_np is not None and det_idx < len(masks_np):
                    mask = masks_np[det_idx]
                    if mask.ndim == 3:
                        mask = mask[0]
                    tight = mask_to_bbox(mask > 0.5)
                    if tight is not None:
                        x1, y1, x2, y2 = [float(v) for v in tight]
                results.append((class_id, x1, y1, x2, y2))
    return results


# ---- YOLOv7 backend -------------------------------------------------------

def load_yolov7(weights):
    if YOLO_SRC not in sys.path:
        sys.path.insert(0, YOLO_SRC)
    # yolov7 checkpoints contain numpy objects; allow them in torch.load.
    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
    # yolov7's attempt_download lowercases the path (utils/google_utils.py:21),
    # breaking any weights path that contains uppercase letters. Patch it out
    # since we always pass an explicit local file.
    from models import experimental
    experimental.attempt_download = lambda *a, **kw: None
    from models.experimental import attempt_load
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = attempt_load(weights, map_location=device)
    torch.load = _orig_load
    model.eval()
    return model, device


def detect_yolov7(model, device, pil_img, confidence, iou=0.45, imgsz=640):
    import cv2
    from utils.datasets import letterbox
    from utils.general import non_max_suppression, scale_coords

    img0 = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    stride = int(model.stride.max())
    img = letterbox(img0, new_shape=imgsz, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0
    if img.ndim == 3:
        img = img.unsqueeze(0)
    with torch.no_grad():
        pred = model(img)[0]
    pred = non_max_suppression(pred, conf_thres=confidence, iou_thres=iou)
    results = []
    det = pred[0]
    if det is not None and len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape)
        for *xyxy, conf, cls in det:
            cls_id = int(cls)
            if cls_id >= len(CLASSES):
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            results.append((cls_id, x1, y1, x2, y2))
    return results


# ---- Pipeline -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Auto-label for iterative YOLO training")
    ap.add_argument("--images", required=True, help="Input images directory")
    ap.add_argument("--output", required=True, help="Output staging directory (flat)")
    ap.add_argument("--labeler", choices=("sam", "yolo"), default="sam",
                    help="Labeler backend (default: sam)")
    ap.add_argument("--prompt", default=None,
                    help="[sam] comma-separated classes, required for sam")
    ap.add_argument("--weights", default=None,
                    help="[yolo] path to yolov7 .pt weights, required for yolo")
    ap.add_argument("--confidence", type=float, default=0.25,
                    help="Score threshold (default: 0.25)")
    ap.add_argument("--use-mask-bbox", action="store_true",
                    help="[sam] derive bbox from segmentation mask (tighter)")
    args = ap.parse_args()

    if args.labeler == "sam" and not args.prompt:
        ap.error("--prompt is required when --labeler sam")
    if args.labeler == "yolo" and not args.weights:
        ap.error("--weights is required when --labeler yolo")

    images = find_images(args.images)
    if not images:
        print(f"No images found in {args.images}")
        return
    print(f"Found {len(images)} images")

    out = Path(args.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    # classes.txt so labelImg can read labels in YOLO mode.
    classes_text = "\n".join(CLASSES) + "\n"
    (out / "classes.txt").write_text(classes_text)
    (out / "labels" / "classes.txt").write_text(classes_text)

    # --- Load chosen backend ---
    if args.labeler == "sam":
        class_map = parse_prompt(args.prompt)
        if not class_map:
            print(f"No valid classes in --prompt. Known: {CLASSES}")
            return
        print("Classes to detect:")
        for term, cid in class_map.items():
            print(f"  '{term}' -> class {cid} ({CLASSES[cid]})")
        print("\nLoading SAM 3...")
        _, processor = load_sam3()
        detect = lambda pil: detect_sam3(
            processor, pil, class_map, args.confidence, args.use_mask_bbox
        )
    else:
        print(f"\nLoading YOLOv7 from {args.weights}...")
        model, device = load_yolov7(args.weights)
        detect = lambda pil: detect_yolov7(model, device, pil, args.confidence)

    # --- Run over images ---
    total_det = 0
    for idx, img_path in enumerate(images):
        pil = Image.open(img_path).convert("RGB")
        W, H = pil.size

        dets = detect(pil)
        lines = []
        for class_id, x1, y1, x2, y2 in dets:
            cx, cy, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, W, H)
            if bw > 0 and bh > 0:
                lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                total_det += 1

        dest = out / "images" / img_path.name
        if not dest.exists():
            shutil.copy2(img_path, dest)

        label_file = out / "labels" / (img_path.stem + ".txt")
        label_file.write_text("\n".join(lines) + ("\n" if lines else ""))

        if (idx + 1) % 10 == 0 or idx == len(images) - 1:
            print(f"  [{idx + 1}/{len(images)}] total detections: {total_det}")

    meta = {
        "labeler": args.labeler,
        "weights": args.weights,
        "prompt": args.prompt,
        "confidence": args.confidence,
        "use_mask_bbox": args.use_mask_bbox,
        "source_images": str(Path(args.images).resolve()),
        "num_images": len(images),
        "num_detections": total_det,
        "classes": CLASSES,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\nDone: {total_det} detections across {len(images)} images")
    print(f"Staging:   {out.resolve()}")
    print(f"Next step: python3 review.py {out.resolve()}")


if __name__ == "__main__":
    main()
