#!/usr/bin/env python3
"""
Take a reviewed staging dir and emit a YOLO-format training dataset
with train/val split and data.yaml.

Usage:
    python3 finalize.py /path/to/staging --output /path/to/dataset
"""
import argparse
import json
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def main():
    ap = argparse.ArgumentParser(
        description="Finalize a reviewed staging dir into a train/val YOLO dataset"
    )
    ap.add_argument("staging", help="Staging directory (images/, labels/, classes.txt)")
    ap.add_argument("--output", required=True, help="Output dataset directory")
    ap.add_argument("--val-split", type=float, default=0.2,
                    help="Validation fraction (default: 0.2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--move", action="store_true",
                    help="Move files instead of copy (destroys staging)")
    args = ap.parse_args()

    staging = Path(args.staging).resolve()
    images_dir = staging / "images"
    labels_dir = staging / "labels"
    classes_file = staging / "classes.txt"
    missing = [p for p in (images_dir, labels_dir, classes_file) if not p.exists()]
    if missing:
        print("Staging dir is missing:")
        for p in missing:
            print(f"  {p}")
        return

    classes = [c for c in classes_file.read_text().splitlines() if c.strip()]
    if not classes:
        print(f"No classes in {classes_file}")
        return

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        print(f"No images found in {images_dir}")
        return

    random.seed(args.seed)
    shuffled = list(images)
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_split)) if len(shuffled) > 1 else 0
    val_set = set(shuffled[:n_val])

    out = Path(args.output).resolve()
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    transfer = shutil.move if args.move else shutil.copy2
    n_train = n_val_actual = 0
    for img in images:
        split = "val" if img in val_set else "train"
        label = labels_dir / (img.stem + ".txt")
        img_dest = out / "images" / split / img.name
        label_dest = out / "labels" / split / (img.stem + ".txt")

        transfer(str(img), str(img_dest))
        if label.exists():
            transfer(str(label), str(label_dest))
        else:
            label_dest.write_text("")

        if split == "val":
            n_val_actual += 1
        else:
            n_train += 1

    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"train: {out}/images/train\n"
        f"val: {out}/images/val\n"
        f"nc: {len(classes)}\n"
        f"names: {classes}\n"
    )

    meta_src = staging / "_meta.json"
    if meta_src.exists():
        meta = json.loads(meta_src.read_text())
        meta["finalized_from"] = str(staging)
        meta["train_count"] = n_train
        meta["val_count"] = n_val_actual
        (out / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Train: {n_train}  Val: {n_val_actual}  (total: {len(images)})")
    print(f"Dataset: {out}")
    print(f"Config:  {yaml_path}")


if __name__ == "__main__":
    main()
