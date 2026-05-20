# sam-yolo-labeler

Iteratively improve a YOLO model by auto-labeling images, reviewing in labelImg, and retraining.

```
images/  ->  label.py  ->  review.py  ->  finalize.py  ->  data.yaml  ->  YOLO train
```

Round 1 bootstraps with SAM 3 (zero-shot). Later rounds use the last YOLO checkpoint, which is
faster and better on domain data.

## Setup

```bash
cd /home/navflex/Code/sam-yolo-labeler

# Build the container (first time only, ~5 min)
docker compose build

# Start an interactive shell in the container
docker compose run labeler

# Authenticate with HuggingFace (first time only, inside the container)
# Requires requesting access at https://huggingface.co/facebook/sam3
hf auth login
```

The SAM 3 checkpoint (~3.5 GB) downloads on first inference and caches to
`~/.cache/huggingface` on the host.

LabelImg runs on the host (GUI). It's expected at
`/home/navflex/Code/labelimg_venv/bin/labelImg`.

## Workflow

### 0. (Optional) Extract images from ROS1 bags

`extract_bag.py` pulls every Nth image from a `.bag` file when
`/af_status_broadcast` matches your filter (e.g. is_picking, dist_to_goal range).

Run inside the **noetic-base** container (needs ROS1 `rosbag` + `cv_bridge`):

```bash
docker compose -f /home/navflex/Code/robot_commissioning/docker-compose.yml \
    exec noetic-base bash
source /opt/ros/noetic/setup.bash
cd /home/navflex/Code/sam-yolo-labeler
```

Single bag:

```bash
python3 extract_bag.py \
  --bag /home/navflex/Code/rosbags/jh_pallets/rosbag_data/2026-04-23-11-12-43_0.bag \
  --output /home/navflex/Code/sam-yolo-labeler/extracted/jh_pallets \
  --every-nth 10 --picking-only --min-dist 0.5 --max-dist 5.0
```

Whole directory of bags (skip `.orig.bag` reindex artifacts):

```bash
OUT=/home/navflex/Code/sam-yolo-labeler/extracted/jh_pallets
for bag in /home/navflex/Code/rosbags/jh_pallets/rosbag_data/*.bag; do
  case "$bag" in *.orig.bag) continue ;; esac
  echo "=== $bag ==="
  python3 extract_bag.py --bag "$bag" --output "$OUT" \
    --every-nth 10 --picking-only --min-dist 0.5 --max-dist 5.0
done
```

Output filenames are nanosecond timestamps, so multiple bags can share one
output dir without collisions. `--every-nth` is per-bag, not global.

| Flag | Default | Description |
|------|---------|-------------|
| `--bag` | required | input `.bag` path |
| `--output` | required | output dir for `.jpg` |
| `--every-nth` | 10 | keep every Nth matching image |
| `--picking-only` | off | only when action_states[0].actionType contains "PICKING" |
| `--min-dist` / `--max-dist` | 0 / inf | dist_to_goal bounds (meters) |
| `--image-topic` | `/cam3/color/image_raw` | image topic |
| `--status-topic` | `/af_status_broadcast` | status topic |
| `--limit` | none | stop after N saved (testing) |

### 1. Auto-label a folder of images

Run inside the Docker container (needs GPU).

```bash
# Round 1: SAM 3 bootstrap
python3 label.py \
  --images /data/round1 \
  --output /staging/round1 \
  --labeler sam \
  --prompt "pallet,cart,container"

# Round 2+: use last YOLO weights
python3 label.py \
  --images /data/round2 \
  --output /staging/round2 \
  --labeler yolo \
  --weights /home/navflex/catkin_ws/src/yolov7-ros/weights/yolov7-full-20250409.pt
```

Output is a FLAT staging directory (no train/val split yet):

```
/staging/round1/
  images/         # all images copied in
  labels/         # one .txt per image (empty = no detections)
  classes.txt     # for labelImg
  _meta.json      # labeler, weights, confidence, timestamp
```

### 2. Review in labelImg

Run on the HOST.

```bash
python3 review.py /staging/round1
```

This launches labelImg pointed at the staging dir. In labelImg:

- Check that save format is set to YOLO (the button on the left toolbar cycles between PascalVOC / YOLO / CreateML).
- Step through images with `D` (next) and `A` (previous).
- Fix false positives, add missed objects, `Ctrl+S` to save.
- View menu > Auto Save mode saves on every image change.

Labels save back into `/staging/round1/labels/` in place.

### 3. Finalize into a train/val dataset

Run inside the container or on the host (no GPU needed).

```bash
python3 finalize.py /staging/round1 --output /datasets/round1 --val-split 0.2
```

Produces:

```
/datasets/round1/
  images/train/  images/val/
  labels/train/  labels/val/
  data.yaml
  _meta.json
```

Pass `data.yaml` to yolov7 train.py to retrain. The new weights feed round 2's label.py.

## Classes

Hardcoded to match `yolov7-ros/class_labels/custom_w_airbag.txt`:

| ID | Class |
|----|-------|
| 0  | pallet |
| 1  | cart |
| 2  | box_trailer |
| 3  | curtain_trailer |
| 4  | container |
| 5  | airbag |

To add or remove classes, edit `CLASSES` at the top of `label.py` and update the yolov7 side to match.

## Reference

### label.py

| Flag | Default | Description |
|------|---------|-------------|
| `--images` | required | Input images directory (recursive) |
| `--output` | required | Flat staging directory to create |
| `--labeler` | `sam` | `sam` or `yolo` |
| `--prompt` | (required for sam) | comma-separated class names |
| `--weights` | (required for yolo) | path to yolov7 `.pt` |
| `--confidence` | 0.25 | detection score threshold |
| `--use-mask-bbox` | off | [sam] derive bbox from segmentation mask (tighter) |

### finalize.py

| Flag | Default | Description |
|------|---------|-------------|
| `--output` | required | output dataset directory |
| `--val-split` | 0.2 | validation fraction |
| `--seed` | 42 | shuffle seed |
| `--move` | off | move files instead of copy (destroys staging) |

## compare.py (single-image debugging)

Side-by-side SAM 3 vs YOLOv7 detections for sanity-checking on one image.

```bash
python3 compare.py /path/to/image.jpg --prompt "pallet" --confidence 0.25
```

| Flag | Default | Description |
|------|---------|-------------|
| `--prompt` | all 6 classes | SAM 3 text prompts (comma-separated, free-form) |
| `--weights` | `yolov7-full-20250409.pt` | YOLOv7 weights |
| `--confidence` | 0.25 | threshold (applied to both) |
| `--output` | `<input>_compare.jpg` | output image path |

Docker one-liner:

```bash
docker compose run --rm labeler -c \
  "python3 compare.py /path/to/image.jpg --prompt 'pallet' --confidence 0.15"
```

## Notes

- SAM 3 uses ~1.7 GB VRAM (bfloat16). YOLOv7 adds ~150 MB. Both fit on the RTX 4060 (8 GB).
- SAM 3 is zero-shot. A fine-tuned YOLO will outperform it on domain data, so use SAM for round 1 only.
- Images with zero detections produce an empty `.txt` file. Keep them: they're valid YOLO negatives.
- Container bind-mounts: `/home/navflex/DATA2`, `/home/navflex/Code`, `/home/navflex/catkin_ws`.
