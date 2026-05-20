#!/usr/bin/env python3
"""
Extract every Nth image from a ROS1 bag when /af_status_broadcast conditions are met.

Conditions (all optional, combined with AND):
  - --picking-only          is_picking True (action_states[0].actionType contains "PICKING")
  - --min-dist / --max-dist dist_to_goal (pathStatus JSON) within bounds

Images are sampled after filtering: of the messages that pass the filter,
every Nth one is saved to --output.

Run this INSIDE the noetic ROS1 container (needs rosbag + cv_bridge):
    docker compose -f /home/navflex/Code/robot_commissioning/docker-compose.yml \\
        exec noetic-base bash
    source /opt/ros/noetic/setup.bash
    python3 extract_bag.py --bag /home/navflex/Code/rosbags/filtered_rgb.bag \\
        --output /home/navflex/Code/sam-yolo-labeler/extracted/ \\
        --every-nth 10 --picking-only --min-dist 0.5 --max-dist 5.0
"""
import argparse
import json
from pathlib import Path

import cv2
import rosbag
from cv_bridge import CvBridge

DEFAULT_STATUS_TOPIC = "/af_status_broadcast"
DEFAULT_IMAGE_TOPIC = "/cam3/color/image_raw"


def is_picking(status_msg):
    """action_states[0].actionType contains 'PICKING'."""
    if status_msg is None:
        return False
    action_states = getattr(status_msg, "action_states", None)
    if not action_states:
        return False
    action_type = getattr(action_states[0], "actionType", "") or ""
    return "PICKING" in action_type


def get_dist_to_goal(status_msg):
    """Parse dist_to_goal from info[type=internal].pathStatus JSON. None if missing."""
    if status_msg is None:
        return None
    for info in getattr(status_msg, "info", None) or []:
        if getattr(info, "infoType", "") != "internal":
            continue
        for ref in getattr(info, "infoReferences", None) or []:
            if getattr(ref, "referenceKey", "") == "pathStatus":
                try:
                    data = json.loads(ref.referenceValue)
                    val = data.get("dist_to_goal")
                    return None if val is None else float(val)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
    return None


def main():
    ap = argparse.ArgumentParser(description="Extract filtered images from a ROS1 bag")
    ap.add_argument("--bag", required=True, help="Path to .bag file")
    ap.add_argument("--output", required=True, help="Output directory for .jpg images")
    ap.add_argument("--every-nth", type=int, default=10,
                    help="Keep every Nth matching image (default: 10)")
    ap.add_argument("--min-dist", type=float, default=0.0,
                    help="Min dist_to_goal inclusive (default: 0.0)")
    ap.add_argument("--max-dist", type=float, default=float("inf"),
                    help="Max dist_to_goal inclusive (default: inf)")
    ap.add_argument("--picking-only", action="store_true",
                    help="Only save frames where is_picking is True")
    ap.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC,
                    help=f"Image topic (default: {DEFAULT_IMAGE_TOPIC})")
    ap.add_argument("--status-topic", default=DEFAULT_STATUS_TOPIC,
                    help=f"Status topic (default: {DEFAULT_STATUS_TOPIC})")
    ap.add_argument("--limit", type=int, default=None,
                    help="Stop after N saved images (useful for testing)")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    bridge = CvBridge()
    current_status = None
    n_image_seen = 0
    n_match = 0
    n_saved = 0

    print(f"Bag:         {args.bag}")
    print(f"Image topic: {args.image_topic}")
    print(f"Filter: every_nth={args.every_nth} picking_only={args.picking_only} "
          f"dist_to_goal in [{args.min_dist}, {args.max_dist}]")

    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[args.status_topic, args.image_topic]):
            if topic == args.status_topic:
                current_status = msg
                continue

            n_image_seen += 1

            if current_status is None:
                continue
            if args.picking_only and not is_picking(current_status):
                continue
            dist = get_dist_to_goal(current_status)
            if dist is None:
                continue
            if dist < args.min_dist or dist > args.max_dist:
                continue

            n_match += 1
            if (n_match - 1) % args.every_nth != 0:
                continue

            try:
                cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as e:
                print(f"  [!] cv_bridge failed at t={t.to_sec():.3f}: {e}")
                continue

            name = f"{t.to_nsec():019d}.jpg"
            cv2.imwrite(str(out / name), cv_image)
            n_saved += 1

            if n_saved % 25 == 0:
                print(f"  saved {n_saved}  (images_seen={n_image_seen} matched={n_match})")

            if args.limit is not None and n_saved >= args.limit:
                print(f"\nReached --limit={args.limit}, stopping.")
                break

    print("\nDone.")
    print(f"Images in bag: {n_image_seen}")
    print(f"Matched:       {n_match}")
    print(f"Saved:         {n_saved}  (every {args.every_nth}th of matched)")
    print(f"Output:        {out.resolve()}")


if __name__ == "__main__":
    main()
