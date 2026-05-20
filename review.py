#!/usr/bin/env python3
"""
Launch labelImg in YOLO mode on an auto-labeled staging directory.

Run this on the HOST (not inside Docker), since labelImg is a GUI app.

Usage:
    python3 review.py /path/to/staging_dir
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

DEFAULT_LABELIMG = "/home/navflex/Code/labelimg_venv/bin/labelImg"


def main():
    ap = argparse.ArgumentParser(description="Launch labelImg on a staging dir")
    ap.add_argument("staging", help="Staging directory produced by label.py")
    ap.add_argument("--labelimg", default=DEFAULT_LABELIMG,
                    help=f"Path to labelImg binary (default: {DEFAULT_LABELIMG})")
    args = ap.parse_args()

    if Path("/.dockerenv").exists():
        print("review.py must run on the HOST, not inside the Docker container.")
        print("labelImg is a GUI app and needs the host's Qt/OpenGL libraries.")
        print("\nExit the container (Ctrl+D) and run this command from the host shell.")
        sys.exit(1)

    staging = Path(args.staging).resolve()
    images = staging / "images"
    labels = staging / "labels"
    classes = staging / "classes.txt"

    missing = [p for p in (images, labels, classes) if not p.exists()]
    if missing:
        print("Staging dir is missing required files:")
        for p in missing:
            print(f"  {p}")
        print("\nRun label.py first to create the staging dir.")
        sys.exit(1)

    labelimg_bin = args.labelimg
    if not Path(labelimg_bin).is_file():
        fallback = shutil.which("labelImg")
        if fallback:
            labelimg_bin = fallback
        else:
            print(f"labelImg binary not found at {args.labelimg}")
            print("Install with: pip install labelImg")
            print("Or pass --labelimg /path/to/labelImg")
            sys.exit(1)

    cmd = [labelimg_bin, str(images), str(classes), str(labels)]
    print(f"Launching: {' '.join(cmd)}")
    print()
    print("In labelImg:")
    print("  - Toggle save format to YOLO if not already (button on left toolbar cycles)")
    print("  - Ctrl+S to save; images auto-advance with D / A")
    print("  - View menu > 'Auto Save mode' saves on every image change")
    print()
    sys.stdout.flush()

    os.execvp(labelimg_bin, cmd)


if __name__ == "__main__":
    main()
