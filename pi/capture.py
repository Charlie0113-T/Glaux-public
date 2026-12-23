#!/usr/bin/env python3
"""Take training photos with the Pi's USB camera.

    python capture.py --test              one photo (test.jpg) to check the camera works
    python capture.py mug                 60 photos of the mug, one every half second, into photos/mug/
    python capture.py mug --web           same, with a live view in your browser to aim first
    python capture.py nothing --count 40  the empty desk, your hand, clutter: the "nothing" class

While it shoots, keep moving the object: turn it, tilt it, move it closer and further,
slide it around inside the square. Run each object two or three times with a different
background or light. Variety teaches the model more than extra copies of the same view.
"""
import argparse
import threading
import time
from pathlib import Path

import cv2

from camera import Camera, Preview, draw_overlay


def main():
    p = argparse.ArgumentParser(description="Take training photos with the USB camera.")
    p.add_argument("label", nargs="?", help="object name; becomes the folder name, e.g. mug")
    p.add_argument("--count", type=int, default=60, help="how many photos (default 60)")
    p.add_argument("--every", type=float, default=0.5, help="seconds between photos (default 0.5)")
    p.add_argument("--out", default="photos", help="folder to save into (default photos/)")
    p.add_argument("--source", default="0", help="camera number, default 0")
    p.add_argument("--test", action="store_true", help="save one photo as test.jpg and stop")
    p.add_argument("--web", action="store_true", help="live view in a browser, to aim before shooting")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    if not args.test and not args.label:
        p.error("say which object, e.g.  python capture.py mug")

    cam = Camera(args.source)
    try:
        if args.test:
            frame, _ = cam.read()
            cv2.imwrite("test.jpg", frame)
            print(f"Saved test.jpg ({frame.shape[1]} x {frame.shape[0]}). Open it to check focus and framing.")
            return
        out = Path(args.out) / args.label
        out.mkdir(parents=True, exist_ok=True)
        before = len(list(out.glob("*.jpg")))
        status = {"text": "aiming: press Enter in the terminal to start"}

        if args.web:
            preview = Preview(args.port)

            def feed():
                fid = 0
                while True:
                    frame, fid = cam.read(fid)
                    draw_overlay(frame, status["text"], "the square is what the model sees")
                    preview.show(frame)
                    time.sleep(0.05)

            threading.Thread(target=feed, daemon=True).start()
            input("Aim the camera, then press Enter to start shooting… ")
        else:
            for n in (3, 2, 1):
                print(f"starting in {n}…", flush=True)
                time.sleep(1)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        fid = 0
        for i in range(1, args.count + 1):
            frame, fid = cam.read(fid)
            cv2.imwrite(str(out / f"{args.label}_{stamp}_{i:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            status["text"] = f"{args.label}: {i}/{args.count}"
            print(f"\r{args.label}: {i}/{args.count}  (keep moving it)", end="", flush=True)
            time.sleep(args.every)
        status["text"] = f"done: {args.count} photos of {args.label}"
        print(f"\nSaved {args.count} photos to {out}/  ({before + args.count} there in total)")
        print("Tip: for the next round, change the background or the light.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cam.close()


if __name__ == "__main__":
    main()
