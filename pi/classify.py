#!/usr/bin/env python3
"""Run the trained model on the USB camera and say what it sees.

    python classify.py                    camera 0, int8 model, prints to the terminal
    python classify.py --web              also streams the camera with the label to your browser
    python classify.py --source mug.jpg   test one photo: prints the top 3 guesses
    python classify.py --model model/model_fp32.onnx   the float32 model, to compare speed

Expects the model files from huggingface.co/EchoForgeEF/Glaux-v1 in model/ next to this script.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from camera import Camera, Preview, center_square, draw_overlay

HERE = Path(__file__).resolve().parent


def preprocess(frame_bgr, size, mean, std):
    """The same preparation as in training: centre square, resize, RGB, 0–1, normalise."""
    square = cv2.resize(center_square(frame_bgr), (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])   # 1 × 3 × size × size, like PyTorch


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def main():
    p = argparse.ArgumentParser(description="Classify what the USB camera sees.")
    p.add_argument("--model", default=str(HERE / "model" / "model_int8.onnx"))
    p.add_argument("--source", default="0", help="camera number (default 0), or a photo or video file")
    p.add_argument("--threshold", type=float, default=0.6, help="below this confidence, say 'not sure' (default 0.6)")
    p.add_argument("--smooth", type=float, default=0.5,
                   help="0 = react instantly; closer to 1 = steadier but slower to change (default 0.5)")
    p.add_argument("--threads", type=int, default=4, help="CPU cores to use (the Pi 4 has 4)")
    p.add_argument("--web", action="store_true", help="stream the camera with labels to a browser")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    model_path = Path(args.model)
    info_path = model_path.with_name("model_info.json")
    if not model_path.exists() or not info_path.exists():
        raise SystemExit(f"Need {model_path} and {info_path.name} next to it. Download them from huggingface.co/EchoForgeEF/Glaux-v1 into {HERE / 'model'} first.")
    info = json.loads(info_path.read_text())
    labels, size, mean, std = info["labels"], info["input_size"], info["mean"], info["std"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def run(frame):
        x = preprocess(frame, size, mean, std)
        start = time.perf_counter()
        logits = session.run(None, {input_name: x})[0][0]
        return softmax(logits), (time.perf_counter() - start) * 1000

    cam = Camera(args.source)
    if cam.still is not None and not args.web:   # one photo: print the top 3 and stop
        probs, ms = run(cam.read()[0])
        for i in probs.argsort()[::-1][:3]:
            print(f"{labels[i]:>12}  {probs[i]:6.1%}")
        print(f"({ms:.0f} ms)")
        return

    preview = Preview(args.port) if args.web else None
    print(f"{model_path.name}: {', '.join(labels)}. Press Ctrl+C to stop.")
    smooth, shown = None, None
    frames, times, last_report, fid = 0, [], time.time(), 0
    try:
        while True:
            frame, fid = cam.read(fid)
            probs, ms = run(frame)
            times.append(ms)
            # Average with recent frames so one blurry frame doesn't flip the answer
            smooth = probs if smooth is None else args.smooth * smooth + (1 - args.smooth) * probs
            top = int(smooth.argmax())
            confidence = float(smooth[top])
            label = labels[top] if confidence >= args.threshold else "not sure"
            if label != shown:
                print(f"{time.strftime('%H:%M:%S')}  {label}  ({confidence:.0%})", flush=True)
                shown = label
            frames += 1
            if time.time() - last_report >= 5:
                fps = frames / (time.time() - last_report)
                print(f"          {fps:.1f} frames/s, model {np.median(times):.0f} ms per frame", flush=True)
                frames, times, last_report = 0, [], time.time()
            if preview:
                draw_overlay(frame, f"{label}  {confidence:.0%}", f"{ms:.0f} ms per frame")
                preview.show(frame)
                if cam.still is not None:
                    time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cam.close()


if __name__ == "__main__":
    main()
