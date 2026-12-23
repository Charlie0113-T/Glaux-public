"""Camera and browser-preview helpers shared by capture.py and classify.py."""
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Camera:
    """Hands out the newest frame from a USB camera, a video file or a single photo.

    source: "0" for the first USB camera, "1" for the next, or a path to a photo or video.
    A background thread keeps reading the camera, so you always get a fresh frame
    instead of one that has been sitting in the camera's buffer.
    """

    def __init__(self, source="0", width=640, height=480):
        self.still = None
        self.cap = None
        self.live = str(source).isdigit()
        if self.live:
            backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(source), backend)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif Path(source).suffix.lower() in IMAGE_EXTS:
            self.still = cv2.imread(str(source))
            if self.still is None:
                raise SystemExit(f"Could not read the photo {source}")
            return
        else:
            self.cap = cv2.VideoCapture(str(source))
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open {source!r}. Is the camera plugged in? List cameras with: ls /dev/video*")

        self.frame, self.count = None, 0
        self.cond = threading.Condition()
        self.running = True
        if self.live:
            threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self.cond:
                self.frame, self.count = frame, self.count + 1
                self.cond.notify_all()

    def read(self, after=0, timeout=5.0):
        """Return (frame, frame_number), waiting for a frame newer than `after`."""
        if self.still is not None:
            return self.still.copy(), after + 1
        if not self.live:  # video file: next frame, starting over at the end
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                raise SystemExit("Could not read from the video.")
            return frame, after + 1
        with self.cond:
            if not self.cond.wait_for(lambda: self.count > after, timeout):
                raise SystemExit("The camera stopped sending frames. Unplug it, plug it back in, and try again.")
            return self.frame.copy(), self.count

    def close(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()


def center_square(frame):
    """The middle square of the frame: the part the model looks at."""
    h, w = frame.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return frame[y:y + s, x:x + s]


def draw_overlay(frame, text, detail=""):
    """Outline what the model sees and write a label across the top (draws on the frame in place)."""
    h, w = frame.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    cv2.rectangle(frame, (x, y), (x + s - 1, y + s - 1), (255, 255, 255), 1)
    cv2.rectangle(frame, (0, 0), (w, 56 if detail else 36), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if detail:
        cv2.putText(frame, detail, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)


PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi camera</title><style>body{margin:0;background:#000;display:flex;justify-content:center}img{width:100%;max-width:960px}</style>
</head><body><img src="/stream" alt="camera"></body></html>"""


class Preview:
    """Streams frames to a browser: open http://<pi-name>.local:<port> on a laptop or phone on the same Wi-Fi."""

    def __init__(self, port=8000):
        self.jpeg = None
        self.lock = threading.Lock()
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(PAGE)))
                    self.end_headers()
                    self.wfile.write(PAGE)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while True:
                            with preview.lock:
                                jpeg = preview.jpeg
                            if jpeg:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                            time.sleep(0.1)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        except OSError:
            raise SystemExit(f"Port {port} is busy (is another script still running?). Try --port {port + 1}.")
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"Preview: open http://{socket.gethostname()}.local:{port} on a laptop or phone on the same Wi-Fi")

    def show(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()
