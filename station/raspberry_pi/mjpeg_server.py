#!/usr/bin/env python3
"""
mjpeg_server.py - serves the camera's lores stream as MJPEG, from INSIDE the
inspection process.

Why it lives here and not in its own script: a camera can only be opened by one
process at a time. `pi_camera_stream.py` worked, but running it meant
inference_onnx.py could not have the camera at all. capture_dataset.build_camera()
already configures TWO streams off the one sensor -

    main  3280x2464  the still that actually gets inspected
    lores  800x600   produced by the ISP in parallel, "costs almost nothing"

so one process can inspect and stream at the same time. This module just wraps the
lores half in an HTTP endpoint.

FRAME RATE IS CAPPED BY THE EXPOSURE TIME, not by this code. Both streams share one
sensor readout, so at the current locked 330 ms exposure (Lux 13.2) nothing can
exceed ~3 fps - the sensor spends a third of a second per frame collecting light.
Install the ~1000-1500 lux diffuse light the conveyor needs anyway, exposure drops
to ~3-5 ms, and the same code streams at 30 fps. Do NOT "fix" this by re-enabling
auto-exposure for the preview: every measurement in this project depends on the
locked capture settings.

One producer thread grabs and encodes at a fixed interval; every connected browser
is served from that single latest frame. Ten viewers cost the camera exactly what
one viewer costs.
"""

import threading
import time
from http import server
from socketserver import ThreadingMixIn

try:
    import cv2
except ImportError:                       # pragma: no cover - always present on the Pi
    cv2 = None

BOUNDARY = "FRAME"


class _Latest:
    """The most recent encoded frame, plus a Condition so handlers sleep until it changes."""

    def __init__(self):
        self.jpeg = None
        self.seq = 0
        self.cond = threading.Condition()

    def put(self, jpeg):
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.cond.notify_all()

    def wait_for(self, last_seq, timeout=5.0):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            return self.jpeg, self.seq


class _Handler(server.BaseHTTPRequestHandler):
    # Deliberately HTTP/1.0 (the default). HTTP/1.1 requires every response body to be
    # delimited by Content-Length or chunked encoding, and an MJPEG stream is unbounded -
    # it ends when the connection closes, which is exactly 1.0 semantics. Declaring 1.1
    # here makes the browser mis-frame the multipart parts.
    latest = None                          # injected by MJPEGServer
    server_version = "fyp-mjpeg"

    def log_message(self, *a):             # the default logger spams one line per frame
        pass

    def _cors(self):
        # the dashboard may be served from another port or opened as a local file
        self.send_header("Access-Control-Allow-Origin", "*")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/stream.mjpg", "/stream", "/"):
            return self._stream()
        if path == "/snapshot.jpg":
            return self._snapshot()
        self.send_error(404)

    def _snapshot(self):
        jpeg, _ = self.latest.wait_for(-1, timeout=3.0)
        if jpeg is None:
            return self.send_error(503, "no frame yet")
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(jpeg)

    def _stream(self):
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self._cors()
        self.end_headers()
        seq = -1
        try:
            while True:
                jpeg, seq = self.latest.wait_for(seq, timeout=5.0)
                if jpeg is None:
                    continue
                self.wfile.write(f"--{BOUNDARY}\r\n".encode())
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass                            # a viewer closed the tab; not an error


class _HTTPServer(ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class MJPEGServer:
    """Start with .start(), stop with .stop(). Both are safe to call when disabled.

    grab() must return a BGR ndarray and do its own locking against the inspection
    path - the camera object is not thread-safe.
    """

    def __init__(self, grab, port=8090, fps=10, quality=70, width=None):
        self.grab = grab
        self.port = int(port)
        self.interval = 1.0 / max(1e-3, float(fps))
        self.quality = int(quality)
        self.width = width
        self.latest = _Latest()
        self._stop = threading.Event()
        self._srv = None
        self._threads = []
        self.frames = 0
        self.errors = 0

    # ---- producer
    def _produce(self):
        misses = 0
        while not self._stop.is_set():
            t0 = time.time()
            try:
                bgr = self.grab()
                if bgr is not None:
                    if self.width and bgr.shape[1] > self.width:
                        s = self.width / float(bgr.shape[1])
                        bgr = cv2.resize(bgr, (self.width, int(bgr.shape[0] * s)),
                                         interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", bgr,
                                           [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
                    if ok:
                        self.latest.put(buf.tobytes())
                        self.frames += 1
                        misses = 0
            except Exception as e:
                self.errors += 1
                misses += 1
                if misses in (1, 10, 100):          # report, then shut up
                    print(f"[stream] grab failed ({e}) - inspection is unaffected")
                time.sleep(0.5)
            # pace to the target rate; the exposure time may make the real rate lower
            time.sleep(max(0.0, self.interval - (time.time() - t0)))

    # ---- lifecycle
    def start(self):
        if cv2 is None:
            print("[stream] cv2 unavailable - live stream disabled")
            return False
        try:
            handler = type("Handler", (_Handler,), {"latest": self.latest})
            self._srv = _HTTPServer(("", self.port), handler)
        except Exception as e:
            print(f"[stream] cannot bind port {self.port}: {e} - live stream disabled")
            self._srv = None
            return False
        for fn in (self._produce, self._srv.serve_forever):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)
        try:
            import socket
            host = socket.gethostname()
            # gethostbyname(hostname) returns Debian's 127.0.1.1 alias from /etc/hosts, which
            # no other machine can reach. Opening a UDP socket towards a LAN address sends
            # nothing but reveals the interface the Pi actually talks to the network on.
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("10.255.255.255", 1))
                addr = s.getsockname()[0]
            finally:
                s.close()
            where = f"http://{host}.local:{self.port}  or  http://{addr}:{self.port}"
        except Exception:
            where = f"http://<pi>:{self.port}"
        print(f"[stream] live view on {where}/stream.mjpg "
              f"(target {1.0/self.interval:.0f} fps; the exposure time may cap it lower)")
        return True

    def stop(self):
        self._stop.set()
        try:
            if self._srv:
                self._srv.shutdown()
                self._srv.server_close()
        except Exception:
            pass
