"""Pure-stdlib Chrome DevTools Protocol (CDP) client for background capture and input."""

import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen
import zlib

TITLE_TERMS = ("雀魂", "mahjong soul", "mahjongsoul", "jantama")
URL_TERMS = ("maj-soul.com", "mahjongsoul", "mahjong-soul", "jantama")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
REFERENCE_SIZE = (1920, 1080)

CANVAS_RECT_JS = """(() => {
  const best = (doc, ox, oy) => {
    let pick = null;
    for (const c of doc.querySelectorAll('canvas')) {
      const r = c.getBoundingClientRect();
      if (r.width >= 320 && r.height >= 200) {
        const area = r.width * r.height;
        if (!pick || area > pick.area) {
          pick = {x: ox + r.left, y: oy + r.top, width: r.width, height: r.height, area};
        }
      }
    }
    for (const f of doc.querySelectorAll('iframe')) {
      try {
        const fr = f.getBoundingClientRect();
        if (f.contentDocument) {
          const inner = best(f.contentDocument, ox + fr.left, oy + fr.top);
          if (inner && (!pick || inner.area > pick.area)) pick = inner;
        }
      } catch (e) {}
    }
    return pick;
  };
  const dpr = window.devicePixelRatio || 1;
  const found = best(document, 0, 0);
  if (found) {
    return {x: found.x, y: found.y, width: found.width, height: found.height,
            viewportWidth: window.innerWidth, viewportHeight: window.innerHeight, dpr, isCanvas: true};
  }
  return {x: 0, y: 0, width: window.innerWidth, height: window.innerHeight,
          viewportWidth: window.innerWidth, viewportHeight: window.innerHeight, dpr, isCanvas: false};
})()"""


def target_window_id(target_id):
    """Map a CDP target id string to a deterministic non-zero positive integer handle."""
    return (zlib.crc32(str(target_id).encode("utf-8")) & 0x7FFFFFFF) or 1


def is_game_target(target):
    if target.get("type") != "page" or not target.get("webSocketDebuggerUrl"):
        return False
    title = (target.get("title") or "").casefold()
    url = (target.get("url") or "").casefold()
    return any(term in title for term in TITLE_TERMS) or any(term in url for term in URL_TERMS)


def discover_game_target(port, host="127.0.0.1", timeout=2.0):
    """Return metadata dict for the first matching Mahjong Soul page target, or None."""
    url = f"http://{host}:{port}/json/list"
    try:
        with urlopen(url, timeout=timeout) as response:
            targets = json.loads(response.read().decode("utf-8"))
    except (URLError, OSError, ValueError):
        return None
    for target in targets:
        if is_game_target(target):
            target_id = target.get("id") or target["webSocketDebuggerUrl"]
            return {
                "id": target_id,
                "window_id": target_window_id(target_id),
                "ws_url": target["webSocketDebuggerUrl"],
                "title": target.get("title") or "",
                "url": target.get("url") or "",
            }
    return None


class CdpError(RuntimeError):
    """Raised when a CDP protocol call fails or the WebSocket disconnects."""


class CdpSession:
    """Minimal synchronous RFC 6455 WebSocket client for local Chrome DevTools Protocol."""

    def __init__(self, ws_url, timeout=5.0):
        self.ws_url = ws_url
        self.timeout = timeout
        self._lock = threading.Lock()
        self._seq = 0
        self._sock = None
        self._buf = bytearray()
        self._connect()

    def _connect(self):
        parsed = urlparse(self.ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        sock = socket.create_connection((host, port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        sock.sendall(request)
        header_buf = bytearray()
        while b"\r\n\r\n" not in header_buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise CdpError("CDP WebSocket handshake closed unexpectedly")
            header_buf.extend(chunk)
            if len(header_buf) > 65536:
                sock.close()
                raise CdpError("CDP WebSocket handshake header too large")
        sep = header_buf.index(b"\r\n\r\n")
        head = header_buf[:sep].decode("iso-8859-1", errors="replace")
        self._buf = bytearray(header_buf[sep + 4:])
        status_line = head.splitlines()[0] if head else ""
        if " 101 " not in status_line:
            sock.close()
            raise CdpError(f"CDP WebSocket upgrade rejected: {status_line}")
        expected_accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        headers = {}
        for line in head.splitlines()[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        if headers.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise CdpError("CDP WebSocket accept key mismatch")
        self._sock = sock

    def close(self):
        with self._lock:
            if self._sock is not None:
                try:
                    self._send_frame(0x8, b"")
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def _recv_exact(self, count):
        while len(self._buf) < count:
            chunk = self._sock.recv(max(65536, count - len(self._buf)))
            if not chunk:
                raise CdpError("CDP WebSocket disconnected")
            self._buf.extend(chunk)
        data = bytes(self._buf[:count])
        del self._buf[:count]
        return data

    def _send_frame(self, opcode, payload):
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(byte ^ mask[i & 3] for i, byte in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _read_message(self):
        chunks = []
        message_opcode = None
        while True:
            first, second = self._recv_exact(2)
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length) if length else b""
            if mask is not None:
                payload = bytes(byte ^ mask[i & 3] for i, byte in enumerate(payload))
            if opcode == 0x8:  # Close
                raise CdpError("CDP WebSocket closed by browser")
            if opcode == 0x9:  # Ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode != 0x0:
                message_opcode = opcode
            chunks.append(payload)
            if fin:
                return message_opcode, b"".join(chunks)

    def call(self, method, params=None, timeout=None):
        with self._lock:
            if self._sock is None:
                raise CdpError("CDP session is closed")
            self._sock.settimeout(self.timeout if timeout is None else timeout)
            self._seq += 1
            call_id = self._seq
            body = json.dumps({"id": call_id, "method": method, "params": params or {}}).encode("utf-8")
            try:
                self._send_frame(0x1, body)
                while True:
                    _, raw = self._read_message()
                    if not raw:
                        continue
                    message = json.loads(raw.decode("utf-8"))
                    if message.get("id") != call_id:
                        continue
                    if "error" in message:
                        raise CdpError(f"CDP {method} failed: {message['error']}")
                    return message.get("result", {})
            except (OSError, ValueError) as error:
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
                raise CdpError(str(error)) from error


def enable_background_focus(session):
    """Keep document.hasFocus() true while the browser window sits behind other apps."""
    try:
        session.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, timeout=2.0)
    except CdpError:
        pass


def query_surface_metrics(session):
    """Return CSS pixel box and viewport metrics of the 16:9 game canvas (or viewport fallback)."""
    result = session.call(
        "Runtime.evaluate",
        {"expression": CANVAS_RECT_JS, "returnByValue": True},
        timeout=3.0,
    )
    value = result.get("result", {}).get("value")
    if not isinstance(value, dict):
        return None
    width, height = float(value.get("width", 0)), float(value.get("height", 0))
    vw, vh = float(value.get("viewportWidth", 0)), float(value.get("viewportHeight", 0))
    dpr = float(value.get("dpr", 1.0)) or 1.0
    target_ratio = REFERENCE_SIZE[0] / REFERENCE_SIZE[1]
    if width >= 320 and height >= 200 and abs((width / height) - target_ratio) <= 0.03:
        return {
            "x": float(value.get("x", 0)), "y": float(value.get("y", 0)),
            "width": width, "height": height,
            "viewport_width": vw or width, "viewport_height": vh or height,
            "dpr": dpr,
        }
    if vw >= 320 and vh >= 200:
        return {
            "x": 0.0, "y": 0.0, "width": vw, "height": vh,
            "viewport_width": vw, "viewport_height": vh,
            "dpr": dpr,
        }
    return None


def query_surface_box(session):
    """Return CSS pixel box (x, y, width, height) of the 16:9 game canvas or viewport fallback."""
    metrics = query_surface_metrics(session)
    if metrics is None:
        return None
    return (metrics["x"], metrics["y"], metrics["width"], metrics["height"])


def crop_canvas_frame(frame, metrics, content_rect=None):
    """Crop the 16:9 game canvas from a BGR numpy frame without touching browser zoom/scale."""
    if metrics is None or frame is None or frame.size == 0:
        return frame
    frame_h, frame_w = frame.shape[:2]
    vw, vh = metrics["viewport_width"], metrics["viewport_height"]
    if vw <= 0 or vh <= 0:
        return frame
    if content_rect is not None:
        rx, ry, rw, rh = content_rect
    else:
        dpr = metrics.get("dpr", 1.0) or 1.0
        rw = min(frame_w, round(vw * dpr))
        rh = min(frame_h, round(vh * dpr))
        rx = 0
        ry = max(0, frame_h - rh)
    if rw < 320 or rh < 200:
        return frame
    sx, sy = rw / vw, rh / vh
    x0 = max(0, min(frame_w, round(rx + metrics["x"] * sx)))
    y0 = max(0, min(frame_h, round(ry + metrics["y"] * sy)))
    x1 = max(x0, min(frame_w, round(rx + (metrics["x"] + metrics["width"]) * sx)))
    y1 = max(y0, min(frame_h, round(ry + (metrics["y"] + metrics["height"]) * sy)))
    if x1 - x0 < 320 or y1 - y0 < 200:
        return frame
    if x0 == 0 and y0 == 0 and x1 == frame_w and y1 == frame_h:
        return frame
    return frame[y0:y1, x0:x1]


def capture_surface_png(session, metrics=None):
    """Capture the page without clip.scale (avoiding Chromium viewport flicker) and crop locally."""
    if metrics is None:
        metrics = query_surface_metrics(session)
    # Never pass clip with scale != 1.0 to Page.captureScreenshot: on Windows Chromium
    # it temporarily rescales the live compositor surface and causes a visible flicker.
    data = session.call("Page.captureScreenshot", {"format": "png", "fromSurface": True}, timeout=5.0).get("data")
    if not data:
        raise CdpError("Empty screenshot from CDP")
    raw = base64.b64decode(data)
    if metrics is None:
        return raw
    needs_crop = (
        abs(metrics["x"]) > 1 or abs(metrics["y"]) > 1
        or abs(metrics["width"] - metrics["viewport_width"]) > 2
        or abs(metrics["height"] - metrics["viewport_height"]) > 2
    )
    if not needs_crop:
        return raw
    try:
        import cv2
        import numpy as np
    except ImportError:
        return raw
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        return raw
    h, w = decoded.shape[:2]
    cropped = crop_canvas_frame(decoded, metrics, content_rect=(0, 0, w, h))
    if cropped is decoded:
        return raw
    ok, encoded = cv2.imencode(".png", cropped, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return encoded.tobytes() if ok else raw


class CdpMouse:
    """Background mouse backend injecting virtual pointer events via CDP without stealing focus."""

    virtual_cursor = True

    def __init__(self, port=9222, host="127.0.0.1", *, discover=discover_game_target,
                 session_factory=CdpSession, query_box=query_surface_box):
        self.port = port
        self.host = host
        self._discover = discover
        self._session_factory = session_factory
        self._query_box = query_box
        self.rect_issue = None
        self._target = None
        self._session = None
        self._box = None
        self._frame_size = None
        self._cursor = (0, 0)
        self._last_box_check = 0.0

    def close(self):
        if self._session is not None:
            self._session.close()
            self._session = None
        self._target = None
        self._box = None

    def escape_pressed(self):
        # Never hijack Escape from foreground apps while running in background mode.
        return False

    def _ensure_session(self, window):
        if self._session is not None and self._target and self._target["window_id"] == window:
            return True
        self.close()
        target = self._discover(self.port, self.host)
        if target is None:
            self.rect_issue = f"未连接到调试端口 {self.port} 上的雀魂网页"
            return False
        if target["window_id"] != window:
            self.rect_issue = "浏览器当前标签页与采集目标不一致"
            return False
        try:
            self._session = self._session_factory(target["ws_url"])
        except (CdpError, OSError):
            self.rect_issue = "CDP 连接失败，等待重连"
            return False
        self._target = target
        self._box = None
        self._last_box_check = 0.0
        return True

    def client_rect(self, window, frame_size):
        self.rect_issue = None
        if not window or not frame_size or min(frame_size) <= 0:
            self.rect_issue = "无效的采集尺寸"
            return None
        if not self._ensure_session(window):
            return None
        now = time.monotonic()
        if self._box is None or now - self._last_box_check >= 0.5:
            try:
                box = self._query_box(self._session)
            except (CdpError, OSError):
                self.close()
                self.rect_issue = "CDP 会话已断开，等待重连"
                return None
            if box is None:
                self.rect_issue = "未在浏览器标签页中找到雀魂画布"
                return None
            self._box = box
            self._last_box_check = now
        self._frame_size = tuple(frame_size)
        return (0, 0, frame_size[0], frame_size[1])

    def can_click(self, window, point):
        if self._session is None or self._target is None or self._target["window_id"] != window or self._frame_size is None:
            return False
        width, height = self._frame_size
        return 0 <= point[0] <= width and 0 <= point[1] <= height

    def cursor(self):
        return self._cursor

    def _to_css(self, point):
        x, y, width, height = self._box
        fw, fh = self._frame_size
        return x + (point[0] * width / fw), y + (point[1] * height / fh)

    def move(self, point):
        if self._session is None or self._box is None or self._frame_size is None:
            return False
        css_x, css_y = self._to_css(point)
        try:
            self._session.call(
                "Input.dispatchMouseEvent",
                {"type": "mouseMoved", "x": css_x, "y": css_y, "button": "none", "buttons": 0},
                timeout=2.0,
            )
        except (CdpError, OSError):
            self.close()
            self.rect_issue = "CDP 鼠标移动失败"
            return False
        self._cursor = (int(point[0]), int(point[1]))
        return True

    def click(self):
        if self._session is None or self._box is None or self._frame_size is None:
            return False
        css_x, css_y = self._to_css(self._cursor)
        try:
            # Give a backgrounded LayaAir/WebGL canvas a tick to settle hover state before press,
            # and hold press long enough (~90ms) so throttled background frames never miss down+up.
            self._session.call(
                "Input.dispatchMouseEvent",
                {"type": "mouseMoved", "x": css_x, "y": css_y, "button": "none", "buttons": 0},
                timeout=2.0,
            )
            time.sleep(0.035)
            self._session.call(
                "Input.dispatchMouseEvent",
                {"type": "mousePressed", "x": css_x, "y": css_y, "button": "left", "buttons": 1, "clickCount": 1},
                timeout=2.0,
            )
            try:
                time.sleep(0.090)
            finally:
                self._session.call(
                    "Input.dispatchMouseEvent",
                    {"type": "mouseReleased", "x": css_x, "y": css_y, "button": "left", "buttons": 0, "clickCount": 1},
                    timeout=2.0,
                )
        except (CdpError, OSError):
            self.close()
            self.rect_issue = "CDP 鼠标点击失败"
            return False
        return True
