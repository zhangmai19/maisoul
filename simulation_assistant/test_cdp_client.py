import base64
import hashlib
import json
import random
import socket
import struct
import threading
import unittest

from auto_discard import AutoDiscard, Observation
from cdp_client import (
    CdpMouse,
    CdpSession,
    WS_GUID,
    capture_surface_png,
    crop_canvas_frame,
    is_game_target,
    query_surface_box,
    query_surface_metrics,
    target_window_id,
)
import numpy as np
from test_auto_discard import SimulatedClock, board_for_test


def _send_server_ws_frame(conn, opcode, payload):
    length = len(payload)
    header = bytearray([0x80 | opcode])
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    conn.sendall(bytes(header) + payload)


def _recv_exact(conn, count):
    buf = bytearray()
    while len(buf) < count:
        chunk = conn.recv(count - len(buf))
        if not chunk:
            raise EOFError("closed")
        buf.extend(chunk)
    return bytes(buf)


def _read_client_ws_frame(conn):
    first, second = _recv_exact(conn, 2)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(conn, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(conn, 8))[0]
    mask = _recv_exact(conn, 4) if masked else None
    payload = _recv_exact(conn, length) if length else b""
    if mask is not None:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return opcode, payload


class FakeCdpSession:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = dict(responses or {})
        self.closed = False

    def call(self, method, params=None, timeout=None):
        self.calls.append((method, dict(params or {})))
        value = self.responses.get(method, {})
        return value(params) if callable(value) else value

    def close(self):
        self.closed = True


class CdpClientTests(unittest.TestCase):
    def test_target_matching_and_deterministic_window_id(self):
        self.assertTrue(is_game_target({
            "type": "page", "title": "雀魂麻将", "url": "https://game.maj-soul.com/1/",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/ABC",
        }))
        self.assertTrue(is_game_target({
            "type": "page", "title": "Loading...", "url": "https://mahjongsoul.game.yo-star.com/",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/DEF",
        }))
        self.assertFalse(is_game_target({
            "type": "page", "title": "GitHub", "url": "https://github.com/",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/GHI",
        }))
        self.assertFalse(is_game_target({
            "type": "background_page", "title": "雀魂", "url": "https://game.maj-soul.com/1/",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/JKL",
        }))
        wid = target_window_id("TARGET-123")
        self.assertGreater(wid, 0)
        self.assertEqual(wid, target_window_id("TARGET-123"))

    def test_websocket_handshake_events_ping_and_large_payload(self):
        large_blob = base64.b64encode(b"PNG" + b"x" * 70000).decode("ascii")
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def serve():
            conn, _ = server.accept()
            with conn:
                req = b""
                while b"\r\n\r\n" not in req:
                    req += conn.recv(4096)
                key = None
                for line in req.decode("ascii").splitlines():
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
                conn.sendall((
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii"))
                opcode, payload = _read_client_ws_frame(conn)
                self.assertEqual(opcode, 0x1)
                msg = json.loads(payload.decode("utf-8"))
                # Send a ping and an unrelated CDP event before the actual response.
                _send_server_ws_frame(conn, 0x9, b"hi")
                pong_op, pong_payload = _read_client_ws_frame(conn)
                self.assertEqual((pong_op, pong_payload), (0xA, b"hi"))
                _send_server_ws_frame(conn, 0x1, json.dumps({"method": "Page.loadEventFired"}).encode("utf-8"))
                reply = json.dumps({"id": msg["id"], "result": {"data": large_blob}}).encode("utf-8")
                _send_server_ws_frame(conn, 0x1, reply)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            session = CdpSession(f"ws://127.0.0.1:{port}/devtools/page/TEST", timeout=3.0)
            try:
                raw = capture_surface_png(session, metrics={
                    "x": 0.0, "y": 0.0, "width": 960.0, "height": 540.0,
                    "viewport_width": 960.0, "viewport_height": 540.0, "dpr": 1.0,
                })
                self.assertEqual(len(raw), 70003)
                self.assertTrue(raw.startswith(b"PNG"))
            finally:
                session.close()
        finally:
            server.close()
            thread.join(timeout=2.0)

    def test_surface_box_crops_locally_without_clip_scale_flicker(self):
        fake = FakeCdpSession({
            "Runtime.evaluate": {
                "result": {
                    "value": {
                        "x": 120.0, "y": 40.0, "width": 960.0, "height": 540.0,
                        "viewportWidth": 1200.0, "viewportHeight": 620.0, "dpr": 1.5, "isCanvas": True,
                    }
                }
            },
            "Page.captureScreenshot": {"data": base64.b64encode(b"fake-png").decode("ascii")},
        })
        metrics = query_surface_metrics(fake)
        self.assertEqual(query_surface_box(fake), (120.0, 40.0, 960.0, 540.0))
        self.assertEqual(metrics["dpr"], 1.5)
        capture_surface_png(fake, metrics=metrics)
        # Never pass clip/scale to Page.captureScreenshot (avoids Chromium viewport rescale flicker).
        method, params = fake.calls[-1]
        self.assertEqual(method, "Page.captureScreenshot")
        self.assertNotIn("clip", params)

        # Verify local WGC frame cropping strips both browser toolbar (top 110px) and letterboxing.
        wgc_frame = np.zeros((1040, 1800, 3), dtype=np.uint8)
        cropped = crop_canvas_frame(wgc_frame, metrics, content_rect=(0, 110, 1800, 930))
        self.assertEqual(cropped.shape[:2], (810, 1440))

    def test_mid_move_abort_always_parks_virtual_cursor_off_hand(self):
        fake_session = FakeCdpSession()
        wid = target_window_id("TAB-2")
        target = {"id": "TAB-2", "window_id": wid, "ws_url": "ws://127.0.0.1:9222/devtools/page/TAB-2"}
        mouse = CdpMouse(
            port=9222,
            discover=lambda _p, _h: target,
            session_factory=lambda _u: fake_session,
            query_box=lambda _s: (0.0, 0.0, 1280.0, 720.0),
        )
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto.enabled.set()
        board = board_for_test()
        board = board.__class__(
            wid, (wid, *board.round_key[1:]), (wid, *board.turn[1:]),
            board.expires, board.frame_size, board.cards, board.boxes,
            board.drawn, board.choices, board.seen, board.decision,
        )
        auto.update(Observation(board, bank=True))
        plan = auto.next_plan(0)
        hand_top = min(box[1] for box in board.boxes)

        # Simulate a capture frame arriving after the 2nd virtual move (cursor already over the hand)
        # that makes the hand unreadable because the hovered tile popped up.
        moves = 0
        orig_move = mouse.move

        def move_then_invalidate(point):
            nonlocal moves
            ok = orig_move(point)
            moves += 1
            if moves == 2:
                # Force virtual cursor inside hand zone and invalidate observation (mimicking unread hand).
                mouse._cursor = (point[0], hand_top + 40)
                auto.update(Observation(blocked="本帧手牌或坐标不完整"))
            return ok

        mouse.move = move_then_invalidate
        self.assertFalse(auto.execute(plan, mouse))
        # Critical: virtual cursor MUST have parked safely above hand_top to avoid a permanent hover deadlock.
        self.assertLess(mouse.cursor()[1], hand_top)

    def test_cdp_mouse_executes_auto_discard_without_foreground_or_physical_cursor(self):
        fake_session = FakeCdpSession()
        wid = target_window_id("TAB-1")
        target = {"id": "TAB-1", "window_id": wid, "ws_url": "ws://127.0.0.1:9222/devtools/page/TAB-1"}
        # Canvas is offset at CSS (100, 50) with size 960x540 (half of 1920x1080 capture).
        mouse = CdpMouse(
            port=9222,
            discover=lambda _p, _h: target,
            session_factory=lambda _u: fake_session,
            query_box=lambda _s: (100.0, 50.0, 960.0, 540.0),
        )
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto.enabled.set()
        board = board_for_test()
        board = board.__class__(
            wid, (wid, *board.round_key[1:]), (wid, *board.turn[1:]),
            board.expires, board.frame_size, board.cards, board.boxes,
            board.drawn, board.choices, board.seen, board.decision,
        )
        auto.update(Observation(board, bank=True))
        plan = auto.next_plan(0)
        self.assertIsNotNone(plan)
        self.assertTrue(auto.execute(plan, mouse))
        self.assertFalse(auto.pointer_interrupted)
        self.assertFalse(mouse.escape_pressed())

        events = [params for method, params in fake_session.calls if method == "Input.dispatchMouseEvent"]
        pressed = [ev for ev in events if ev["type"] == "mousePressed"]
        released = [ev for ev in events if ev["type"] == "mouseReleased"]
        self.assertEqual(len(pressed), 1)
        self.assertEqual(len(released), 1)

        # Verify clicked CSS point equals canvas_origin + normalized_point * canvas_size.
        point = board.point(plan.discard)
        expected_css_x = 100.0 + round(point[0] * 1920) * 960.0 / 1920.0
        expected_css_y = 50.0 + round(point[1] * 1080) * 540.0 / 1080.0
        self.assertAlmostEqual(pressed[0]["x"], expected_css_x, places=3)
        self.assertAlmostEqual(pressed[0]["y"], expected_css_y, places=3)
        self.assertEqual((released[0]["x"], released[0]["y"]), (pressed[0]["x"], pressed[0]["y"]))

        # Mismatched window handle must refuse cleanly.
        self.assertIsNone(mouse.client_rect(wid + 1, (1920, 1080)))
        self.assertIsNotNone(mouse.rect_issue)

    def test_virtual_cursor_allows_two_retries_on_background_drop(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto._virtual_mouse = True
        auto.enabled.set()
        board = board_for_test(expires=15)
        auto.update(Observation(board, bank=True))
        first = auto.next_plan(0)
        auto.input_at = 0.2
        auto.record_attempt(first)
        self.assertIsNotNone(auto.retry)

        clock.now = 1.2
        auto.update(Observation(board.__class__(**{**board.__dict__, "seen": 1.2}), bank=True))
        retry1 = auto.next_plan(1.2)
        self.assertTrue(retry1.retry)
        auto.input_at = 1.4
        auto.record_attempt(retry1)
        # Second retry is allowed for background virtual cursor (prevents 18s timeout on rare double-drop).
        self.assertIsNotNone(auto.retry)

        clock.now = 2.4
        auto.update(Observation(board.__class__(**{**board.__dict__, "seen": 2.4}), bank=True))
        retry2 = auto.next_plan(2.4)
        self.assertTrue(retry2.retry)
        auto.input_at = 2.6
        auto.record_attempt(retry2)
        # Capped after 2 retries (3 total attempts).
        self.assertIsNone(auto.retry)


if __name__ == "__main__":
    unittest.main()
