"""Read Windows capture packets from stdin and write public-frame JSON to stdout."""

import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from capture_protocol import HEADER
from reaction_prompt import (action_buttons, auto_win_switch, bank_clock_visible, choice_panel_bounds, confirmed_win_button,
                             hand_brightness, highlighted_reach_slots, skip_reference, visible_choice_groups,
                             visible_turn_clock, win_caption)
from round_tracker import post_call_turn
from settlement_screen import detect_settlement

BASE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "table_vision"))
    from table_reader import TableReader, normalize_frame, open_frame, read_calibration, read_face

    data = args.references or args.root
    config = read_calibration(data)
    profile = data / "reference-features.npz"
    if profile.is_file() and not (data / "hand_labels.json").is_file():
        with np.load(profile, allow_pickle=False) as saved:
            reactions = list(saved["skip_features"])
            win_captions = list(saved["win_features"])
    else:
        default_reference = config.get("reaction_reference", "live-recognition-sample/edge-mgzk0xz7/12.png")
        paths = config.get("reaction_references", [default_reference]) or []
        if isinstance(paths, str):
            paths = [paths]
        reactions = []
        for path in paths:
            if not path:
                continue
            try:
                template = skip_reference(open_frame(data / path))
            except (OSError, ValueError) as error:
                print(f"已跳过不可用的跳过按钮样本 {path} · {error}", file=sys.stderr)
            else:
                if template.any():
                    reactions.append(template)
        win_captions = []
        win_paths = config.get("win_references", ("15.png",)) or ()
        if isinstance(win_paths, str):
            win_paths = (win_paths,)
        for path in win_paths:
            reference = data / path
            if not reference.is_file():
                continue
            try:
                image = open_frame(reference)
                point = action_buttons(image, reactions).get("hora")
                caption = win_caption(image, point) if point else None
                if caption is not None:
                    win_captions.append(caption)
            except (OSError, ValueError) as error:
                print(f"已跳过不可用的和牌按钮样本 {path} · {error}", file=sys.stderr)
    tesseract = shutil.which("tesseract")
    if tesseract is None:
        raise RuntimeError("Tesseract was not found in WSL.")
    previous_source = 0
    last_controls = None
    reader = None
    with ExitStack() as resources:
        while header := sys.stdin.buffer.read(HEADER.size):
            if len(header) != HEADER.size:
                raise EOFError("Incomplete capture header")
            length, captured, hwnd = HEADER.unpack(header)
            if hwnd and hwnd != previous_source:
                if reader is not None:
                    reader.reset()
                previous_source = hwnd
                last_controls = None
            if length == 0:
                response = {"status": "waiting", "message": "请打开雀魂客户端或 Edge 里的雀魂"}
            else:
                if length > 10 * 1024 * 1024:
                    raise ValueError("Capture packet is too large")
                payload = sys.stdin.buffer.read(length)
                if len(payload) != length:
                    raise EOFError("Incomplete capture image")
                started = perf_counter()
                try:
                    with Image.open(io.BytesIO(payload)) as source:
                        frame = normalize_frame(source)
                        frame_size = source.size
                    settlement = detect_settlement(frame)
                    if settlement:
                        response = {"status": "settlement", "settlement": settlement}
                    else:
                        if reader is None:
                            # A settlement only needs the button matcher, even on the first frame after reconnecting.
                            reader = resources.enter_context(TableReader(data, tesseract))
                        response = reader.read(frame)
                        panel = choice_panel_bounds(frame)
                        controls = {} if panel else action_buttons(frame, reactions)
                        after_call = post_call_turn(response)
                        own = response.get("drawn_slot") or response.get("active_seat") == "self" or after_call
                        if response.get("drawn_slot") or after_call:
                            controls = {kind: point for kind, point in controls.items() if kind not in {"chi", "pon"}}
                        win_verified = confirmed_win_button(frame, controls, win_captions)
                        if "hora" in controls and "none" not in controls and not win_verified:
                            # A lone red patch on the table without Skip or a matching win caption is table art.
                            controls = {kind: point for kind, point in controls.items() if kind != "hora"}
                        response["action_buttons"] = controls
                        response["auto_win_switch"] = auto_win_switch(frame)
                        response["win_button_verified"] = win_verified
                        response["reaction_prompt"] = (
                            bool(panel or {"chi", "pon", "kan", "hora", "none"} & controls.keys())
                            and not response.get("drawn_slot") and not after_call and "reach" not in controls
                        )
                        if panel:
                            response["call_groups"] = visible_choice_groups(
                                frame, lambda tile: read_face(tile, reader.templates, hand=True), panel)
                        response["bank_clock"] = bank_clock_visible(frame) if own else False
                        response["turn_clock"] = visible_turn_clock(frame) if response.get("drawn_slot") else False
                        scope = (*[response.get(key) for key in ("round", "honba", "dealer")],
                                 len(response.get("rivers", {}).get("self", ())))
                        prior = (last_controls and last_controls[1] == scope
                                 and captured - last_controls[0] <= 6_000_000_000)
                        reaction_buttons = "none" in controls and bool({"chi", "pon"} & controls.keys())
                        if prior and not panel and (own or not reaction_buttons):
                            _, _, previous, cards, boxes, brightness = last_controls
                            closed = ({"reach", "kan"} & previous.keys()) - controls.keys()
                            if closed and not ({"hora", "reach", "kan"} & controls.keys()):
                                slots = highlighted_reach_slots(
                                    frame, cards, boxes, lambda tile: read_face(tile, reader.templates, hand=True),
                                    baseline=brightness)
                                if slots:
                                    if "reach" in closed:
                                        response["reach_slots"] = slots
                                    if "kan" in closed:
                                        response["kan_slots"] = slots
                                    response["action_buttons"] = {kind: point for kind, point in controls.items()
                                                                  if kind == "none"}
                                    response["reaction_prompt"] = False
                        if {"reach", "kan"} & controls.keys() and not (response.get("reach_slots") or response.get("kan_slots")):
                            cards = tuple(response.get("hand") or ())
                            if response.get("drawn"):
                                cards += (response["drawn"],)
                            boxes = response.get("hand_boxes") or ()
                            brightness = hand_brightness(frame, boxes) if {"reach", "kan"} & controls.keys() else ()
                            last_controls = (captured, scope, controls, cards, boxes, brightness)
                    response["frame_size"] = frame_size
                except (OSError, ValueError):
                    response = {"status": "waiting", "message": "等待全屏牌桌"}
                except subprocess.SubprocessError:
                    response = {"status": "waiting", "message": "等待清晰牌面"}
                response["vision_ms"] = round((perf_counter() - started) * 1000)
            response["captured_ns"] = captured
            response["source_hwnd"] = hwnd
            print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
