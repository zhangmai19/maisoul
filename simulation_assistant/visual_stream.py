"""Read Windows capture packets from stdin and write public-frame JSON to stdout."""

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

from capture_protocol import HEADER
from reaction_prompt import has_reaction_prompt, skip_reference

BASE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "table_vision"))
    from table_reader import TableReader, normalize_frame, open_frame, read_calibration

    data = args.references or args.root
    config = read_calibration(data)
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
    tesseract = shutil.which("tesseract")
    if tesseract is None:
        raise RuntimeError("Tesseract was not found in WSL.")
    previous_source = 0
    with TableReader(data, tesseract) as reader:
        while header := sys.stdin.buffer.read(HEADER.size):
            if len(header) != HEADER.size:
                raise EOFError("Incomplete capture header")
            length, captured, hwnd = HEADER.unpack(header)
            if hwnd and hwnd != previous_source:
                reader.reset()
                previous_source = hwnd
            if length == 0:
                response = {"status": "waiting", "message": "请打开雀魂客户端或 Edge 里的雀魂"}
            else:
                if length > 10 * 1024 * 1024:
                    raise ValueError("Capture packet is too large")
                data = sys.stdin.buffer.read(length)
                if len(data) != length:
                    raise EOFError("Incomplete capture image")
                try:
                    with Image.open(io.BytesIO(data)) as source:
                        frame = normalize_frame(source)
                    response = reader.read(frame)
                    response["reaction_prompt"] = any(has_reaction_prompt(frame, template) for template in reactions)
                except (OSError, ValueError):
                    response = {"status": "waiting", "message": "等待全屏牌桌"}
                except subprocess.SubprocessError:
                    response = {"status": "waiting", "message": "等待清晰牌面"}
            response["captured_ns"] = captured
            response["source_hwnd"] = hwnd
            print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
