"""Export matching features from labeled frames without storing the original frames."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "simulation_assistant"), str(ROOT / "table_vision")]

from reaction_prompt import action_buttons, skip_reference, win_caption
from table_reader import TableReader, open_frame, read_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = read_calibration(args.references)
    with TableReader(args.references, None) as reader:
        bank = reader.templates
        tile_labels = [name for name, tiles in zip(bank.labels, np.split(bank.templates, bank.starts[1:]), strict=True)
                       for _ in tiles]
        features = {"tile_labels": np.asarray(tile_labels), "tile_features": bank.templates}
        for field, samples in {**reader.numbers, "wind": reader.winds}.items():
            labels, symbols = zip(*samples) if samples else ((), ())
            features[f"{field}_labels"] = np.asarray(labels)
            features[f"{field}_features"] = np.asarray(symbols)

    paths = config.get("reaction_references", [config.get(
        "reaction_reference", "live-recognition-sample/edge-mgzk0xz7/12.png")]) or []
    skips = [skip_reference(open_frame(args.references / path)) for path in ([paths] if isinstance(paths, str) else paths)
             if path and (args.references / path).is_file()]
    features["skip_features"] = np.asarray([mask for mask in skips if mask.any()], dtype=bool)

    wins = []
    paths = config.get("win_references", ["15.png"]) or []
    for path in [paths] if isinstance(paths, str) else paths:
        if (args.references / path).is_file():
            frame = open_frame(args.references / path)
            point = action_buttons(frame, skips).get("hora")
            mask = win_caption(frame, point) if point else None
            if mask is not None:
                wins.append(mask)
    features["win_features"] = np.asarray(wins, dtype=bool)

    with args.output.open("xb") as output:
        np.savez_compressed(output, **features)


if __name__ == "__main__":
    main()
