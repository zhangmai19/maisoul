"""Recognize the bottom hand in saved Mahjong Soul screenshots.

Dependencies: Pillow and NumPy. Reference screenshots and hand_labels.json
are loaded from the same folder. An unrecognized tile is reported as null.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image


REFERENCE_SIZE = (1919, 1079)
MAX_DISTANCE = 0.047
MIN_MARGIN = 0.012


def bright_face_columns(pixels, top, bottom):
    band = pixels[top:bottom]
    pale = (band.min(axis=2) > 115) & (np.ptp(band, axis=2) < 35)
    return pale.mean(axis=0) > 0.65


def find_tiles(image, *, return_boxes=False):
    width, height = image.size
    ref_width, ref_height = REFERENCE_SIZE
    if abs(width * ref_height / (height * ref_width) - 1) > 0.015:
        raise ValueError("Expected a screenshot with the reference aspect ratio")
    if image.size != REFERENCE_SIZE:
        image = image.resize(REFERENCE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(image)
    # Both bands are on the upright tile faces below the replay controls.
    face = bright_face_columns(pixels, 940, 954) & bright_face_columns(pixels, 1060, 1069)
    face[:190] = face[1890:] = False
    edges = np.flatnonzero(np.diff(np.r_[False, face, False]))
    bounds = [(int(left), int(right)) for left, right in zip(edges[::2], edges[1::2])
              if 80 <= right - left <= 102]
    gaps = [right[0] - left[1] for left, right in zip(bounds, bounds[1:])]
    if bounds:
        if abs(bounds[0][0] - 223) > 25 or len(bounds) > 14:
            raise ValueError("Tile positions do not match the reference layout")
        if any(gap > 14 for gap in gaps[:-1]):
            raise ValueError("Unexpected gap inside the standing hand")
    drawn = len(bounds) % 3 == 2 and len(bounds) >= 2 and gaps[-1] > 14
    boxes = [(left + 9, 952, right - 9, 1067) for left, right in bounds]
    crops = [image.crop(box) for box in boxes]
    if return_boxes:
        return crops, drawn, boxes
    return crops, drawn


def tile_features(tile):
    rgb = np.asarray(tile.resize((48, 72), Image.Resampling.BILINEAR), dtype=np.float32)
    red, green, blue = rgb.transpose(2, 0, 1)
    ink = np.clip((185 - rgb.min(axis=2)) / 150, 0, 1)
    red_ink = np.maximum(red - np.maximum(green, blue), 0) / 255
    green_ink = np.maximum(green - np.maximum(red, blue), 0) / 255
    return np.stack((ink, red_ink, green_ink))


def load_frame(path):
    with Image.open(path) as image:
        crops, drawn = find_tiles(image.convert("RGB"))
    return [tile_features(tile) for tile in crops], drawn


def load_references(labels_path):
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    references = {}
    for name, hand in labels.items():
        features, drawn = load_frame(labels_path.parent / name)
        expected = hand["standing"] + ([hand["drawn"]] if hand["drawn"] else [])
        if len(features) != len(expected) or drawn != bool(hand["drawn"]):
            raise ValueError(f"Detected layout does not match the labels for {name}")
        references[name] = (list(zip(expected, features)), drawn)
    return references, labels


def make_templates(references, exclude=()):
    templates = defaultdict(list)
    for name, (tiles, _) in references.items():
        if name not in exclude:
            for label, feature in tiles:
                templates[label].append(feature)
    return {label: np.stack(features) for label, features in templates.items()}


def match(feature, templates):
    if not templates:
        return None
    scores = sorted(
        (float(np.abs(variants - feature).mean(axis=(1, 2, 3)).min()), label)
        for label, variants in templates.items()
    )
    distance, label = scores[0]
    margin = scores[1][0] - distance if len(scores) > 1 else 1.0
    if distance > MAX_DISTANCE or margin < MIN_MARGIN:
        return None
    return label


def replay_identifier(name, label):
    return label.get("replay_group") or label.get("replay_url") or name


def validate(references, replay_groups=None):
    totals = {
        "frames": len(references), "visible_tiles": 0, "seen_type_correct": 0,
        "seen_type_rejected": 0, "unseen_type_rejected": 0, "wrong": 0,
    }
    frames = {}
    for name, (tiles, drawn) in references.items():
        excluded = (name,)
        if replay_groups is not None:
            excluded = replay_groups[name]
        templates = make_templates(references, exclude=excluded)
        predictions = []
        errors = []
        for slot, (label, feature) in enumerate(tiles, 1):
            prediction = match(feature, templates)
            predictions.append(prediction)
            totals["visible_tiles"] += 1
            if prediction == label:
                totals["seen_type_correct"] += 1
            elif prediction is None:
                key = "seen_type_rejected" if label in templates else "unseen_type_rejected"
                totals[key] += 1
            else:
                totals["wrong"] += 1
                errors.append({"slot": slot, "expected": label, "read": prediction})
        frames[name] = {
            "standing": predictions[:-1] if drawn else predictions,
            "drawn": predictions[-1] if drawn else None,
            "drawn_slot": drawn,
            "errors": errors,
        }
    metric = "leave_one_replay_out" if replay_groups is not None else "leave_one_frame_out"
    return {metric: totals, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screenshots", type=Path, nargs="*")
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("hand_labels.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Hold out each labeled frame in turn")
    mode.add_argument("--validate-replays", action="store_true", help="Hold out each labeled replay in turn")
    args = parser.parse_args()
    if not (args.validate or args.validate_replays or args.screenshots):
        parser.error("provide one or more saved screenshots, or choose a validation mode")
    references, labels = load_references(args.labels)
    if args.validate or args.validate_replays:
        replay_groups = None
        if args.validate_replays:
            groups = defaultdict(set)
            for name, hand in labels.items():
                groups[replay_identifier(name, hand)].add(name)
            replay_groups = {name: group for group in groups.values() for name in group}
        print(json.dumps(validate(references, replay_groups), ensure_ascii=False, indent=2))
        return
    templates = make_templates(references)
    result = {}
    for screenshot in args.screenshots:
        features, drawn = load_frame(screenshot)
        tiles = [match(feature, templates) for feature in features]
        result[str(screenshot)] = {
            "status": "visible_hand" if tiles else "no_visible_hand",
            "standing": tiles[:-1] if drawn else tiles,
            "drawn": tiles[-1] if drawn else None,
            "drawn_slot": drawn,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
