"""Match normalized Mahjong Soul glyphs against labeled examples."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter

FIVES = {"5m", "5p", "5s", "5mr", "5pr", "5sr"}


def balance_tile_light(tile, *, stride=1):
    pixels = np.asarray(tile, dtype=np.float32)
    y, x = tile.height // 8, tile.width // 8
    interior = pixels[y:tile.height - y:stride, x:tile.width - x:stride]
    if not interior.size:
        return tile
    surface = np.percentile(interior, 90, axis=(0, 1))
    brightest = float(surface.max())
    cast = brightest - float(surface.min())
    if brightest < 175 or cast > 35:
        # Restore ink contrast and color relative to the lit tile face.
        gain = max(224 / max(brightest, 110), 1 + cast / 43)
        return Image.fromarray(np.uint8(np.clip(224 + (pixels - surface) * gain, 0, 255)))
    return tile


def five_color(code, feature):
    if code not in FIVES:
        return code
    base = code[:2]
    # Normal five-man has red ink only below the numeral; fives of the
    # other suits have red ink throughout the glyph only on the red copy.
    rows = slice(0, 24) if base == "5m" else slice(None)
    red = float(feature[1, rows].sum())
    ink = float(feature[0, rows].sum())
    if ink and red > max(12., .58 * ink):
        return base + "r"
    if red < .38 * ink:
        return base
    return code


def five_red_ratio(feature):
    if feature is None:
        return 0.0
    ink = float(feature[0].sum())
    return float(feature[1].sum()) / ink if ink else 0.0


def glyph(tile, *, horizontal_margin=.10, vertical_margin=.08):
    width, height = tile.size
    inset_x = round(horizontal_margin * width)
    inset_y = round(vertical_margin * height)
    tile = tile.crop((inset_x, inset_y, width - inset_x, height - inset_y))
    pixels = np.asarray(tile, dtype=np.float32)
    r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    darkest = np.minimum(np.minimum(r, g), b)
    base = np.percentile(darkest, 90)
    if base < 100:
        return None
    ink = np.clip((base - darkest - 34) / max(base - 52, 1), 0, 1)
    keep = ink > .38
    if keep.mean() < .015:
        return np.zeros((4, 56, 44), dtype=np.float32)
    y, x = np.nonzero(keep)
    narrow = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    r_n, g_n, b_n = r[narrow], g[narrow], b[narrow]
    ink_n, keep_n = ink[narrow], keep[narrow]
    red = np.clip((r_n - np.maximum(g_n, b_n)) / 125, 0, 1)
    green = np.clip((g_n - np.maximum(r_n, b_n)) / 90, 0, 1)
    neutral = ink_n * np.clip(1 - 2.0 * np.maximum(red, green), 0, 1)
    # CMYK packs 4 independent uint8 channels without RGBA alpha premultiplication.
    packed = np.empty((*ink_n.shape, 4), dtype=np.uint8)
    packed[:, :, 0] = np.uint8(255 * ink_n)
    packed[:, :, 1] = np.uint8(255 * (red * keep_n))
    packed[:, :, 2] = np.uint8(255 * (green * keep_n))
    packed[:, :, 3] = np.uint8(255 * neutral)
    blurred = (Image.fromarray(packed, mode="CMYK")
               .resize((44, 56), Image.Resampling.BILINEAR)
               .filter(ImageFilter.GaussianBlur(1.15)))
    return np.asarray(blurred, dtype=np.float32).transpose(2, 0, 1) / 255


class TemplateBank:
    def __init__(self, samples):
        self.labels = tuple(samples)
        self.templates = np.concatenate([np.stack(samples[label]) for label in self.labels])
        self.matrix = np.ascontiguousarray(self.templates.reshape(len(self.templates), -1), dtype=np.float32)
        self.squared = np.einsum("ij,ij->i", self.matrix, self.matrix)
        pooled = self.templates.reshape(len(self.templates), 4, 28, 2, 22, 2).mean(axis=(3, 5))
        self.pooled = np.ascontiguousarray(pooled.reshape(len(self.templates), -1), dtype=np.float32)
        self.pooled_squared = np.einsum("ij,ij->i", self.pooled, self.pooled)
        counts = np.array([len(samples[label]) for label in self.labels])
        self.starts = np.r_[0, np.cumsum(counts[:-1])]
        self.ends = np.r_[self.starts[1:], len(self.templates)]

    def __len__(self):
        return len(self.labels)

    def match(self, feature):
        flat = feature.reshape(-1)
        pooled = feature.reshape(4, 28, 2, 22, 2).mean(axis=(2, 4)).reshape(-1)
        lower = (self.pooled_squared + float(pooled @ pooled) - 2 * np.einsum("ij,j->i", self.pooled, pooled)) / pooled.size
        low_per_label = np.minimum.reduceat(lower, self.starts)

        # Average pooling lower-bounds the full squared distance. Evaluate one
        # template from each of two labels to bound the runner-up before pruning.
        first, second = np.argpartition(low_per_label, 1)[:2]
        if low_per_label[second] < low_per_label[first]:
            first, second = second, first
        representatives = [self.starts[label] + int(lower[self.starts[label]:self.ends[label]].argmin())
                           for label in (first, second)]
        seeds = self.matrix[representatives] - flat
        bound = float(np.einsum("ij,ij->i", seeds, seeds).max()) / flat.size
        candidates = np.flatnonzero(lower <= bound + .000001)
        kept = self.matrix[candidates]
        score = (self.squared[candidates] + float(flat @ flat) - 2 * np.einsum("ij,j->i", kept, flat)) / flat.size
        distance = np.full(len(lower), np.inf, dtype=np.float32)
        distance[candidates] = score
        per_label = np.minimum.reduceat(distance, self.starts)
        first, second = np.argpartition(per_label, 1)[:2]
        if per_label[second] < per_label[first]:
            first, second = second, first
        return self.labels[first], max(0., float(per_label[first])), float(per_label[second] - per_label[first])


def classify(feature, templates):
    if feature is None:
        return None, None, None
    return templates.match(feature)


def template_bank(examples):
    bank = defaultdict(list)
    for name, image in examples:
        feature = glyph(image)
        if feature is not None:
            bank[name].append(feature)
    if len(bank) < 2:
        raise ValueError("At least two distinct template labels are required.")
    return TemplateBank(bank)
