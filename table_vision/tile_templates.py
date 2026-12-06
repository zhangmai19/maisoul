"""Match normalized Mahjong Soul glyphs against labeled examples."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter


def glyph(tile, *, horizontal_margin=.10, vertical_margin=.08):
    width, height = tile.size
    inset_x = round(horizontal_margin * width)
    inset_y = round(vertical_margin * height)
    tile = tile.crop((inset_x, inset_y, width - inset_x, height - inset_y))
    pixels = np.asarray(tile, dtype=np.float32)
    r, g, b = pixels.transpose(2, 0, 1)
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
    red = np.clip((r - np.maximum(g, b)) / 125, 0, 1)
    green = np.clip((g - np.maximum(r, b)) / 90, 0, 1)
    neutral = ink * np.clip(1 - 2.0 * np.maximum(red, green), 0, 1)
    channels = (ink, red * keep, green * keep, neutral)
    return np.stack([
        np.asarray(
            Image.fromarray(np.uint8(255 * channel[narrow]))
            .resize((44, 56), Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(1.15)),
            dtype=np.float32,
        ) / 255
        for channel in channels
    ])


class TemplateBank:
    def __init__(self, samples):
        self.labels = tuple(samples)
        self.templates = np.concatenate([np.stack(samples[label]) for label in self.labels])
        self.matrix = self.templates.reshape(len(self.templates), -1)
        self.squared = np.einsum("ij,ij->i", self.matrix, self.matrix)
        pooled = self.templates.reshape(len(self.templates), 4, 28, 2, 22, 2).mean(axis=(3, 5))
        self.pooled = pooled.reshape(len(self.templates), -1)
        self.pooled_squared = np.einsum("ij,ij->i", self.pooled, self.pooled)
        counts = np.array([len(samples[label]) for label in self.labels])
        self.starts = np.r_[0, np.cumsum(counts[:-1])]

    def __len__(self):
        return len(self.labels)

    def match(self, feature):
        flat = feature.reshape(-1)
        pooled = feature.reshape(4, 28, 2, 22, 2).mean(axis=(2, 4)).reshape(-1)
        product = np.einsum("ij,j->i", self.pooled, pooled)
        lower = (self.pooled_squared + (pooled @ pooled) - 2 * product) / pooled.size
        low_per_label = np.minimum.reduceat(lower, self.starts)

        # Average pooling lower-bounds the full squared distance. Evaluate one
        # template from each of two labels to bound the runner-up before pruning.
        first, second = np.argsort(low_per_label)[:2]
        ends = np.r_[self.starts[1:], len(lower)]
        representatives = [start + lower[start:end].argmin()
                           for label in (first, second)
                           for start, end in [(self.starts[label], ends[label])]]
        seeds = self.matrix[representatives] - flat
        bound = float(np.einsum("ij,ij->i", seeds, seeds).max()) / flat.size
        candidates = np.flatnonzero(lower <= bound + .000001)
        kept = self.matrix[candidates]
        score = (self.squared[candidates] + (flat @ flat) - 2 * np.einsum("ij,j->i", kept, flat)) / flat.size
        distance = np.full(len(lower), np.inf, dtype=np.float32)
        distance[candidates] = score
        per_label = np.minimum.reduceat(distance, self.starts)
        first, second = np.argsort(per_label)[:2]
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
