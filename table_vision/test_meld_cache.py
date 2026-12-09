"""Regressions for concealed-count shortcuts and same-count added kans."""

from pathlib import Path
import os
import unittest
from unittest.mock import patch

from PIL import Image, ImageOps

import meld_reader as melds
from table_reader import open_frame, references, template_bank


class MeldCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.getenv("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (root / "10.png").is_file():
            raise unittest.SkipTest("Set MAISOUL_DATA to the workspace containing the calibration frames.")
        cls.examples = list(references(root, {"10.png"}))
        cls.bank = template_bank(cls.examples)
        cls.frame = open_frame(root / "10.png")

    def test_skip_warp_for_confirmed_empty_seats(self):
        with melds.MeldReader(self.bank) as reader, patch.object(melds, "warp_meld_strip") as warp:
            self.assertEqual(reader.read(self.frame, dict.fromkeys(melds.SEATS, 0)),
                             dict.fromkeys(melds.SEATS, []))
            warp.assert_not_called()

    def test_across_chi_keeps_the_red_five_and_the_called_four(self):
        group = [melds.Tile(code, 0, 56, 70, 60, 0., index == 0)
                 for index, code in enumerate(("4m", "5mr", "6m"))]
        self.assertEqual(melds.meld_kind(group), "chi")
        self.assertEqual(melds.public_group(None, "across", "chi", group, self.bank),
                         {"type": "chi", "tiles": ["4m", "5mr", "6m"], "called": "4m", "called_idx": 0,
                          "from": "right"})

    def test_across_melds_preserve_a_red_five_in_blue_light(self):
        for codes in (("4m", "5mr", "6m"), ("5pr", "5p", "5p"), ("5sr", "5s", "5s")):
            with self.subTest(codes=codes):
                strip = Image.new("RGB", (690, 199), (30, 43, 35))
                cursor = 671
                for index, code in enumerate(reversed(codes)):
                    raw = max((sample for name, sample in self.examples if name == code),
                              key=lambda sample: sample.height > 100)
                    sideways = index == 2
                    width, height = (72, 50) if sideways else (54, 69)
                    if sideways:
                        raw = raw.transpose(Image.Transpose.ROTATE_90)
                    elif code in {"5mr", "6m"}:
                        raw = raw.resize((42, 58), Image.Resampling.BILINEAR)
                    raw = ImageOps.expand(raw, border=3, fill=(217, 217, 213))
                    raw = raw.resize((width - 2, height - 2), Image.Resampling.BILINEAR)
                    raw = Image.blend(raw, Image.new("RGB", raw.size, (105, 158, 221)), .52)
                    cursor -= width
                    strip.paste(raw, (cursor + 1, 187 - height))
                groups = melds.read_strip(strip, "across", self.bank).groups
                self.assertEqual(groups, [{"type": "chi" if codes[0] == "4m" else "pon", "tiles": list(codes),
                                           "called": codes[0], "called_idx": 0, "from": "right"}])

    def test_added_kan_refreshes_a_group_with_unchanged_count(self):
        for seat in ("left", "right"):
            with self.subTest(seat=seat):
                self.check_added_kan(seat)

    def check_added_kan(self, seat):
        points = melds.MELD_STRIPS[seat]
        stacked = melds.warp_meld_strip(self.frame, points)
        complete = melds.read_strip(stacked, seat, self.bank)
        self.assertIn("kakan", [group["type"] for group in complete.groups])
        x0, y0, x1, y1 = min(complete.regions, key=lambda box: box[1])
        unstacked = stacked.copy()
        # Remove the elevated tile while retaining the sideways tile underneath.
        unstacked.paste((28, 42, 38), (x0, y0, x1, y1 - 5))
        background_changed = unstacked.copy()
        background_changed.paste((0, 0, 0), (5, 5, 30, 30))
        counts = dict.fromkeys(melds.SEATS, 0)
        counts[seat] = len(complete.groups)

        with melds.MeldReader(self.bank) as reader:
            with patch.object(melds, "warp_meld_strip", side_effect=(unstacked, background_changed, stacked)):
                with patch.object(reader.pool, "submit", wraps=reader.pool.submit) as submit:
                    initial = reader.read(self.frame, counts)[seat]
                    self.assertIn("pon", [group["type"] for group in initial])
                    self.assertEqual(reader.read(self.frame, counts)[seat], initial)
                    self.assertEqual(submit.call_count, 1)
                    self.assertEqual(reader.read(self.frame, counts)[seat], complete.groups)
                    self.assertEqual(submit.call_count, 2)


if __name__ == "__main__":
    unittest.main()
