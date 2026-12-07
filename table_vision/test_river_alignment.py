import os
from pathlib import Path
import unittest

from PIL import Image, ImageDraw

from river_geometry import ROWS, TILE_HEIGHT, warp_row
from table_reader import DORA_SLOTS, open_frame, read_dora, read_river_row, read_rivers, references
from tile_templates import template_bank


class RiverAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(os.getenv("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (cls.data / "hand_labels.json").is_file():
            raise unittest.SkipTest("Set MAISOUL_DATA to the workspace with the labeled screenshots.")
        cls.templates = template_bank(references(cls.data, set()))

    def test_recorded_rows_with_sideways_tiles_keep_their_last_tile(self):
        right = read_rivers(open_frame(self.data / "6.png"), self.templates)["right"]
        left = read_rivers(open_frame(self.data / "8.png"), self.templates)["left"]
        across = read_rivers(open_frame(self.data / "8.png"), self.templates)["across"]
        for entries, expected in ((right[:6], "S 1p 6m 2m* N 8m"),
                                  (left[6:12], "E W 9m 2p 3s* 9p"),
                                  (across[12:], "5m* S")):
            actual = [entry["pai"] + ("*" if entry["riichi"] else "") for entry in entries]
            self.assertEqual(actual, expected.split())

    def test_shifted_row_resynchronizes_at_the_end_of_the_wider_tile(self):
        source = warp_row(open_frame(self.data / "6.png"), ROWS["right"][0], 7, pad_left=12)
        row = Image.new("RGB", source.size, (35, 52, 45))
        bounds = (12, 63, 119, 176, 251, 307, 361)
        cursor = 19
        for index, (left, right) in enumerate(zip(bounds, bounds[1:])):
            tile = source.crop((left, 0, right, TILE_HEIGHT))
            width = tile.width + (9 if index == 3 else 1)
            row.paste(tile.resize((width, TILE_HEIGHT), Image.Resampling.BICUBIC), (cursor, 0))
            cursor += width
        entries, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
        self.assertTrue(rotated)
        self.assertEqual([entry["pai"] for entry in entries], "S 1p 6m 2m N 8m".split())

    def test_own_sideways_tile_can_be_at_or_before_the_row_end(self):
        source = warp_row(open_frame(self.data / "3.png"), ROWS["self"][0], 7, pad_left=12)
        bounds = (12, 68, 125, 182, 239, 296, 355)
        expected = "1p 1p P 1s S 4s".split()
        for turned in (4, 5):
            with self.subTest(index=turned):
                row = Image.new("RGB", source.size, (35, 52, 45))
                cursor = 16
                for index, (left, right) in enumerate(zip(bounds, bounds[1:])):
                    tile = source.crop((left, 0, right, TILE_HEIGHT))
                    if index == turned:
                        tile = tile.transpose(Image.Transpose.ROTATE_90).resize((77, 57), Image.Resampling.BICUBIC)
                    row.paste(tile, (cursor, 12 if index == turned else 0))
                    cursor += tile.width
                entries, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
                self.assertTrue(rotated)
                self.assertEqual([entry["pai"] for entry in entries], expected)
                self.assertEqual([index for index, entry in enumerate(entries) if entry["riichi"]], [turned])

    def test_unread_row_end_does_not_hide_an_occupied_next_row(self):
        frame = open_frame(self.data / "3.png")
        ImageDraw.Draw(frame).polygon(((1079, 543), (1135, 543), (1142, 601), (1083, 601)), fill=(35, 52, 45))
        river = read_rivers(frame, self.templates)["self"]
        self.assertIsNone(river[5]["pai"])
        self.assertEqual([entry["pai"] for entry in river[6:]], "2p 8m 9s 9s 8s".split())

    def test_nominal_alignment_beats_a_false_seam_inside_an_upright_tile(self):
        templates = template_bank(references(self.data, {"10.png"}))
        river = read_rivers(open_frame(self.data / "10.png"), templates)["right"]
        self.assertEqual([entry["pai"] for entry in river],
                         "8s 2s 2p 6p 9s 6s 5sr 6p 9p 3p F S 9m 7s 8s C 5s C".split())

    def test_dora_keeps_an_occluded_slot_before_visible_indicators(self):
        patch = open_frame(self.data / "1.png").crop(DORA_SLOTS[0])
        frame = Image.new("RGB", (1919, 1079), (38, 49, 46))
        frame.paste(patch, DORA_SLOTS[1][:2])
        frame.paste(patch, DORA_SLOTS[4][:2])
        self.assertEqual(read_dora(frame, self.templates), [None, "8p", None, None, "8p"])


if __name__ == "__main__":
    unittest.main()
