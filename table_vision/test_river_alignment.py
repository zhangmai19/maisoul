import os
from pathlib import Path
import unittest

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from river_geometry import ROWS, TILE_HEIGHT, TILE_WIDTH, upright_tile, warp_row
from table_reader import DORA_SLOTS, open_frame, read_dora, read_face, read_hand, read_river_row, read_rivers, references
from simulation_assistant.reaction_prompt import hand_brightness, highlighted_reach_slots, visible_choice_groups
from tile_templates import template_bank


class RiverAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(os.getenv("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (cls.data / "hand_labels.json").is_file():
            raise unittest.SkipTest("Set MAISOUL_DATA to the workspace with the labeled screenshots.")
        cls.examples = list(references(cls.data, set()))
        cls.templates = template_bank(cls.examples)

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

    def test_sideways_honors_keep_their_glyph_in_shadow_and_blue_highlights(self):
        cases = (
            ("3.png", (12, 68, 125, 182, 239, 296, 355), "1p 1p P 1s S 4s", 2, 10),
            ("7.png", (12, 65, 122, 177, 235, 291, 348), "W C 1s N S S", 0, 18),
            ("7.png", (12, 65, 122, 177, 235, 291, 348), "W C 1s N S S", 5, 3),
        )
        for name, bounds, expected, turned, top in cases:
            source = warp_row(open_frame(self.data / name), ROWS["self"][0], 7, pad_left=12)
            for lighting in ("normal", "dim", "blue", "deep_blue"):
                with self.subTest(tile=expected.split()[turned], lighting=lighting):
                    row = Image.new("RGB", source.size, (35, 52, 45))
                    cursor = 16
                    for index, (left, right) in enumerate(zip(bounds, bounds[1:])):
                        tile = source.crop((left, 0, right, TILE_HEIGHT))
                        y = 0
                        if index == turned:
                            tile = tile.transpose(Image.Transpose.ROTATE_90).resize((79, 55), Image.Resampling.BICUBIC)
                            y = top
                            if lighting == "dim":
                                tile = ImageEnhance.Brightness(tile).enhance(.64)
                            elif lighting in ("blue", "deep_blue"):
                                opacity = .48 if lighting == "blue" else .68
                                tile = Image.blend(tile, Image.new("RGB", tile.size, (105, 158, 221)), opacity)
                        row.paste(tile, (cursor, y))
                        cursor += tile.width
                    entries, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
                    self.assertTrue(rotated)
                    self.assertEqual([entry["pai"] for entry in entries], expected.split())
                    self.assertEqual([index for index, entry in enumerate(entries) if entry["riichi"]], [turned])

    def test_live_riichi_picker_filters_to_the_bright_seven_man(self):
        before_path, selection_path = self.data / "16.png", self.data / "17.png"
        if not before_path.is_file() or not selection_path.is_file():
            self.skipTest("The live riichi selection pair is not installed.")
        before, selection = open_frame(before_path), open_frame(selection_path)
        hand = read_hand(before, self.templates)
        cards = [*hand["hand"], hand["drawn"]]
        boxes = hand["hand_boxes"]
        classify = lambda tile: read_face(tile, self.templates, hand=True)
        self.assertEqual(highlighted_reach_slots(before, cards, boxes, classify), [])
        slots = highlighted_reach_slots(selection, cards, boxes, classify)
        self.assertEqual(slots, [5])
        self.assertEqual(cards[slots[0]], "7m")

    def test_riichi_reads_every_highlight_against_its_own_tile(self):
        if not (self.data / "17.png").is_file():
            self.skipTest("The live riichi selection pair is not installed.")
        before = open_frame(self.data / "16.png")
        selection = open_frame(self.data / "17.png")
        hand = read_hand(before, self.templates)
        cards = [*hand["hand"], hand["drawn"]]
        boxes = hand["hand_boxes"]
        other = boxes[6]
        # Leave the seven-man highlighted from the live image and add a second, slightly dimmer option.
        selection.paste(ImageEnhance.Brightness(before.crop(other)).enhance(.91), other[:2])
        slots = highlighted_reach_slots(
            selection, cards, boxes, lambda tile: read_face(tile, self.templates, hand=True),
            baseline=hand_brightness(before, boxes),
        )
        self.assertEqual([cards[index] for index in slots], ["7m", "2p"])

    def test_meld_picker_detects_a_variable_number_of_groups(self):
        path = self.data / "13.png"
        if not path.is_file():
            self.skipTest("The live meld picker sample is not installed.")
        sample = open_frame(path)
        classify = lambda tile: read_face(tile, self.templates, hand=True)
        real = visible_choice_groups(sample, classify)
        self.assertEqual([tiles for tiles, _ in real], [("1p", "2p"), ("2p", "4p"), ("4p", "5p")])
        self.assertTrue(860 < real[1][1][0] * sample.width < 940)

        surfaces = {code: sample.crop((x, 708, x + 78, 826))
                    for code, x in (("1p", 661), ("2p", 741), ("4p", 941), ("5p", 1141))}
        surfaces["?"] = Image.new("RGB", (78, 118), (196, 121, 47))

        def compose(groups):
            image = Image.new("RGB", sample.size, (34, 53, 49))
            content_width = sum(80 * len(group) for group in groups) + 38 * (len(groups) - 1)
            width = max(350, content_width + 110)
            left = round((image.width - width) / 2)
            draw = ImageDraw.Draw(image)
            draw.rectangle((left, 700, left + width, 851), fill=(87, 83, 79))
            draw.line((left, 851, left + width, 851), fill=(223, 160, 88), width=4)
            image.paste(sample.crop((748, 645, 1172, 694)), (748, 645))
            x = round((image.width - content_width) / 2)
            for group in groups:
                for code in group:
                    image.paste(surfaces[code], (x, 708))
                    x += 80
                x += 38
            return image

        patterns = (
            [("2p", "4p")],
            [("1p", "2p"), ("2p", "4p")],
            [("1p", "2p"), ("2p", "4p"), ("4p", "5p"), ("1p", "5p"), ("2p", "5p")],
            [("2p",), ("?", "5p", "5p", "?")],
        )
        for pattern in patterns:
            with self.subTest(pattern=pattern):
                found = visible_choice_groups(compose(pattern), classify)
                self.assertEqual([tiles for tiles, _ in found], [tuple(sorted(group)) for group in pattern])

    def test_riichi_at_start_of_second_row_below_existing_tiles(self):
        path = self.data / "15.png"
        if not path.is_file():
            self.skipTest("The later live riichi capture is not installed.")
        self_river = read_rivers(open_frame(path), self.templates)["self"]
        self.assertEqual(self_river[-1], {"pai": "3m", "riichi": True})

    def test_sideways_five_sou_handles_compressed_and_wide_faces(self):
        samples = (("8.png", "self", 3, "5s"), ("10.png", "right", 0, "5sr"))
        for name, seat, slot, expected in samples:
            source = warp_row(open_frame(self.data / name), ROWS[seat][1], 7, pad_left=12)
            standing = upright_tile(source, 12 + slot * TILE_WIDTH)
            for top, width, height, shift, opacity in ((24, 85, 52, 4, .4), (4, 82, 49, -5, 0), (0, 85, 49, 4, .4)):
                with self.subTest(tile=expected, top=top, width=width):
                    tile = standing.transpose(Image.Transpose.ROTATE_90).resize((width, height), Image.Resampling.BICUBIC)
                    tile = Image.blend(tile, Image.new("RGB", tile.size, (105, 158, 221)), opacity)
                    row = Image.new("RGB", source.size, (35, 52, 45))
                    row.paste(tile, (12 + shift, top))
                    entries, sideways = read_river_row(row, self.templates, 1, lead=12, rotated=False)
                    self.assertTrue(sideways)
                    self.assertEqual(entries, [{"pai": expected, "riichi": True}])

    def test_red_fives_keep_their_color_when_sideways_and_next_to_other_tiles(self):
        source = warp_row(open_frame(self.data / "3.png"), ROWS["self"][0], 7, pad_left=12)
        bounds = (12, 68, 125, 182, 239, 296, 355)
        for code, blend in (("5mr", .48), ("5pr", 0), ("5sr", .68)):
            raw = next(tile for name, tile in self.examples if name == code and tile.height > 100)
            face = ImageOps.expand(raw, border=4, fill=(214, 213, 211))
            face = face.transpose(Image.Transpose.ROTATE_90).resize((85, 52), Image.Resampling.BICUBIC)
            face = Image.blend(face, Image.new("RGB", face.size, (105, 158, 221)), blend)
            for position in (2, 4, 5):
                with self.subTest(tile=code, position=position):
                    row = Image.new("RGB", source.size, (35, 52, 45))
                    x = 16
                    for index, (left, right) in enumerate(zip(bounds, bounds[1:])):
                        tile = face if index == position else source.crop((left, 0, right, TILE_HEIGHT))
                        row.paste(tile, (x, 24 if index == position else 0))
                        x += tile.width
                    actual, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
                    expected = "1p 1p P 1s S 4s".split()
                    expected[position] = code
                    self.assertTrue(rotated)
                    self.assertEqual([entry["pai"] for entry in actual], expected)
                    self.assertEqual([i for i, entry in enumerate(actual) if entry["riichi"]], [position])

    def test_shifted_row_end_reads_a_dim_discard_and_leaves_empty_space_empty(self):
        source = warp_row(open_frame(self.data / "6.png"), ROWS["right"][0], 7, pad_left=12)
        row = Image.new("RGB", source.size, (35, 52, 45))
        row.paste(source.crop((0, 0, 307, TILE_HEIGHT)))
        initial, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
        self.assertTrue(rotated)
        self.assertEqual([entry["pai"] for entry in initial], "S 1p 6m 2m N".split())

        tail = source.crop((307, 0, 361, TILE_HEIGHT)).resize((54, 69), Image.Resampling.BICUBIC)
        row.paste(ImageEnhance.Brightness(tail).enhance(.63), (313, 7))
        recovered, rotated = read_river_row(row, self.templates, 6, lead=12, rotated=False)
        self.assertTrue(rotated)
        self.assertEqual(recovered, [*initial, {"pai": "8m", "riichi": False}])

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
