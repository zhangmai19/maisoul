"""Tile naming and shanten calculations shared by the assistant."""

from collections import Counter

from riichienv import calculate_shanten

SUITS = {"m": "万", "p": "筒", "s": "索"}
NUMERALS = "一二三四五六七八九"
HONORS = dict(zip("ESWNPFC", "东南西北白发中"))
TILES = tuple(f"{rank}{suit}" for suit in SUITS for rank in range(1, 10)) + tuple(HONORS)
REDS = tuple(f"5{suit}r" for suit in SUITS)
ACTION_TILES = TILES + REDS
TILE_CN = {f"{rank}{suit}": number + name
           for suit, name in SUITS.items() for rank, number in enumerate(NUMERALS, 1)}
TILE_CN.update(HONORS)
TILE_CN.update({red: "赤" + TILE_CN[red[:-1]] for red in REDS})


def count_visible_tiles(board):
    seen = Counter(tile.removesuffix("r") for tile in board.get("human_hand", ()))
    seen.update(tile.removesuffix("r") for tile in board.get("dora_markers", ()))
    seen.update(discard["pai"].removesuffix("r") for river in board.get("discards", ())
                for discard in river if not discard.get("called"))
    seen.update(tile.removesuffix("r") for groups in board.get("melds", ())
                for group in groups for tile in group["tiles"])
    return [seen[tile] for tile in TILES]


def compute_discard_ukeire(board, discard, *, visible):
    hand = Counter(tile.removesuffix("r") for tile in board["human_hand"])
    hand[discard.removesuffix("r")] -= 1
    counts = [hand[tile] for tile in TILES]
    physical = [4 * i + copy for i, amount in enumerate(counts) for copy in range(amount)]
    shanten = calculate_shanten(physical)
    ukeire = sum(4 - seen for i, seen in enumerate(visible)
                 if seen < 4 and counts[i] < 4
                 and calculate_shanten([*physical, 4 * i + counts[i]]) < shanten)
    return {"shanten": shanten, "ukeire": ukeire}
