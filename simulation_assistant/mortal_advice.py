"""Turn observed MJAI events into ranked Mortal-S42 recommendations."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from mortal_runtime.encoder import mjai, state as rules
from mortal_runtime.model import Brain, DQN
from tile_stats import ACTION_TILES, REDS, TILE_CN

CHECKPOINT_SHA256 = "e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660"
ACTION_COUNT = 46
TEMPERATURE = 0.85
REACH, CHI_LOW, CHI_HIGH, PON, KAN, HORA, ABORT, PASS = 37, 38, 40, 41, 42, 43, 44, 45


class DecisionEncoder:
    engine_type = "mortal"
    version = 4
    is_oracle = False
    enable_quick_eval = False
    enable_rule_based_agari_guard = False
    name = "Maisoul"

    def __init__(self):
        self.observations = self.masks = ()

    def react_batch(self, observations, masks, _hidden):
        self.observations = observations
        self.masks = masks
        # The decoder needs a legal choice, but the assistant scores the full mask below.
        choices = [PASS if mask[PASS] else int(np.flatnonzero(mask)[0]) for mask in masks]
        return choices, [[0.0] * ACTION_COUNT for mask in masks], [mask.tolist() for mask in masks], [True] * len(masks)


class MortalAdvice:
    def __init__(self, weights):
        with Path(weights).open("rb") as checkpoint:
            if hashlib.file_digest(checkpoint, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Mortal-S42 权重校验失败")
        configured = os.environ.get("MORTAL_DEVICE", "")
        self.device = torch.device(configured or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.brain = Brain(version=4, conv_channels=192, num_blocks=40).eval()
        self.dqn = DQN(version=4).eval()
        tensors = torch.load(weights, map_location="cpu", weights_only=True)
        self.brain.load_state_dict(tensors["mortal"])
        self.dqn.load_state_dict(tensors["current_dqn"])
        self.amp = self.device.type == "cuda" and os.environ.get("MORTAL_FP32") != "1"
        self.amp_dtype = torch.bfloat16 if self.amp and torch.cuda.is_bf16_supported() else torch.float16
        self.bfloat16 = self.amp and self.amp_dtype == torch.bfloat16
        dtype = torch.bfloat16 if self.bfloat16 else torch.float32
        self.brain.to(device=self.device, dtype=dtype)
        self.dqn.to(device=self.device, dtype=dtype)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.score([np.zeros((1012, 34), dtype=np.float32)], [np.ones(ACTION_COUNT, dtype=bool)])
        if self.device.type == "cpu":
            torch.set_num_threads(int(os.environ.get("MORTAL_CPU_THREADS", min(os.cpu_count() or 1, 8))))

    @torch.inference_mode()
    def score(self, observations, masks):
        obs = torch.as_tensor(np.stack(observations), dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(np.stack(masks), dtype=torch.bool, device=self.device)
        if self.bfloat16:
            obs = obs.to(torch.bfloat16)
        with torch.autocast(self.device.type, enabled=self.amp and not self.bfloat16, dtype=self.amp_dtype):
            return self.dqn(self.brain(obs), mask).float().cpu()

    def evaluate(self, events, actor=0):
        if not events:
            return []
        encoder = DecisionEncoder()
        bot = mjai.Bot(encoder, actor)
        timeline = [json.dumps(event, separators=(",", ":")) for event in events]
        for i, event in enumerate(timeline):
            bot.react(event, can_act=i == len(timeline) - 1)
        if not encoder.masks:
            return []
        mask = encoder.masks[-1]
        last = events[-1]
        if last["type"] == "dahai" and last["actor"] != actor and not mask[CHI_LOW:HORA + 1].any():
            return []

        scores = self.score(encoder.observations[-1:], encoder.masks[-1:])[0]
        probabilities = (scores / TEMPERATURE).softmax(dim=-1).tolist()
        kan_tile = None
        if len(encoder.masks) > 1:
            kan_scores = self.score(encoder.observations[:1], encoder.masks[:1])[0]
            kan_tile = ACTION_TILES[int(kan_scores.argmax())]
        state = getattr(bot, "state", None)
        if state is None:
            state = rules.PlayerState(actor)
            for event in timeline:
                state.update(event)
        candidates = []
        for index in np.flatnonzero(mask).tolist():
            label, action = describe(index, state, actor, last, bool(mask[PASS]), kan_tile)
            candidates.append({"label": label, "mjai": action, "prob": round(probabilities[index] * 100, 1),
                               "q": round(float(scores[index]), 3), "idx": index})
        return sorted(candidates, key=lambda candidate: -candidate["q"])


def describe(index, state, actor, last, reacting, kan_tile):
    if index < len(ACTION_TILES):
        tile = ACTION_TILES[index]
        return f"切 {TILE_CN[tile]} ({tile})", {
            "type": "dahai", "actor": actor, "pai": tile,
            "tsumogiri": last["type"] == "tsumo" and last.get("actor") == actor and tile == state.last_self_tsumo()}
    if index == REACH:
        return "立直", {"type": "reach", "actor": actor}
    if index == HORA:
        return "和了", {"type": "hora", "actor": actor, "target": last["actor"] if reacting else actor}
    if index == ABORT:
        return "九种九牌流局", {"type": "ryukyoku"}
    if index == PASS:
        return "跳过", {"type": "none"}

    reds = {red[:-1]: red for red, present in zip(REDS, state.akas_in_hand) if present}
    if reacting:
        called = state.last_kawa_tile()
        base = called.removesuffix("r")
        action = {"actor": actor, "target": last["actor"], "pai": called}
        if CHI_LOW <= index <= CHI_HIGH:
            start = int(base[0]) - (index - CHI_LOW)
            partners = [f"{rank}{base[1]}" for rank in range(start, start + 3) if rank != int(base[0])]
            return "吃", dict(action, type="chi", consumed=[reds.get(p, p) for p in partners])
        group = [reds.get(base, base), base]
        if index == PON:
            return "碰", dict(action, type="pon", consumed=group)
        return "杠", dict(action, type="daiminkan", consumed=[*group, base])

    concealed = state.ankan_candidates()
    added = state.kakan_candidates()
    tile = (kan_tile or (concealed or added)[0]).removesuffix("r")
    if any(tile == option.removesuffix("r") for option in concealed):
        return "暗杠", {"type": "ankan", "actor": actor, "consumed": [reds.get(tile, tile), tile, tile, tile]}
    drawn = reds.get(tile, tile)
    previous = f"{tile}r" if tile.startswith("5") and drawn == tile else tile
    return "加杠", {"type": "kakan", "actor": actor, "pai": drawn, "consumed": [previous, tile, tile]}
