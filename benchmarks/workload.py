# SPDX-License-Identifier: Apache-2.0
"""Build the fixed-reference and unseen-reference inputs before starting the clock."""

import base64
import hashlib
import random
import wave
from dataclasses import dataclass
from pathlib import Path


FIXED_CLIP = "prompt-wavs/00118280-00000245.wav"
EXCLUDED_CLIP = "prompt-wavs/00004565-00000105.wav"
WARMUP_COUNT = 24
NEW_COUNTS = {1: 72, 8: 128, 16: 160, 32: 192, 64: 288}
NEW_128_COUNT = 512


@dataclass(frozen=True)
class Sample:
    text: str
    reference: str
    transcript: str
    sample_id: str
    seed: int | None = None


def encode(audio: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")


def samples(data: Path, new: bool) -> list[Sample]:
    root = data / "zh"
    rows = [line.split("|") for line in (root / "meta.lst").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 2020:
        raise ValueError("Expected the 2,020-row SeedTTS Chinese evaluation set")
    fixed = next(prompt for _, prompt, path, _ in rows if path == FIXED_CLIP)
    if new:
        rows = [row for row in rows if row[2] != EXCLUDED_CLIP]
    random.Random(7).shuffle(rows)
    if not new:
        with wave.open(str(data / "ref.wav")) as clip:
            if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth(), clip.getnframes()) != (
                16000,
                1,
                2,
                89856,
            ):
                raise ValueError("Expected the 5.616 s, 16 kHz mono fixed reference")
        audio = encode((data / "ref.wav").read_bytes())
        return [Sample(text, audio, fixed, key) for key, _, _, text in rows]

    transcripts = {fixed}
    hashes: set[bytes] = set()
    selected = []
    for key, prompt, path, text in rows:
        if prompt in transcripts:
            continue
        with wave.open(str(root / path)) as clip:
            if not 3.01 < clip.getnframes() / clip.getframerate() < 9.99:
                continue
        raw = (root / path).read_bytes()
        digest = hashlib.sha256(raw).digest()
        if digest in hashes:
            continue
        hashes.add(digest)
        transcripts.add(prompt)
        selected.append(Sample(text, encode(raw), prompt, key, 73491 + len(selected)))
        if len(selected) == WARMUP_COUNT + sum(NEW_COUNTS.values()):
            return selected
    raise ValueError("Not enough distinct SeedTTS prompts")


def documents() -> dict[str, str]:
    places = "河边的小镇 安静的山村 北方的车站 南方的海港 湖边的公园 古老的街区 江边的小城".split()
    views = "清晨的第一缕阳光 远处缓缓移动的白云 街上来来往往的行人 屋檐下的几只小鸟 山间的一片薄雾 桥下清澈的流水 树梢上摇动的叶子 正在升起的月亮".split()
    actions = [
        "就忍不住停下脚步，拿出相机拍了几张照片",
        "于是坐在长椅上，静静听了一会儿风声",
        "心里想起小时候在外婆家度过的夏天",
        "我让同行的朋友也过来看看",
        "随手在日记里写下了当时的感受",
        "才发现时间已经悄悄过去了很久",
    ]
    story = "清晨的阳光照进车厢，我们从海边出发，开始了这次漫长的旅行。"
    ending = "我们一起把这些珍贵的回忆都写进了旅行日记，约好在明年春暖花开的时候一起回来，沿着这条熟悉的小路再走一遍。最后一班火车平安到站，今天的故事就讲到这里，谢谢大家收听。"
    index = 0
    while len(story) < 10000 - len(ending):
        story += f"经过{places[index % len(places)]}的时候，我们看到了{views[index % len(views)]}，{actions[index % len(actions)]}。"
        index += 1
    return {
        "short": "今天的天气很好我们一起去公园散步。",
        "1k": story[:979] + "今天的旅程就到这里，谢谢大家一路上的陪伴。",
        "10k": story + ending,
    }
