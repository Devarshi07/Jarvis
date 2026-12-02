#!/usr/bin/env python3
"""Image-understanding check with several distinct images (rollout gate / GPU-window test).

The smoke test asks one image question; this asks N different ones (a word, a number and a
colored shape per image, sizes from small to the 1280 px cap), so a vision path that is only
partly broken (e.g. some encoder blocks reading the wrong weights) can't pass by luck.

    envs/vllm/bin/python scripts/vision_check.py [--base-url http://127.0.0.1:8000/v1] [--min-correct 4]
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test import load_api_key  # noqa: E402

CASES = [
    # (canvas size, word, number, shape, color)
    ((640, 360), "APPLE", "42", "circle", "red"),
    ((800, 600), "RIVER", "17", "square", "blue"),
    ((1280, 720), "CLOUD", "88", "triangle", "green"),
    ((320, 320), "STONE", "3", "circle", "yellow"),
    ((1024, 1024), "TIGER", "56", "square", "purple"),
]


def make_image(size, word, number, shape, color) -> str:
    from PIL import Image, ImageDraw, ImageFont

    w, h = size
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    fs = max(24, h // 7)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", fs)
    except OSError:
        font = ImageFont.load_default(size=fs)
    d.text((w // 16, h // 10), word, fill="black", font=font)
    d.text((w // 16, h // 10 + int(fs * 1.4)), number, fill="black", font=font)
    s = min(w, h) // 3
    x0, y0 = w - s - w // 12, h - s - h // 12
    if shape == "circle":
        d.ellipse((x0, y0, x0 + s, y0 + s), fill=color, outline="black", width=3)
    elif shape == "square":
        d.rectangle((x0, y0, x0 + s, y0 + s), fill=color, outline="black", width=3)
    else:
        d.polygon([(x0 + s // 2, y0), (x0, y0 + s), (x0 + s, y0 + s)], fill=color, outline="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--min-correct", type=int, default=4)
    a = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(base_url=a.base_url, api_key=load_api_key(), timeout=300)
    model = client.models.list().data[0].id
    good = 0
    for size, word, number, shape, color in CASES:
        r = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=80,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": make_image(size, word, number, shape, color)}},
                {"type": "text", "text": "Read the word and the number in this image, and name the color of the "
                                         "shape. Answer as: word, number, color."},
            ]}],
        )
        text = (r.choices[0].message.content or "").lower()
        ok = word.lower() in text and number in text and color in text
        good += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {size[0]}x{size[1]} {word}/{number}/{color}: {text[:90]!r}")
    print(f"vision_check: {good}/{len(CASES)} correct (need {a.min_correct})")
    sys.exit(0 if good >= a.min_correct else 1)


if __name__ == "__main__":
    main()
