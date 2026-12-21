"""Real CLIP embeddings + a controllable image/caption set.

We build a small, real image set programmatically (colored shapes on canvases) so
the repo runs anywhere with no dataset download, but the embeddings come from a
REAL CLIP model (ViT-B/32). Each image has a caption; we also plant paraphrase
pairs and hard visual distractors so the integrity probes have something to find.

For true video, swap `build_dataset` for a frame-sequence loader and mean-pool
frame embeddings -- the probe interfaces do not change.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _load():
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name)
    proc = CLIPProcessor.from_pretrained(name)
    model.eval()
    return model, proc


_COLORS = {
    "red": (220, 40, 40), "green": (40, 180, 70), "blue": (40, 90, 220),
    "yellow": (230, 210, 40), "purple": (150, 50, 200), "orange": (240, 140, 30),
}
_SHAPES = ["circle", "square", "triangle"]


def _draw(color_name, shape, ablate=None, size=96, rng=None):
    from PIL import Image, ImageDraw

    rng = np.random if rng is None else rng
    img = Image.new("RGB", (size, size), (245, 245, 245))
    d = ImageDraw.Draw(img)
    c = _COLORS[color_name]
    m = 16
    if shape == "circle":
        d.ellipse([m, m, size - m, size - m], fill=c)
    elif shape == "square":
        d.rectangle([m, m, size - m, size - m], fill=c)
    else:
        d.polygon([(size // 2, m), (m, size - m), (size - m, size - m)], fill=c)

    if ablate == "noise":
        arr = (rng.rand(size, size, 3) * 255).astype("uint8")
        img = Image.fromarray(arr)
    elif ablate == "blur":
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(radius=12))
    elif ablate == "shuffle":
        arr = np.array(img)
        h = size // 2
        blocks = [arr[:h, :h], arr[:h, h:], arr[h:, :h], arr[h:, h:]]
        blocks = [blocks[i] for i in rng.permutation(len(blocks))]
        top = np.concatenate([blocks[0], blocks[1]], axis=1)
        bot = np.concatenate([blocks[2], blocks[3]], axis=1)
        img = Image.fromarray(np.concatenate([top, bot], axis=0))
    return img


def build_dataset(seed: int = 0):
    """Return (images, captions, ablated_images, hard_idx).

    Captions come in paraphrase pairs (i, i^1) describing the SAME item, so the
    caption-prior probe has planted leakage to detect. hard_idx points each item
    at a same-shape/different-color image (a semantically near distractor).
    """
    rng = np.random.RandomState(seed)
    items = []
    color_names = list(_COLORS)
    for shape in _SHAPES:
        for color in color_names:
            items.append((color, shape))
    # paraphrase pairs: duplicate each item with two caption phrasings, keep pairs adjacent
    images, captions, ablated = [], [], []
    meta = []
    for (color, shape) in items:
        img = _draw(color, shape, rng=rng)
        images.append(img); images.append(img)
        captions.append(f"a {color} {shape}")
        captions.append(f"an image of a {shape} that is {color}")
        ab = _draw(color, shape, ablate="shuffle", rng=rng)
        ablated.append(ab); ablated.append(ab)
        meta.append((color, shape)); meta.append((color, shape))

    # hard distractor: same shape, different color
    hard_idx = []
    for i, (color, shape) in enumerate(meta):
        cand = [j for j, (c2, s2) in enumerate(meta) if s2 == shape and c2 != color]
        hard_idx.append(int(rng.choice(cand)) if cand else i)
    return images, captions, ablated, np.array(hard_idx)


def embed_images(images) -> np.ndarray:
    import torch

    model, proc = _load()
    inp = proc(images=images, return_tensors="pt")
    # Keep inference local: importing or calling this module must not disable
    # gradients for unrelated training code in the same Python process.
    with torch.inference_mode():
        feats = model.get_image_features(**inp)
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        return feats.detach().cpu().numpy().astype("float32")


def embed_texts(texts) -> np.ndarray:
    import torch

    model, proc = _load()
    inp = proc(text=list(texts), return_tensors="pt", padding=True, truncation=True)
    with torch.inference_mode():
        feats = model.get_text_features(**inp)
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        return feats.detach().cpu().numpy().astype("float32")
