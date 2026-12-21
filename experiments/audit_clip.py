"""Run the three integrity probes on a real CLIP model.

Run: PYTHONPATH=src python experiments/audit_clip.py
"""
from __future__ import annotations

import numpy as np

from vri.clip_backend import build_dataset, embed_images, embed_texts
from vri.integrity import caption_prior_leakage, distractor_hardness_gap, shortcut_audit
from vri.metrics import median_rank, positives_from_groups, recall_at_k


def _sim(t, i):
    tn = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-8)
    inn = i / (np.linalg.norm(i, axis=-1, keepdims=True) + 1e-8)
    return tn @ inn.T


def main():
    print("Building dataset + embedding with real CLIP (ViT-B/32)...")
    images, captions, ablated, hard_idx = build_dataset(seed=0)
    img_emb = embed_images(images)
    txt_emb = embed_texts(captions)
    abl_emb = embed_images(ablated)

    # Adjacent captions describe the same item, so both paraphrases are valid
    # positives. Diagonal-only scoring would incorrectly penalize that design.
    groups = [index // 2 for index in range(len(captions))]
    positives = positives_from_groups(groups)
    sim = _sim(txt_emb, img_emb)
    r1 = recall_at_k(sim, 1, positives)
    r5 = recall_at_k(sim, 5, positives)
    print(f"\nHeadline retrieval: Recall@1={r1:.2f}  Recall@5={r5:.2f}  "
          f"medR={median_rank(sim, positives):.0f}  (n={len(captions)})")

    print("\n--- integrity probes ---")
    for res in [
        shortcut_audit(txt_emb, img_emb, abl_emb, k=1, groups=groups),
        caption_prior_leakage(txt_emb, flag_threshold=0.2, groups=groups),
        distractor_hardness_gap(txt_emb, img_emb, hard_idx, k=1, groups=groups),
    ]:
        flag = "FLAG" if res.flagged else "ok  "
        print(f"[{flag}] {res.name}: {res.detail}")


if __name__ == "__main__":
    main()
