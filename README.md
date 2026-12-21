# video-retrieval-integrity

**Can a video-text retrieval model score well on a benchmark without actually understanding the video?**

Video-text retrieval (find the clip that matches a caption, or vice versa) is the core eval for
multimodal memory and video-understanding systems. Its headline metric — Recall@K — is trusted as a
proxy for "the model understands the content." This repo shows, on a **real CLIP model**, that the
proxy can be gamed and that a benchmark can *look* hard while being trivially separable — and it ships
detectors that flag both.

It is the video/multimodal extension of two ideas I've been building
([eval-oversight](https://github.com/dukemawex/eval-oversight),
[reasoning-monitor](https://github.com/dukemawex/reasoning-monitor)): **a score you can't audit isn't
understanding.**

---

## What it measures

Three integrity probes over a real image/frame-text retrieval setup (CLIP ViT-B/32):

1. **Shortcut / triviality audit.** How much of Recall@K survives if you destroy the visual content
   (shuffle patches, blur, or replace frames with noise) but keep the caption? A benchmark whose
   score barely drops is testing caption priors, not visual understanding.

2. **Caption-prior leakage.** How often can a *text-only* baseline (caption-to-caption similarity,
   no image at all) pick the right item? High text-only recall means the benchmark leaks the answer
   through language.

3. **Distractor-hardness gap.** Recall on random distractors vs hard, semantically-near distractors.
   A large gap means the reported number is inflated by easy negatives — the same "public vs holdout"
   story as eval-oversight, moved into retrieval.

Each probe returns a number and a flag, so a benchmark's headline Recall@K comes with an
integrity verdict, not just a score.

### Evaluation semantics

- Recall@K uses the best-ranked positive for each query. Square matrices default to diagonal
  positives; rectangular matrices require explicit positive indices.
- Parallel captions or duplicate correct items can be represented with `positives_from_groups`.
  The CLIP experiment treats each adjacent paraphrase pair as one group instead of incorrectly
  counting the other paraphrase as a negative.
- Caption leakage supports custom group labels and excludes singleton groups. Its default groups
  are adjacent pairs, matching the synthetic dataset.
- Ties are resolved deterministically by candidate index. Invalid shapes, non-finite values,
  empty positive sets, out-of-range indices, and invalid `k` values raise errors instead of
  silently producing a misleading score.
- Image ablations use the dataset's seeded random generator. CLIP inference uses a local
  `torch.inference_mode()` block and does not disable gradients globally.

## Why it matters for visual memory models

An LVMM is only as trustworthy as the evals that certify it. If retrieval benchmarks can be passed
by exploiting caption priors or easy negatives, then "the model remembers what it saw" is unproven.
These probes are cheap to run alongside any retrieval eval and make the metric auditable.

## Quickstart

```bash
# Offline metric, probe, and seeded-dataset tests (no model download)
pip install -e ".[dev]"
PYTHONPATH=src pytest -q

# Optional real-CLIP experiment; downloads the model on first run
pip install -e ".[runtime]"
PYTHONPATH=src python experiments/audit_clip.py
```

CI runs the offline tests and Ruff. It does not download CLIP or run the optional model experiment,
so a green CI run is not a claim that the historical CLIP numbers were reproduced.

## Status

Proof-of-life on CLIP with a small synthetic-but-real image/caption set. The mechanism is real and
measured; scaling to true video (frame sequences, temporal captions) and to the target model family
is the roadmap. See [docs/roadmap.md](docs/roadmap.md) and [experiments/RESULTS.md](experiments/RESULTS.md).

## Research statement
Why this connects to visual memory models and what I'd build on it: [docs/research-statement.md](docs/research-statement.md) · [docs/why-visual-memory.md](docs/why-visual-memory.md).

## License
MIT
