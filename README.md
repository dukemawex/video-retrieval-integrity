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

## Why it matters for visual memory models

An LVMM is only as trustworthy as the evals that certify it. If retrieval benchmarks can be passed
by exploiting caption priors or easy negatives, then "the model remembers what it saw" is unproven.
These probes are cheap to run alongside any retrieval eval and make the metric auditable.

## Quickstart

```bash
pip install -e ".[dev,runtime]"     # torch + transformers (CLIP), numpy, scikit-learn
PYTHONPATH=src pytest -q
PYTHONPATH=src python experiments/audit_clip.py     # runs the probes on real CLIP
```

## Status

Proof-of-life on CLIP with a small synthetic-but-real image/caption set. The mechanism is real and
measured; scaling to true video (frame sequences, temporal captions) and to the target model family
is the roadmap. See [docs/roadmap.md](docs/roadmap.md) and [experiments/RESULTS.md](experiments/RESULTS.md).

## Research statement
Why this connects to visual memory models and what I'd build on it: [docs/research-statement.md](docs/research-statement.md) · [docs/why-visual-memory.md](docs/why-visual-memory.md).

## License
MIT
