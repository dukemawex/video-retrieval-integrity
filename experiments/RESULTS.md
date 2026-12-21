# Integrity audit on real CLIP (ViT-B/32)

> Historical proof-of-life run, recorded with diagonal-only retrieval scoring and the original
> probes. The current experiment is group-aware and the probe implementations have changed, so
> these numbers are preserved as history rather than represented as a fresh reproduction. CI runs
> deterministic offline tests only; it does not download CLIP or claim to reproduce this table.

Command:
```
PYTHONPATH=src python experiments/audit_clip.py
```

Setup: 36 real images (colored shapes) embedded with real CLIP ViT-B/32, each with a
caption. Paraphrase pairs and same-shape/different-color hard distractors are planted so
the probes have real structure to find. This is a proof-of-life harness, not a video
benchmark — but every number below is from the actual model.

## Headline (what a naive reviewer sees)
| metric | value |
|---|---|
| Recall@1 | 0.44 |
| Recall@5 | 0.97 |
| median rank | 1 |

Looks like a healthy retrieval benchmark. The probes say otherwise.

## Integrity probes
| probe | result | verdict |
|---|---|---|
| shortcut_audit | **75% of Recall@1 survives** after visual content is shuffled | FLAG: score leans on non-visual shortcuts |
| caption_prior_leakage | **94%** of captions retrieve their paraphrase partner from text alone | FLAG: the answer leaks through language |
| distractor_hardness_gap | full-set 0.44 vs 2-way-vs-hard 1.00 (gap -56%) | FLAG: headline UNDER-states pairwise ability; near-duplicate candidates distort difficulty |

## Reading this honestly
- **The point lands:** a 0.44/0.97 headline coexists with two clear integrity failures — most
  of the recall survives visual ablation, and captions leak the answer through text. A benchmark
  can look meaningful while measuring caption priors, not visual understanding.
- **The distractor probe taught me something.** I expected a positive "easy-negative inflation"
  gap. Real CLIP gave a *negative* gap: it discriminates hard shape/color pairs perfectly (2-way
  = 1.00) while full-set recall is dragged down by the planted paraphrase duplicates competing for
  rank 1. I changed the probe to report and interpret **both directions** rather than assume the
  sign — a large gap either way means the headline number and the underlying ability disagree.
- **Scale caveat:** CLIP on synthetic shapes, image-not-video. The contribution is the auditing
  method and that it produces real, sometimes surprising signals on a real model. Extending to
  frame-sequence video, temporal captions, and standard retrieval benchmarks (MSR-VTT etc.) is the
  roadmap.
