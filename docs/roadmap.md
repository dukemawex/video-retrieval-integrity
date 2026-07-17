# Roadmap

## M0 - harness (this repo)
- [x] Retrieval metrics (Recall@k, median rank)
- [x] Three integrity probes: shortcut audit, caption-prior leakage, distractor-hardness gap
- [x] Real CLIP (ViT-B/32) backend + controllable image/caption set
- [x] Audit experiment on real CLIP + tests (see experiments/RESULTS.md)

## M1 - real video
- [ ] Frame-sequence loader; mean-pool / temporal-pool frame embeddings (probe interfaces unchanged)
- [ ] Temporal captions and temporal shortcut audit (does shuffling FRAME ORDER change recall?)
- [ ] Run on a standard benchmark (MSR-VTT / DiDeMo) and audit its published split

## M2 - deeper integrity
- [ ] Hard-negative mining instead of planted distractors
- [ ] Modality-ablation matrix (audio/video/text) for omnimodal retrieval
- [ ] A "benchmark integrity report card" artifact per dataset

## Why this exists
An LVMM is only as trustworthy as the evals that certify it. If retrieval scores can be passed by
exploiting caption priors or easy negatives, "the model remembers what it saw" is unproven. These
probes make the metric auditable. Companion to eval-oversight (eval gaming) and reasoning-monitor
(reasoning-chain attacks).
