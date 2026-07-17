# Why retrieval integrity matters for visual memory models

A Large Visual Memory Model is judged by whether it can *retrieve the right thing it saw*. That is a
retrieval eval. The field's default metric, Recall@K, is treated as a proxy for understanding.

Three ways that proxy breaks, each detected here:

1. **Shortcut.** The model scores via caption priors or dataset artifacts, not the visual/temporal
   content. Detected by ablating the visual content and measuring how much recall survives.
2. **Language leakage.** Captions are near-duplicates or over-descriptive, so the answer is
   recoverable from text alone. Detected by a text-only baseline.
3. **Easy negatives.** The candidate pool has no hard distractors, so a high number reflects an easy
   task. Detected by comparing full-set recall to recall against mined hard negatives.

For a memory model that must be trusted in security, operations, and physical-world deployment, an
un-audited retrieval score is not evidence of memory. This is the eval-oversight thesis
(a score you can't audit isn't understanding) applied to video-text retrieval.
