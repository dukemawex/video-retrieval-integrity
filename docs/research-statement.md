# Research statement — Emmanuel Duke
### For the Memories.ai 2026 Fall Research Fellowship

**One line:** I bring mechanistic interpretability and evaluation-integrity rigor to systems whose
internals we can't see — and a visual memory model is exactly such a system.

## Why me, for this program
Major labs scale language models; Memories.ai is building persistent, retrievable *visual* memory.
That shift makes an old problem urgent: **an LVMM is only as trustworthy as the evals that certify
it.** Retrieval scores (Recall@K) are treated as proof that a model "remembers what it saw." My work
is about not taking that on faith.

I did not come up through a vision lab, and I won't pretend otherwise. What I bring is a track record
of making opaque models legible and their evaluations honest:

- **Interpretability.** Mechanism clustering on real grokked transformers via Stochastic Parameter
  Decomposition; cross-architecture universality of deception features; reward-generalization
  early-warning. (Public repos.)
- **Evaluation integrity.** `eval-oversight` — detecting evaluation gaming with independent,
  held-out oversight; a gaming model that aces the public benchmark and still gets 0% trust because
  it collapses on held-out evidence.
- **Agentic security.** `reasoning-monitor` — activation probes that flag injected/absorbed premises
  in agentic reasoning chains; `Teger AI` — social-engineering detection with an open dataset
  (OpenAI Cybersecurity Grant).

## What I'd work on here
I built a concrete bridge into your domain before writing this:
[`video-retrieval-integrity`](https://github.com/dukemawex/video-retrieval-integrity). On a **real
CLIP model**, it shows a healthy-looking retrieval headline (Recall@1 0.44 / Recall@5 0.97) hiding
two integrity failures: **75% of recall survives destroying the visual content**, and **94% of
captions leak the answer through language**. It ships probes — shortcut audit, caption-prior leakage,
distractor-hardness gap — that turn a headline number into an auditable verdict.

At Memories.ai I'd extend this to the systems you actually build:

1. **Retrieval-integrity report cards for LVMM evals.** Frame-sequence and temporal versions of the
   probes: does shuffling *frame order* change recall? Does the memory index encode *when*, not just
   *what*? Run them on standard video benchmarks (MSR-VTT, DiDeMo) and on internal splits.
2. **Interpretability of visual memory.** Probe what a visual-memory representation actually stores
   over long horizons — object, location, time — and whether "remembering" is genuine retrieval or a
   caption/prior shortcut.
3. **Held-out oversight for multimodal retrieval.** Bring the eval-oversight separation-of-powers
   idea (the judged must not influence the judge) to omnimodal retrieval, where benchmark leakage
   and easy negatives are easy to miss.

## How I work
Build the thing, measure it honestly, write down what still doesn't work. Every repo above ships
runnable code, real numbers, and a RESULTS file that states its own limitations — including when a
probe surprised me and I had to fix my assumption, not the data.
