# v0 Build Prompt — Retrieval Integrity Auditor (hosted web app)

> Paste everything below the line into v0. It scaffolds the Next.js frontend + API layer.
> The heavy model audit runs on a separate AWS Python worker (spec included) because
> Vercel/Next serverless cannot run CLIP/torch. Push v0 output to
> github.com/dukemawex/video-retrieval-integrity under `/web`.

---

Build a production web app called **Retrieval Integrity Auditor**. It lets a developer upload an
image/caption dataset (or point at a HuggingFace CLIP-style model), runs integrity probes on a real
model via a backend worker, and renders a shareable "integrity report card". This is a real tool,
not a mock — wire every button to a real API route.

## Product summary
Video/image-text retrieval models are scored with Recall@K, which is trusted as proof the model
"understands" the content. This app audits that: it flags when a headline score hides (1) visual
shortcut, (2) caption-prior leakage, (3) easy-negative inflation. Output is a report card with the
headline metrics next to pass/flag verdicts and evidence.

## Tech stack (use exactly this)
- **Frontend:** Next.js (App Router) + TypeScript + Tailwind + shadcn/ui. Dark, technical, minimal.
- **API:** Next.js Route Handlers (app/api/*) — thin. They ONLY: create jobs, upload files to S3,
  read job status/results. NO model code in Next.js.
- **Auth:** email magic-link (NextAuth). Gate the dashboard; landing page is public.
- **DB:** Postgres via Prisma (use Neon/RDS). Tables: User, AuditJob, AuditResult.
- **Object storage:** AWS S3 for uploaded datasets and generated report JSON/HTML.
- **Queue:** AWS SQS. Next API enqueues a job; the Python worker consumes it.
- **Heavy compute:** a SEPARATE AWS worker (spec below) — do NOT try to run torch/CLIP in Next.

## Pages / UI
1. **Landing (`/`)** — public. Hero: "Your retrieval score isn't understanding — prove it."
   Explain the 3 probes with small diagrams. CTA: "Run an audit". Show a sample report card.
2. **Dashboard (`/app`)** — auth-gated. List of past audit jobs with status
   (queued / running / done / failed), model name, created time, and headline Recall@1.
3. **New audit (`/app/new`)** — form:
   - Model source: (a) HuggingFace model id (e.g. `openai/clip-vit-base-patch32`), or
     (b) upload a dataset ZIP of images + a captions.csv (columns: filename, caption,
     optional group_id, optional hard_distractor_filename).
   - Probe toggles: shortcut audit, caption-prior leakage, distractor-hardness gap (all on by default).
   - K values for Recall@K (default 1,5). Ablation type for shortcut audit (shuffle/blur/noise).
   - Submit -> POST /api/jobs -> returns jobId -> redirect to job page.
4. **Job detail (`/app/jobs/[id]`)** — live status (poll /api/jobs/[id] every 3s). When done, render
   the **Report Card**:
   - Headline: Recall@1, Recall@5, median rank.
   - Three probe cards, each: name, value, PASS/FLAG badge (green/red), one-line plain-English detail.
   - "Shortcut audit" card shows real vs ablated recall as a small bar.
   - Buttons: Download report (JSON), Download report (self-contained HTML), Copy shareable link.
5. **Public report (`/r/[token]`)** — read-only shareable report card (no auth), for PRs/papers.

## API routes (Next.js — thin)
- `POST /api/jobs` — validate input, create AuditJob(status=queued), if dataset upload issue an S3
  presigned PUT url, push a message to SQS with {jobId, modelId|datasetS3Key, probes, kValues,
  ablation}. Return {jobId, uploadUrl?}.
- `GET /api/jobs` — list current user's jobs.
- `GET /api/jobs/[id]` — job status + result JSON (from S3/DB) when done.
- `POST /api/jobs/[id]/share` — mint a public read-only token -> /r/[token].
- `GET /api/r/[token]` — public result fetch.
All routes: zod-validate inputs, enforce auth except public report, return typed JSON.

## Data model (Prisma)
- User(id, email, createdAt)
- AuditJob(id, userId, modelId?, datasetS3Key?, probes Json, kValues Int[], ablation, status enum
  [queued,running,done,failed], error?, createdAt, updatedAt, shareToken?)
- AuditResult(id, jobId unique, headline Json, probes Json, reportHtmlS3Key, reportJsonS3Key, createdAt)

## Report JSON contract (the worker produces this; the frontend renders it)
```json
{
  "model": "openai/clip-vit-base-patch32",
  "n": 36,
  "headline": { "recall_at_1": 0.44, "recall_at_5": 0.97, "median_rank": 1 },
  "probes": [
    { "name": "shortcut_audit", "value": 0.75, "baseline": 0.44, "flagged": true,
      "detail": "75% of Recall@1 survives after visual content is destroyed",
      "evidence": { "real_recall": 0.44, "ablated_recall": 0.33 } },
    { "name": "caption_prior_leakage", "value": 0.94, "flagged": true,
      "detail": "94% of captions retrieve their paraphrase partner from text alone" },
    { "name": "distractor_hardness_gap", "value": -0.56, "flagged": true,
      "detail": "full-set 0.44 vs 2-way-vs-hard 1.00 — headline understates pairwise ability" }
  ]
}
```
Render the frontend strictly against this contract so it works before the worker exists (seed with
the sample above).

## Empty/loading/error states
Every page: skeletons while loading, clear empty state on the dashboard, explicit error card if a
job fails (show job.error). No dead buttons.

---

# AWS Python worker (BUILD SEPARATELY — not v0; this is the spec to hand a backend dev or build yourself)

This is the piece that actually runs the model. It reuses the existing `vri` package in this repo.

- **Runtime:** Python 3.11 container. Base image with torch + transformers + pillow + the repo's
  `src/vri` package installed (`pip install -e .[runtime]`).
- **Deploy target:** AWS. Simplest correct option: **ECS Fargate** service polling SQS
  (CPU is fine for CLIP ViT-B/32; add a GPU task def later for big models). Alternative: an EC2 GPU
  instance with a systemd worker. Do NOT use Lambda (model size + cold start + timeout).
- **Loop:**
  1. Long-poll SQS for a job message.
  2. Set AuditJob.status=running (via a small internal API token or direct DB).
  3. If datasetS3Key: download + unzip images + captions.csv from S3. If modelId only: use the
     repo's built-in demo dataset.
  4. Load the model with `transformers` (CLIPModel/CLIPProcessor by id).
  5. Compute embeddings and run the probes from `vri.integrity`
     (shortcut_audit, caption_prior_leakage, distractor_hardness_gap) + `vri.metrics`.
  6. Build the report JSON (contract above) and a self-contained HTML report card.
  7. Upload both to S3; write AuditResult; set status=done. On any exception: status=failed + error.
- **Security:** worker holds AWS creds + DB creds via task role / secrets manager — never in the
  frontend. Frontend never sees model weights or AWS keys.
- **Cost control:** cap dataset size (e.g. 2k images), cap concurrent jobs, scale worker to zero
  when the queue is empty (Fargate + SQS-based autoscaling).

## Env vars (document in README)
Frontend: DATABASE_URL, NEXTAUTH_SECRET, EMAIL_SERVER, AWS_REGION, S3_BUCKET, SQS_QUEUE_URL,
AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (frontend uses S3/SQS only, least-privilege IAM).
Worker: same AWS creds (separate least-priv IAM role), DATABASE_URL, S3_BUCKET, SQS_QUEUE_URL.

## Deliverables from v0
- The full Next.js app under `/web` with all pages, API routes, Prisma schema, seed sample report.
- A README section: how to set env vars, run `prisma migrate`, and that the Python worker is a
  separate deploy (link to /worker spec).
- Do not stub the API routes — implement real S3 presign + SQS enqueue + DB reads.
