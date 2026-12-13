# Homework 2: Media Agent

An agent that starts its own GPUs on Nebius (a Sana Endpoint, then a Serverless Job), and an image judge that has to pass a keyframe before any video is made. It follows lessons [2.3](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/02-multi-agent-media-workflows/03-gpu-tools.md) and [2.4](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/02-multi-agent-media-workflows/04-judge-loop.md), as Python modules instead of notebooks.

Brief: [homework.md](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/cohorts/2026/homework/02-multi-agent-media-workflows/homework.md) · Submit: [course platform](https://datatalks.club/courses/production-ai-agents-generative-media/2026/homework/module2)

## Layout

| Path | Role |
|---|---|
| `media_agent/agent/` | The agents and their tools: `endpoint.py` (Q1), `job.py` (Q2, Q3), `judge.py` (Q4, Q5), `review_loop.py` (Q6) |
| `media_agent/core/` | Settings, the card ideas and briefs, the `Review` model |
| `media_agent/llm/` | Token Factory models and the `TOOL CALL` printer |
| `media_agent/services/` | Sana client, Nebius cleanup, bucket copies |
| `media_agent/utils/` | HTML galleries |
| `worker/keyframe_job.py` | Runs inside the Job: loads Sana once, makes one image per prompt |
| `fixtures/` | Module 1 images and a clip for the judge tests and the replay |
| `tests/` | The video gate and `Review` validation, with no LLM calls |
| `results/<run_id>/` | The runs submitted. Scratch runs go to `out/` (git-ignored) |

## Setup

From the repo root:

```bash
uv sync --extra hw02 --extra dev
cp hw02-media-agent/.env.example hw02-media-agent/.env
```

In `.env`, set `NEBIUS_API_KEY` (Token Factory), `BUCKET` (Object Storage, the name only) and `AWS_PROFILE` (an AWS CLI profile with a Nebius Object Storage access key). The `PHOENIX_*` settings are optional and turn on tracing.

The `nebius` CLI profile has to be signed in. Run `nebius iam whoami` at the start of a session: `nebius-serverless` only reads the cached sign-in and can't renew it.

## Run it

From `hw02-media-agent/`:

| Question | Command | GPU |
|---|---|---|
| Q1 | `uv run --extra hw02 python -m media_agent endpoint` | Yes |
| Q2, Q3 | `uv run --extra hw02 python -m media_agent job --prompts 6` | Yes |
| Q4 | `uv run --extra hw02 python -m media_agent judge --short-brief` | No |
| Q5 | `uv run --extra hw02 python -m media_agent judge --repeat 5` | No |
| Q6 | `uv run --extra hw02 python -m media_agent loop --max-batches 1` | No |
| Clean up | `uv run --extra hw02 python -m media_agent cleanup` | |

Add `| tee out/<name>.log` to keep a command's output: the `TOOL CALL` lines and the summaries are only printed.

## Results

Run folder: [`results/20261213-h100-spot/`](results/20261213-h100-spot/), with spot H100s in eu-north1 on 2026-12-13.

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Tool calls with an Endpoint | 3 | `start_endpoint`, `generate_image`, `stop_endpoint`. [`q1-endpoint/`](results/20261213-h100-spot/q1-endpoint/): the keyframe and its prompt |
| 2 | Images from a Job | 4 | [`q2-q3-job/`](results/20261213-h100-spot/q2-q3-job/): 4 images, the request with 4 prompts |
| 3 | Cost per image with a Job | $0.03 | [`job.json`](results/20261213-h100-spot/q2-q3-job/job.json): 198.8 s × $2.07/h ÷ 4 = $0.0286 |
| 4 | Judging with a shorter brief | 2 | [`q4-judge-short-brief.html`](results/20261213-h100-spot/q4-judge-short-brief.html) |
| 5 | Judge consistency | 15 | 15 of 15 verdicts matched the reference |
| 6 | Reviews with one batch | 2 | [`q6-loop.html`](results/20261213-h100-spot/q6-loop.html): two `RETRY`s, no video |

Q3: the Job time is from creation to finish in Nebius's Job record. The Job itself loaded Sana in 51.5 s and generated the four images in 7.8 s ([`metrics.json`](results/20261213-h100-spot/q2-q3-job/metrics.json)), so most of the cost is the start: provisioning, the image pull and the model load.

Q4: without "readable text or letters" in the brief, the judge passed `h100_k01_illustration.png`, whose only problem is the signature in the corner. It still rejected `2b_gift_under_stars.webp`, which has Emma in it.

Q5 verdicts, against the reference in `CASES`:

| Image | Reference | Verdicts (5 runs) |
|---|---|---|
| `02-first-image.png` | PASS | PASS ×5 |
| `2b_gift_under_stars.webp` | RETRY | RETRY ×5 |
| `h100_k01_illustration.png` | RETRY | RETRY ×5 |
