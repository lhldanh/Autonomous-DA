# Deploying the replay demo

The public demo is the replay-only server of [replay.md](replay.md) in a slim image, hosted on a
free Hugging Face Space (Docker SDK). Nothing here runs a model, Spark or a database.

## Pieces

| File | Role |
|---|---|
| `infra/Dockerfile.replay` | python 3.12 slim, base dependencies only (`uv sync --frozen --no-dev`, no `spark`, `llm` or `s3` extra, no JVM), non-root user, port 7860, `HEALTHCHECK` on `/health`, `DEMO_REPLAY_ONLY=1` |
| `infra/Dockerfile.replay.dockerignore` | allow-list build context: only `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `apps/`, `dataworker/`, `demo/fixtures/`; no `.env`, `data/`, `.git` |
| `deploy/hf-space/README.md` | Space front-matter (`sdk: docker`, `app_port: 7860`) and the manual steps |
| `deploy/hf-space/stage.sh` | builds the Space tree from tracked files only, with the Dockerfile as `Dockerfile` |
| `.github/workflows/deploy-replay.yml` | on `workflow_dispatch` or a `demo-v*` tag (never on a plain push): build, smoke test, push |
| `tests/replay/test_deploy.py` | the context excludes secrets, the app starts with `pyspark` unimportable, the workflow triggers |

The workflow smoke-tests the real image: `/health`, `/demo/runs`, one instant replay of
`orders-by-status` reaching `succeeded`, and `import pyspark` failing inside the container. The push
step runs only when the secret `HF_TOKEN` and the variable `HF_SPACE` (`<user>/<space>`) are set;
otherwise it is skipped with a notice and the rest still runs. The token is used for the push and
never printed.

Local check: `docker build -f infra/Dockerfile.replay -t ada-replay .`, then
`docker run --rm -p 7860:7860 ada-replay` and open `http://localhost:7860/`.

## What is replayed

Only the curated fixtures in `demo/fixtures/` (listed in `catalog.json`), loaded and validated at
start. The two committed ones, `orders-by-status` and `revenue-2017`, are **scripted samples**
generated from the offline test fakes (canned model replies, a toy table), not real model output
and not real data. Real runs can be added with `export-fixture` after the licence and redaction
review in [replay.md](replay.md); the Olist data is CC BY-NC-SA 4.0 ([olist.md](olist.md)).
The visitor sees the recorded event stream, plan, SQL, results and report with the recorded timing
(`1x`, `4x` or instant), and can answer a recorded clarification question to pick a branch.

## Limits and known limitations

Free tier (check Hugging Face's current terms; these were the values when this was written):

- CPU basic hardware, shared; a Space with no traffic goes to sleep and the first visit is a cold
  start (build plus boot, usually under a minute once built).
- Ephemeral disk and no persistent volume; the Space restarts on every push and sometimes without
  notice.
- One instance; no horizontal scaling.

Demo limitations (W10):

- It is not the product: no new question can be asked, no data can be uploaded, `POST /runs` and
  every write on a non-replay id return `403 demo_replay_only`.
- The answers shown were produced earlier; they do not reflect the current code and are not
  evidence of accuracy. For measured behaviour see [real-runs.md](real-runs.md) and
  [status.md](status.md).
- Replay sessions are in memory: lost on restart, expire after `REPLAY_SESSION_TTL_S` (30 min),
  at most 50 unfinished sessions and 3 per client; `POST /demo/runs` is rate limited per IP
  (`RATE_LIMIT_PER_MINUTE`). Behind the Space proxy the client IP seen by the app is the proxy's
  unless `TRUST_FORWARDED_FOR=1` is set as a Space variable (then `X-Forwarded-For` is used; only
  safe because the Space proxy always sets it), so without it the per-client limits are coarse.
- Event timestamps are offsets from 2000-01-01, not wall time.
- The memory review API and data source routes are off in this mode.
- The image has no model client: setting `OPENAI_API_KEY` or any model secret on the Space does
  nothing and is not needed. Do not add one.
