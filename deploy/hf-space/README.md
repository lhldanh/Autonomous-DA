---
title: Autonomous DA replay demo
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Replay of recorded autonomous data-analysis runs
---

# Autonomous DA: replay demo

Pick a recorded analysis run and watch it replay. Nothing is computed here: no model, no Spark,
no database, and nothing you type reaches an engine. See `docs/deploy-replay.md` in the
[source repository](https://github.com/lhldanh/Autonomous-DA) for what is replayed and the limits.

## Deploy steps (maintainer)

1. Create a Hugging Face account and a Space: *New Space*, SDK **Docker**, blank template, free
   CPU basic hardware, public. Note its id, `<user>/<space>`.
2. Create a fine-grained access token with **write** access to that Space only
   (Settings, Access Tokens).
3. In the GitHub repository (Settings, Secrets and variables, Actions) add the secret `HF_TOKEN`
   (the token) and the variable `HF_SPACE` (`<user>/<space>`).
4. Run the workflow *Deploy replay demo* (Actions tab, *Run workflow*) or push a tag:
   `git tag demo-v1 && git push origin demo-v1`. It builds `infra/Dockerfile.replay`, smoke-tests
   the container (`/health`, `/demo/runs`, one replayed run), then pushes the staged tree to the Space.
   Without `HF_TOKEN` or `HF_SPACE` the smoke test still runs and the push is skipped with a notice.
5. Open `https://huggingface.co/spaces/<user>/<space>` and wait for the build (a few minutes).

By hand: `deploy/hf-space/stage.sh /tmp/space && cd /tmp/space && git init -b main && git add -A &&
git commit -m "deploy" && git push --force https://<user>:<token>@huggingface.co/spaces/<user>/<space> main`.
The staged tree is tracked files only (no `.env`, no `data/`); it is the repository layout with
`infra/Dockerfile.replay` as `Dockerfile` and this file as `README.md`. Details: `docs/deploy-replay.md`.
