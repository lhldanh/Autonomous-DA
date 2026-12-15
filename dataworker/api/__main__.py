"""``python -m dataworker.api [--demo-fake] [--host H] [--port P]``: serve the API and the console.

Without ``--demo-fake`` this is the real runtime (Postgres + Spark + model; see docs/api.md). With
it, an offline scripted pipeline answers every question, so the console can be tried with
nothing installed beyond the package.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m dataworker.api", description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument(
        "--demo-fake",
        action="store_true",
        help="offline scripted pipeline (sample output only): no Postgres, Spark or LLM",
    )
    args = p.parse_args(argv)
    if args.demo_fake:
        from dataworker.api import ApiSettings, create_app
        from dataworker.api.demo_fake import LABEL, build_demo_deps

        settings = ApiSettings(rate_limit_per_minute=120)
        app = create_app(build_demo_deps(), settings)
        print(
            f"DataWorker demo ({LABEL}): fake data, scripted model, in-memory runs.\n"
            f'Open http://{args.host}:{args.port}/ and ask "What was the total revenue in 2017?" '
            "(it asks a clarification first).",
            flush=True,
        )
    else:
        from dataworker.api import app  # builds the real runtime lazily

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
