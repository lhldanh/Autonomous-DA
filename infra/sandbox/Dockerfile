# Image for DockerSandbox (ADA-102): Python + the libraries model-written analysis code may use.
# Built with: docker build -t dataworker-sandbox:latest -f infra/sandbox/Dockerfile .
FROM python:3.12-slim

RUN pip install --no-cache-dir "polars>=1.0" "numpy>=1.26" "scipy>=1.11" \
    && mkdir -p /sbx/work /opt/sandbox

COPY dataworker/sandbox/_local_runner.py /opt/sandbox/runner.py

# Never root: the backend also passes --user with the caller's uid at run time.
USER 65534:65534
WORKDIR /sbx/work
# env -i: the image's own variables (PATH, GPG_KEY, ...) must not reach the code either.
ENTRYPOINT ["env", "-i", "/usr/local/bin/python", "-I", "-u", "-B", "/opt/sandbox/runner.py", "/sbx"]
