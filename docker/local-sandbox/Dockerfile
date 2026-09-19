# Local evaluation sandbox for causal_gym_arms: the stock upstream image plus everything a rollout
# would otherwise download from PyPI at start-up (which times out on a slow link and costs ~1 min).
# Contents are exactly what upstream installs at task setup, same pinned versions; the task's own
# `pip install` then finds every requirement satisfied and makes no downloads.
FROM python:3.11-slim
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120
RUN pip install --no-cache-dir --only-binary=:all: --retries 10 \
      numpy==2.3.2 pandas==2.3.2 scipy==1.16.1 statsmodels==0.14.5 scikit-learn==1.7.1
# uv, where verifiers looks for it, and a warm wheel cache for the bash harness program's dependencies.
RUN pip install --no-cache-dir --user --retries 10 uv
ENV UV_HTTP_TIMEOUT=120
RUN /root/.local/bin/uv venv /tmp/warm && \
    /root/.local/bin/uv pip install --python /tmp/warm openai "mcp>=1.24.0,<2" httpx tenacity && \
    rm -rf /tmp/warm
WORKDIR /workspace
