FROM ghcr.io/astral-sh/uv:0.12.1 AS uv
FROM python:3.12.12-slim-trixie@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c

COPY --from=uv /uv /uvx /usr/local/bin/
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=true \
    OTEL_SDK_DISABLED=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN groupadd --gid 1000 raglab && useradd --uid 1000 --gid raglab --create-home raglab \
    && mkdir -p /app/.cache /app/runs && chown -R raglab:raglab /app/.cache /app/runs

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --extra application --extra retrieval --extra experimentation
COPY src ./src
RUN uv sync --locked --no-dev --extra application --extra retrieval --extra experimentation
COPY raglab_app ./raglab_app
COPY dashboard.py ./
COPY .streamlit ./.streamlit
COPY tests/fixtures/task007_challenge.json ./tests/fixtures/task007_challenge.json

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY LICENSE ./

USER raglab
EXPOSE 8000 8501 5000
CMD ["uvicorn", "raglab_app.api:create_app", "--factory", "--host", "127.0.0.1", "--port", "8000", "--no-access-log"]
