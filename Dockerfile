FROM node:24-bookworm-slim AS ui
WORKDIR /app
COPY playground/package*.json ./
RUN npm ci
COPY playground/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 cadence && install -d -o cadence -g cadence /home/cadence/app
USER cadence
WORKDIR /home/cadence/app
ENV UV_COMPILE_BYTECODE=1 MAX_SESSIONS=1
COPY --chown=cadence pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra local
COPY --chown=cadence scripts/models.py scripts/models.py
RUN uv run --no-sync python scripts/models.py
COPY --chown=cadence results/ results/
COPY --chown=cadence cadence/ cadence/
COPY --from=ui /app/dist playground/dist
EXPOSE 7860
CMD ["uv","run","--no-sync","uvicorn","cadence.api:app","--host","0.0.0.0","--port","7860","--ws-max-size","8192","--ws-max-queue","16"]
