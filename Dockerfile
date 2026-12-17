FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir .

EXPOSE 8000
# The default container runs the clearly labelled simulated demo. Point --config at a
# mounted production config with your own OpenAI-compatible backend URLs for real traffic.
CMD ["python", "-m", "llm_gateway", "--config", "configs/demo.mock.yaml"]
