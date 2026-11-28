# ResX engine and agent, for running inside an operator's network.
#
#   docker build -t resx .
#   docker run --rm resx python -m resx.agent --checks
#
# numpy and the standard library are the whole runtime. No model is baked
# in: point RESX_MODEL at a server you run (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY resx ./resx
RUN pip install --no-cache-dir . \
 && useradd --create-home resx && mkdir -p /data && chown resx /data
USER resx

EXPOSE 8765
# Bound to 0.0.0.0 inside the container only; compose publishes it on the
# host's loopback, so nothing outside the machine reaches it by default.
CMD ["python", "-m", "resx.agent.server", "--host", "0.0.0.0", "--port", "8765", "--ledger", "/data/ledger.jsonl"]
