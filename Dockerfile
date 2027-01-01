# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app

# Create dedicated non-root user and persistent state directory
RUN groupadd --system --gid 10001 vrule \
    && useradd --system --uid 10001 --gid vrule --no-create-home vrule \
    && mkdir -p /data \
    && chown -R vrule:vrule /data

COPY pyproject.toml LICENSE README.md /app/
COPY vrule /app/vrule
COPY phase5_clean/src/dsl_engine.py /app/phase5_clean/src/dsl_engine.py

# Minimal supply chain: installs ONLY cryptography (+ Python stdlib)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

USER vrule

EXPOSE 18100
VOLUME ["/data"]

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18100/health', timeout=2)" || exit 1

ENTRYPOINT ["vrule"]
CMD ["serve", "--host", "0.0.0.0", "--port", "18100", "--state-db", "/data/vrule_gate_state.db"]
