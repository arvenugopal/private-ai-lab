# API + chat page. Ollama stays outside the container: on a Mac, containers cannot use the
# Metal GPU, so the model runs natively and the API reaches it on host.docker.internal.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    LAB_OLLAMA_URL=http://host.docker.internal:11434 LAB_DATA_DIR=/data

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[chroma]" && useradd -u 10001 -m lab && mkdir /data && chown lab /data

USER lab
VOLUME ["/data"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/api/health')"
CMD ["uvicorn", "privatelab.api:app", "--host", "0.0.0.0", "--port", "8080"]
