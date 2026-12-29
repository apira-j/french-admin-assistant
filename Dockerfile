FROM python:3.13-slim
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Uses the real pages (data/chunks.jsonl.gz) if they are there, otherwise the made-up sample pages.
RUN test -f data/chunks.jsonl -o -f data/chunks.jsonl.gz || python -m app.ingest data/sample
ENV PRELOAD=1
EXPOSE 8000
# Render and most hosts give the port in $PORT.
CMD uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}
