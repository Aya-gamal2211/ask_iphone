# iPhone User Guide chatbot: Chainlit UI on port 8000.
#
#   docker build -t chatbot:1.0 .
#   docker run -p 8000:8000 --env-file .env chatbot:1.0
#
# Keys are passed only at run time with --env-file; none are in the image.
# The Qdrant collection is already populated, so nothing is ingested here.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Model files baked into the image, so startup downloads nothing.
    RERANK_MODEL_DIR=/app/models \
    TIKTOKEN_CACHE_DIR=/app/models/tiktoken

# Run as a non-root user. It owns /app, where Chainlit writes its translations
# and session files; files are copied with --chown so nothing is copied twice.
RUN useradd --create-home --uid 10001 app \
 && mkdir /app && chown app:app /app
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# The reranker model and the tokenizer OpenAIEmbeddings uses to count tokens.
# Must match RERANK_MODEL (the default in config.py).
ARG RERANK_MODEL=ms-marco-MiniLM-L-12-v2
USER app
RUN python -c "from flashrank import Ranker; Ranker(model_name='${RERANK_MODEL}', cache_dir='/app/models')" \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY --chown=app:app .chainlit/config.toml .chainlit/config.toml
COPY --chown=app:app chainlit.md app.py ./
COPY --chown=app:app src/ src/
# Henkel branding: logo_light/logo_dark (header) and favicon (tab + assistant avatar).
COPY --chown=app:app public/ public/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)"

CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
