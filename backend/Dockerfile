# Backend image. Used by Hugging Face Spaces (Docker SDK) and for local runs:
#   docker build -t emotiondecoder backend
#   docker run -p 7860:7860 emotiondecoder
FROM python:3.12-slim

# Hugging Face Spaces runs containers as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860
WORKDIR /home/user/app

# CPU-only PyTorch: the default PyPI wheel bundles several GB of CUDA libraries
# that a CPU host can't use.
RUN pip install --user torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# Download the model weights during the build, so a fresh container only has
# to load them from disk instead of fetching about 1.6 GB on every cold start.
ARG MODEL_NAME=facebook/bart-large-mnli
ENV MODEL_NAME=${MODEL_NAME}
RUN python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='${MODEL_NAME}')"

COPY --chown=user . .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
