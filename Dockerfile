FROM python:3.11-slim

# HF Spaces runs containers as a non-root user with UID 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Install dependencies first (better layer caching)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Copy app code + model artifacts
COPY --chown=user . .

EXPOSE 7860

# Single worker so the model loads into memory only once; threads handle
# concurrent requests. Long timeout because CPU inference is not instant.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
