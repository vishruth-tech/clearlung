# 1. Lightweight official Python 3.12 Linux base
FROM python:3.12-slim

# 2. Working directory inside the container
WORKDIR /app

# 3. Install Python packages first (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy API code, trained model weights, and web UI
COPY app/ ./app/
COPY models/ ./models/
COPY static/ ./static/

# 5. Document port 8000 and start FastAPI (uses $PORT on Render, 8000 locally)
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]