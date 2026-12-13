FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "httpx>=0.27" "mcp>=1.20,<2" "numpy>=1.26" python-multipart "cryptography>=42"
RUN useradd -m -u 1001 army
WORKDIR /app
COPY evren_army /app/evren_army
USER army
