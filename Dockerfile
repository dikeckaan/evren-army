FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates fonts-dejavu-core graphviz && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "httpx>=0.27" "mcp>=1.20,<2" "numpy>=1.26" python-multipart "cryptography>=42" "yt-dlp>=2026.12" "trafilatura>=2.0" "pypdf>=5" "pillow>=10" "defusedxml>=0.7" "python-docx>=1.1" "python-pptx>=1.0" "openpyxl>=3.1" "pandas>=2.2" "matplotlib>=3.9"
RUN useradd -m -u 1001 army
WORKDIR /app
COPY evren_army /app/evren_army
COPY README.md /app/README.md
USER army
