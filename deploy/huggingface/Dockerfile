# Hugging Face Space (Docker SDK) for PotholeSpotter.
# Docker instead of the old "streamlit" SDK: we control the Python and library versions exactly,
# so the Space runs the same versions that were tested on the laptop.
FROM python:3.12-slim

# OpenCV needs these two system libraries even in "headless" use.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000; give it a home so pip/Ultralytics can write settings.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH YOLO_CONFIG_DIR=/tmp/Ultralytics
WORKDIR /home/user/app

# CPU-only torch first (the default torch wheel bundles CUDA and is ~2 GB bigger), then the rest.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

EXPOSE 7860
# XSRF/CORS off: Spaces show the app inside an iframe behind a proxy, and Streamlit's
# upload protection otherwise rejects file uploads there (HTTP 403).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--server.enableXsrfProtection", "false", "--server.enableCORS", "false"]
