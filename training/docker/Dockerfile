# IMLE-VLA training on RTX 5090. Package versions are those of the lab PC environment (imle-vla-droid), except:
# - CUDA libraries come from jax[cuda12] without torch's CUDA 12.6 pins, which do not support the 5090
# - torch is the CPU build, because it only loads data here
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.7.1+cpu torchvision==0.22.1+cpu --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r /tmp/requirements.txt "jax[cuda12]==0.5.3" "nvidia-cublas-cu12>=12.8" "nvidia-cuda-nvcc-cu12>=12.8"
WORKDIR /work
