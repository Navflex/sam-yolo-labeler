FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev git \
    && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.8
RUN pip3 install --break-system-packages \
    torch torchvision --index-url https://download.pytorch.org/whl/cu128

# SAM 3 from Meta
RUN git clone https://github.com/facebookresearch/sam3.git /opt/sam3 \
    && pip3 install --break-system-packages -e /opt/sam3

# Missing SAM 3 runtime deps + OpenCV + HuggingFace CLI
RUN pip3 install --break-system-packages \
    einops pycocotools psutil huggingface-hub opencv-python-headless

# YOLOv7 runtime deps (for compare.py)
RUN pip3 install --break-system-packages \
    pandas seaborn scipy pyyaml requests tqdm thop

WORKDIR /workspace
