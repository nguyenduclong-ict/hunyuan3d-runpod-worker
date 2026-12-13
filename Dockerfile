FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_CUDA_ARCH_LIST="8.6;8.9"

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common git wget \
        libgl1 libglib2.0-0 libegl1 libgomp1 libxrender1 libxext6 libxi6 libxkbcommon0 libsm6 \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-distutils \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.11-config /usr/local/bin/python3-config \
    && wget -q https://bootstrap.pypa.io/get-pip.py -O /tmp/get-pip.py \
    && python /tmp/get-pip.py \
    && python -m pip install --upgrade setuptools wheel

WORKDIR /workspace

# PyTorch matching the version Tencent tests Hunyuan3D-2.1 with.
RUN pip install torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu124

COPY requirements.txt /workspace/requirements.txt
RUN pip install --ignore-installed blinker && pip install -r /workspace/requirements.txt \
    && sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' \
       /usr/local/lib/python3.11/dist-packages/basicsr/data/degradations.py

# Official Hunyuan3D-2.1 source, pinned.
ARG HUNYUAN_COMMIT=82920d643c0dc2f7bfd7255f45f62d386edfe60c
RUN git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /workspace/Hunyuan3D-2.1 \
    && cd /workspace/Hunyuan3D-2.1 \
    && git checkout ${HUNYUAN_COMMIT} \
    && rm -rf .git assets

# Compile the two CUDA extensions the paint pipeline needs.
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer \
    && pip install -e . --no-build-isolation
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer \
    && bash compile_mesh_painter.sh

RUN mkdir -p /workspace/Hunyuan3D-2.1/hy3dpaint/ckpt \
    && wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
        -O /workspace/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth

RUN mkdir -p /root/.u2net \
    && wget -q https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx \
        -O /root/.u2net/u2net.onnx

COPY handler.py /workspace/handler.py

# Preflight: fail the build here, not on a billed GPU job, if any part of
# the paint import chain is broken.
RUN cd /workspace/Hunyuan3D-2.1 && python -c "\
import sys; \
sys.path.insert(0, './hy3dshape'); sys.path.insert(0, './hy3dpaint'); \
import torch; print('torch ok', torch.__version__); \
import bpy; print('bpy ok', bpy.app.version); \
import custom_rasterizer; print('custom_rasterizer ok'); \
from DifferentiableRenderer import mesh_utils; print('mesh_utils ok'); \
from DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint; print('InPaint ok'); \
from textureGenPipeline import Hunyuan3DPaintPipeline; print('paint pipeline ok'); \
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline; print('shape pipeline ok', flush=True); import os; os._exit(0)"

CMD ["python", "-u", "/workspace/handler.py"]
