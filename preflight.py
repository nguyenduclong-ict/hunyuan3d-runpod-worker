"""Build-time preflight: import the ENTIRE paint chain and exercise the
CPU-safe pieces, so a missing dependency fails the image build instead of
a billed GPU job. Run from /workspace/Hunyuan3D-2.1."""
import os
import sys

sys.path.insert(0, "./hy3dshape")
sys.path.insert(0, "./hy3dpaint")
sys.path.insert(0, ".")

import torch
print("torch ok", torch.__version__, flush=True)

import bpy
print("bpy ok", bpy.app.version, flush=True)

import pytorch_lightning as pl
import torchmetrics
print("pytorch_lightning ok", pl.__version__, "torchmetrics", torchmetrics.__version__, flush=True)

import custom_rasterizer
print("custom_rasterizer ok", flush=True)

from DifferentiableRenderer import mesh_utils
from DifferentiableRenderer.MeshRender import MeshRender
from DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint
print("DifferentiableRenderer ok", flush=True)

# Deep import: the custom diffusers pipeline package. This is where
# pytorch_lightning hid last time (hunyuanpaintpbr.unet.model).
import hunyuanpaintpbr
from hunyuanpaintpbr import HunyuanPaintPipeline, HunyuanPaint, Dino_v2
from hunyuanpaintpbr.unet import modules as unet_modules
from hunyuanpaintpbr.unet import attn_processor
print("hunyuanpaintpbr ok", flush=True)

# Every utils module textureGenPipeline touches.
from utils.simplify_mesh_utils import remesh_mesh
from utils.multiview_utils import multiviewDiffusionNet
from utils.pipeline_utils import ViewProcessor
from utils.image_super_utils import imageSuperNet
from utils.uvwrap_utils import mesh_uv_wrap
print("hy3dpaint utils ok", flush=True)

from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
print("paint config ok", conf.multiview_pretrained_path, flush=True)

# RealESRGAN / basicsr chain (lazy imports inside imageSuperNet).
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.data import degradations  # noqa: F401  (torchvision functional_tensor site)
rrdb = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
print("realesrgan/basicsr ok", sum(p.numel() for p in rrdb.parameters()), flush=True)

# Mesh tooling used at paint time: pymeshlab remesh, xatlas UV, and
# trimesh quadric decimation (needs fast_simplification, faces > 40000).
import numpy as np
import trimesh
import pymeshlab
import xatlas
import fast_simplification  # noqa: F401
sphere = trimesh.creation.icosphere(subdivisions=4)
decimated = sphere.simplify_quadric_decimation(500)
assert len(decimated.faces) <= 600, len(decimated.faces)
vmapping, indices, uvs = xatlas.parametrize(sphere.vertices, sphere.faces)
ms = pymeshlab.MeshSet()
print("pymeshlab/xatlas/fast_simplification ok", flush=True)

# Shape pipeline import (already proven on GPU, keep guarding it).
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.rembg import BackgroundRemover
print("shape pipeline ok", flush=True)

print("PREFLIGHT ALL OK", flush=True)
os._exit(0)  # bpy/torch teardown can segfault; build result is what matters
