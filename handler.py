"""RunPod Serverless handler for Hunyuan3D-2.1 image-to-3D.

Input:  {"image_base64": "<png/jpg>", "seed": 1234, "texture": true}
Output: {"glb_gzip_base64": "...", "glb_bytes": N, "timings": {...}}

Shape (10GB VRAM) and paint (21GB VRAM) run sequentially so the whole
pipeline fits a 24GB card: each stage is unloaded before the next loads.
Weights download from Hugging Face on first use into the container disk
and stay cached while the worker lives.
"""
import base64
import gc
import gzip
import io
import os
import sys
import time
import traceback

os.chdir("/workspace/Hunyuan3D-2.1")
sys.path.insert(0, "/workspace/Hunyuan3D-2.1/hy3dshape")
sys.path.insert(0, "/workspace/Hunyuan3D-2.1/hy3dpaint")
sys.path.insert(0, "/workspace/Hunyuan3D-2.1")

import runpod
from PIL import Image

MODEL_PATH = "tencent/Hunyuan3D-2.1"
WORK = "/tmp/job"
os.makedirs(WORK, exist_ok=True)


def log(msg):
    print(f"[hunyuan-worker] {msg}", flush=True)


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def run_shape(image_path, seed):
    from hy3dshape.rembg import BackgroundRemover
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    image = Image.open(image_path).convert("RGBA")
    # White-background RGB inputs need background removal for a clean alpha.
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] > 250:
        log("removing background")
        image = BackgroundRemover()(image.convert("RGB"))
    clean_path = os.path.join(WORK, "input_rgba.png")
    image.save(clean_path)

    log("loading shape pipeline")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(MODEL_PATH)
    try:
        kwargs = {}
        if seed is not None:
            import torch
            kwargs["generator"] = torch.Generator(device="cuda").manual_seed(int(seed))
        mesh = pipeline(image=image, **kwargs)[0]
        out = os.path.join(WORK, "shape.glb")
        mesh.export(out)
        return out, clean_path
    finally:
        del pipeline
        free_gpu()


def run_paint(mesh_path, image_path):
    from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

    conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
    conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
    conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
    conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
    log("loading paint pipeline")
    pipeline = Hunyuan3DPaintPipeline(conf)
    try:
        # Paint pipeline writes OBJ (+ textures) to output_mesh_path, then
        # converts to GLB alongside it via bpy. It must get a .obj path:
        # passing .glb would put OBJ text in a .glb file and the
        # .obj->.glb rename inside would be a no-op.
        out_obj = os.path.join(WORK, "textured.obj")
        pipeline(mesh_path=mesh_path, image_path=image_path,
                 output_mesh_path=out_obj)
        out_glb = out_obj.replace(".obj", ".glb")
        if not os.path.exists(out_glb):
            raise RuntimeError(f"paint finished but no GLB at {out_glb}")
        with open(out_glb, "rb") as f:
            magic = f.read(4)
        if magic != b"glTF":
            raise RuntimeError(f"paint GLB has bad magic {magic!r}")
        return out_glb
    finally:
        del pipeline
        free_gpu()


def handler(job):
    started = time.time()
    timings = {}
    try:
        job_input = job.get("input") or {}
        image_b64 = job_input.get("image_base64")
        if not image_b64:
            return {"error": "image_base64 is required"}
        seed = job_input.get("seed")
        want_texture = job_input.get("texture", True)

        image_path = os.path.join(WORK, "input.png")
        with open(image_path, "wb") as f:
            f.write(base64.b64decode(image_b64))

        t = time.time()
        shape_path, clean_path = run_shape(image_path, seed)
        timings["shape_seconds"] = round(time.time() - t, 1)
        log(f"shape done in {timings['shape_seconds']}s")

        final_path = shape_path
        paint_error = None
        if want_texture:
            t = time.time()
            try:
                final_path = run_paint(shape_path, clean_path)
                timings["paint_seconds"] = round(time.time() - t, 1)
                log(f"paint done in {timings['paint_seconds']}s")
            except Exception:
                paint_error = traceback.format_exc()
                log("paint failed, returning untextured shape:\n" + paint_error)
                final_path = shape_path

        with open(final_path, "rb") as f:
            glb = f.read()
        timings["total_seconds"] = round(time.time() - started, 1)
        result = {
            "glb_gzip_base64": base64.b64encode(gzip.compress(glb)).decode(),
            "glb_bytes": len(glb),
            "textured": bool(want_texture and not paint_error),
            "timings": timings,
        }
        if paint_error:
            result["paint_error"] = paint_error
        return result
    except Exception as e:
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
                "timings": {"total_seconds": round(time.time() - started, 1)}}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
