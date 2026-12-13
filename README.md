# Hunyuan3D-2.1 RunPod Serverless worker

Private worker that turns one image into a textured GLB with
[Tencent Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
(pinned commit, cloned at image build time). Shape and paint stages run
sequentially so the pipeline fits a 24GB GPU.

Job input: `{"image_base64": "...", "seed": 1234, "texture": true}`
Job output: `{"glb_gzip_base64": "...", "glb_bytes": N, "timings": {...}}`

Weights download from Hugging Face (`tencent/Hunyuan3D-2.1`) on first use.
No secrets in this repo or image.
