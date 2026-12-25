# Third-Party Notices

`gaussian-capture` is original MIT-licensed source code. No third-party source files, model weights, actor captures, or non-commercial assets are vendored in this repository. External runtime dependencies are installed separately under their respective licenses:

- **[PyTorch](https://pytorch.org/)** — BSD-3-Clause License.
- **[NumPy](https://numpy.org/) & [SciPy](https://scipy.org/)** — BSD-3-Clause License.
- **[Pillow](https://python-pillow.org/)** — MIT-CMU License.
- **[nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat)** — Apache License 2.0 (optional CUDA 3D Gaussian rasterizer under `.[cuda]`).
- **[OpenCV](https://opencv.org/) & [pycolmap](https://github.com/colmap/colmap)** — Apache-2.0 / BSD-3-Clause (optional SfM backend under `.[sfm]`).
- **[timm](https://github.com/huggingface/pytorch-image-models) & [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)** — Apache License 2.0 (optional frozen features for dense registration under `.[features]`).
