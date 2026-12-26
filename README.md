# gaussian-capture

Subject-agnostic calibrated multi-view 3D Gaussian Splatting capture, registration, reconstruction, and `splat-bundle` interchange library.

`gaussian-capture` sits at the root of the modular character and capture DAG:

```
gaussian-capture  ──►  splat-bundle (cameras + calibrated frames + 3DGS cloud/PLY)
                       ├──► gaussian-head   (GNM v4 mesh fitting, lookdev & rigged 3DGS)
                       ├──► gaussian-hair   (head-agnostic 3DGS-to-strands groom fitting)
                       └──► gaussian-body   (future full-body fitting & rigging)
```

Companion repositories: [gaussian-head](https://github.com/suterusu-desu/gaussian-head) · [gaussian-hair](https://github.com/suterusu-desu/gaussian-hair).

It contains **zero GNM**, **zero Blender**, and **zero subject-specific anatomy** — the same capture pipeline reconstructs heads, hair, bodies, or props.

## Capabilities

- **Dense GPU Registration & COLMAP SfM (`dense_register`, `dense_bundle`, `dense_match`, `dense_feature`, `sfm`):** GPU pixel-grid dense bundle adjustment with optional Apache-2.0 DINOv2 frozen feature matching alongside COLMAP.
- **Visual Hull Carving & Photographic Backing (`carve`, `backing`):** Multi-view silhouette carving and matted photographic backdrop consistency.
- **EViL Free-Space 3DGS Reconstruction (`freespace`, `error_volume`, `losses`, `normal_axis`, `directional`, `raster`):** Online tomographic error-volume relocation at fixed splat budgets, late perceptual loss, optional sparse SH, normal-axis alignment, and SH3 upgrade.
- **Linear Relighting Core (`relight.light`, `relight.shading`):** Subject-agnostic linear light basis and Gaussian PBR shading primitives.
- **Standard `splat-bundle` & Engine Export (`bundle`, `export`, `cli`):** Validated `gaussian-capture.bundle/1` interchange directories plus `3DGRUT`-compatible binary 3DGS PLY and `KHR_gaussian_splatting` glTF 2.0 (GLB) writers.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
gaussian-capture validate path/to/bundle
```
