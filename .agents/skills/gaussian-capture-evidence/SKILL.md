---
name: gaussian-capture-evidence
description: Use for 3D Gaussian capture, dense alignment, error allocation, or bundle export when a change must survive reconstruction and be measurable by a consumer.
---

# Gaussian Capture Evidence

Start at the requested downstream measurement. Identify the actual archive and camera record loaded, including file digests, coordinate frame, units, view split, opacity and splat ordering. Inspect a full uncropped view and reopen the strongest existing reconstruction before replacing a stage.

## Follow the evidence

- [Dense observations](../../../gaussian_capture/dense_evidence.py) retain source IDs, pixel rays, support, uncertainty and fit error. Keep original observation identity through selection, pruning and export. Do not relabel a settled or invented point as measured. A change to a training subset must preserve the original camera IDs and keep evaluation neighbors out of training.
- [Surface depth](../../../docs/SURFACE.md) distinguishes camera measurements from rendered depth. Keep raw and bias-adjusted residuals, incidence and support separate. A proxy used to train a field is a poor independent reference for that field.
- For a localized residual use [PinholeTrace.pixel_operator](../../../gaussian_capture/contributions.py) with a boolean output mask. Include all occluders. Rows follow the mask in row-major order and columns follow input primitives. Check sums against opacity and empty rays against zero. Use `A @ features` and `A.T @ residual` at fixed visibility. Recompute visibility after moving splats. An unsigned error volume tells you where to look. Derive direction from a signed observation.
- For a research adaptation, name the original signal, what the implementation retained and what was lost. Compare identical observations and total precision with and without the new allocation. Inspect reserved viewpoints and the effect after reload. A stored field with no reader is unfinished.

## Exercise the contract

From the repository root with the development environment active, run

```sh
python -m pytest -q tests/test_dense_evidence.py tests/test_dense_registration.py tests/test_error_volume.py tests/test_contributions.py tests/test_bundle_and_export.py
```

Run the full suite per AGENTS.md. If the export or signal changes, update the round-trip failure case and this entry point together. Leave subject data, screenshots and host paths outside the package.
