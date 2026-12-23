<a name="experimental-inout-painting"></a>

# In/Out-Painting

## Workflow role

Both JLC Flux2 ControlNet Inpaint Adapter variants are stable. The adapter upgrades an already configured JLC ControlNet path to the FLUX.2-dev Fun ControlNet Union mask-aware 260-channel contract (128 hint channels, four packed inverse keep-mask lanes and 128 masked-source latent channels).

```text
Text or reference conditioning
    -> JLC Flux2 ControlNet Apply or Orchestrator
    -> JLC Flux2 ControlNet Inpaint Adapter
    -> guider and sampler
```

The sampler continues to use the validated clean or Empty Flux2 Latent. The source image latent is used as mask-aware conditioning context. Eligible host hint and context prepare automatically before native joint model loading with the final Adapter VAE. Ordinary qualifying workflows need no extra LATENT connection or dedicated preparation branch. See [Inpaint Context Preparation and Caching](inpaint-context-cache-experimental.md) for optional advisory/explicit preparation and fallback.

## Mask convention

The user-facing convention is fixed:

- **white / 1.0** = editable or regenerate;
- **black / 0.0** = preserve or retain guidance.

These values guide conditioning; black areas are not guaranteed pixel-exact copies.

The mask is thresholded at `>= 0.5` and remains hard and binary.

Editable source-image pixels are replaced with pixel-space `0.5` before VAE encoding. Under ComfyUI's VAE normalization, this corresponds to neutral model-space zero. The packed ControlNet mask lanes use the inverse hard keep-mask.

## Exact canvas requirement

The source image and mask must:

- have identical spatial dimensions;
- exactly match the active sampling canvas;
- be prepared upstream from the same width and height source used by the scheduler and Empty Flux2 Latent.

Mismatches produce a clear error rather than silent resizing. Image and mask source batches must be positive and equal or singleton-compatible; the actual sampler canvas is derived from the latent and final Adapter VAE compression.

For outpainting, create the expanded canvas and its mask upstream. The source image should already be placed into the larger canvas, with white over the region to generate and black over content to retain.

## First-active host branch

For a standalone Apply result, that configured control receives the inpaint context. An upgrade of a chained standalone Apply detaches its previous chain. Prefer the standalone Apply or flat Orchestrator pattern.

For an Orchestrator result, only the first active child receives the shared inpaint context. “Active” means the first child whose strength is not exactly zero. Other children remain ordinary full-frame controls. If every strength is zero, the first child is selected as host but all branches bypass side-model execution.

This design preserves one shared non-recursive injection hook and follows the Union model's shared inpaint-context restriction.

## Recommended host and auxiliaries

OpenPose/DWPose is the recommended host because it supplies sparse structural guidance without densely reproducing the source image.

Additional branches are not mask-gated. Dense modalities such as:

- depth;
- luminance;
- color;
- tile/detail;
- full-frame edges;

can preserve or imprint source structure inside white editable regions.

Use conservative strengths and short activation ranges for dense auxiliaries. Add them one at a time at a fixed seed.

## Reference images

Native reference-image conditioning remains supported. Apply references before the ControlNet path:

```text
Reference Image Orchestrator
    -> ControlNet Orchestrator
    -> Inpaint Adapter
```

Reference tokens are preserved in the native FLUX.2 sequence. The JLC ControlNet path appends exact-zero raw control padding for reference tokens where required.

<a name="known-experimental-limitations"></a>

## Known visual limitations

- Hard mask boundaries can produce seed-variable contour or edge artifacts.
- Additional dense controls may overpower prompt, reference, or inpaint guidance.
- Mask expansion and feathering controls are not included; an experimental revision produced visible mask-shaped gray artifacts and was removed.
- Results remain sensitive to mask geometry, model behavior, seed, control modality, strength, and timing.
- Successful computational preparation does not guarantee pixel-exact preservation, seamless blending or a particular artistic result.

## Troubleshooting

### Editable areas remain too similar to the source

Disable dense auxiliary controls. Validate with only OpenPose/DWPose as the host, then reintroduce auxiliaries conservatively.

### A gray or mask-shaped region appears

Confirm that no external feathering or gray-valued mask preprocessing is being introduced. The adapter thresholds at 0.5, but upstream image preparation can still affect the source canvas.

### A geometry error appears

Drive scheduler, Empty Flux2 Latent, source-image resize and mask creation from the same width and height values. If using optional explicit context preparation, connect the same input latent and final Adapter VAE.

### Edge artifacts vary by seed

That remains a known visual limitation of the hard binary mask path. Compare several seeds and avoid claiming an artifact-free boundary.


---

[Documentation home](../README.md) · [Project README](../../README.md)
