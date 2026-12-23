<a name="experimental-inpaint-context-cache"></a>

# Inpaint Context Preparation and Caching

## Purpose

The stable Inpaint Adapter variants use static mask-aware context:

- a packed four-channel hard inverse keep-mask context;
- a VAE-encoded neutral-filled masked-source FLUX.2 latent.

For an eligible host, the native sampler lifecycle prepares the context before native joint model loading, using actual sampling geometry and the final Adapter VAE. That VAE is also authoritative for the host hint. Matching persistent CPU entries can be reused. Invocation-local preparation may retain context for this sample even when persistent admission is refused.

Ordinary qualifying workflows use the adapter with the normal sampler, requiring no separate cache-preparation branch. See [automatic preparation and caching](latent-caching.md) for independent limits, lifetimes and fallback.

<a name="required-placement"></a>

## Optional explicit preparation

The maintained [JLC Flux2 Conditioning Cache Prep](../nodes/cache-preparation.md) can explicitly prepare the same context. The older [JLC Flux2 Inpaint Context Cache - Deprecated](../nodes/inpaint-context-cache-experimental.md) remains registered and functional for existing workflows. Both use the maintained backend.

<a name="critical-latent-wiring-rule"></a>

## LATENT wiring for explicit preparation

When using unified explicit preparation of an active inpaint pair, connect `empty_flux2_latent` to the same **Empty Flux2 Latent** used by the sampler. The legacy specialist uses the `latent` socket. This diagram describes that legacy setup:

```text
Empty Flux2 Latent
    ├── sampler latent_image
    └── Inpaint Context Cache latent
```

Use the same input latent, source image, mask and final Adapter VAE as inference. An optional Orchestrator `sampling_latent` may also supply advisory geometry. Actual sampling geometry and request identity remain authoritative.

## Exact geometry contract

The source `image` and `mask` must already match:

- each other;
- the sampling canvas represented by the connected latent.

Automatic spatial resizing is intentionally rejected. This prevents a visually plausible but incorrectly aligned mask from being silently cached.

The source image must use ComfyUI IMAGE layout. The mask may use supported MASK layouts, but the final spatial dimensions must be exact. Image and mask source batches must be positive and equal or singleton-compatible. Canvas dimensions derive from the latent and effective VAE compression; unsupported geometry or incompatible batches may fail normal runtime validation.

## Cache preparation

The maintained context backend:

1. validates FLUX.2 latent rank and 128-channel geometry;
2. fingerprints the image, thresholded mask, VAE, target geometry, latent format, and hard-mask contract;
3. checks the bounded shared CPU cache;
4. returns immediately on a hit;
5. otherwise prepares mask context and masked-source latent;
6. stores detached contiguous CPU float32 tensors if capacity permits.

The legacy specialist outputs pass through the input image and mask for branch routing and provide `cache_set` plus a human-readable `cache_report`. The unified node reports complete, incomplete (an error with its report), or `no_cache_required` when all selected inputs are inactive.

## Runtime fallback

The adapter checks actual geometry and cache identity when consuming context. If an eligible invocation-local result is unavailable, a matching persistent entry or normal inline preparation supplies context. Persistent admission refusal can still allow inference; validation or resource errors may fail. See the [inpainting guide](in-out-painting-experimental.md) for visual and spatial constraints.

## What the cache does not accelerate

It does not reduce:

- base FLUX.2 denoising;
- ControlNet side-model execution;
- reference-token attention;
- residual size;
- additional branch cost;
- conditioning conflict.

A workflow can become computationally fast while still producing poor results from competing dense controls.

## Validated release pattern

A historical warmed Release 1.0.x configuration included:

- 1024 × 1536 target resolution;
- three reduced-size reference images;
- OpenPose/DWPose at full range;
- optional conservative luminance guidance;
- warmed hint, reference, and inpaint-context caches.

A third dense auxiliary branch can remain fast but introduce visible conditioning-conflict artifacts.


---

[Documentation home](../README.md) · [Project README](../../README.md)
