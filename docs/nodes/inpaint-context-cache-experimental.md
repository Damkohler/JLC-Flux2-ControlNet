<a name="inpaint-context-cache-node--experimental"></a>

# Inpaint Context Cache — Deprecated

<a name="jlc-flux2-inpaint-context-cache---experimental"></a>

## JLC Flux2 Inpaint Context Cache - Deprecated

Serialized identifier: `JLCFlux2InpaintContextCachePrep`

**Status:** Deprecated (registered and functional). Formerly displayed with an Experimental suffix.

This legacy utility prewarms one hard-mask inpaint context in the shared bounded CPU cache. Ordinary eligible requests are prepared automatically by the stable Inpaint Adapter's sampler lifecycle. Existing workflows can continue to execute this node; optional explicit preparation in new workflows can use [JLC Flux2 Conditioning Cache Prep](cache-preparation.md). The inpaint backend remains maintained.

## Inputs

| Input | Type | Default | Notes |
|---|---|---:|---|
| `vae` | VAE | — | Must match the adapter VAE. |
| `image` | IMAGE | — | Source/edit canvas. |
| `mask` | MASK | — | White/edit; black/retain guidance. |
| `latent` | LATENT | — | Same Empty Flux2 Latent used by the sampler. |
| `clear_before_prepare` | BOOLEAN | `false` | Clears the shared inpaint cache. |
| `diagnostics` | BOOLEAN | `true` | Emits cache and geometry information. |

## Outputs

| Output | Type | Purpose |
|---|---|---|
| `image` | IMAGE | Passthrough for branch routing. |
| `mask` | MASK | Passthrough for branch routing. |
| `cache_set` | BOOLEAN | True on a hit or successful insert. |
| `cache_report` | STRING | Key, hit/miss, entry count, and byte total. |

## Validation

The connected LATENT must contain rank-4 `samples` with 128 FLUX.2 channels.

Image and mask must exactly match the pixel canvas implied by the latent and effective VAE compression. Automatic resizing is rejected. Image and mask source batches must be equal or singleton-compatible and positive. Use the same sampler input latent and final Adapter VAE as inference.

## Prepared tensors

- mask context: four patchified inverse hard keep-mask channels;
- masked-source latent: 128 FLUX.2 channels.

Stored tensors are detached contiguous CPU float32 tensors.

## Branch behavior

The node is not an output node. It must be requested by a downstream setup branch. `IS_CHANGED` returns NaN so the side effect is refreshed every time that branch executes.

A persistent cache miss or refusal need not prevent normal inference. The stable adapter can consume invocation-local preparation, reuse a matching persistent entry or prepare inline. See [Inpaint Context Preparation and Caching](../guides/inpaint-context-cache-experimental.md).


---

[Documentation home](../README.md) · [Project README](../../README.md)
