# Reference Image Orchestrator

## JLC Flux2 Reference Image Orchestrator

Serialized identifier: `JLCFlux2ReferenceImageOrchestrator`

**Status:** Stable

This node applies one to ten independently prepared reference images through native FLUX.2 reference-latent conditioning. Upstream encoding and default-enabled persistent CPU reuse happen automatically when the node executes, as in earlier releases. Graph-output reuse can also avoid rerunning the node. It has no sampling LATENT input.

## Required inputs

| Input | Type | Default | Purpose |
|---|---|---:|---|
| `positive` | CONDITIONING | — | Positive conditioning stream. |
| `negative` | CONDITIONING | — | Negative conditioning stream. |
| `vae` | VAE | — | Encodes reference images. |
| `apply_to` | dropdown | `positive_and_negative` | Routes the reference sequence. |
| `reference_latents_method` | dropdown | `do_not_set` | Optional native reference-method metadata. |
| `slot_count` | INT | `2` | Active range `1–10`. |
| `enabled_1` … `enabled_10` | BOOLEAN | `true` | Exact per-slot omission controls. |
| `cache_enabled` | BOOLEAN | `true` | Enables the shared CPU reference cache. |
| `cache_max_entries` | INT | `32` | Entry capacity, `0–256`. |
| `cache_max_cpu_mb` | INT | `256` | CPU payload limit, `0–4096` MiB. |
| `clear_cache_before_run` | BOOLEAN | `false` | Clears the shared reference cache. |
| `diagnostics` | BOOLEAN | `true` | Console and JSON diagnostics. |

## Optional inputs

`reference_image_1` through `reference_image_10` are optional IMAGE inputs. An enabled but unconnected slot is skipped.

## Outputs

- `positive`
- `negative`
- `vae`
- `reference_image_1` through `reference_image_10`
- `diagnostics_json`

Image passthroughs return the exact connected image for active, enabled slots. All other registered image outputs return `None`.

## `apply_to` values

- `positive_and_negative`
- `positive_only`
- `negative_only`

## Reference methods

- `do_not_set`
- `offset`
- `index`
- `uxo/uno`
- `index_timestep_zero`

The dropdown passes native metadata. Method interpretation depends on the native host, while VAE encoding and cache identity remain method-agnostic.

## Exact omission

When `enabled_N` is false, that slot is omitted before validation, hashing, cache retrieval, VAE encoding, or conditioning mutation. If no active images remain, conditioning is returned unchanged.

## Diagnostics JSON

The final string output reports:

- active and skipped slots;
- `cache_hits`, `cache_misses`, `cache_inserts`, `cache_insert_skips`, and `uncached_vae_encodes`;
- image and latent shapes;
- normalized reference method;
- current cache information;
- whether conditioning remained unchanged.

## Upstream preparation

The exact input image is encoded. Resize, crop, pad, or place reference images upstream. The cache widgets configure the shared reference backend. Disabled caching or admission refusal still permits normal encoding, subject to resource and input validation. If explicitly prewarming with [JLC Flux2 Conditioning Cache Prep](cache-preparation.md), use the same exact prepared tensor and VAE as ordinary execution. The [deprecated specialist](cache-preparation.md#jlc-flux2-reference-latents-cache) remains functional. See [Reference Images](../guides/reference-images.md).


---

[Documentation home](../README.md) · [Project README](../../README.md)
