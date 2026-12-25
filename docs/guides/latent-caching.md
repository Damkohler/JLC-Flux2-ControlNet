<a name="latent-caching-and-prewarming"></a>

# Automatic Conditioning Preparation and Caching

**Automatic conditioning preparation and caching — no additional workflow wiring or manual cache management required.**

For ordinary qualifying workflows in v1.2.0, connect the usual conditioning, VAE, images, model and sampler input latent. No dedicated cache-preparation branch, additional LATENT connection, special sampler or manual cache-management operation is required.

| Conditioning domain | Ordinary preparation and ownership | Persistent CPU cache |
|---|---|---|
| Reference images | The Reference Image Orchestrator encodes or reuses the exact upstream-prepared images while constructing conditioning, as in earlier releases. | Reference-latent cache |
| ControlNet hints | Hints are prepared when the sampler starts, using the actual sampling geometry, before the first step. | ControlNet hint-latent cache |
| Inpaint context | Either stable Inpaint Adapter upgrades the host control. The packed mask and masked-source latent are prepared together with the hint, using the final Adapter VAE. | Inpaint-context cache |

Native denoising, timestep activation and residual injection continue through the established paths.

**Preparation is speculative. Sampling is authoritative. Cache persistence is optional.**

The three maintained cache backends have independent key spaces, limits, stored values and eviction policies. The unified Conditioning Cache Prep is an optional explicit utility. References are prepared upstream, and preparation at sampler start covers only hints and inpaint context.

## What caching improves

Matching persistent entries avoid repeated static VAE encoding. Invocation-local preparation can also reduce late static encoding and associated model load/offload churn. Actual benefit depends on eligibility, admission, inputs, resources and the existing workflow. Late encodes remain possible.

Caching does **not** remove:

- FLUX.2 base-model execution;
- ControlNet side-model execution;
- per-step residual composition and injection;
- reference-token attention cost;
- the effect of high output resolution;
- conditioning conflict between control branches.

## Shared process-local lifetime

The three persistent caches live in the current ComfyUI Python process. Entries are detached, contiguous CPU tensors. They do not retain GPU tensors, sampler state, conditioning objects, residual tensors or model patches. They are neither stored on disk nor preserved across a server restart.

Each backend defaults to 32 entries and 256 MiB of CPU payload storage, subject to configuration. Least-recently-used entries can be evicted when limits are exceeded. The Reference Image Orchestrator's cache widgets configure the shared reference backend. These independent payload budgets do not describe total host memory.

## Preparation within one sampler run

Each control keeps its own prepared hint, and the inpaint host also keeps its mask context, until the run ends. Every step reuses them, even when persistent caching is disabled or refuses the entry. The actual size is checked at every step, and a new run starts without values from an earlier or interrupted one.

<a name="runtime-caching-versus-explicit-prewarming"></a>

## Automatic, advisory, explicit and fallback preparation

<a name="runtime-path"></a>

### Ordinary automatic path

When nothing was prepared for the actual size, the established runtime fallback uses a matching persistent entry or prepares the request inline and may insert it for future reuse. Each run starts without the values of an interrupted one. VAE preparation restores previously used models through normal model management. Resource or validation errors can still fail inference.

### Optional advisory preparation

Both [ControlNet Orchestrators](../nodes/controlnet-orchestrators.md) accept an optional `sampling_latent` from the same input latent used by the sampler. This gives node-local advisory preparation the intended width and height, and may warm the persistent hint cache. An upgraded inpaint host can inherit the geometry and warm its hint and context with the final Adapter VAE. Sampling validates its actual request independently. Both Apply variants retain their existing sockets.

### Automatic preparation eligibility

Preparation before the first step needs an ordinary FLUX.2 latent, a nonzero strength and a VAE. It does not depend on the sampler, the guider or other nodes' wrappers.

| Case | Preparation behavior |
|---|---|
| Regions | An area conditioning uses a cropped size, so its image is encoded again for that size in the first step. |
| Hint source batches | A batch of hint images is encoded in the first step, which keeps native broadcasting. Inpaint may still be prepared early. |
| Inpaint source batches | Exact canvas geometry and equal or singleton-compatible positive image/mask batches are required. Other inputs are handled in the first step and may fail normal validation. |
| Packed or nested latents | Encoding happens in the first step. |
| Grouped CFG and mixed controls | Native CFG grouping has existing batch/reference-padding compatibility limits. See [composition boundaries](multi-controlnet-composition.md#composition-and-sampler-boundaries). |
| Strength and range | Exact zero strength skips preparation and side-model execution. The required image remains mandatory. Nonzero branches are prepared even if their timestep range never activates. |

### Unified explicit prewarm path

For optional explicit prewarming and diagnostics, including otherwise-supported workflows outside automatic eligibility, **JLC Flux2 Conditioning Cache Prep** can prepare:

- `0–10` reference images;
- `0–4` ControlNet hints;
- one optional inpaint IMAGE/MASK pair.

Set `reference_count`, `control_count`, and `use_inpaint`, then press **Apply Input Layout**. The button exposes only the sockets selected by the current layout.

When an active ControlNet hint or active inpaint pair is present, connect `empty_flux2_latent` to the same **Empty Flux2 Latent** used by the sampler. Do not connect the sampler output. The node derives ControlNet and inpaint geometry from that latent, which keeps cache preparation aligned with the active generation canvas.

Use the exact final images, masks, VAE and sampling geometry that the later inference request will use. For an upgraded host, the Adapter VAE is authoritative. The node has no VAE passthrough output. This helps prevent the inference graph from accidentally traversing the cache-preparation branch.

### Muted and optional branches

In normal frontend workflows, a hidden revisioned wire contract distinguishes a prewired inactive branch from a missing connection:

- selected and physically wired input with a runtime tensor → active and prepared;
- selected and physically wired input that is muted, pruned, bypassed, or resolves to `None` → intentionally inactive and skipped;
- selected input that was never physically wired → configuration error.

This supports Group Controllers, switchboards, Set/Get pairs, and other optional branch arrangements.

Inpaint is treated as one paired selection:

- image and mask both active → prepare inpaint context;
- image and mask both physically wired but inactive → skip inpaint;
- only one active, or either selected socket unwired → error.

When the frontend wire contract is unavailable, such as in a manually authored headless/API prompt, the node falls back to strict runtime input-presence validation.

### Branch completion and routing

`cache_ready_image` is emitted only after every active requested entry is confirmed as either a cache hit or a successful insertion.

Incomplete active preparation raises an error containing the report. Persistent cache admission is required for this explicit utility, whereas ordinary automatic inference may use temporary preparation or runtime fallback.

The returned image follows this precedence:

1. active inpaint image;
2. otherwise the last active ControlNet image;
3. otherwise the last active reference image.

`cache_set` remains available as a Boolean diagnostic, and `cache_report` provides the combined preparation result.

If every selected conditioning branch is inactive, preparation completes as `no_cache_required`. No backend is cleared or modified, and the node returns a small CPU image labeled **No Images to Cache** so an IMAGE-routed lazy branch remains valid.

A typical workflow is:

```text
Shared Boolean (cache_set)
    FALSE -> JLC Flux2 Conditioning Cache Prep -> image_on_false
    TRUE  -> normal inference image             -> image_on_true

                    JLC Conditional Save Image
```

A common configuration uses `save_when="TRUE"` (default) so the setup branch executes without saving its routing image, while the inference branch writes the final PNG.

### Original specialist preparation nodes

The following three specialized preparation nodes are deprecated but remain registered and functional for existing workflows. Their underlying backends remain maintained. Existing functioning workflows can retain their wiring.

- **JLC Flux2 ControlNet Latents Cache - Deprecated**
- **JLC Flux2 Reference Latents Cache - Deprecated**
- **JLC Flux2 Inpaint Context Cache - Deprecated**

See [explicit conditioning cache preparation](../nodes/cache-preparation.md) for exact interfaces and legacy signatures.

## ControlNet hint-latent cache identity

The hint cache covers, among other inputs:

- the final control-hint tensor;
- output pixel and latent geometry;
- connected VAE identity;
- control preprocessing callable;
- resize and crop contract;
- FLUX.2 latent format.

The unified node derives target geometry from `empty_flux2_latent`, then follows the same common-upscale, center-crop, VAE encode, and FLUX.2 `process_in` path used at runtime.

## Reference-latent cache identity

The reference cache covers:

- exact final upstream-prepared reference image;
- connected VAE identity;
- external preparation contract;
- latent contract.

It does not include the native reference method because that method is downstream conditioning metadata and does not change VAE encoding.

<a name="experimental-inpaint-context-cache-identity"></a>

## Inpaint-context cache identity

The inpaint cache covers:

- exact source-image content;
- thresholded mask content;
- target latent and pixel geometry;
- connected VAE identity;
- FLUX.2 latent format;
- hard-mask preparation contract;
- cache-contract revision.

The unified and specialist inpaint preparation paths both derive geometry from a connected Empty Flux2 Latent. See the dedicated [Inpaint Context Preparation and Caching guide](inpaint-context-cache-experimental.md). Seed and strength/range changes alone do not change static request identity.

## Cold/warm procedure

For ordinary operation, enable diagnostics while validating a workflow, queue normal generation, then change only the seed and queue again in the same process. Observe cache reports and preparation timing. A persistent miss alone does not identify late encoding or failure.

For an optional explicit setup branch:

1. Build the setup and inference branches.
2. Enable diagnostics while validating the workflow.
3. Select setup.
4. Optionally clear the relevant active caches.
5. Queue one setup run.
6. Confirm the report indicates hits or successful inserts.
7. Select inference.
8. Queue normal generation in the same ComfyUI process.
9. Leave cache clearing disabled for subsequent warm runs.

## Cache misses are safe

A persistent cache miss, disabled cache, refusal or eviction need not prevent inference or reuse within the same run. Later prompts may require another encode. Explicit unified preparation instead requires every active requested entry to hit or insert, or a valid no-op. Incomplete explicit preparation raises an error with a report. A miss commonly occurs after changing:

- an image or mask;
- output width or height;
- VAE;
- reference preparation;
- cache contract or implementation version;
- the ComfyUI server process.

---

[Documentation home](../README.md) · [Project README](../../README.md)
