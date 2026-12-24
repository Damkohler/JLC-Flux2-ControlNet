# Architecture

## Design objective

JLC Flux2 ControlNet integrates a compact FLUX.2-dev Fun ControlNet Union side model without replacing ComfyUI's native FLUX.2 transformer, sampler, or global model classes.

The architecture is based on:

- a `ControlBase` lifecycle object;
- a deferred compact side-model owner;
- ComfyUI `CoreModelPatcher` loading and offloading;
- a native diffusion-forward wrapper and local block replacements;
- conditioning-delivered `TransformerOptionsHook` registration;
- explicit flat composition and conventional single-control chaining;
- bounded invocation-local static preparation and independent persistent CPU caches.

**Preparation is speculative. Sampling is authoritative. Cache persistence is optional.**

## Source layers

### Node interface layer — `nodes/`

Defines ComfyUI inputs, outputs, validation, dynamic slots, passthroughs, and user-facing utilities.

### Runtime layer — `jlc_flux2_controlnet/`

Owns:

- checkpoint architecture inspection and deferred loading;
- ControlBase lifecycle;
- compact side-model execution;
- hook installation and residual injection;
- flat composition;
- reference-token alignment;
- hint, reference, and inpaint caches;
- specialized mask-aware context construction;
- shared static preparation, sampler-local discovery, request identity, ownership and capacity accounting.

### Frontend layer — `web/`

Adds project icons, dynamic slot visibility and the explicit unified preparation layout/connection contract. Backend `slot_count` validation remains authoritative even when stale hidden workflow values exist.

## Lazy side-model loading

The Loader creates a `LazyFlux2ControlHandle` rather than immediately reading the multi-gigabyte checkpoint. Materialization occurs when ComfyUI asks a configured, active control for its models through `get_models()`. Header-based filtering does not materialize the full checkpoint.

Since [ComfyUI commit c0117553](https://github.com/Comfy-Org/ComfyUI/commit/c01175530ed36fcb5961c2f2f2598e19b73287b9) the graph executor also calls `get_models()` on every node output that another node consumes, to protect the pinned RAM of models used by the running prompt. A bare Loader output, which has no hint yet, and a zero-strength control therefore report no model, so a workflow whose controls are all inactive never reads the checkpoint. An active control reports its model as soon as its Apply or Orchestrator output is consumed. That read happens before sampling and is intentional: without it the side model would not receive the executor's protection.

The handle:

1. loads the checkpoint safely;
2. inspects required Union architecture keys;
3. validates 260 control input channels;
4. derives hidden size, head dimensions, and control-block count;
5. chooses inference and manual-cast dtypes through ComfyUI;
6. constructs the side model on the meta device;
7. assigns state tensors;
8. wraps the model in `CoreModelPatcher`, with the storage policy ComfyUI detects for the checkpoint's disk;
9. publishes the completed owner atomically.

All shallow child controls from the same Loader object share this handle. The Loader detects supported dense BF16 and mixed FP8/BF16 representations from checkpoint contents. The mixed path validates scale/weight tensors and native quantization descriptors, and selects ComfyUI operations for materialization. Device placement and offloading remain under native model management.

## Control context

The ordinary ControlNet path builds a 260-channel raw context:

```text
128 control-latent channels
+ 4 zero mask channels
+ 128 zero masked-source-latent channels
= 260 channels
```

The stable Inpaint Adapter variants replace the zero mask and masked-source portions with:

```text
128 control-latent channels
+ 4 packed inverse hard keep-mask channels
+ 128 masked-source FLUX.2 latent channels
= 260 channels
```

For a standalone Apply, upgrading retains its configured hint, strength, range and lazy owner while detaching any previous chain. For a flat composition, the first nonzero-strength child becomes the one context host (the first child is selected but bypassed when all strengths are zero). Other children are copied as ordinary full-frame branches. The final Adapter VAE is authoritative for host hint preparation and masked-source encoding, even when it differs from the original Orchestrator VAE.

The context backend validates exact pixel canvas dimensions derived from the sampling latent and VAE compression. White/edit and black/retain guidance are thresholded at >= 0.5. Editable source pixels become neutral 0.5 before VAE encoding. Equal or singleton-compatible positive image and mask source batches are required. See [In/Out-Painting](../guides/in-out-painting-experimental.md) for geometry and artistic limits.

## Reference-token compatibility

The Reference Image Orchestrator encodes exact upstream-prepared images or reuses matching persistent entries during conditioning construction, preserving ordered native `reference_latents`, stream routing and reference-method metadata. Reference preparation predates the sampler-local path and remains upstream. VAE encoding is independent of reference-method metadata.

Native FLUX.2 appends reference image tokens after target image tokens. The JLC control path preserves the target control prefix and appends exact-zero 260-channel raw control tokens for the reference suffix.

This aligns the compact side model with the complete native image-token sequence without inventing a reference control hint.

## Residual path

The compact model contains up to four control transformer blocks. The current checkpoint contract maps outputs to native FLUX.2 double blocks:

```text
0, 2, 4, 6
```

Strength is applied at injection time. On the first target block, the wrapper evaluates the active side-branch requests independently against the same native forward inputs. For each target block, it delegates to the existing replacement (or native block) and adds the sum of the active branch residuals weighted by each branch's strength. Branch-specific timestep gating remains in the established runtime path. Per-forward residual state and copied transformer-option replacement dictionaries are local to the denoising forward. The wrapper preserves existing ComfyUI block replacements and performs no global monkey patch.

## Conventional Apply chaining

Both Apply variants configure shallow copies of the Loader object and preserve existing conditioning control through `previous_controlnet`. Advanced Apply shares a configured object between entries with identical previous-control identity. Conventional previous-chain execution remains available, including the qualified recognized JLC chain. Flat composition requires clean conditioning. Exact zero strength bypasses the configured branch's encoding, staging, side execution and injection while retaining required input validation.

## Flat composition

`JLCFlux2ComposedControl` owns detached child controls.

- Child `previous_controlnet` pointers are cleared.
- Child hook groups are hidden.
- The composed owner installs one injection hook.
- Each child contributes a request to a shared transformer-options list.
- Requests are evaluated in a flat loop.
- Residuals are accumulated by target block and injected once.

Active children share model weights but retain separate hints, ranges, strengths, and cache state.

## Conditioning-delivered native preparation lifecycle

Ordinary qualifying workflows require the established conditioning and sampler inputs. The same AllConditioning transformer-options hook delivered by both Apply and both Orchestrator variants (including the Adapter's upgraded controls) supplies the native DIFFUSION_MODEL wrapper plus optional stateless OUTER_SAMPLE and PREPARE_SAMPLING wrappers from `sampler_preparation.py`. The optional wrappers are registered only when the native wrapper constants, wrapper retrieval and KSAMPLER function registry are available. The existing residual injection remains registered when the optional facility is unavailable.

```text
Reference Image Orchestrator (upstream encodes / persistent reuse)
    -> Apply or flat Orchestrator -> optional Inpaint Adapter
    -> native guider gathers conditioning hooks, clones model options
        OUTER_SAMPLE: claim invocation-local working set
          PREPARE_SAMPLING: discover / prepare final eligible static requests
            -> native discovery and joint model loading
            -> native control pre_run, sampler steps:
               actual geometry / request identity -> copy or fallback
               independent side requests -> native double-block injection
        finally: close working set and remove invocation handle
```

Before native joint model loading, PREPARE_SAMPLING inspects the final converted conditioning in native order. It traverses recognized JLC composed children and previous-control chains, removes duplicate control identities, excludes controls seen in cropped/regional occurrences and skips exact zero strengths or missing VAE. Hint and context preparation use their own full request keys, including actual target geometry and effective VAE. Static preparation uses shared cache lookup and numerical functions, without side-model discovery or restructuring the native sampler. Actual checkpoint reads can occur earlier under native discovery.

### Invocation ownership and storage

OUTER_SAMPLE owns the `PreparedConditioning` handle in the native invocation's cloned transformer options, keyed by the model-options dictionary identity. Duplicate outer registrations for one invocation delegate without another owner, and PREPARE_SAMPLING uses a one-shot marker. A nested call with a different cloned dictionary removes inherited ownership from its own options and independently decides eligibility. Graph-cached conditioning carries stateless hook functions.

The working set stores independent, detached, contiguous CPU copies, keyed by family and the full persistent request key. Hints retain the accepted dtype and source batch. Inpaint retains the packed mask and masked-source pair together in CPU float32. Equal requests deduplicate across branches and conditioning streams within the invocation.

A conservative byte estimate is reserved before preparation. Capacity is 128 MiB and 64 requests per invocation with the same aggregate process cap including reservations. Actual storage bytes are accounted after copying, and rejected reservations are released. Conservative estimates can defer a request. Persistent admission may occur after a local result is retained. Disabled persistence, refusal, eviction or clearing do not invalidate independently retained values. Each backend's separate persistent budget remains distinct.

### Actual runtime consumption and fallback

`control.py` and `inpaint_control.py` consult the working set using the actual denoising geometry, eligible original source batch and complete request identity. A matching value is copied to the active device and dtype, then the established native broadcasting, context construction, strength/range gating and residual computation execute. If local preparation is absent or the request differs, the accepted runtime path uses its per-run state, matching persistent entries or inline preparation. Matching hint requests use the same centered common-upscale, preprocessing, VAE and FLUX.2 latent-format transform. VAE preparation preserves native restoration of previously used models. True VAE, geometry and resource errors remain errors.

### Optional advisory and explicit preparation

Both Orchestrators optionally accept `sampling_latent` from the same sampler input latent, extracting only positive W/H from rank-4 128-channel non-nested samples. This advisory geometry can warm matching persistent hints, deduplicate requests during the node execution and be carried through composition copies. An upgraded inpaint host may warm hint and context using the final Adapter VAE. Runtime identity and actual sampler geometry retain authority. The maintained unified Conditioning Cache Prep explicitly prepares the same backend families with stricter hit/insert or no-op completion semantics. Existing specialist nodes remain functional, deprecated interfaces. See [Automatic Conditioning Preparation and Caching](../guides/latent-caching.md) and [Explicit Conditioning Cache Preparation](../nodes/cache-preparation.md).

### Eligibility and compatibility boundaries

- The native sampler entry must expose the expected model options and patcher APIs, Flux2 latent format and matching positive rank-4 non-nested noise and input latent of 128 channels. When provided, latent_shapes must describe the single matching shape. The known native k-diffusion functions through exact KSAMPLER are eligible, excluding DPM fast/adaptive closures. Other sampler implementations, context windows and incompatible shapes defer.
- Foreign OUTER_SAMPLE/PREPARE_SAMPLING wrappers, SAMPLER_SAMPLE/PREDICT_NOISE/CALC_COND_BATCH wrappers, custom conditioning-batch or pre-CFG callbacks disable local staging for that invocation. Native diffusion-model cloning or additional multigpu models make the path ineligible. CLIP/diffusion split-device routing can qualify with a single diffusion model.
- Regional occurrences defer associated controls, including shared children. Only original singleton hint sources qualify for local hint staging/consumption. Non-singleton hints intentionally preserve the accepted stateful native broadcasting and persistent runtime path across CFG regrouping. Eligible inpaint context can stage independently for compatible image/mask source batches.
- Native grouped CFG can encounter the existing singleton context versus grouped diffusion batch reference-padding error. Foreign roots may hide JLC predecessors. Distinct mixed hook groups may produce multiple diffusion-wrapper registrations. Flat composition rejects existing control, and standalone Adapter upgrading detaches predecessors. The automatic-eligibility guard does not expand inference support for arbitrary mixed graphs or batch layouts.

See [composition and sampler boundaries](../guides/multi-controlnet-composition.md#composition-and-sampler-boundaries) for workflow guidance, and [Validation and Design History](validation-and-design-history.md) for qualified numerical and fallback behavior. The diagnostic environment setting `JLC_FLUX2_DISABLE_SAMPLER_PREP=1` leaves advisory and inline paths available.

## Stable caches

The three maintained backends store bounded process-local CPU payload and use independent LRU eviction and identity spaces. The actual default singletons use 32 entries and 256 MiB per backend, configurable independently. Admission is optional for inference, and restart clears persistence. Reference capacity widgets configure the shared reference backend. Keys include the relevant input content, geometry, VAE and preprocessing/latent format contracts. Seed and strength/range alone are not part of static request identity.

### Hint cache

Stores processed control latents keyed by hint content, target geometry, VAE, preprocess callable, resize/crop policy, and latent format.

### Reference cache

Stores detached VAE reference latents keyed by exact prepared image and VAE. It is method-agnostic.

<a name="experimental-inpaint-cache"></a>

## Inpaint-context cache

Stores a pair:

- packed mask context;
- masked-source latent.

Identity includes source image, thresholded mask, canvas geometry, VAE, latent format, and contract revision.

## Cleanup

The invocation owner closes its working set in a finally clause on success, interruption or exception, releases reservations and empties payload even if a cloned options dictionary or traceback still references the handle. Native control cleanup clears per-run state while shared process caches remain bounded and process-local. Because normal native cleanup can be skipped after interruption, pre_run refreshes hint and inpaint runtime fields for the next call. ComfyUI retains authority over model loading, offloading and device placement.


---

[Documentation home](../README.md) · [Project README](../../README.md)
