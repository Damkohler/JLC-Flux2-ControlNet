# Performance and Memory

FLUX.2-dev plus the compact Union ControlNet side model is a demanding workload. The v1.2.0 preparation architecture preserves native ComfyUI model management and shared side-model ownership while reducing avoidable late static VAE preparation in eligible requests.

**Automatic conditioning preparation and caching — no additional workflow wiring or manual cache management required.** Ordinary qualifying workflows use the existing sampler and usual inputs. Reference encoding or reuse takes place upstream in the Reference Image Orchestrator. Eligible ControlNet hints and inpaint context are prepared when the sampler starts, before the first step, using the actual sampling geometry and, for an inpaint host, the final Adapter VAE.

See [Automatic Conditioning Preparation and Caching](latent-caching.md) for the full eligibility, key and lifetime contract.

## Main cost drivers

The base FLUX.2 denoiser continues to execute at each sampling step. Static conditioning preparation reduces repeated VAE work while the native denoising, side-branch execution and reference-token attention costs remain.

### Output resolution

Higher output resolution increases target token count, activation size, VAE work, and residual tensors.

### Active ControlNet branches

The Orchestrator shares one side-model weight set, but each active branch still executes the side model independently during denoising. Sharing weights prevents model duplication. Four active branches still incur their own side-model computations.

### Reference images

Reference images add native reference tokens to the FLUX.2 image sequence. Every active ControlNet branch processes the expanded target-plus-reference sequence. Reducing reference-image dimensions can therefore have a large effect.

### Inpainting preparation

The eligible host's packed mask and masked-source latent are prepared before the first step even when the persistent cache is cold. A matching persistent entry avoids repeated VAE encoding. If the size of a call differs, a matching persistent entry or inline preparation is used, which may require a late encode. Denoising cost remains.

## What the implementation optimizes

- Deferred checkpoint ownership avoids reading the full side checkpoint at Loader-node execution. ComfyUI's executor discovers an active control as soon as its Apply or Orchestrator output is consumed, which reads the checkpoint before sampling. A workflow whose controls all have zero strength does not read it.
- ComfyUI `CoreModelPatcher` ownership participates in normal loading and offloading.
- Orchestrator children share one model owner and weight set.
- Exact zero-strength branches do not stage or execute the side model.
- Each branch's residuals are added to one running total and released, so memory held for the base model does not grow with the number of branches.
- Controls attach without a conditioning hook, so ComfyUI's dynamic VRAM loading stays active for the base model unless another node adds a hook.
- Hint, reference, and inpaint-context caches retain only bounded CPU tensors.
- Upstream reference preparation and eligible automatic hint/context staging can reduce avoidable late VAE encoding and model-management churn.
- Earlier node-local advisory warming through either Orchestrator's optional `sampling_latent` and the maintained unified explicit tool remain available when useful. The actual sampler request determines whether an earlier prepared value can be reused.

## Independent memory budgets

- Three independent process-local persistent CPU caches (hint, reference and inpaint context) default to 32 entries and 256 MiB each, subject to their configuration. Clearing, eviction and refusal affect future persistent reuse.
- Each control holds its prepared hint on the GPU, and an inpaint host also holds its mask context on the CPU, until the run ends.
- A persistent admission refusal need not prevent a local result from serving the current sample. The optional unified explicit preparation node requires successful hits or inserts for all active requests, or a valid no-op, and reports an incomplete preparation as an error.

These limits describe retained conditioning payload, not total RAM or VRAM use. Native VAE encoding, transient copies, model weights, active tensors, allocator reserves, offloading and other workflows also consume memory.

## Validation snapshot

The earlier Release 1.0.0-era observation was a warmed 1024 × 1536 run of approximately 119.38 seconds on an RTX 4090 Laptop GPU with 16 GB VRAM:

- three reduced-size reference images;
- OpenPose/DWPose as the host;
- conservative luminance and depth auxiliaries;
- three active ControlNet branches;
- warmed hint, reference and inpaint-context caches.

The surviving historical description does not record its step count or a paired timing baseline, so this is a dated observation. The same three-branch setup could exhibit visible conditioning conflict.

For v1.2.0, controlled full-size comparisons used a 1152 × 1280 generation canvas, ten references (maximum dimension 800 pixels), four ControlNet branches, one inpaint context, two LoRAs, eight Euler steps and matched realized inputs. The two arms compared the already prepared advisory path with automatic sampler-local preparation. Both performed 15 early VAE encodes and zero late encodes on the fresh-worker cold runs. The seed-changing warm pair used no static encodes. The automatic path retained five static hint/context requests, and both matched pairs completed with exact observed outputs. Timings, comparison baselines, compact fixtures, capacity-limited and batched observations and investigator-reported results are recorded in [Validation and Design History](../developer/validation-and-design-history.md).

For v1.3.0, comparisons with v1.2.2 used a 1360 × 2048 canvas, four references, one to four ControlNet branches and two LoRAs on an RTX 5070 Ti. Method and results are in [Validation and Design History](../developer/validation-and-design-history.md#13-residual-accumulation-and-hook-free-attachment).

These controlled comparisons establish behavior for their measured configurations. Workload, cache state, host resource availability, native graph-output reuse and realized conditioning can change time and memory use. Universal improvement, cache hits or absence of late encodes is not established.

## Practical scaling strategy

1. Validate one ControlNet at moderate resolution.
2. Add reference images at reduced size.
3. Queue normal inference with diagnostics enabled, then change only the seed and queue again in the same ComfyUI process. This exercises warm sampling while allowing matching persistent entries and native graph-output reuse. Optional advisory or explicit prewarming may help otherwise-supported configurations.
4. Increase output resolution.
5. Add a second control.
6. Add a third or fourth control only when visually justified.

Change one dimension at a time so performance regressions can be attributed.

## VRAM versus system RAM

Dynamic model offloading can make a workflow fit in limited VRAM at the cost of transfer time and system-memory pressure. The caches themselves use CPU memory and are bounded, but FLUX.2 model management can use substantially more RAM than the cache totals.

Qualified split-device routing assigned CLIP and a single diffusion model to separate GPUs. Native diffusion-model multi-GPU clones or additional multigpu models are a distinct native execution configuration. Check [automatic-preparation eligibility](latent-caching.md#automatic-preparation-eligibility) and the [qualified environment](../getting-started/installation.md#comfyui-compatibility-and-qualified-environment) before interpreting memory results. An eligible path can still encounter resource exhaustion.

### Pinned memory and multiple GPUs

ComfyUI can pin system RAM so that model weights reach the GPU faster. Task Manager reports pinned RAM as shared GPU memory. A high, steady value is expected and does not mean that the GPU has run out of memory; a sudden increase in time per step is the better warning sign.

With pinned memory enabled and more than one GPU visible, ComfyUI v0.50.0 on Windows can stop with `CUDA error: out of memory`, often preceded by `hostbuf_read_file_slice: device copy failed`. The pinned RAM is then reported on every active GPU. ComfyUI's web page is enough to activate the second GPU. This was reproduced without any ControlNet in the workflow.

| Setup | Startup arguments | Result with two controls, four references and two LoRAs |
|---|---|---|
| One GPU | `--cuda-device 0` | About 17 s per step |
| Two GPUs | `--cuda-device all --disable-pinned-memory` | About 19.5 s per step |
| Two GPUs, pinned memory enabled | `--cuda-device all` | Stops with an out-of-memory error |

Measured at 1360 × 2048 on an RTX 5070 Ti (16 GB) with an RTX 3080 Ti as the second GPU and 64 GB of system RAM. Restart ComfyUI after this error; its worker may no longer accept jobs.

## Diagnostics

Enable diagnostics while validating:

- checkpoint materialization;
- cache hits, misses, and inserts;
- active strengths and ranges;
- reference-token expansion;
- injection blocks;
- inpaint-context source.

Useful source-verified cues (the console includes the JLC log prefix and request details):

| Message or report field | Interpretation |
|---|---|
| `Hint-latent cache miss: encoding control image` / `Hint-latent cache hit: reused CPU latent` | Persistent-cache lookup outcome. Interpret timing relative to model-loading and denoising logs. |
| `Inpaint-context cache hit` / `Inpaint-context cache insert skipped` | Shared cache lookup/admission outcome. Inpaint runtime reports source values `local_reuse`, `shared_hit`, `inline_miss_inserted` or `inline_miss_uncached`. |
| Reference Orchestrator `diagnostics_json` | `cache_hits`, `cache_misses`, `cache_inserts`, `cache_insert_skips`, `uncached_vae_encodes`, slot omission and cache information describe upstream reference work. |
| Explicit unified `cache_report` | `complete`, `incomplete` (raises with report) or `no_cache_required` for inactive inputs. This is a separate explicit utility contract. |

A cache miss before the first progress update is the normal early encode.

### Practical troubleshooting

| Symptom | Checks and next action |
|---|---|
| Missing nodes or compatible Loader checkpoint | Check import/restart, supported native APIs and the safetensors header/model folder in [Installation](../getting-started/installation.md#common-installation-problems). |
| Encoding during the first step | Check for an area conditioning, a batch of hint images or a packed latent. See [eligibility](latent-caching.md#automatic-preparation-eligibility). |
| Persistent miss, refusal or unexpected late VAE encode | Check exact image, mask, VAE, target geometry and preprocessing contracts, cache enablement and limits, and surrounding log order. A cold or changed request, eviction or mismatched runtime request can require an encode. The established path can continue when valid and resources permit. |
| Non-singleton hint source batch | Expect the ordinary persistent/stateful native broadcasting path for batched hints. Inpaint may qualify independently. See [composition and sampler boundaries](multi-controlnet-composition.md#composition-and-sampler-boundaries). |
| Grouped CFG or mixed-control compatibility error | Check actual source and grouped diffusion batch, reference padding and chain structure. Recognized previous-control chains differ from arbitrary mixed graphs. Prefer the established standalone/flat paths and inspect the exact error. |
| Incorrect mask or source dimensions | Match image, mask and clean/empty FLUX.2 latent canvas via the effective Adapter VAE, with equal or singleton-compatible source batches. Follow [In/Out-Painting](in-out-painting-experimental.md#exact-canvas-requirement). |
| Split device or diffusion cloning | Verify actual CLIP/diffusion routing. Native diffusion-model cloning makes automatic staging ineligible. A different native sampler or competing wrapper can also defer staging. |
| `CUDA error: out of memory` or `device copy failed` with several visible GPUs | See [Pinned memory and multiple GPUs](#pinned-memory-and-multiple-gpus). |
| Repeated `Pin error.` messages | Check whether the log says `loaded partially` for the base model. If so, another node's conditioning hook may have selected ComfyUI's older loader. Use `--disable-pinned-memory` for that workflow. |
| Excessive host or GPU memory pressure | Reduce output resolution, reference image dimensions/count or active branches. Check native model placement/offload and available RAM/VRAM. Keep independent cache budgets in perspective. |
| Visual conditioning conflict | Isolate the primary sparse structural host before adding dense auxiliaries. Compare fixed-seed variations and mask boundaries. See [In/Out-Painting](in-out-painting-experimental.md#known-visual-limitations). |

Record the host commit, Python/PyTorch/GPU, sampler/guider, actual latent and image/mask shapes, checkpoint/VAE, cache state, source batch, optional preparation and relevant console ordering or error when investigating. Disable diagnostics for routine operation after the workflow is understood.

## Visual conflict is not a performance failure

A dense third branch may be computationally fast after cache warming yet reduce image quality. Distinguish:

- **compute performance** — time, memory, staging, cache hits;
- **conditioning performance** — whether prompt, reference, structural, and inpaint guidance agree.

High-end constraints depend on both computational resources and conditioning balance. Even a computationally successful run can exhibit visual conflicts.


---

[Documentation home](../README.md) · [Project README](../../README.md)
