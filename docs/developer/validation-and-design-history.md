# Validation and Design History

This page preserves the engineering path through Release 1.0.0 and subsequent releases, then records the development and qualification of v1.2.0 and v1.3.0. Historical results and later controlled comparisons have their own configuration and scope. Reproduce tests using matched realized inputs, model representations and host revisions.

## 1. Native single-ControlNet baseline

The first validated milestone established:

- compact Union checkpoint loading;
- ComfyUI `ControlBase` ownership;
- `CoreModelPatcher` model management;
- local per-invocation FLUX.2 wrapping;
- residual injection at double blocks 0, 2, 4, and 6;
- exact zero-strength bypass;
- no global FLUX.2 monkey patch.

This path remains the stable Apply regression baseline.

## 2. Flat non-recursive composition

The next milestone replaced recursive multi-branch ownership with an explicit composed owner.

Validation included:

- two independently configured branches;
- shared side-model weights;
- no child `previous_controlnet` recursion;
- one shared injection hook;
- independent timing ranges;
- three and four active branches;
- a pixel-exact composition check in which two identical `0.5` branches matched one `1.0` branch. The historical paper records zero RGB pixel difference at 512 × 768 on four Euler steps with Flux.2 scheduler, on an RTX 4090 Laptop GPU with 16 GB VRAM and the early [native ComfyUI revision 2a610155](https://github.com/Comfy-Org/ComfyUI/commit/2a610155821d670a2d8047e654e5fce96b790eb5). Cache state of this composition check is not specified in the paper.

The Orchestrator later gained authoritative dynamic `slot_count` behavior while retaining a fixed maximum of four.

## 3. Native reference-image compatibility

Reference support was aligned with ComfyUI's native `reference_latents` append contract.

Validation included:

- target-plus-reference token expansion;
- exact-zero raw control padding for reference tokens;
- preservation of target ControlNet influence;
- native reference-method metadata;
- positive/negative routing;
- up to ten dynamic reference slots.

The Reference Image Orchestrator deliberately avoids non-native weighting or fusion.

## 4. Static latent caches

The project then introduced bounded process-local CPU caches for:

- ControlNet hint latents;
- reference-image VAE latents.

At this stage, cold runs could insert prepared tensors when admitted, and matching warm runs could reuse them. Separate prep nodes allowed preparation in a mutually exclusive setup branch before inference.

## 5. Experimental mask-aware adapter

The In/Out-Paint Adapter established a downstream mask-aware upgrade without changing the sampler latent.

Important corrections and validations included:

- retaining the native standalone Apply injection hook;
- retaining the composed owner's shared hook;
- one shared inpaint context on the first active branch;
- hard white-edit / black-retain mask guidance;
- neutral pixel-space source fill before VAE encoding;
- strict source image, mask, and canvas validation;
- native reference-image compatibility;
- removal of experimental expansion/feathering controls after gray mask-shaped artifacts.

The remaining edge limitations are part of the hard Union-model mask contract and conditioning balance. The current stable adapters retain those visual constraints.

## 6. Experimental Inpaint Context Cache

The final Release 1.0.0 performance milestone caches:

- the packed four-channel inverse keep-mask context;
- the VAE-encoded masked-source FLUX.2 latent.

A warmed 1024 × 1536 validation run with three reduced reference images and three active ControlNets completed in approximately 119.38 seconds on an RTX 4090 Laptop GPU with 16 GB VRAM. The historical description does not record the step count or a paired timing baseline. This is a specific warmed observation of the earlier prewarming path.

The same testing also demonstrated that computational success does not guarantee visual harmony: a third dense auxiliary control can remain fast while introducing visible conditioning-conflict artifacts.

## Stable versus experimental freeze

Historical Release 1.0.0 lifecycle status (superseded by the v1.2.0 decisions below).

### Stable Release 1.0.0 paths

- Loader
- Apply and Apply Advanced
- Orchestrator and Orchestrator Advanced
- Reference Image Orchestrator
- ControlNet Latents Cache
- Reference Latents Cache
- Conditional Save Image

### Experimental Release 1.0.0 paths

- Inpaint Adapter
- Inpaint Adapter Advanced
- Inpaint Context Cache

## 7. Release 1.0.1 and 1.1.0 continuity

The unified Conditioning Cache Prep interface brought three independent persistent cache families together at the node layer. Release 1.1.0 introduced a unified Loader for compatible original dense BF16 and JLC mixed FP8/BF16 Union-2602 checkpoints, with native quantization metadata validation and the same downstream control abstraction. See the [released v1.1.0 source](https://github.com/Damkohler/JLC-Flux2-ControlNet/commit/3de82c9acb8b10ae58451e129845fbc673ecbf52), [Loader reference](../nodes/loader-and-apply.md) and publisher model pages linked from [Installation](../getting-started/installation.md#model-checkpoints).

## 8. Conditioning lifecycle audit and released baseline

The v1.2.0 investigation began with a source-level audit mapping native conditioning, ordered upstream reference preparation, static ControlNet hint and inpaint context preparation, native additional-model discovery, model-management calls, timestep activation and injection. The release already had process-local caches and flat composition. Earlier native discovery could open a deferred side checkpoint before the later joint model loading call. The audit identified an opportunity to schedule eligible static preparation ahead of that joint load without changing side-model execution or treating caches as a required correctness path.

Baseline verification used the immutable public v1.1.0 source with a pinned [native ComfyUI v0.48.2 revision](https://github.com/Comfy-Org/ComfyUI/commit/d17e3b67206f516a278a7b4b22bd312cdb0ec2ca). In matched small and combined fixtures, final sampler latents and pixels were repeatable with the same realized inputs. A 512 × 512, three-Euler-step combined run (one reference, one hint, one inpaint context) matched with and without explicit prewarming. The prewarmed arm moved three static encodes earlier. On the original 1152 × 1280, ten-reference, four-hint, one-context, eight-step maximum workload, the fresh-process explicit setup arm completed. The ordinary arm encountered five late encodes and failed a GPU allocation at its first denoiser, so final-output parity was unavailable for that pair. This was a workload-specific resource limit. Later matched experiments addressed it.

## 9. Alternative B — optional node-local advisory geometry

For engineering history, the three maintained paths are defined as follows:

- **Alternative A:** established runtime preparation and persistent-cache lookup at actual sampling geometry, including inline VAE encoding when required. Upstream reference preparation is unchanged.
- **Alternative B:** shared value-returning static preparation functions plus optional node-local advisory geometry from the sampler input LATENT on both Orchestrators. The Adapter propagates this geometry and warms the upgraded host's hint/context with the final VAE. Runtime validates exact requests and retains A fallback.
- **Alternative C:** native sampler-local preparation owned by a qualifying invocation, delivered by conditioning hooks before native joint model loading. It works without additional ordinary workflow wiring. Advisory B and runtime A remain available.

The B implementation consolidated previously duplicated hint preparation, preserved VAE restoration and request/eviction contracts, and introduced optional advisory W/H without requiring the sampler output or changing Apply inputs. It was formally accepted after source review, CPU and real-VAE static checks, native frontend workflow load/save, slot handling and exported prompt execution for both Orchestrators, controlled full-model comparisons and the subsequent investigator interactive acceptance.

| Matched cold workload (public v1.1.0 versus B) | Configuration | Observed result |
|---|---|---|
| Small | 384 × 384, one hint, two Euler steps, three independent cold pairs | Exact measured final latents and pixels. |
| Combined | 512 × 512, one reference, one hint, one context, three Euler steps, three independent cold pairs | Exact measured final latents and pixels. |
| Original maximum | 1152 × 1280 generation, ten references at max 800 pixels, four hints, one inpaint context, two LoRAs, eight Euler steps | Two matched cold pairs exact through latent, decoded crop and stitch. The second pair matched all 18 observed assembled contexts. Both maximum arms had 15 early encodes, zero late encodes and one logical checkpoint open. |

These real-checkpoint laboratory comparisons used the native qualified environment described in [Installation](../getting-started/installation.md#comfyui-compatibility-and-qualified-environment). The principal maximum public-reference arm used explicit preparation and B used the optional advisory input. Fresh workers had empty process and graph caches (the OS file cache could be warm). Observed principal executor times were 277.701 s released and 276.860 s B. Three seed-changing warm jobs per arm had medians 232.108 s and 231.338 s, respectively. Combined warm comparisons were exact. The first maximum warm pair was exact. Two later integrated pairs differed after live upstream DWPose regenerated a different realized hint in the released arm. A corresponding controlled frozen-hint pair with matched inputs restored exact final-latent, decode and stitch parity. This established the distinction between intended workflow equivalence and realized-input equivalence. Ordinary disconnected/mismatched geometry, persistent refusal and zero-strength cases retained the existing fallback behavior.

## 10. Alternative C — native invocation-local preparation

The accepted B path became the behavioral comparison baseline for C. The new design attaches OUTER_SAMPLE and PREPARE_SAMPLING to the existing conditioning-delivered hook. Each qualifying native guider invocation owns its bounded CPU working set (128 MiB/64 requests, with the same aggregate process cap including reservations). Final configured controls are discovered at the sampler boundary, prepared before native joint model loading, and matched again at actual consumption. Scope cleanup and native pre_run refresh prevent stale runtime state after interruption. No new sampler or mandatory graph prep branch is needed. See [Architecture](architecture.md#conditioning-delivered-native-preparation-lifecycle).

### Controlled full-size and real-checkpoint results

The original full-size maximum comparison used the same 1152 × 1280 generation, eight Euler steps, ten references (max 800 pixels), four hints, one inpaint context, two LoRAs, matched seeds and frozen realized hints to isolate the previously observed upstream variability. The RTX 5070 Ti ran diffusion and RTX 3080 Ti ran CLIP under the pinned qualification stack. C omitted explicit preparation and optional LATENT wiring. B was already early-prepared via advisory geometry.

| Measured native prompt | Accepted B | Initial C | Static VAE encodes (B / C) |
|---|---:|---:|---|
| Fresh-worker cold | 267.10 s | 269.18 s | 15 early / 0 late in both arms |
| Seed-changing warm | 230.70 s | 230.92 s | 0 in both arms |

Cold arms opened the logical side checkpoint once and warm arms did not reopen it. C retained five hint/context requests, about 14.15 MiB, and released its scope storage afterward. The cold and warm matched comparisons had exact observed final latent, floating decode/stitch and emitted pixels, with all 18 cold assembled contexts matched. These are individual measured comparisons against accepted B, including C's validation/copy overhead, with no generalized performance improvement over already early-prepared B inferred.

Additional real-checkpoint arms kept the ordinary inference, advisory and explicit coexistence paths intact:

| Fixture / cache condition | Qualification finding |
|---|---|
| 384 × 384, two Euler steps, single hint, cold C, persistent hint cache off | Eligible local hint retained despite refusal, one early encode and zero late. Native KSamplerAdvanced entry also exercised. |
| 512 × 512, three Euler steps, one reference/hint/context, cold C, persistent static hint/context caches disabled and distinct final Adapter VAE instance | Three early encodes, zero late, two retained requests. Both persistent static backends refused admission, and the local values served actual runtime uses. |
| Same combined fixture, reduced lab-only local cap (700,000 bytes), persistent caches enabled | Context retained and one hint deferred, two early and one late encode, exact matched output. This cap was an experimental restriction. |
| Combined warm, or optional advisory/explicit coexistence | Matching warm B/C outputs with zero encodes. The cold coexistence arm performed three early encodes and zero late. |

The complete matched trials compared shape/dtype, observed static values, runtime values and contexts via exact tensor digests, and the resulting final latents, floating RGB and decoded pixels. Zero measured differences apply to the specified observed values under matched conditions.

### Final batch and native capability correction

The initial C hint copy strategy exposed a real native CFG regrouping difference from the accepted B stateful broadcasting path for non-singleton source images. One valid native counterexample used latent batch two, source batch four, CFG 2 and regrouping after split chunks. Runtime B kept previously contracted source rows, while initial C rebroadcast the original rows. The final C conservatively defers non-singleton hints to the accepted runtime path. Inpaint context preparation remains independently eligible for its compatible source batches. Twenty helper hint sequences matched after correction, including direct-method stress cases outside ordinary valid native sampling. Inpaint component checks matched for compatible source batches. These helper fixtures do not establish arbitrary native batching support.

The subsequent real-GPU targeted verification compared the 512 × 512 three-step combined final C with both persistent static hint/context caches disabled against archived accepted B (same realized inputs, seed and model selection). It retained two requests, performed three early and zero late encodes and matched the observed outputs exactly. A 384 × 384 latent batch of two with two distinct source hints, two Euler steps and matched B/final C arms also matched both decoded outputs exactly. B prepared one hint early and final C performed one inline late encode, as intended. The original singleton maximum remained the applicable full-size qualification. Simulated native API absence and legacy argument delegation checks also passed on the pinned host. The correction retained the original validated singleton path.

### Principal-investigator interactive observations

The investigator independently reported a cold 321.76 s and seed-changing warm 286.55 s on a larger 1344 × 1472 canvas, ten references at max 832 pixels, four active controls, one context, two LoRAs, DWPose and eight steps with split-device routing. The runs used C without explicit preparation or optional LATENT. The cold run recorded all 15 static VAE encodes before native joint model loading, and the warm run had 15 persistent hits and zero static encodes. This was an interactive observation, separate from the controlled laboratory comparisons. There is no matched B or public-release timing baseline for that observation.

## 11. Both Apply variants and lifecycle freeze

Both Apply variants were verified to inherit the conditioning-delivered C lifecycle without new sockets. A separate compact deterministic GPU campaign used a 64 × 64 canvas, two Euler steps, the real native CFGGuider and FLUX.2 model/side-model classes with small deterministic transformer weights and the actual FLUX.2 VAE, on one GPU. The four fixtures covered Basic Apply, Advanced Apply with reference padding, a conventional two-Apply chain and Apply followed by the Inpaint Adapter. Paired modes included C disabled/cold, C enabled/cold, seed-changing warm with matched baseline seed and disabled persistent caching. All twelve paired comparisons were exact in their observed final latents, floating decode, pixels, static/runtime data, residuals and injection fingerprints. The test directly exercised native attention and injection with nonzero residuals, but used compact weights for these fixtures. The earlier maximum supplies full-size real-checkpoint coverage.

Native grouped singleton control versus grouped diffusion batch reference-padding mismatch was reproduced with the preparation enabled and disabled. Distinct mixed hook groups can duplicate diffusion wrapper registrations even when static requests deduplicate; since v1.2.2 the outermost wrapper claims all requests, so each branch still injects once. The tested conventional Apply chain is preserved. General mixed, regional, grouped and batched inference remain subject to the established constraints.

Both Inpaint Adapter variants graduated to stable, retaining computation, schema and identifiers. The three original specialist preparation nodes were deprecated and remain registered and functional. The maintained unified Conditioning Cache Prep stays optional. Underlying cache families and computational architecture were frozen. All 53 CPU/lifecycle tests passed at the functional freeze, including specialist cold/warm behavior. Native registration verified 13 public nodes, exactly three deprecated and zero experimental markers. See [Installation](../getting-started/installation.md#verify-installation) for current names and IDs.

## 12. Conditional Save Image filesystem correction

**Superseded in v1.2.2:** Conditional Save Image again saves only inside the configured ComfyUI output root, as in the initial correction below, and no longer expands environment variables or `~`. The remainder of this section records the v1.2.0 development history.

A focused review after the functional freeze established a scoped filesystem containment weakness in the earlier Conditional Save Image output handling. The initial approved correction used the configured ComfyUI output root as the authoritative resolved boundary, checked destination and filename paths and used exclusive creation with counter advancement. A subsequent maintainer-accepted correction retains resolved-path validation and exclusive creation while permitting explicit absolute local destinations outside the configured output root. Relative destinations and absolute paths spelled under the configured root remain confined to that root. Explicit external local destinations establish their own resolved save boundary. Lazy inputs, save modes, PNG behavior and serialized schema are preserved. Saving disabled returns before output-path resolution.

The initial correction was qualified separately: 53 inherited CPU/lifecycle tests passed, 32 new focused tests passed and five real symbolic-link tests were skipped because creation privileges were unavailable, with controlled mock supplements. Junctions, hardlinks, collision handling and PNG fidelity were exercised. Native registration again confirmed the same 13 public identifiers and lifecycle flags. Path-based containment has residual parent-directory modification/check-use race limitations and no atomic filesystem sandbox. Actual UNC and other filesystem/platform behavior was not fully qualified. See [Conditional Save Image](../nodes/conditional-save-image.md#output-paths) for the maintained contract and scope. The computational architecture remains frozen.

### Scope of numerical evidence

The controlled comparisons were exact for the specified realized inputs, paired seeds, model/precision representation, hardware/software and observed outputs or tensor families. Cross-checkpoint, BF16/FP8, cross-hardware, future host versions and different conditioning equivalence are outside those findings. Real-world preprocessing may change inputs across queues. Capacity, unsupported invocations or a new request may require late VAE encoding. Successful computational preparation cannot guarantee visual quality. The matched C comparisons use accepted B or C-disabled matched baselines, with public v1.1.0 used in the earlier B qualification.

## 13. Residual accumulation and hook-free attachment

v1.3.0 reopens the frozen lifecycle to reduce GPU memory and let ComfyUI keep its dynamic VRAM loader for the base model.

- **Residual accumulation.** The per-forward wrapper adds each branch's residuals to one running total per injection block and releases them. Totals are released after injection. The last side-model block no longer computes its unused text output.
- **Hook-free attachment.** ComfyUI selects its older loader for the base model when a conditioning entry or its ControlNet carries hooks. Controls no longer carry one: `get_control` adds the wrapper to the copied transformer options of the forward it controls. This replaces the hook and the sampler-level staging of Alternative C described in section 10.
- **Early preparation.** Hints and inpaint context are encoded in each control's `pre_run`, after native model loading and before the first step. A new sampler run is recognized by its latent-shape list. When the older loader is in use, models restored after VAE encoding leave the memory that was free before it.

Automated checks run real ComfyUI sampling on CPU with small random models. Twenty-four scenarios, including inpainting, were byte-identical to v1.2.2.

GPU comparisons used ComfyUI v0.50.0, PyTorch 2.12.1+cu130, an RTX 5070 Ti (16 GB), a 1360 × 2048 canvas, four references and two LoRAs, with one three-step run per case. v1.2.2 ran with `--disable-pinned-memory` and v1.3.0 with pinned memory. Seconds are the median of steps two and three.

| Active controls | Seconds per step, v1.2.2 | v1.3.0 | Peak working memory, v1.2.2 | v1.3.0 |
|---:|---:|---:|---:|---:|
| 1 | 20.7 | 15.9 | 5.3 GiB | 4.7 GiB |
| 2 | 21.8 | 17.0 | 6.4 GiB | 5.6 GiB |
| 4 | 24.4 | 19.4 | 8.6 GiB | 5.6 GiB |
| 2, inpainting | 21.9 | 17.1 | | |

Peak working memory is the highest PyTorch allocation during a step and excludes base-model weights held by ComfyUI's dynamic loader. Without LoRAs, two and four controls took 15.2 and 18.2 seconds in v1.2.2, and 15.8 and 17.9 seconds in v1.3.0, with byte-identical latents. With LoRAs, full images differed by a mean of about 0.8 of 255. A maintainer acceptance session then completed four eight-step images with two and four controls in ComfyUI Desktop.

Not covered: the dense BF16 checkpoint, diffusion on the RTX 3080 Ti, native multi-GPU cloning and other operating systems. A control image batch that does not match a larger diffusion batch still raises the established batch-mismatch error.

## Historical paper

[JLC Flux2 ControlNet Technical Paper preview](../JLC_Flux2_ControlNet_Technical_Paper_preview.pdf) records early concepts and should be read as a historical white-paper preview. Current code and documentation supersede incomplete or inaccurate early assumptions.

## Compatibility posture

FLUX.2 and ComfyUI internals can evolve. The inherited declared minimum and qualified/recommended environment are distinct, as described in [Installation](../getting-started/installation.md#comfyui-compatibility-and-qualified-environment). Qualification establishes behavior within the tested scope. Bug reports should include exact ComfyUI, Python, PyTorch, GPU, checkpoint, workflow, and diagnostic information.


---

[Documentation home](../README.md) · [Project README](../../README.md)
