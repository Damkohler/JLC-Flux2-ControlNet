<p align="center">
  <img src="assets/icons/jlc-comfyui-nodes_Logo-0512.png" alt="JLC ComfyUI Nodes logo" width="180">
</p>

<h1 align="center">JLC Flux2 ControlNet for ComfyUI</h1>

<p align="center">
  ComfyUI-native FLUX.2 ControlNet with flat multi-ControlNet composition,<br>
  multi-reference conditioning, automatic conditioning preparation, and mask-aware inpainting.
</p>

<p align="center">
  <img alt="Release" src="https://img.shields.io/badge/release-v1.3.0-blue.svg">
  <img alt="ComfyUI custom nodes" src="https://img.shields.io/badge/ComfyUI-custom%20nodes-2f80ed.svg">
  <img alt="FLUX2 ControlNet" src="https://img.shields.io/badge/FLUX2-ControlNet-6f42c1.svg">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg">
  <img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue.svg">
</p>

---

## Overview

**JLC Flux2 ControlNet** integrates the compact FLUX.2-dev Fun ControlNet Union side model into ComfyUI while preserving ComfyUI's native FLUX.2 transformer, sampler, hooks, model loading, offloading, and cleanup paths. The same Loader and downstream interfaces support dense BF16 and compatible mixed FP8/BF16 checkpoints.

The project provides a conventional single-ControlNet Apply path and a **flat, non-recursive Orchestrator** for combining up to four independently configured ControlNet branches through one shared loaded side model, alongside multi-reference conditioning and mask-aware inpainting.

**Version 1.2.0 introduces automatic pre-sampling conditioning preparation and caching for eligible workflows.** Ordinary Apply, Orchestrator, reference-image and inpainting workflows use their usual connections and require no separate cache-preparation branch. Optional explicit preparation remains available for advanced workflow control.

**[v1.3.0](RELEASE_NOTES.md) lowers GPU memory use, most of all with several controls, and speeds up sampling with LoRAs by keeping ComfyUI's dynamic VRAM loading active.** Existing workflows need no changes. If ComfyUI can see more than one GPU, read [Pinned memory and multiple GPUs](docs/guides/performance-and-memory.md#pinned-memory-and-multiple-gpus).

**[v1.2.2](RELEASE_NOTES.md) fixes controls being applied more than once in some multi-Loader and multi-Orchestrator graphs, confines Conditional Save Image to the ComfyUI output directory and removes the environment-variable settings.** Affected graphs will produce different, correctly weighted images. Workflows that saved to another folder or drive need `output_folder` changed. See the release notes.

> **Extend FLUX.2 without replacing it.**

## Highlights

- **ComfyUI-native integration** with no global replacement of the FLUX.2 model or sampler
- **Unified BF16 and FP8 ControlNet loading** — the same Loader automatically supports the original dense FLUX.2 Fun ControlNet checkpoints and the JLC mixed FP8/BF16 Union-2602 checkpoint, with no precision selector or separate FP8 node family
- **Single-ControlNet Apply** and positive/negative Advanced Apply interfaces
- **One-to-four-branch ControlNet Orchestrator** with independent images, strengths, and timestep ranges
- **Flat non-recursive composition** with shared side-model weights
- **Up to ten reference images** with per-slot enable controls and native reference-method metadata
- **Automatic conditioning preparation** for eligible ControlNet hints and inpaint context before sampling, with upstream reference-image preparation and runtime fallback
- **Bounded process-local CPU caches** for ControlNet hints, reference images, and inpaint context
- **Optional unified Conditioning Cache Prep** for advanced workflows
- **Deprecated specialist cache-prep nodes retained** for existing workflows and backward compatibility
- **Dynamic slot interfaces** that expose only the configured ControlNet, reference-image, and cache-preparation sockets
- **Conditional Save Image** utility designed for branch-gated cache workflows, saving inside the ComfyUI output directory
- **Stable Inpaint Adapter and Advanced variant** for mask-aware FLUX.2-dev Fun ControlNet Union workflows

## Project Principles

- **Native ComfyUI first** — use ComfyUI's lifecycle instead of replacing it.
- **Local execution hooks** — no global FLUX.2 monkey-patching.
- **Explicit ownership** — configured branches share model weights without duplicating the side model.
- **Flat composition** — Orchestrator branches are evaluated independently rather than recursively chained.
- **Narrow claims** — supported behavior, qualification scope, and limitations are documented.

---

## Included Workflows

Five v1.2.0 examples demonstrate a progression from single-ControlNet pose guidance to combined spatial and reference-image conditioning, mask-aware editing, and optional explicit cache preparation. They remain available on GitHub. Registry installations of v1.2.2 download the examples separately using the links below.

Start with Example 01, then compare Examples 02–04. Each displayed ComfyUI workflow graph shows the node architecture and can be clicked to open its full-resolution PNG. The PNG contains embedded workflow data and can be dragged directly onto the canvas. JSON workflows and separate generated-result PNGs with embedded workflow data are available via the links beneath each graph.

Copy the linked input images into `ComfyUI/input/` using their original filenames, select your locally installed models, and follow the Markdown Note inside the workflow.

**Workflow color key:** Purple nodes belong to JLC FLUX.2 ControlNet. Brown nodes belong to [JLC ComfyUI Nodes](https://github.com/Damkohler/jlc-comfyui-nodes).

### Example 01 — Basic ControlNet

A starting point for pose-guided image generation. DWPose extracts pose from the base image, and a single JLC Flux2 ControlNet Apply node lets the prompt determine appearance and style.

<p align="center">
  <a href="https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.png?raw=true"><img src="https://raw.githubusercontent.com/Damkohler/JLC-Flux2-ControlNet/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.png" alt="Example 01 ComfyUI workflow node graph" width="100%"></a>
</p>

**Workflow:** [PNG workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.png) · [JSON workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.json) · [Generated result (embedded workflow)](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/results/jlc_Flux2_ControlNet_Workflow_00001.png)

**Required input images:** [Base_Image_1.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Base_Image_1.jpg)

### Example 02 — Multiple ControlNets

Combines DWPose and Depth Anything V2 conditioning derived from the same base image. A single Orchestrator combines the independently configured pose and depth branches through shared ControlNet weights.

<p align="center">
  <a href="https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.png?raw=true"><img src="https://raw.githubusercontent.com/Damkohler/JLC-Flux2-ControlNet/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.png" alt="Example 02 ComfyUI workflow node graph" width="100%"></a>
</p>

**Workflow:** [PNG workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.png) · [JSON workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.json) · [Generated result (embedded workflow)](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/results/jlc_Flux2_ControlNet_Workflow_00002.png)

**Required input images:** [Base_Image_1.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Base_Image_1.jpg)

### Example 03 — Multiple ControlNets and Reference Images

**Flagship demonstration.** DWPose and Depth Anything V2 guide spatial composition while four reference images guide the subject's appearance. The Reference Image Orchestrator feeds native FLUX.2 conditioning into the ControlNet Orchestrator, with automatic preparation and reusable conditioning latents. No character-specific LoRA or explicit cache-preparation node is required.

<p align="center">
  <a href="https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.png?raw=true"><img src="https://raw.githubusercontent.com/Damkohler/JLC-Flux2-ControlNet/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.png" alt="Example 03 flagship ComfyUI workflow node graph" width="100%"></a>
</p>

**Workflow:** [PNG workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.png) · [JSON workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.json) · [Generated result (embedded workflow)](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/results/jlc_Flux2_ControlNet_Workflow_00003.png)

**Required input images:** [Base_Image_1.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Base_Image_1.jpg) · [Ref_Image_1.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_1.jpg) · [Ref_Image_2.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_2.jpg) · [Ref_Image_3.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_3.jpg) · [Ref_Image_4.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_4.jpg)

### Example 04 — Mask-Aware Inpainting

Uses the Inpaint Adapter with DWPose guidance to edit the clothing and guitar of the musician depicted on a concert poster while preserving the surrounding scene as closely as possible. The supplied masked PNG contains the mask in its alpha channel.

<p align="center">
  <a href="https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.png?raw=true"><img src="https://raw.githubusercontent.com/Damkohler/JLC-Flux2-ControlNet/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.png" alt="Example 04 ComfyUI workflow node graph" width="100%"></a>
</p>

**Workflow:** [PNG workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.png) · [JSON workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.json) · [Generated result (embedded workflow)](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/results/jlc_Flux2_ControlNet_Workflow_00004.png)

**Required input images:** [Base_Image_3_Masked.png](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Base_Image_3_Masked.png) (retain PNG format to preserve its alpha mask).

## Advanced Workflow — Optional Explicit Conditioning Cache Preparation

### Example 05 — Explicit Conditioning Cache Preparation

This advanced example uses JLC Flux2 Conditioning Cache Prep and JLC Conditional Save Image with four reference images and two ControlNet slots (DWPose and DSINE normal-map guidance). It illustrates explicit preparation using matching conditioning images, VAE and sampling geometry. The cache readiness signal selects the inference branch and the default `save_when = TRUE` saves the generated result.

<p align="center">
  <a href="https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.png?raw=true"><img src="https://raw.githubusercontent.com/Damkohler/JLC-Flux2-ControlNet/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.png" alt="Example 05 ComfyUI workflow node graph" width="100%"></a>
</p>

**Workflow:** [PNG workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.png) · [JSON workflow](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.json) · [Generated result (embedded workflow)](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/results/jlc_Flux2_ControlNet_Workflow_00005.png)

**Required input images:** [Base_Image_2.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Base_Image_2.jpg) · [Ref_Image_1.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_1.jpg) · [Ref_Image_2.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_2.jpg) · [Ref_Image_3.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_3.jpg) · [Ref_Image_4.jpg](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/inputs/Ref_Image_4.jpg)

> [!IMPORTANT]
> Explicit cache preparation is optional. Ordinary qualifying v1.2.0 workflows automatically prepare conditioning before sampling using their usual connections. Example 03 demonstrates multi-ControlNet and reference-image conditioning without a separate cache-preparation branch.

## Example Dependencies

All five examples use the same compatible FLUX.2-dev model stack, including the [JLC mixed FP8/BF16 Union-2602 checkpoint](https://huggingface.co/Damkohler/FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8) and the Flux.2 Turbo acceleration LoRA. The embedded Markdown Notes list the exact model filenames and settings.

Install the following companion packages separately for the supplied workflows.

- [JLC ComfyUI Nodes](https://github.com/Damkohler/jlc-comfyui-nodes) — brown utility nodes
- ComfyUI ControlNet Auxiliary Preprocessors — DWPose, Depth Anything V2 and DSINE normal-map preprocessing
- ComfyUI Impact Pack — workflow utilities

The core JLC FLUX.2 ControlNet package does not include model weights or external node packages. See [Installation](docs/getting-started/installation.md) for dependencies and compatibility, and [earlier workflow examples](docs/getting-started/workflows.md) for historical releases.

---

## Installation

Clone the repository into ComfyUI's `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Damkohler/JLC-Flux2-ControlNet.git
```

Or copy the repository manually to:

```text
ComfyUI/custom_nodes/JLC-Flux2-ControlNet/
```

Place a compatible compact FLUX.2-dev Fun ControlNet Union checkpoint in:

```text
ComfyUI/models/controlnet/
```

### Model checkpoints

JLC Flux2 ControlNet supports the original dense BF16 FLUX.2 Fun ControlNet checkpoints and the JLC mixed FP8/BF16 Union-2602 derivative through the same Loader:

- **Original BF16 FLUX.2 Fun ControlNet Union:** [Alibaba-PAI / FLUX.2-dev-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union)
- **JLC mixed FP8/BF16 Union-2602:** [FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8](https://huggingface.co/Damkohler/FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8)

Model weights are not included in this repository. Download the desired checkpoint from its model repository and follow the applicable model license and usage terms.

The Loader automatically identifies compatible FLUX.2 Fun ControlNet checkpoints and handles supported dense and mixed-precision representations without requiring a separate node or precision setting.

Then restart ComfyUI.

---

### Requirements

- ComfyUI **v0.48.2 or newer** with native FLUX.2 support. Computational qualification used v0.48.2, followed by installed-environment qualification and interface refinement on v0.49.3. See [compatibility and qualified environment](docs/getting-started/installation.md#comfyui-compatibility-and-qualified-environment).
- Python 3.10 or newer
- A compatible FLUX.2-dev diffusion model, text encoder, and VAE
- A compatible compact `FLUX.2-dev-Fun-Controlnet-Union` checkpoint
- Sufficient system RAM, VRAM, or model-offloading capacity for FLUX.2-dev and the ControlNet side model

Model weights are not included in this repository. Obtain all model files from their original distribution sources and follow their respective licenses and terms.

---

## Quick Start

Begin with [Example 01](#example-01--basic-controlnet) to see a conventional Apply workflow, or follow these steps to build an Orchestrator workflow.

1. Load a FLUX.2-dev diffusion model, compatible text encoder, and FLUX.2 VAE.
2. Add **JLC Flux2 ControlNet Loader** and select the compact ControlNet checkpoint.
3. Prepare a control image with the appropriate external preprocessor.
4. Add **JLC Flux2 ControlNet Orchestrator** and connect the loader, conditioning, VAE, and control image to slot 1.
5. Set `slot_count` to the number of ControlNet branches in use. Slot 1 is required; slots 2–4 are optional.
6. Configure each active branch's strength and start/end percentages.
7. Connect the resulting conditioning to the FLUX.2 guider and sampler.

Use **JLC Flux2 ControlNet Apply** for a conventional single-ControlNet path. Use an **Advanced** variant when separate positive and negative conditioning inputs are required.

### Add reference images

Place **JLC Flux2 Reference Image Orchestrator** before the ControlNet Apply or Orchestrator node. It can attach one shared reference-latent sequence to positive conditioning, negative conditioning, or both, with up to ten independently enabled reference-image slots.

### Automatic preparation and optional explicit caching

For ordinary qualifying workflows, reference encoding occurs upstream and eligible ControlNet hints and inpaint context are prepared before native sampling. Unchanged entries may be reused from bounded, process-local CPU caches. The standard workflow connections are sufficient.

For advanced workflows requiring explicit preparation, **JLC Flux2 Conditioning Cache Prep** provides one optional setup node for:

- `0–10` reference images;
- `0–4` ControlNet hints;
- an optional inpaint image-and-mask pair.

Choose the required counts, enable or disable inpaint, and press **Apply Input Layout** to expose only the selected sockets.

The unified node is an additive convenience layer. It does not merge or replace the three cache engines. Reference images, ControlNet hints, and inpaint context continue to use their existing independent cache backends, key spaces, limits, and eviction policies.

When ControlNet hints or inpaint are active, connect `empty_flux2_latent` to the same **Empty Flux2 Latent** used by the sampler. Do not connect a sampler-output latent. The node derives ControlNet and inpaint geometry directly from this generation latent.

The `cache_ready_image` output becomes available only after every active requested entry is confirmed as either a cache hit or a successful insertion. For Example 05, connect the preparation image to `image_on_false`, the generated image to `image_on_true`, and use `cache_set` as the switch with `save_when = TRUE`.

Selected sockets that are physically wired but muted, bypassed, pruned, or resolved to `None` are treated as intentionally inactive and skipped. A selected socket that was never wired remains a configuration error. This allows the node to work with Group Controllers, switchboards, and Set/Get-based optional branches.

If every selected conditioning branch is inactive, the node completes successfully without clearing or modifying any cache. It returns a small CPU image labeled **No Images to Cache** so IMAGE-routed branch control remains valid.

The original specialist nodes are deprecated and remain available for existing workflows:

- **JLC Flux2 ControlNet Latents Cache - Deprecated**
- **JLC Flux2 Reference Latents Cache - Deprecated**
- **JLC Flux2 Inpaint Context Cache - Deprecated**

Caches are process-local and are cleared when the ComfyUI process ends or when explicitly reset. Automatic preparation retains a runtime fallback to matching persistent entries or inline preparation for the few cases that cannot be prepared before the first step.

---

## In/Out-Paint Adapter

JLC Flux2 ControlNet includes a maintained **Inpaint Adapter** for the FLUX.2-dev Fun ControlNet Union mask-aware path.

The adapter is placed after **JLC Flux2 ControlNet Apply** or **JLC Flux2 ControlNet Orchestrator** and preserves the validated clean/empty Flux2 sampler latent workflow.

Mask convention:

- **White** = editable or regenerate
- **Black** = preserve or retain

The adapter uses a hard binary mask thresholded at `0.5`. The source image and mask must already match the active sampling canvas exactly; mismatched dimensions are rejected with a clear error rather than resized silently.

The first active ControlNet branch carries the shared inpaint context. Additional ControlNet branches remain ordinary full-frame controls and are not spatially mask-gated. Dense controls such as luminance, depth, or color may therefore preserve or imprint source structure inside editable regions. OpenPose/DWPose is the recommended host control, with auxiliary controls kept at conservative strengths and short activation ranges.

> [!WARNING]
> Seed-variable mask-edge or contour artifacts may still occur, and dense or high-strength auxiliary branches can compete with prompt, reference-image, or inpaint guidance.

## Inpaint Context Cache

The maintained inpaint context cache stores the static packed four-channel hard keep-mask context and VAE-encoded masked-source Flux2 latent. Eligible v1.2.0 workflows prepare this context before sampling, with reuse of matching cached entries and runtime fallback.

Example 04 demonstrates automatic preparation. Advanced users can optionally request explicit inpaint context preparation through **JLC Flux2 Conditioning Cache Prep**, using the same generation latent and effective VAE as the sampler. The deprecated specialist Inpaint Context Cache still supports existing workflows.

See [Inpaint Context Preparation](docs/guides/inpaint-context-cache-experimental.md) for cache identity, geometry and supported behavior.

---

## Node Overview

| Node | Status | Purpose |
|---|---|---|
| **JLC Flux2 ControlNet Loader** | Stable | Loads compatible dense BF16 or mixed FP8/BF16 FLUX.2 Fun ControlNet checkpoints as the same reusable JLC ControlNet object. |
| **JLC Flux2 ControlNet Apply** | Stable | Attaches one configured ControlNet branch to one conditioning stream. |
| **JLC Flux2 ControlNet Apply Advanced** | Stable | Attaches one shared configuration to positive and negative conditioning. |
| **JLC Flux2 ControlNet Orchestrator** | Stable | Builds a flat one-to-four-branch composition for one conditioning stream. |
| **JLC Flux2 ControlNet Orchestrator Advanced** | Stable | Shares one flat composition across positive and negative conditioning. |
| **JLC Flux2 Reference Image Orchestrator** | Stable | Encodes and attaches up to ten reference images with optional CPU caching. |
| **JLC Flux2 Conditioning Cache Prep** | Stable utility (optional explicit) | Unified preparation surface for up to ten reference images, four ControlNet hints, and optional inpaint context using the existing independent cache backends. |
| **JLC Flux2 ControlNet Latents Cache - Deprecated** | Deprecated, functional | Prewarms reusable ControlNet hint latents for up to four active images. |
| **JLC Flux2 Reference Latents Cache - Deprecated** | Deprecated, functional | Prewarms reusable reference-image latents for up to ten active images. |
| **JLC Flux2 Inpaint Context Cache - Deprecated** | Deprecated, functional | Precomputes the packed hard keep-mask context and masked-source Flux2 latent. |
| **JLC Conditional Save Image** | Stable utility | Selects a lazy true/false image branch and conditionally saves its result. |
| **JLC Flux2 ControlNet Inpaint Adapter** | Stable | Adds one shared mask-aware in/out-paint context to the first active branch of an existing JLC control path. |
| **JLC Flux2 ControlNet Inpaint Adapter Advanced** | Stable | Applies the same shared mask-aware context to positive and negative streams. |

---

## Documentation

Documentation is organized from practical usage toward implementation detail. The source code and current ComfyUI node interfaces remain authoritative for exact behavior.

- [Documentation home](docs/README.md)

### Getting Started

- [Installation](docs/getting-started/installation.md)
- [Quick Start](docs/getting-started/quick-start.md)
- [Earlier Workflow Catalog](docs/getting-started/workflows.md)

### Feature Guides

- [Multi-ControlNet Composition](docs/guides/multi-controlnet-composition.md)
- [Reference Images](docs/guides/reference-images.md)
- [Automatic Conditioning Preparation and Caching](docs/guides/latent-caching.md)
- [Inpaint Context Cache](docs/guides/inpaint-context-cache-experimental.md)
- [In/Out-Painting](docs/guides/in-out-painting-experimental.md)
- [Performance and Memory](docs/guides/performance-and-memory.md)

### Node Reference

- [ControlNet Loader and Apply Nodes](docs/nodes/loader-and-apply.md)
- [ControlNet Orchestrators](docs/nodes/controlnet-orchestrators.md)
- [Reference Image Orchestrator](docs/nodes/reference-image-orchestrator.md)
- [Conditioning and Specialist Cache-Preparation Nodes](docs/nodes/cache-preparation.md)
- [Inpaint Context Cache](docs/nodes/inpaint-context-cache-experimental.md)
- [Conditional Save Image](docs/nodes/conditional-save-image.md)
- [In/Out-Paint Adapter](docs/nodes/in-out-paint-adapter-experimental.md)

### Architecture and Development

- [Architecture](docs/developer/architecture.md)
- [Repository Layout](docs/developer/repository-layout.md)
- [Validation and Design History](docs/developer/validation-and-design-history.md)

### Historical Material

- [Early technical concept paper](docs/JLC_Flux2_ControlNet_Technical_Paper_preview.pdf) — retained as a historical white-paper preview; some concepts are incomplete or superseded by the current implementation and documentation.

---

## Current Scope and Limitations

- The validated target is the compact FLUX.2-dev Fun ControlNet Union architecture.
- The stable Orchestrator supports a fixed maximum of four ControlNet branches.
- The Reference Image Orchestrator and cache-preparation utilities support up to ten reference images.
- The unified Conditioning Cache Prep supports up to four ControlNet hints and one optional inpaint pair.
- Control-image preprocessing is external to this repository.
- The caches retain bounded CPU tensors only and last for the current ComfyUI server process.
- The inpaint context cache requires an exact match for the source image, mask, VAE identity, and active sampling geometry; unmatched runs fall back to inline preparation.
- High-resolution workflows combining several ControlNets and reference images can be slow and memory intensive.
- Single-device execution is the validated target; the project does not claim a separate multi-GPU branch-cloning implementation.
- The hard binary Union-model mask contract can produce seed-variable edge or contour artifacts, especially when dense auxiliary controls compete with inpaint guidance.
- This is an independent project and is not an official Black Forest Labs or ComfyUI release.

---

## Repository Layout

```text
JLC-Flux2-ControlNet/
├── assets/
│   ├── icons/
│   └── workflows/
│       ├── Reddit_Posts/
│       └── Release_1.2.0/
│           ├── inputs/
│           └── results/
├── docs/
│   ├── developer/
│   ├── getting-started/
│   ├── guides/
│   ├── legal/
│   └── nodes/
├── jlc_flux2_controlnet/
├── nodes/
├── web/
├── __init__.py
├── jlc_flux2_controlnet_versions.py
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## Feedback and Issue Reports

Reproducible bug reports and testing feedback are welcome. Please include, when possible:

- ComfyUI version or commit
- Python and PyTorch versions
- Operating system and GPU
- ControlNet checkpoint filename
- Relevant workflow JSON
- Console diagnostics or traceback
- Whether reference images, any cache-preparation nodes, or the Inpaint Adapter were active

---

## Acknowledgments

This project builds on and was informed by ComfyUI's native FLUX.2 implementation and model lifecycle, Black Forest Labs' FLUX.2 model family, Alibaba VideoX-Fun's FLUX.2 ControlNet work, the public Flux2Fun experiment, and the authors and distributors of the compact FLUX.2 ControlNet checkpoint.

JLC Flux2 ControlNet implements its own ComfyUI-native integration and does not import those reference projects at runtime or bundle their model weights.

Developed by **J. L. Córdova**, with research and implementation assistance from **OpenAI ChatGPT** and **Anthropic Claude Code**.

See [Third-Party Reference Notes](docs/legal/third-party-notes.md) for upstream references, attribution, and licensing notes.

---

## License

The source code in this repository is released under the [MIT License](LICENSE).

Model weights are not included and remain subject to the licenses and terms of their original publishers.
