<a name="docsgetting-startedinstallationmd"></a>

# Installation

## Requirements

JLC Flux2 ControlNet requires:

- ComfyUI v0.48.2 or newer with native FLUX.2 support and the required model, quantization, hook and sampler APIs;
- Python 3.10 or newer;
- a compatible FLUX.2-dev diffusion model, text encoder, and VAE;
- a compatible compact FLUX.2-dev Fun ControlNet Union checkpoint;
- enough VRAM, system RAM, or model-offloading capacity for FLUX.2-dev and the compact side model.

The repository does not bundle model weights or image preprocessors.

The unified Loader introduced in Release 1.1.0 supports compatible dense BF16 and mixed FP8/BF16 FLUX.2 Fun ControlNet checkpoints through the same interface. No separate FP8 loader or precision selector is required. The validated target is the compact FLUX.2-dev Fun ControlNet Union architecture.

### ComfyUI compatibility and qualified environment

| Compatibility layer | Scope |
|---|---|
| Declared support floor | v1.2.0 declares `requires-comfyui = ">=0.48.2"` and Python `>=3.10`. The floor uses the demonstrated computational reference and focused source review of the final changes. |
| Source-level compatibility | Inspection of [ComfyUI v0.25.0](https://github.com/Comfy-Org/ComfyUI/commit/135abed8da169e33ab0b86550e05e3ae55d6df8c) found the relevant native FLUX.2 latent/model, ControlBase, hook, patcher, sampler lifecycle and mixed-precision APIs. This historical inspection established source-level evidence only. End-to-end qualification at v0.25.0 was not performed. |
| Demonstrated end-to-end qualification | Controlled real-checkpoint comparisons of advisory and automatic preparation, subsequent Apply and batch qualification, CPU and native interface validation used [ComfyUI v0.48.2, native commit d17e3b67206f516a278a7b4b22bd312cdb0ec2ca](https://github.com/Comfy-Org/ComfyUI/commit/d17e3b67206f516a278a7b4b22bd312cdb0ec2ca). Split-device experiments used a CLIP device-routing adjustment in the isolated qualification environment. |
| Subsequent installed-environment qualification | [ComfyUI v0.49.3, native commit a75193d3](https://github.com/Comfy-Org/ComfyUI/commit/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def) with frontend 1.61.21 supported subsequent installation, interface refinements and maintainer acceptance. |
| Recommended environment | v0.48.2 or newer. The final changes use backend APIs and frontend link, socket and widget facilities available at the v0.48.2 reference and its pinned frontend 1.61.13. The complete final interface was qualified subsequently at v0.49.3; a new end-to-end campaign at the support floor was not performed. |

The observed qualification stack included Windows, Python 3.13.12, PyTorch 2.12.1+cu130, comfy-aimdo 0.6.2 and ComfyUI frontend 1.61.16. The desktop qualification system had RTX 5070 Ti (16 GB) and RTX 3080 Ti (12 GB) GPUs and approximately 64 GiB system RAM. Full-size split-device comparisons used the first GPU for diffusion and the second for CLIP. Smaller trials and compact deterministic GPU fixtures used one GPU. These versions and hardware are qualification observations. The current release version declarations are given above. Actual resource requirements depend on the workload.

Automatic sampler-local preparation is capability- and invocation-dependent. The optional lifecycle wrappers are enabled when the requisite native wrapper and sampler APIs exist. Supported sampler, guider, latent geometry, source batches and competing wrappers determine eligibility on each invocation. Otherwise-supported inference can use advisory or established runtime preparation when the optional facility is unavailable. The required native FLUX.2, model patcher, diffusion hook and quantization APIs must still be present. See [automatic preparation eligibility](../guides/latent-caching.md#automatic-preparation-eligibility), [Performance and Memory](../guides/performance-and-memory.md) and [Validation and Design History](../developer/validation-and-design-history.md).

## Install through the Comfy Registry or Manager

After v1.2.0 has been published and is actually available in the Comfy Registry or Manager, search for **JLC Flux2 ControlNet**, confirm the desired version is available, then use the normal install or update action. Check the selected published version in your installation. Availability depends on the actual Registry listing and version state.

When the intended version is unavailable there, use the GitHub installation method below, checking which version is publicly released. Registry releases are versioned snapshots. A later change to GitHub `main` does not silently rewrite an already published Registry version.

Restart ComfyUI after installation or update.

## Install from GitHub

From the ComfyUI installation directory:

```bash
cd custom_nodes
git clone https://github.com/Damkohler/JLC-Flux2-ControlNet.git
```

The resulting path should be:

```text
ComfyUI/
└── custom_nodes/
    └── JLC-Flux2-ControlNet/
```

To update an existing Git clone later:

```bash
cd ComfyUI/custom_nodes/JLC-Flux2-ControlNet
git pull
```

Restart ComfyUI after updating.

## Manual installation

Download or copy the repository into:

```text
ComfyUI/custom_nodes/JLC-Flux2-ControlNet/
```

Do not place a second nested copy of the repository inside that folder. The root should contain `__init__.py`, `README.md`, `pyproject.toml`, `nodes/`, and `jlc_flux2_controlnet/`.

## Install model files

Place a compatible compact FLUX.2-dev Fun ControlNet checkpoint in:

```text
ComfyUI/models/controlnet/
```

### Model checkpoints

JLC Flux2 ControlNet supports the original dense BF16 FLUX.2 Fun ControlNet checkpoints and the JLC mixed FP8/BF16 Union-2602 derivative through the same Loader:

- **Original BF16 FLUX.2 Fun ControlNet Union:** [Alibaba-PAI / FLUX.2-dev-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union)
- **JLC mixed FP8/BF16 Union-2602:** [FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8](https://huggingface.co/Damkohler/FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8)

Model weights are not included in this repository. Download the desired checkpoint from its model repository and follow the applicable model license and usage terms.

The **JLC Flux2 ControlNet Loader** reads the same ControlNet model folder that ComfyUI exposes to other ControlNet loaders.

The unified Loader filters its dropdown to checkpoints whose safetensors structure matches the supported FLUX.2 Fun ControlNet architecture. Compatible dense and mixed-precision representations are detected automatically; users do not select a precision mode manually.

For supported mixed FP8/BF16 checkpoints, the runtime additionally validates the quantization metadata, FP8 weights, scale tensors, and ComfyUI-native quantized-module descriptors before publishing the loaded model.

FLUX.2 diffusion-model, text-encoder, and VAE files belong in the model folders expected by their corresponding ComfyUI loader nodes. Exact filenames can vary by distribution. Included workflows may contain development filenames and should be updated to match the files installed on the local system.

## Optional companion nodes

This package does not include pose, depth, edge, luminance, color, or other image preprocessors.

Included workflows may use:

- ComfyUI core nodes;
- ComfyUI ControlNet Auxiliary Preprocessors;
- KJNodes;
- Impact Pack or other workflow utilities;
- the optional companion [JLC ComfyUI Nodes](https://github.com/Damkohler/jlc-comfyui-nodes) package.

These companion packages are not required for the core JLC Flux2 ControlNet nodes. They are required only when a loaded example workflow contains nodes from them.

Equivalent local preprocessors or routing utilities may be substituted where appropriate.

## Verify installation

After restarting ComfyUI, verify the console import and the following registered names and identifiers for v1.2.0. Ten maintained nodes and three deprecated specialized preparation nodes are registered. The legacy specialists remain functional and accessible by identifier, even if the frontend hides them from ordinary search. A saved custom node title may retain an earlier name.

| Registered display name | Serialized identifier | Lifecycle |
|---|---|---|
| JLC Flux2 ControlNet Loader | `JLCFlux2ControlNetLoader` | Stable |
| JLC Flux2 ControlNet Apply | `JLCFlux2ControlNetApplyDiagnostic` | Stable |
| JLC Flux2 ControlNet Apply Advanced | `JLCFlux2ControlNetApplyAdvanced` | Stable |
| JLC Flux2 ControlNet Orchestrator | `JLCFlux2ControlNetOrchestrator` | Stable |
| JLC Flux2 ControlNet Orchestrator Advanced | `JLCFlux2ControlNetOrchestratorAdvanced` | Stable |
| JLC Flux2 Reference Image Orchestrator | `JLCFlux2ReferenceImageOrchestrator` | Stable |
| JLC Flux2 ControlNet Inpaint Adapter | `JLCFlux2ControlNetInpaintAdapter` | Stable |
| JLC Flux2 ControlNet Inpaint Adapter Advanced | `JLCFlux2ControlNetInpaintAdapterAdvanced` | Stable |
| JLC Flux2 Conditioning Cache Prep | `JLCFlux2ConditioningCachePrep` | Stable utility (optional explicit) |
| JLC Conditional Save Image | `JLCConditionalSaveImage` | Stable utility |
| JLC Flux2 ControlNet Latents Cache - Deprecated | `JLCFlux2HintLatentCachePrep` | Deprecated, functional |
| JLC Flux2 Reference Latents Cache - Deprecated | `JLCFlux2ReferenceLatentCachePrep` | Deprecated, functional |
| JLC Flux2 Inpaint Context Cache - Deprecated | `JLCFlux2InpaintContextCachePrep` | Deprecated, functional |

The registration has no experimental nodes. The display names above omit their leading typographic em-space. Underlying cache backends remain maintained. Existing functioning specialist-node workflows can retain their wiring.

Verify the unified-loader path by selecting a compatible original dense checkpoint or the JLC mixed FP8/BF16 Union-2602 checkpoint in **JLC Flux2 ControlNet Loader**. Both use the same downstream Apply and Orchestrator nodes. Test an ordinary single Apply workflow with normal FLUX.2 conditioning, VAE and native sampling. Eligible automatic preparation uses the usual workflow connections and requires no extra LATENT input or explicit setup branch. See the [Loader and Apply reference](../nodes/loader-and-apply.md).

## Common installation problems

### Nodes do not appear

Confirm that:

- the repository is not nested one folder too deep;
- ComfyUI was restarted after installation;
- the console shows the JLC Flux2 ControlNet package loading;
- there is no import traceback;
- the installed ComfyUI version has native FLUX.2 support and the required APIs for this package.

If import succeeds but a deprecated node is absent from ordinary search, check the saved node identifier and the frontend's handling of deprecated nodes. A missing optional preparation log alone does not indicate an installation failure.

### The checkpoint is absent from the Loader dropdown

Confirm that:

- the checkpoint is inside `ComfyUI/models/controlnet/`;
- the file is a compatible FLUX.2 Fun ControlNet checkpoint;
- the checkpoint safetensors header matches the supported compact FLUX.2 Fun ControlNet Union structure (260 input channels and contiguous control-block indices).

Then refresh or restart ComfyUI.

The dropdown is intentionally filtered to compatible checkpoint headers. If no matching files are found, the Loader displays `[No compatible FLUX.2 Fun ControlNet checkpoints found]`. Other ControlNet families and arbitrary FP8 files are outside the supported target.

### A mixed FP8/BF16 checkpoint is rejected

The Loader validates quantization metadata, tensor weights/scales and native quantized-module descriptors for the supported mixed-precision contract.

For the JLC mixed FP8/BF16 Union-2602 release, confirm that the checkpoint was downloaded intact from:

[FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8](https://huggingface.co/Damkohler/FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8)

The model page publishes the release checksum and validation information.

### An included workflow reports missing nodes

Install the companion package named in the missing-node dialog, or replace that node with an equivalent local tool.

The core package intentionally does not bundle third-party preprocessors or general workflow utilities.

### A workflow loads but points to missing images or models

Example workflows may retain development filenames as wiring examples.

Before running, replace:

- image paths;
- model selections;
- optional LoRAs;
- output folders;

with locally installed equivalents.

For workflows using mask-aware conditioning, confirm common canvas dimensions across the scheduler, Empty Flux2 Latent, source image and mask. If using optional explicit hint or inpaint preparation, connect the same sampler input latent and use the effective VAE. Inspect older Conditional Save Image workflows for machine-specific output paths. Explicit absolute local destinations remain supported, while relative destinations must resolve within ComfyUI's configured output root. See [Conditional Save Image](../nodes/conditional-save-image.md).

### Automatic preparation is unavailable or unexpectedly falls back

Check the actual native sampler, guider, sampling geometry and wrapper capabilities rather than only the host version. The [eligibility table](../guides/latent-caching.md#automatic-preparation-eligibility) explains supported and deferred cases, and [practical diagnostics](../guides/performance-and-memory.md#diagnostics) helps distinguish ordinary fallback, persistent-cache misses and actual inference errors.

---

[Documentation home](../README.md) · [Project README](../../README.md)