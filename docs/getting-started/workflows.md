# Included Workflows

Release 1.2.0 provides five approved examples covering single and multiple ControlNets, reference images, mask-aware inpainting and optional explicit conditioning cache preparation. These examples remain available on GitHub for v1.2.1; Registry installations download them separately using the links below.

PNG workflow files contain embedded ComfyUI workflow data and can be dragged directly onto the canvas. JSON files are provided for standard loading and source control. The [project README](../../README.md#included-workflows) includes the full-resolution graphs, required input images and generated results for each example.

## Release 1.2.0 examples

| Example | Workflow PNG | Workflow JSON |
| --- | --- | --- |
| 01 — Basic ControlNet | [PNG](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.png) | [JSON](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Basic.json) |
| 02 — Multiple ControlNets | [PNG](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.png) | [JSON](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-2ctr.json) |
| 03 — Multiple ControlNets and Reference Images (flagship) | [PNG](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.png) | [JSON](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref.json) |
| 04 — Mask-Aware Inpainting | [PNG](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.png) | [JSON](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux.2-ControlNet-Inpainting-Basic_rel.json) |
| 05 — Explicit Conditioning Cache Preparation (advanced, optional) | [PNG](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.png) | [JSON](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.2.0/assets/workflows/Release_1.2.0/JLC-Flux2-ControlNet-2ctrl-4ref-Cache.json) |

Examples 01–04 use ordinary workflow connections. Eligible conditioning is prepared automatically before sampling. Example 05 demonstrates optional explicit preparation and Conditional Save Image.

The Loader supports compatible dense BF16 and mixed FP8/BF16 FLUX.2 ControlNet checkpoints through the same downstream interfaces. See [Example Dependencies](../../README.md#example-dependencies) for the model stack and companion packages used by the approved workflows.

## Earlier release workflows

The [v1.1.0 workflow catalog](https://github.com/Damkohler/JLC-Flux2-ControlNet/blob/v1.1.0/docs/getting-started/workflows.md) remains available for historical reference. Earlier assets remain available under the corresponding release tags.

## External dependencies

The example workflows may include nodes from packages outside this repository, such as:

- ComfyUI ControlNet Auxiliary Preprocessors;
- KJNodes;
- Impact Pack;
- rgthree-comfy;
- JLC ComfyUI Nodes.

Use ComfyUI's missing-node information to identify absent packages.

Equivalent local preprocessors or routing nodes may be substituted where appropriate. These companion packages are not required for the core JLC Flux2 ControlNet runtime unless a particular workflow contains nodes from them.

## Local files to replace

Before running an example:

1. Select locally installed FLUX.2 model, text encoder, VAE, and ControlNet files.
2. Replace reference and source images.
3. Replace optional LoRAs or remove their loaders.
4. Inspect output-folder fields; development paths may not exist on another system.
5. Confirm width and height are shared consistently by the scheduler, Empty Flux2 Latent, cache-preparation nodes, source image, and mask where applicable.
6. Confirm mask polarity before sampling when using the mask-aware inpaint path.

## Cache workflow sequence

For the optional detailed setup/inference example (Example 05):

1. Set the shared setup switch to the cache-preparation state.
2. Optionally clear caches before preparation.
3. Queue one setup run.
4. Read cache reports or diagnostics if enabled.
5. Set the switch to the inference state.
6. Queue the generation without restarting ComfyUI.

If a cached identity no longer matches the current inputs, the runtime path performs its normal cold preparation rather than intentionally reusing the stale entry.

---

[Documentation home](../README.md) · [Project README](../../README.md)