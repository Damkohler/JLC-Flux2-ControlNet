# v1.3.0 - Lower GPU memory use and faster sampling with LoRAs

Node inputs, outputs, identifiers, cache settings and default limits are unchanged from v1.2.2. Existing workflows need no changes.

**Several controls now need much less GPU memory.** Each branch's residuals are added to one running total and released, instead of being held until the base model runs. Peak working memory at 1360 × 2048 with four reference images and two LoRAs:

| Active controls | v1.2.2 | v1.3.0 |
|---:|---:|---:|
| 1 | 5.3 GiB | 4.7 GiB |
| 2 | 6.4 GiB | 5.6 GiB |
| 4 | 8.6 GiB | 5.6 GiB |

**ComfyUI's dynamic VRAM loading now stays active for the base model.** Earlier versions attached a conditioning hook to every control, which made ComfyUI switch FLUX.2 to its older loader. In the same tests on an RTX 5070 Ti (16 GB) with LoRAs, a step went from 21.8 to 17.0 seconds with two controls and from 24.4 to 19.4 seconds with four. Without LoRAs, speed was about the same. A conditioning hook from another node can still select the older loader.

**The repeated `Pin error.` messages did not appear in these tests.** v1.2.2 was timed with `--disable-pinned-memory`, which was the way to avoid them; v1.3.0 was timed without that flag.

**Known ComfyUI problem with more than one visible GPU.** With pinned memory enabled, ComfyUI v0.50.0 on Windows can stop with `CUDA error: out of memory` when two GPUs are visible, even without any ControlNet. Use one of these:

- `--cuda-device 0` (or the number of the GPU to use), which was the fastest setup tested;
- `--disable-pinned-memory`, if a workflow needs both GPUs.

**Images:** without LoRAs, tested outputs were identical to v1.2.2. With LoRAs, the same seed can give very small pixel differences, because ComfyUI applies LoRAs at a different point during loading.

Control images and inpaint context are still encoded before the first step, now with less code. Attribution throughout the package now also credits Claude Code (Anthropic).

# v1.2.2 - Single ControlNet injection, output confinement and fixed cache defaults

Node inputs, outputs, identifiers and default cache limits are unchanged from v1.2.1.

**Each control now runs and injects once per model call.** Previously, some graphs ran every branch once per ComfyUI hook group and multiplied its strength:

- an Apply chain fed by two different Loader outputs;
- separate standard Orchestrators on positive and negative conditioning;
- combined conditionings passed through the standard Orchestrator.

**Workflows wired this way will produce different, correctly weighted images.** Single-Loader Apply chains, and a single Orchestrator with one conditioning entry, are unchanged.

**Model loading follows current ComfyUI behavior.** The side checkpoint is no longer read when every control has zero strength, and the Loader now passes ComfyUI's fast-disk storage policy to the model patcher.

**Conditional Save Image now saves only inside the ComfyUI output directory.** Subfolders of any depth still work, as do absolute paths that resolve inside that directory. Other locations are refused, before the workflow runs where the folder is set on the node. Environment variables and `~` in `output_folder` are no longer expanded.

- Workflows that saved elsewhere: set `output_folder` to `output` or a subfolder.
- To keep saving to another drive or folder: start ComfyUI with `--output-directory <path>`, which relocates output for every node.

**Environment-variable settings are removed.** The package no longer reads any environment variables.

- `JLC_FLUX2_HINT_CACHE_*`, `JLC_FLUX2_INPAINT_CACHE_*` and `JLC_FLUX2_REFERENCE_CACHE_*`: each cache now starts at 32 entries and 256 MiB, the previous defaults. Use `override_cache_settings` on the Orchestrator, Inpaint Adapter or Reference Image Orchestrator nodes to change them.
- `JLC_FLUX2_DISABLE_SAMPLER_PREP`: removed. Automatic preparation still falls back to the runtime path when a workflow is ineligible.

# v1.2.1 - Packaging maintenance

This maintenance release reduces the Comfy Registry download by excluding example workflow assets. The approved workflows, input images and generated results remain available on GitHub. Earlier duplicate release examples remain accessible through their original release tags.

Package version metadata advances to 1.2.1. There are no functional changes to nodes, computational behavior, workflow compatibility, cache contracts or supported environments.
