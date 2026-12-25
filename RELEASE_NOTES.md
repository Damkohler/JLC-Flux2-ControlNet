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
