# v1.2.2 - Output confinement and fixed cache defaults

ControlNet computation, node identifiers and default cache limits are unchanged from v1.2.1.

**Conditional Save Image now saves only inside the ComfyUI output directory.** Subfolders of any depth still work, as do absolute paths that resolve inside that directory. Other locations are refused, before the workflow runs where the folder is set on the node. Environment variables and `~` in `output_folder` are no longer expanded.

- Workflows that saved elsewhere: set `output_folder` to `output` or a subfolder.
- To keep saving to another drive or folder: start ComfyUI with `--output-directory <path>`, which relocates output for every node.

**Environment-variable settings are removed.** The package no longer reads any environment variables.

- `JLC_FLUX2_HINT_CACHE_*`, `JLC_FLUX2_INPAINT_CACHE_*` and `JLC_FLUX2_REFERENCE_CACHE_*`: each cache now starts at 32 entries and 256 MiB, the previous defaults. Use `override_cache_settings` on the Orchestrator, Inpaint Adapter or Reference Image Orchestrator nodes to change them.
- `JLC_FLUX2_DISABLE_SAMPLER_PREP`: removed. Automatic preparation still falls back to the runtime path when a workflow is ineligible.

# v1.2.1 - Packaging maintenance

This maintenance release reduces the Comfy Registry download by excluding example workflow assets. The approved workflows, input images and generated results remain available on GitHub. Earlier duplicate release examples remain accessible through their original release tags.

Package version metadata advances to 1.2.1. There are no functional changes to nodes, computational behavior, workflow compatibility, cache contracts or supported environments.
