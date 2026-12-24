# Unreleased - ComfyUI alignment

- Each control now runs and injects once per model call however many hook groups a sampler run contains. Previously, a chain fed by two different Loader outputs, separate Orchestrators on positive and negative conditioning, or combined conditionings from the standard Orchestrator ran every branch once per hook group and multiplied its strength. **Workflows wired this way will produce different, correctly weighted images.** Single-Loader Apply chains and single Orchestrators are unchanged.
- The side checkpoint is no longer read when every control has zero strength.
- The Loader now passes ComfyUI's fast-disk storage policy to the model patcher.

# v1.2.1 - Packaging maintenance

This maintenance release reduces the Comfy Registry download by excluding example workflow assets. The approved workflows, input images and generated results remain available on GitHub. Earlier duplicate release examples remain accessible through their original release tags.

Package version metadata advances to 1.2.1. There are no functional changes to nodes, computational behavior, workflow compatibility, cache contracts or supported environments.
