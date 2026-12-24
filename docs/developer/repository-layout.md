# Repository Layout

## Front-page map

```text
JLC-Flux2-ControlNet/
├── assets/
│   ├── icons/
│   └── workflows/
│       ├── Reddit_Posts/
│       ├── Release_0.1.0/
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
├── tests/
├── web/
├── .gitignore
├── __init__.py
├── jlc-structure-mapper.ps1
├── jlc_flux2_controlnet_versions.py
├── make-milestone-archive.ps1
├── LICENSE
├── pyproject.toml
└── README.md
```

## `assets/`

Repository presentation and example workflows.

- `icons/` contains package artwork.
- `workflows/Release_0.1.0/` retains early regression examples.
- `workflows/Release_1.2.0/` contains the five approved workflows, required input images and generated results.
- `workflows/Reddit_Posts/` retains earlier community-post illustrations and workflow exports.

The retained assets preserve their original paths and filenames. Examples from [v1.0.0](https://github.com/Damkohler/JLC-Flux2-ControlNet/tree/v1.0.0/assets/workflows/Release_1.0.0), [v1.0.1](https://github.com/Damkohler/JLC-Flux2-ControlNet/tree/v1.0.1/assets/workflows/Release_1.0.1) and [v1.1.0](https://github.com/Damkohler/JLC-Flux2-ControlNet/tree/v1.1.0/assets/workflows/Release_1.1.0) remain available under their original release tags. See the [workflow catalog](../getting-started/workflows.md) for current examples. Historical assets may use legacy display names, optional setup wiring or machine-specific model/image selections.

## `docs/`

Progressive documentation.

- `getting-started/` answers installation and first-run questions.
- `guides/` explains user goals and feature interactions.
- `nodes/` records current UI contracts.
- `developer/` explains implementation and validation history.
- `legal/` contains third-party reference and licensing notes.
- the [technical paper PDF](../JLC_Flux2_ControlNet_Technical_Paper_preview.pdf) is historical and may contain superseded concepts.

Existing guide and node-reference filenames containing `experimental` remain in place for historical link compatibility. The current titles and lifecycle descriptions reflect the accepted architecture.

## `jlc_flux2_controlnet/`

Core runtime modules.

| File | Responsibility |
|---|---|
| `constants.py` | Shared channel, block, hook, and log constants. |
| `loader.py` | Deferred checkpoint inspection and model-patcher construction. |
| `model.py` | Compact FLUX.2 ControlNet side-model implementation. |
| `control.py` | Stable `ControlBase` lifecycle and ordinary 260-channel context. |
| `composition.py` | Flat non-recursive composed-control owner. |
| `hooks.py` | Conditioning-delivered native hooks and local diffusion-forward residual injection. |
| `sampler_preparation.py` | Stateless native sampler wrappers, eligibility, discovery and hint/context staging before native joint model loading. |
| `prepared_conditioning.py` | Invocation-owned independent CPU storage, request keys, reservation limits, copies and cleanup. |
| `hint_preparation.py` | Shared key construction, static hint preprocessing/encoding and cache-admission interface for runtime, automatic, advisory and explicit callers. |
| `conditioning_cache_prep_helpers.py` | Domain-specific shared explicit preparation and report helpers used by preparation nodes. |
| `hint_latent_cache.py` | Stable control-hint CPU cache. |
| `reference_latent_cache.py` | Stable reference-latent CPU cache. |
| `inpaint_control.py` | Specialized mask-aware ControlNet context. |
| `inpaint_context_cache.py` | Maintained packed mask-context and masked-source-latent cache, spatial/batch validation and numerical preparation. |

## `nodes/`

User-facing ComfyUI node classes.

| File | Nodes |
|---|---|
| `jlc_flux2_controlnet_loader_node.py` | Loader |
| `jlc_flux2_controlnet_apply_node.py` | Apply and Apply Advanced |
| `jlc_flux2_controlnet_orchestrator_node.py` | Orchestrator and Advanced |
| `jlc_flux2_reference_image_orchestrator_node.py` | Reference Image Orchestrator |
| `jlc_flux2_conditioning_cache_prep_node.py` | Maintained optional unified Conditioning Cache Prep, layout and readiness contract |
| `jlc_flux2_hint_latent_cache_prep_node.py` | ControlNet Latents Cache - Deprecated |
| `jlc_flux2_reference_latent_cache_prep_node.py` | Reference Latents Cache - Deprecated |
| `jlc_flux2_inpaint_context_cache_prep_node.py` | Inpaint Context Cache - Deprecated |
| `jlc_flux2_controlnet_inpaint_adapter_node.py` | Stable Inpaint Adapter and Inpaint Adapter Advanced |
| `jlc_conditional_save_image_node.py` | Maintained lazy conditional PNG utility with resolved save-boundary validation and explicit absolute local destinations |

`nodes/__init__.py` marks the node module namespace. The root initializer supplies the actual registered names and mappings. See [Installation](../getting-started/installation.md#verify-installation) for the 13 public identifiers and lifecycle statuses.

## `web/`

- `jlc_flux2_controlnet_icons.js` applies project icons.
- `jlc_flux2_dynamic_slots.js` hides and reveals slot widgets and pins.
- `jlc_flux2_conditioning_cache_prep.js` drives the unified explicit preparation layout and records its revisioned dynamic connection contract.
- `assets/icons/` contains the frontend icon.

The backend does not depend on frontend visibility for correctness.

## `tests/`

Source-side regression tests use the native ComfyUI utilities with isolated fixtures and compare selected accepted source baselines when configured. These are development verification material.

| File | Coverage |
|---|---|
| `test_hint_preparation.py` | Shared hint preparation, cache identity, admission and runtime behavior. |
| `test_sampling_geometry.py` | Advisory geometry, cache warming, Adapter VAE and fallback. |
| `test_sampler_preparation.py` | Native hook lifecycle, invocation ownership, capacity, identity and cleanup. |
| `test_sampler_batch_compatibility.py` | Native batching/regrouping and Inpaint compatibility against accepted earlier behavior. |
| `test_apply_sampler_qualification.py` | Both Apply variants, previous-control chains and supported native boundaries. |
| `test_preparation_node_lifecycle.py` | Deprecated specialist registration and execution, existing outputs and cache use. |
| `test_comfyui_alignment.py` | Single injection across distinct hook groups, checkpoint reads for active controls only and storage policy, through the real CPU sampler. Run with `COMFYUI_PATH=<checkout> pytest tests`. |
| `test_conditional_save_security.py` | Output-boundary paths, links, collisions, lazy/mode/schema behavior and PNG fidelity. |

The documented qualification context and limitations are in [Validation and Design History](validation-and-design-history.md).

## Root metadata

- `__init__.py` registers classes, display names, static frontend files, and package version.
- `jlc_flux2_controlnet_versions.py` is the central package version source.
- `pyproject.toml` provides Comfy Registry metadata.
- `LICENSE` applies the MIT license to repository source.
- `README.md` is the public landing page.

## Development utilities and release material

- `jlc-structure-mapper.ps1` generates a source-structure report for development.
- `make-milestone-archive.ps1` supports development milestone archives.
- `.gitignore` covers generated reports, bytecode caches, local backups, temporary outputs, model weights and logs.

The source tree tracks the regression tests and development utilities as well as the runtime, documentation and historical assets. Final Registry archive inventory is a release-stage packaging decision. Generated/local material, backups and model weights are excluded from ordinary source tracking.

### Files not intended for release

Keep generated bytecode, local backups and archives, temporary outputs and model weights outside the release package. Source-side tests and development utilities are evaluated separately during release preparation.


---

[Documentation home](../README.md) · [Project README](../../README.md)
