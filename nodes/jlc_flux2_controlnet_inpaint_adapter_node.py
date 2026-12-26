"""
JLC Flux2 ControlNet Inpaint Adapter
---------------------------------------------------------

- Project and Status
  - This node is part of **JLC Flux2 ControlNet**, developed by **J. L. Córdova**.

  - The core FLUX.2 mask-aware conditioning path has been validated with
    standalone Apply conditioning, flat non-recursive Orchestrator composition,
    OpenPose/DWPose guidance, native reference-image conditioning, strict
    image/mask canvas validation, and the shared inpaint-context CPU cache.

  - The node retains its own adapter revision while reporting the package
    version through ``JLC_FLUX2_CONTROLNET_VERSION``.

- Node Purpose
  - The adapter upgrades an existing JLC Flux2 ControlNet conditioning chain
    to the FLUX.2-dev Fun ControlNet Union mask-aware 260-channel contract.

  - It combines:
        • the existing structural ControlNet hint
        • one source/edit-canvas ``image``
        • one user-facing editable-region ``mask``
        • one VAE-encoded hard-masked source-image latent
        • one packed four-channel inverse keep-mask context

  - It does not replace or modify the sampler latent. The validated sampler
    workflow continues to use the clean/empty Flux2 latent path.

- Workflow Placement
  - Standalone Apply path:

        text / reference conditioning
        -> JLC Flux2 ControlNet Apply
        -> JLC Flux2 ControlNet Inpaint Adapter
        -> guider / sampler

  - Multi-ControlNet path:

        text / reference conditioning
        -> JLC Flux2 ControlNet Orchestrator
        -> JLC Flux2 ControlNet Inpaint Adapter
        -> guider / sampler

- Single and Composed Control Behavior
  - For a standalone Apply result, the upgraded control remains the
    sampler-visible object and retains its native Flux2 residual injector.

  - For a composed control, the adapter attaches one shared inpaint context
    only to the first active child. Other active children remain ordinary
    control-only branches, and the flat composition wrapper retains ownership
    of the single shared residual injector.

  - No recursive ``previous_controlnet`` chain is created.

- Mask and Image Contract
  - User-facing mask polarity is fixed:

        white / 1.0 = editable or regenerate
        black / 0.0 = preserve or retain

  - The mask is thresholded at ``>= 0.5`` and remains hard and binary.

  - Editable source-image pixels are replaced with pixel-space ``0.5`` before
    VAE encoding, which maps to neutral model-space zero under ComfyUI's VAE
    normalization.

  - The packed ControlNet mask lanes use the inverse hard keep-mask, resized
    with nearest-exact sampling and patchified into four 2x2 lanes.

  - IMAGE and MASK must already match each other and the active sampling canvas
    exactly. Silent spatial resizing is rejected with a clear error.

  - The ordinary ControlNet hint remains separate from the edit canvas and
    mask. Reference-image tokens remain supported and receive exact-zero
    260-channel ControlNet padding where required by the runtime sequence.

- Cache and Model-Management Behavior
  - Prepared inpaint context can be pre-warmed in the shared bounded CPU cache.
    Runtime uses the shared entry on a hit and falls back to inline preparation
    on a miss.

  - PyTorch inference tensors are treated as versionless without accessing an
    unavailable autograd version counter.

  - DynamicVRAM/model-loading state is restored after masked-source VAE
    encoding. Existing hint-latent and reference-latent caches are unchanged.

- Canonical Inputs
  - The visible source-image input is named ``image`` and appears above
    ``mask``. No compatibility alias is retained for the earlier
    ``edit_canvas_image`` name.

- Known Limitations
  - The release deliberately retains the hard-mask contract. Mask
    expansion and feathering were removed after testing produced visible
    mask-shaped gray artifacts.

  - Seed-variable boundary or contour artifacts may still occur.

  - Only the first active ControlNet child receives the mask-aware inpaint
    context. Additional dense controls such as depth, luminance, or color are
    not spatially mask-gated and may preserve or imprint source structure
    inside editable regions. Use conservative strengths and short ranges.

  - Continue validating mask geometry, modality balance, reference
    conditioning, batch execution, inpainting/outpainting layouts, and
    changing ComfyUI model-management behavior.

- Attribution and License
  - Concept and implementation by **J. L. Córdova**, with development
    assistance from **ChatGPT (OpenAI)** and **Claude Code (Anthropic)**.

  - Repository:
    https://github.com/Damkohler/JLC-Flux2-ControlNet

  - Designed to interoperate with ComfyUI:
    https://github.com/comfyanonymous/ComfyUI

  - Copyright (c) 2026 J. L. Córdova
  - Released under the **MIT License**.

- Current Behavior
  - Standard adapts one conditioning path; Advanced adapts positive and
    negative conditioning. Eligible static context prepares at sampler entry;
    exact runtime matching and inline fallback remain available. Persistent CPU
    retention is independent of automatic preparation. Default inherit uses the
    current server policy, initially 32 entries and 256 MiB. Explicit override and
    clear apply only on actual node execution; zero limits disable retention.
    The last successful override controls this cache domain.
  - SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from ..jlc_flux2_controlnet_versions import JLC_FLUX2_CONTROLNET_VERSION
from ..jlc_flux2_controlnet.control import JLCFlux2Control

from ..jlc_flux2_controlnet.hint_preparation import warm_control_hint
from ..jlc_flux2_controlnet.inpaint_context_cache import (
    INPAINT_CONTEXT_CACHE,
    make_inpaint_context_cache_key,
    prepare_inpaint_context_tensors,
    speculative_inpaint_batch,
)
from ..jlc_flux2_controlnet.composition import JLCFlux2ComposedControl
from ..jlc_flux2_controlnet.inpaint_control import JLCFlux2InpaintControl
from .cache_controls import apply_cache_controls, cache_control_inputs


ADAPTER_VERSION = "0.4.0"


MANIFEST = {
    "name": "JLC Flux2 ControlNet Inpaint Adapter",
    "version": ADAPTER_VERSION,
    "author": "J. L. Córdova",
    "description": (
        "Downstream FLUX.2 mask-aware ControlNet adapter for "
        "standalone JLC Flux2 ControlNet Apply workflows and validated "
        "non-recursive multi-ControlNet Orchestrator workflows. It attaches "
        "one hard binary editable-region mask, one source image, and one "
        "VAE-encoded neutral-filled masked-source latent to the first active "
        "ControlNet branch while preserving structural hints, native reference "
        "conditioning, strength/timestep policy, DynamicVRAM restoration, and "
        "the clean sampler-latent workflow."
        " Standard adapts one conditioning path; Advanced adapts positive and "
        "negative conditioning. Eligible static context prepares at sampler entry; "
        "exact runtime matching and inline fallback remain available. Persistent CPU "
        "retention is independent of automatic preparation. Default inherit uses the "
        "current server policy, initially 32 entries and 256 MiB. Explicit override and "
        "clear apply only on actual node execution; zero limits disable retention. "
        "The last successful override controls this cache domain."
    ),
    "capabilities": (
        "single_controlnet_apply",
        "multi_controlnet_orchestrator",
        "mask_aware_controlnet",
        "inpainting",
        "outpainting",
        "shared_inpaint_context",
        "non_recursive_composition",
        "native_flux2_hook_preservation",
        "reference_image_compatibility",
        "hard_binary_mask_contract",
        "inference_tensor_safe_context_cache",
        "shared_inpaint_context_cpu_cache",
        "strict_canvas_geometry_validation",
        "dynamic_vram_restore",
    ),
    "mask_contract": {
        "user_white": "editable_or_regenerate",
        "user_black": "preserve_or_keep",
        "threshold": 0.5,
        "masked_source_pixel_fill": 0.5,
        "packed_mask": "inverse_hard_keep_mask_2x2_patchified",
    },
    "workflow_position": (
        "JLC Flux2 ControlNet Apply or Orchestrator",
        "JLC Flux2 ControlNet In/Out-Paint Adapter",
        "Guider or Sampler",
    ),
    "canonical_inputs": ("image", "mask"),
    "known_limitations": (
        "hard_mask_boundary_artifacts_may_be_seed_variable",
        "dense_or_high_strength_controls_may_overpower_inpaint_or_reference_guidance",
        "mask_expansion_and_feathering_not_included_due_to_visible_artifacts",
        "image_and_mask_must_exactly_match_the_sampling_canvas",
        "additional_dense_controlnet_branches_are_not_mask_gated",
    ),
    "status": "stable",
    "release_track": f"JLC Flux2 ControlNet {JLC_FLUX2_CONTROLNET_VERSION}",
    "base_package_version": JLC_FLUX2_CONTROLNET_VERSION,
    "license": "MIT",
    "node_ids": (
        "JLCFlux2ControlNetInpaintAdapter",
        "JLCFlux2ControlNetInpaintAdapterAdvanced",
    ),
}


def _validate_image_mask_pair(image, mask, *, node_name: str) -> None:
    """Fail at node execution when IMAGE and MASK disagree with each other.

    Full target-canvas validation occurs in the inpaint context/cache layer,
    where the active sampling latent geometry is known.
    """

    if not hasattr(image, "shape") or len(image.shape) != 4 or image.shape[-1] < 3:
        raise ValueError(
            f"{node_name} expected IMAGE in BHWC layout, got {getattr(image, 'shape', None)}."
        )
    image_hw = (int(image.shape[1]), int(image.shape[2]))

    if not hasattr(mask, "shape"):
        raise ValueError(f"{node_name} expected a MASK tensor.")
    if len(mask.shape) == 2:
        mask_hw = (int(mask.shape[0]), int(mask.shape[1]))
    elif len(mask.shape) == 3:
        mask_hw = (int(mask.shape[-2]), int(mask.shape[-1]))
    elif len(mask.shape) == 4:
        if mask.shape[-1] == 1:
            mask_hw = (int(mask.shape[1]), int(mask.shape[2]))
        else:
            mask_hw = (int(mask.shape[-2]), int(mask.shape[-1]))
    else:
        raise ValueError(
            f"{node_name} received unsupported MASK shape {tuple(mask.shape)}."
        )

    if image_hw != mask_hw:
        raise ValueError(
            f"{node_name} requires IMAGE and MASK to have identical spatial "
            f"dimensions. Received image={image_hw[1]}x{image_hw[0]}, "
            f"mask={mask_hw[1]}x{mask_hw[0]}."
        )


def _finalize_detached_child(child, diagnostics):
    child.diagnostics_enabled = bool(diagnostics)
    child.set_previous_controlnet(None)
    return child


def _as_inpaint_child(control, *, vae, mask, image, diagnostics):
    if isinstance(control, JLCFlux2InpaintControl):
        child = control.copy()
    elif isinstance(control, JLCFlux2Control):
        child = JLCFlux2InpaintControl.from_control(control)
    else:
        raise TypeError(
            "JLC Flux2 ControlNet In/Out-Paint Adapter can only upgrade "
            f"JLCFlux2Control children, got {type(control)!r}."
        )

    # The adapter VAE is authoritative for the masked-source latent. The
    # configured control hint, strength and timestep range were retained by
    # JLCFlux2InpaintControl.from_control().
    child.vae = vae
    child.set_inpaint_conditioning(
        mask=mask,
        image=image,
    )
    return _finalize_detached_child(child, diagnostics)


def _as_plain_child(control, *, diagnostics):
    """Copy one ordinary composed branch without adding inpaint context."""
    if not isinstance(control, JLCFlux2Control):
        raise TypeError(
            "JLC Flux2 ControlNet In/Out-Paint Adapter expected a JLCFlux2Control "
            f"child, got {type(control)!r}."
        )
    return _finalize_detached_child(control.copy(), diagnostics)


def _inpaint_host_index(children) -> int:
    """Choose one deterministic active branch to carry the shared mask."""
    for index, child in enumerate(children):
        if float(getattr(child, "strength", 0.0)) != 0.0:
            return index
    return 0


def _upgrade_control_object(control, *, vae, mask, image, diagnostics):
    if isinstance(control, JLCFlux2ComposedControl):
        if not control.children:
            raise ValueError(
                "JLC Flux2 ControlNet In/Out-Paint Adapter received an empty "
                "composed control object."
            )

        host_index = _inpaint_host_index(control.children)
        children = tuple(
            _as_inpaint_child(
                child,
                vae=vae,
                mask=mask,
                image=image,
                diagnostics=diagnostics,
            )
            if index == host_index
            else _as_plain_child(child, diagnostics=diagnostics)
            for index, child in enumerate(control.children)
        )
        return JLCFlux2ComposedControl(
            children,
            diagnostics_enabled=bool(diagnostics),
            sampling_geometry=control.sampling_geometry,
        )

    if isinstance(control, (JLCFlux2Control, JLCFlux2InpaintControl)):
        return _as_inpaint_child(
            control,
            vae=vae,
            mask=mask,
            image=image,
            diagnostics=diagnostics,
        )

    raise TypeError(
        "JLC Flux2 ControlNet In/Out-Paint Adapter requires conditioning that "
        "already contains a JLC Flux2 ControlNet Apply or Orchestrator control. "
        f"Found unsupported control object: {type(control)!r}."
    )


def _upgrade_conditioning(
    conditioning,
    *,
    vae,
    mask,
    image,
    diagnostics,
    upgraded_by_identity,
    node_name,
):
    output = []
    for tensor, metadata in conditioning:
        metadata_copy = metadata.copy()
        control = metadata_copy.get("control")
        if control is None:
            raise ValueError(
                f"{node_name} must be placed after JLC Flux2 ControlNet Apply "
                "or Orchestrator. It cannot operate on clean text conditioning."
            )

        key = id(control)
        if key not in upgraded_by_identity:
            upgraded_by_identity[key] = _upgrade_control_object(
                control,
                vae=vae,
                mask=mask,
                image=image,
                diagnostics=diagnostics,
            )

        metadata_copy["control"] = upgraded_by_identity[key]
        metadata_copy["control_apply_to_uncond"] = False
        output.append([tensor, metadata_copy])
    return output


def _warm_upgraded_controls(controls):
    seen_hints: set[str] = set()
    seen_contexts: set[str] = set()
    for control in controls:
        if not isinstance(control, JLCFlux2ComposedControl) or control.sampling_geometry is None:
            continue
        host = control.children[_inpaint_host_index(control.children)]
        if host.strength == 0.0 or host.vae is None:
            continue
        warm_control_hint(host, control.sampling_geometry, seen_hints)
        _warm_inpaint_context(host, control.sampling_geometry, seen_contexts)


def _warm_inpaint_context(host, geometry, seen_contexts):
    if not INPAINT_CONTEXT_CACHE.is_enabled():
        return
    args = host._inpaint_preparation_args(*geometry)
    if speculative_inpaint_batch(**args) is None:
        return
    request = make_inpaint_context_cache_key(**args)
    if request.key in seen_contexts:
        return
    seen_contexts.add(request.key)
    if INPAINT_CONTEXT_CACHE.get(request, diagnostics=host.diagnostics_enabled) is None:
        mask_context, latent = prepare_inpaint_context_tensors(**args)
        INPAINT_CONTEXT_CACHE.put(
            request, mask_context, latent, diagnostics=host.diagnostics_enabled
        )


class JLCFlux2ControlNetInpaintAdapter:
    """Attach one mask-aware context to existing JLC control conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {"tooltip": "Conditioning conditioning stream to process."}),
                "vae": ("VAE", {"tooltip": "VAE used to encode the conditioning image latents."}),
                "image": ("IMAGE", {"tooltip": "Source image used to prepare the mask-aware inpaint context."}),
                "mask": ("MASK", {"tooltip": "Mask defining the inpaint region for context preparation."}),
                "diagnostics": ("BOOLEAN", {"default": True, "tooltip": "Log preparation, effective shared inpaint-context cache policy and adapter lifecycle diagnostics when this node executes (default on)."}),
            },
            "optional": cache_control_inputs("inpaint-context"),
        }

    RETURN_TYPES = ("CONDITIONING", "VAE")
    RETURN_NAMES = ("conditioning", "vae")
    OUTPUT_TOOLTIPS = (
        "Conditioning with the node's accepted FLUX.2 conditioning changes applied.",
        "VAE passed through for downstream conditioning preparation.",
    )
    FUNCTION = "apply_inpaint_context"
    CATEGORY = "JLC Flux2 ControlNet"
    SEARCH_ALIASES = [
        "inpainting",
        "outpainting",
        "mask adapter",
    ]
    DESCRIPTION = (
        "Adds hard-mask inpaint/outpaint context to one conditioning path and the first "
        "active ControlNet branch. Requires matching canvas geometry; eligible "
        "automatic preparation and inline fallback support an independent persistent"
        " context cache."
    )

    def apply_inpaint_context(
        self,
        conditioning,
        vae,
        image,
        mask,
        diagnostics,
        override_cache_settings=False,
        cache_enabled=True,
        cache_max_entries=32,
        cache_max_cpu_mb=256,
        clear_cache_before_run=False,
    ):
        _validate_image_mask_pair(
            image, mask, node_name="JLC Flux2 ControlNet In/Out-Paint Adapter"
        )
        upgraded_by_identity = {}
        output = _upgrade_conditioning(
            conditioning,
            vae=vae,
            mask=mask,
            image=image,
            diagnostics=diagnostics,
            upgraded_by_identity=upgraded_by_identity,
            node_name="JLC Flux2 ControlNet In/Out-Paint Adapter",
        )
        apply_cache_controls(
            INPAINT_CONTEXT_CACHE,
            "inpaint-context",
            override_cache_settings=override_cache_settings,
            cache_enabled=cache_enabled,
            cache_max_entries=cache_max_entries,
            cache_max_cpu_mb=cache_max_cpu_mb,
            clear_cache_before_run=clear_cache_before_run,
            diagnostics=diagnostics,
        )
        _warm_upgraded_controls(upgraded_by_identity.values())
        return (output, vae)


class JLCFlux2ControlNetInpaintAdapterAdvanced:
    """Attach one shared mask-aware context to positive and negative streams."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING", {"tooltip": "Positive conditioning stream to process."}),
                "negative": ("CONDITIONING", {"tooltip": "Negative conditioning stream to process."}),
                "vae": ("VAE", {"tooltip": "VAE used to encode the conditioning image latents."}),
                "image": ("IMAGE", {"tooltip": "Source image used to prepare the mask-aware inpaint context."}),
                "mask": ("MASK", {"tooltip": "Mask defining the inpaint region for context preparation."}),
                "diagnostics": ("BOOLEAN", {"default": True, "tooltip": "Log preparation, effective shared inpaint-context cache policy and adapter lifecycle diagnostics when this node executes (default on)."}),
            },
            "optional": cache_control_inputs("inpaint-context"),
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "VAE")
    RETURN_NAMES = ("positive", "negative", "vae")
    OUTPUT_TOOLTIPS = (
        "Conditioning with the node's accepted FLUX.2 conditioning changes applied.",
        "Conditioning with the node's accepted FLUX.2 conditioning changes applied.",
        "VAE passed through for downstream conditioning preparation.",
    )
    FUNCTION = "apply_inpaint_context"
    CATEGORY = "JLC Flux2 ControlNet"
    SEARCH_ALIASES = [
        "inpaint advanced",
        "outpaint advanced",
        "inpaint CFG",
    ]
    DESCRIPTION = (
        "Adds shared hard-mask inpaint/outpaint context to positive and negative "
        "conditioning and the first active ControlNet branch. Requires matching canvas "
        "geometry; supports eligible preparation, inline fallback and independent "
        "persistent cache controls."
    )

    def apply_inpaint_context(
        self,
        positive,
        negative,
        vae,
        image,
        mask,
        diagnostics,
        override_cache_settings=False,
        cache_enabled=True,
        cache_max_entries=32,
        cache_max_cpu_mb=256,
        clear_cache_before_run=False,
    ):
        _validate_image_mask_pair(
            image, mask, node_name="JLC Flux2 ControlNet In/Out-Paint Adapter Advanced"
        )
        upgraded_by_identity = {}
        positive_out = _upgrade_conditioning(
            positive,
            vae=vae,
            mask=mask,
            image=image,
            diagnostics=diagnostics,
            upgraded_by_identity=upgraded_by_identity,
            node_name="JLC Flux2 ControlNet In/Out-Paint Adapter Advanced",
        )
        negative_out = _upgrade_conditioning(
            negative,
            vae=vae,
            mask=mask,
            image=image,
            diagnostics=diagnostics,
            upgraded_by_identity=upgraded_by_identity,
            node_name="JLC Flux2 ControlNet In/Out-Paint Adapter Advanced",
        )
        apply_cache_controls(
            INPAINT_CONTEXT_CACHE,
            "inpaint-context",
            override_cache_settings=override_cache_settings,
            cache_enabled=cache_enabled,
            cache_max_entries=cache_max_entries,
            cache_max_cpu_mb=cache_max_cpu_mb,
            clear_cache_before_run=clear_cache_before_run,
            diagnostics=diagnostics,
        )
        _warm_upgraded_controls(upgraded_by_identity.values())
        return (positive_out, negative_out, vae)
