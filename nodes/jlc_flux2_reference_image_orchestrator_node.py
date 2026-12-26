"""
JLC Flux2 Reference Image Orchestrator
--------------------------------------

- JLC Flux2 ControlNet
  - This node is part of the **JLC Flux2 ControlNet** package developed
    by **J. L. Córdova**.

  - Repository
    https://github.com/Damkohler/JLC-Flux2-ControlNet

- Node Purpose
  - The **JLC Flux2 Reference Image Orchestrator** applies one to ten
    independently prepared reference images through ComfyUI's native FLUX.2
    `reference_latents` conditioning mechanism.

  - The node:
        • accepts up to ten dynamically exposed reference-image slots
        • provides one explicit enabled/disabled toggle per visible slot
        • assumes all resizing, cropping, and image preparation occur upstream
        • VAE-encodes each enabled and connected image independently
        • appends reference latents in original slot order
        • can attach references to positive conditioning, negative conditioning,
          or both
        • optionally sets the native FLUX.2 reference-latent method
        • reports concrete cache and slot diagnostics

- Native Conditioning Contract
  - Each enabled reference is appended with the same conditioning operation used
    by ComfyUI's stock ReferenceLatent node:

        conditioning_set_values(
            conditioning,
            {"reference_latents": [latent]},
            append=True,
        )

  - The implementation performs no reference-strength scaling, VAE-latent
    multiplication, averaging, pooling, attention weighting, token fusion, or
    ControlNet-style residual composition.

  - `enabled_N = False` is an exact slot omission. The image is not validated,
    hashed, retrieved from cache, VAE-encoded, or appended to conditioning.

  - `slot_count` is authoritative. Slots above it are ignored even when an older
    workflow contains stale hidden values or connections. Empty slots within the
    visible range are skipped without promoting later references forward.

  - When no enabled reference image is connected, the input conditioning objects
    are returned unchanged and no reference method is attached.

- Reference-Latent Cache
  - The only non-native conditioning enhancement is the bounded JLC
    reference-latent CPU cache.

  - On a cold cache request, the node:
        • keys the final upstream-prepared BHWC RGB image and VAE identity
        • VAE-encodes the image
        • stores a detached CPU latent when cache capacity permits

  - On a warm request, the node clones the cached CPU latent and avoids repeated
    VAE encoding. Conditioning outputs retain detached CPU latents so ComfyUI's
    node-output cache does not unnecessarily retain VAE GPU tensors.

  - This contract aligns with **JLC Flux2 Reference Latent Cache Prep** whenever
    both nodes receive the same final upstream-prepared image tensors and VAE.
    Cache identity is method-agnostic because native reference-method selection
    is applied later as conditioning metadata and does not alter VAE encoding.

- Workflow Role
  - Use this node as the stable native multi-reference path for FLUX.2.

  - Future weighted, fused, pooled, gated, or otherwise non-native reference
    methods are intentionally outside this version's implementation and should
    be introduced only as separately named, explicitly experimental modes after
    architectural validation.

- Attribution & License
  - Concept and implementation by **J. L. Córdova**
    with development assistance from **ChatGPT (OpenAI)** and **Claude Code (Anthropic)**.

  - Built for interoperability with:
    https://github.com/comfyanonymous/ComfyUI

  - Copyright (c) 2026 J. L. Córdova

  - Released under the **MIT License**.

- Current Behavior
  - Reference encoding occurs upstream of sampling. The unified utility is
    optional explicit preparation; the historical Reference Latents Cache node
    is deprecated. Persistent CPU retention is independent of automatic
    preparation. Default inherit uses the current server policy, initially
    32 entries and 256 MiB. Explicit override and clear apply only on actual node
    execution; zero limits disable retention. The last successful override
    controls this cache domain.
  - SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

import torch

import node_helpers

from ..jlc_flux2_controlnet_versions import JLC_FLUX2_CONTROLNET_VERSION

from .cache_controls import apply_cache_controls, cache_control_inputs

try:
    from ..jlc_flux2_controlnet.constants import PROJECT_LOG_PREFIX
except Exception:  # pragma: no cover - permits standalone syntax inspection.
    PROJECT_LOG_PREFIX = "[JLC Flux2]"

try:
    from ..jlc_flux2_controlnet.reference_latent_cache import (
        REFERENCE_LATENT_CACHE,
        make_reference_latent_cache_key,
        reference_latent_cache_info,
    )
except Exception:  # pragma: no cover - permits helper-local inspection.
    from reference_latent_cache import (  # type: ignore
        REFERENCE_LATENT_CACHE,
        make_reference_latent_cache_key,
        reference_latent_cache_info,
    )


REFERENCE_IMAGE_ORCHESTRATOR_VERSION = "1.0.1"

MANIFEST = {
    "name": "JLC Flux2 Reference Image Orchestrator",
    "version": REFERENCE_IMAGE_ORCHESTRATOR_VERSION,
    "author": "J. L. Córdova",
    "description": (
        "Stable native FLUX.2 multi-reference orchestrator with up to ten "
        "dynamic reference-image slots, exact per-slot enable/disable behavior, "
        "native slot-ordered reference_latents appending, positive/negative "
        "routing, optional native reference-method selection, and a bounded "
        "method-agnostic CPU reference-latent cache that avoids repeated VAE "
        "encoding across native reference-method changes. No reference "
        "weighting, latent scaling, fusion, pooling, or non-native "
        "composition is performed."
        " Reference encoding occurs upstream of sampling. The unified utility is "
        "optional explicit preparation; the historical Reference Latents Cache node "
        "is deprecated. Persistent CPU retention is independent of automatic "
        "preparation. Default inherit uses the current server policy, initially "
        "32 entries and 256 MiB. Explicit override and clear apply only on actual node "
        "execution; zero limits disable retention. The last successful override "
        "controls this cache domain."
    ),
    "base_package_version": JLC_FLUX2_CONTROLNET_VERSION,
    "status": "stable",
    "license": "MIT",
    "node_ids": (
        "JLCFlux2ReferenceImageOrchestrator",
    ),
}


MAX_REFERENCE_SLOTS = 10
APPLY_TO_MODES = ["positive_and_negative", "positive_only", "negative_only"]
REFERENCE_METHODS = [
    "do_not_set",
    "offset",
    "index",
    "uxo/uno",
    "index_timestep_zero",
]
_REFERENCE_CACHE_RESIZE_MODE = "none"
_REFERENCE_CACHE_UPSCALE_METHOD = "external"
_REFERENCE_CACHE_CROP_MODE = "external"
_REFERENCE_PREP_CONTRACT = "upstream_prepared_image"
_NATIVE_CONDITIONING_CONTRACT = "stock_reference_latents_append"


def _empty_preview_image() -> torch.Tensor:
    return torch.zeros((1, 1, 1, 3), dtype=torch.float32)


def _safe_reference_image(image: torch.Tensor) -> torch.Tensor:
    """Return the final upstream-prepared BHWC RGB tensor for ``vae.encode``."""

    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Expected IMAGE tensor, got {type(image)!r}.")
    if image.ndim != 4:
        raise ValueError(
            f"Expected IMAGE tensor in BHWC format, got shape {tuple(image.shape)}."
        )
    if image.shape[-1] < 3:
        raise ValueError(
            "Expected IMAGE tensor with at least 3 channels, "
            f"got shape {tuple(image.shape)}."
        )
    return image[:, :, :, :3].contiguous()


def _normalize_reference_method(reference_latents_method: str) -> Optional[str]:
    """Translate the user-facing dropdown label to ComfyUI's native value."""

    if reference_latents_method == "do_not_set":
        return None
    if any(alias in reference_latents_method for alias in ("uxo", "uso", "uno")):
        return "uxo"
    return str(reference_latents_method)


def _conditioning_set_reference_method(
    conditioning: Any,
    reference_latents_method: str,
) -> Any:
    normalized = _normalize_reference_method(reference_latents_method)
    if normalized is None:
        return conditioning
    return node_helpers.conditioning_set_values(
        conditioning,
        {"reference_latents_method": normalized},
    )


def _append_reference_latent(conditioning: Any, latent: torch.Tensor) -> Any:
    """Mirror ComfyUI's stock ReferenceLatent append operation exactly."""

    return node_helpers.conditioning_set_values(
        conditioning,
        {"reference_latents": [latent]},
        append=True,
    )


def _cpu_reference_latent_for_conditioning(latent: torch.Tensor) -> torch.Tensor:
    """Return a detached CPU-owned latent safe for conditioning and caching."""

    cpu_latent = latent.detach().to(device="cpu").contiguous()
    if latent.device.type == "cpu":
        cpu_latent = cpu_latent.clone()
    cpu_latent.requires_grad_(False)
    return cpu_latent


def _enabled_value(kwargs: dict[str, Any], index: int) -> bool:
    return bool(kwargs.get(f"enabled_{index}", True))


def _image_value(kwargs: dict[str, Any], index: int) -> Optional[torch.Tensor]:
    return kwargs.get(f"reference_image_{index}")

def _reference_image_outputs(kwargs: dict[str, Any], slot_count: int) -> tuple[Optional[torch.Tensor], ...]:
    count = max(1, min(MAX_REFERENCE_SLOTS, int(slot_count)))
    outputs: list[Optional[torch.Tensor]] = []
    for index in range(1, MAX_REFERENCE_SLOTS + 1):
        image = _image_value(kwargs, index)
        if index <= count and _enabled_value(kwargs, index) and image is not None:
            outputs.append(image)
        else:
            outputs.append(None)
    return tuple(outputs)


class JLCFlux2ReferenceImageOrchestrator:
    """Native FLUX.2 multi-reference conditioning with CPU latent caching."""

    @classmethod
    def INPUT_TYPES(cls):
        required: dict[str, Any] = {
            "positive": ("CONDITIONING", {"tooltip": "Positive conditioning stream to process."}),
            "negative": ("CONDITIONING", {"tooltip": "Negative conditioning stream to process."}),
            "vae": ("VAE", {"tooltip": "VAE used to encode the conditioning image latents."}),
            "apply_to": (
                APPLY_TO_MODES,
                {
                    "default": "positive_and_negative",
                    "tooltip": (
                        "Attach the same native reference-latent sequence to "
                        "positive conditioning, negative conditioning, or both."
                    ),
                },
            ),
            "reference_latents_method": (
                REFERENCE_METHODS,
                {
                    "default": "do_not_set",
                    "tooltip": (
                        "Optional equivalent of ComfyUI's native Edit Model "
                        "Reference Method node."
                    ),
                },
            ),
            "slot_count": (
                "INT",
                {
                    "default": 2,
                    "min": 1,
                    "max": MAX_REFERENCE_SLOTS,
                    "step": 1,
                    "tooltip": (
                        "Number of visible reference-image slots. The backend "
                        "ignores every slot above this count."
                    ),
                },
            ),
        }

        for index in range(1, MAX_REFERENCE_SLOTS + 1):
            required[f"enabled_{index}"] = (
                "BOOLEAN",
                {
                    "default": True,
                    "tooltip": (
                        "When disabled, this slot is omitted before image "
                        "validation, cache lookup, VAE encoding, or conditioning."
                    ),
                },
            )

        controls = cache_control_inputs("reference-latent")
        override = controls.pop("override_cache_settings")
        required.update(controls)
        required["diagnostics"] = (
            "BOOLEAN", {"default": True, "tooltip": "Log reference preparation and effective shared reference-cache policy."}
        )

        optional: dict[str, Any] = {"override_cache_settings": override}
        for index in range(1, MAX_REFERENCE_SLOTS + 1):
            optional[f"reference_image_{index}"] = ("IMAGE", {"tooltip": "Reference image for this slot, encoded with the supplied VAE when active."})

        return {"required": required, "optional": optional}

    RETURN_TYPES = (
        "CONDITIONING",
        "CONDITIONING",
        "VAE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "STRING",
    )
    RETURN_NAMES = (
        "positive",
        "negative",
        "vae",
        "reference_image_1",
        "reference_image_2",
        "reference_image_3",
        "reference_image_4",
        "reference_image_5",
        "reference_image_6",
        "reference_image_7",
        "reference_image_8",
        "reference_image_9",
        "reference_image_10",
        "diagnostics_json",
    )
    OUTPUT_TOOLTIPS = (
        "Conditioning with the node's accepted FLUX.2 conditioning changes applied.",
        "Conditioning with the node's accepted FLUX.2 conditioning changes applied.",
        "VAE passed through for downstream conditioning preparation.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "Active reference image passed through for downstream use.",
        "JSON report of reference preparation, omitted slots and cache activity.",
    )
    FUNCTION = "apply"
    CATEGORY = "JLC Flux2 ControlNet"
    SEARCH_ALIASES = [
        "multiple reference images",
        "multi-reference",
        "reference conditioning",
        "ref images",
    ]
    DESCRIPTION = (
        "Appends up to ten independently enabled reference-image latents in slot order "
        "to native FLUX.2 conditioning. Encodes upstream-prepared images automatically, "
        "with optional independent persistent CPU cache controls and native method "
        "selection."
    )

    def _encode_one_reference(
        self,
        *,
        image: torch.Tensor,
        vae: Any,
        slot_index: int,
        cache_active: bool,
        diagnostics: bool,
        stats: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        final_image = _safe_reference_image(image)
        target_height = int(final_image.shape[1])
        target_width = int(final_image.shape[2])

        request = None
        cached = None
        if cache_active:
            request = make_reference_latent_cache_key(
                image=final_image,
                vae=vae,
                resize_mode=_REFERENCE_CACHE_RESIZE_MODE,
                upscale_method=_REFERENCE_CACHE_UPSCALE_METHOD,
                target_width=target_width,
                target_height=target_height,
                target_megapixels=None,
                crop_mode=_REFERENCE_CACHE_CROP_MODE,
            )
            cached = REFERENCE_LATENT_CACHE.get(
                request,
                diagnostics=diagnostics,
            )

        if cached is not None:
            stats["cache_hits"] += 1
            source = "cache_hit"
            latent_for_conditioning = cached.clone()
        else:
            if cache_active:
                stats["cache_misses"] += 1
                source = "vae_encode_cache_miss"
            else:
                stats["uncached_vae_encodes"] += 1
                source = "vae_encode_cache_inactive"

            if diagnostics:
                logging.info(
                    "%s Reference slot %d VAE encode: image_shape=%s, key=%s.",
                    PROJECT_LOG_PREFIX,
                    slot_index,
                    tuple(final_image.shape),
                    None if request is None else request.short_key,
                )

            encoded = vae.encode(final_image)

            if cache_active and request is not None:
                inserted = REFERENCE_LATENT_CACHE.put(
                    request,
                    encoded,
                    diagnostics=diagnostics,
                )
                if inserted:
                    stats["cache_inserts"] += 1
                else:
                    stats["cache_insert_skips"] += 1

            latent_for_conditioning = _cpu_reference_latent_for_conditioning(encoded)

        slot_info = {
            "slot": slot_index,
            "enabled": True,
            "source": source,
            "cache_key": None if request is None else request.short_key,
            "image_shape": list(final_image.shape),
            "latent_shape": list(latent_for_conditioning.shape),
            "latent_dtype": str(latent_for_conditioning.dtype),
            "latent_device": str(latent_for_conditioning.device),
            "reference_preprocess_contract": _REFERENCE_PREP_CONTRACT,
            "resize_mode": _REFERENCE_CACHE_RESIZE_MODE,
            "upscale_method": _REFERENCE_CACHE_UPSCALE_METHOD,
            "target_width": target_width,
            "target_height": target_height,
            "target_megapixels": None,
            "crop_mode": _REFERENCE_CACHE_CROP_MODE,
        }
        return latent_for_conditioning, final_image, slot_info

    def apply(
        self,
        positive,
        negative,
        vae,
        apply_to,
        reference_latents_method,
        slot_count=2,
        cache_enabled=True,
        cache_max_entries=32,
        cache_max_cpu_mb=256,
        clear_cache_before_run=False,
        diagnostics=True,
        override_cache_settings=True,
        **kwargs,
    ):
        if vae is None:
            raise ValueError(
                "JLC Flux2 Reference Image Orchestrator requires a VAE."
            )

        slot_count = max(1, min(MAX_REFERENCE_SLOTS, int(slot_count)))
        apply_cache_controls(
            REFERENCE_LATENT_CACHE,
            "reference-latent",
            override_cache_settings=override_cache_settings,
            cache_enabled=cache_enabled,
            cache_max_entries=cache_max_entries,
            cache_max_cpu_mb=cache_max_cpu_mb,
            clear_cache_before_run=clear_cache_before_run,
            diagnostics=diagnostics,
        )
        cache_active = REFERENCE_LATENT_CACHE.is_enabled()

        stats: dict[str, Any] = {
            "node_version": REFERENCE_IMAGE_ORCHESTRATOR_VERSION,
            "base_package_version": JLC_FLUX2_CONTROLNET_VERSION,
            "conditioning_contract": _NATIVE_CONDITIONING_CONTRACT,
            "native_reference_latents": True,
            "reference_weighting": False,
            "reference_fusion": False,
            "apply_to": apply_to,
            "reference_latents_method": reference_latents_method,
            "reference_latents_method_normalized": _normalize_reference_method(
                reference_latents_method
            ),
            "reference_preprocess_contract": _REFERENCE_PREP_CONTRACT,
            "slot_count": slot_count,
            "cache_enabled_requested": bool(cache_enabled) if override_cache_settings else None,
            "override_cache_settings": bool(override_cache_settings),
            "cache_active": cache_active,
            "cache_key_method_agnostic": True,
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_inserts": 0,
            "cache_insert_skips": 0,
            "uncached_vae_encodes": 0,
            "skipped_disabled_slots": 0,
            "skipped_empty_slots": 0,
            "ignored_slots_above_slot_count": MAX_REFERENCE_SLOTS - slot_count,
            "slots": [],
        }

        active_latents: list[torch.Tensor] = []
        first_reference_image: Optional[torch.Tensor] = None

        for slot_index in range(1, slot_count + 1):
            enabled = _enabled_value(kwargs, slot_index)
            image = _image_value(kwargs, slot_index)

            if not enabled:
                stats["skipped_disabled_slots"] += 1
                stats["slots"].append(
                    {
                        "slot": slot_index,
                        "enabled": False,
                        "source": "disabled_exact_omission",
                    }
                )
                continue

            if image is None:
                stats["skipped_empty_slots"] += 1
                stats["slots"].append(
                    {
                        "slot": slot_index,
                        "enabled": True,
                        "source": "empty_slot",
                    }
                )
                continue

            latent, final_image, slot_info = self._encode_one_reference(
                image=image,
                vae=vae,
                slot_index=slot_index,
                cache_active=cache_active,
                diagnostics=bool(diagnostics),
                stats=stats,
            )
            stats["slots"].append(slot_info)
            active_latents.append(latent)

            if first_reference_image is None:
                first_reference_image = final_image

        output_positive = positive
        output_negative = negative

        # Exact all-slots-bypassed behavior: leave both conditioning objects
        # untouched, including the reference_latents_method field.
        if active_latents:
            if apply_to in {"positive_and_negative", "positive_only"}:
                output_positive = _conditioning_set_reference_method(
                    output_positive,
                    reference_latents_method,
                )
                for latent in active_latents:
                    output_positive = _append_reference_latent(
                        output_positive,
                        latent,
                    )

            if apply_to in {"positive_and_negative", "negative_only"}:
                output_negative = _conditioning_set_reference_method(
                    output_negative,
                    reference_latents_method,
                )
                for latent in active_latents:
                    output_negative = _append_reference_latent(
                        output_negative,
                        latent,
                    )

        stats["active_reference_count"] = len(active_latents)
        stats["conditioning_unchanged"] = len(active_latents) == 0
        stats["cache_info"] = reference_latent_cache_info()

        if diagnostics:
            logging.info(
                "%s Reference Image Orchestrator: active_refs=%d, disabled=%d, "
                "empty=%d, hits=%d, misses=%d, inserts=%d, uncached_encodes=%d.",
                PROJECT_LOG_PREFIX,
                len(active_latents),
                stats["skipped_disabled_slots"],
                stats["skipped_empty_slots"],
                stats["cache_hits"],
                stats["cache_misses"],
                stats["cache_inserts"],
                stats["uncached_vae_encodes"],
            )

        diagnostics_json = json.dumps(stats, sort_keys=True, indent=2)
        return (
            output_positive,
            output_negative,
            vae,
            *_reference_image_outputs(kwargs, slot_count),
            diagnostics_json,
        )


NODE_CLASS_MAPPINGS = {
    "JLCFlux2ReferenceImageOrchestrator": JLCFlux2ReferenceImageOrchestrator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JLCFlux2ReferenceImageOrchestrator": (
        "\u2003JLC Flux2 Reference Image Orchestrator"
    ),
}
