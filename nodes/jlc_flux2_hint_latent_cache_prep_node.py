"""
JLC Flux2 ControlNet Latents Cache - Deprecated
------------------------------------------------

- JLC Flux2 ControlNet
  - This node is part of the **JLC Flux2 ControlNet** package developed
    by **J. L. Córdova**.

  - Repository
    https://github.com/Damkohler/JLC-Flux2-ControlNet

- Node Lifecycle
  - This specialized preparation interface is deprecated and retained for
    existing workflow compatibility. New workflows should use ordinary
    automatic conditioning preparation for supported configurations, with
    Alternative C preparing eligible ControlNet and Inpaint requests at
    sampler entry. Use JLC Flux2 Conditioning Cache Prep when explicit
    preparation is desired.

- Node Purpose
  - The **JLC Flux2 ControlNet Latents Cache** node pre-populates the bounded,
    process-local CPU cache used for reusable FLUX.2 ControlNet hint latents.

  - It performs only the validated hint-preparation path:

        IMAGE -> BCHW control hint -> common_upscale(center) -> VAE encode
              -> FLUX.2 latent-format process_in -> bounded CPU cache

  - It does not execute the FLUX.2 base model, the ControlNet side model,
    residual composition, injection hooks, or sampling.

- Workflow Role
  - Use this node in a mutually exclusive cache-preparation branch before
    running the normal inference branch in the same ComfyUI server session.

  - The node is intentionally **not** an output node. A downstream lazy Switch,
    Group Controller, or equivalent execution gate must request this branch.
    When the prep branch is inactive, this node does not independently pull its
    image or VAE dependencies into the execution graph.

  - `IS_CHANGED` returns NaN so the cache side effect is refreshed whenever the
    prep branch is actually requested, even when the visible inputs are unchanged.

- Cache Contract
  - Cached tensors are detached, contiguous CPU tensors keyed from the final
    control-hint tensor, target latent geometry, VAE identity, preprocessing
    callable, interpolation/crop contract, and FLUX.2 latent format.

  - `width` and `height` are user-facing output pixel dimensions. They replace
    the previous LATENT input and are converted internally to target latent
    geometry using the active VAE compression ratio.

  - The first IMAGE is returned unchanged for workflow routing.
    `cache_set` is True when all active connected slots are either cache hits
    or successful inserts. `cache_report` summarizes hits, misses, inserts,
    skips, entry count, and total cached CPU bytes.

- Attribution & License
  - Concept and implementation by **J. L. Córdova**
    with development assistance from **ChatGPT (OpenAI)** and **Claude Code (Anthropic)**.

  - Built for interoperability with:
    https://github.com/comfyanonymous/ComfyUI

  - Copyright (c) 2026 J. L. Córdova
  - Released under the **MIT License**.

- Current Behavior
  - The shared hint request and persistent cache remain supported independently
    of this deprecated interface.
  - SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from ..jlc_flux2_controlnet_versions import JLC_FLUX2_CONTROLNET_VERSION

import logging
from typing import Iterable

import torch

import comfy.controlnet
import comfy.latent_formats

from ..jlc_flux2_controlnet.constants import PROJECT_LOG_PREFIX
from ..jlc_flux2_controlnet.hint_latent_cache import (
    HINT_LATENT_CACHE,
    clear_hint_latent_cache,
    hint_latent_cache_info,
)

from ..jlc_flux2_controlnet.hint_preparation import prepare_hint_latent


MANIFEST = {
    "name": "JLC Flux2 ControlNet Latents Cache - Deprecated",
    "version": JLC_FLUX2_CONTROLNET_VERSION,
    "author": "J. L. Córdova",
    "status": "deprecated",
    "description": (
        "Deprecated specialized preparation interface retained for existing "
        "workflows. Prefer automatic preparation in supported configurations "
        "(Alternative C for eligible ControlNet and Inpaint requests), or "
        "JLC Flux2 Conditioning Cache Prep for explicit preparation. "
        "Pre-populates the bounded CPU cache for reusable FLUX.2 ControlNet "
        "hint latents without executing the base model, ControlNet side model, "
        "or sampler. The node is branch-driven rather than an independent "
        "output sink, allowing a lazy Switch or Group Controller to suppress "
        "the inactive preparation path."
        " The shared hint request and persistent cache remain supported independently"
        " of this deprecated interface."
    ),
    "base_package_version": JLC_FLUX2_CONTROLNET_VERSION,
    "license": "MIT",
    "node_ids": (
        "JLCFlux2HintLatentCachePrep",
    ),
}

_FLUX2_CONTROL_COMPRESSION_RATIO = 1
_MAX_HINT_SLOTS = 4


def _image_to_control_hint(image: torch.Tensor) -> torch.Tensor:
    """Convert ComfyUI IMAGE layout to the ControlBase cond_hint layout.

    ComfyUI IMAGE tensors are normally BHWC. ControlBase.set_cond_hint receives
    BCHW. The runtime apply path uses the BCHW form as cond_hint_original, so the
    prep node must do the same before building the cache key.
    """

    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(
            "JLC Flux2 Hint Latent Cache Prep expected each IMAGE input to be a rank-4 tensor."
        )

    # Standard ComfyUI IMAGE layout: B,H,W,C.
    if image.shape[-1] in (1, 3, 4):
        return image.movedim(-1, 1).contiguous()

    # Defensive support for already-channel-first tensors supplied by custom nodes.
    if image.shape[1] in (1, 3, 4):
        return image.contiguous()

    # Prefer ComfyUI IMAGE semantics when the layout is ambiguous.
    return image.movedim(-1, 1).contiguous()


def _default_control_preprocess_callable():
    """Return the same identity preprocess callable shape used by ControlBase."""

    return comfy.controlnet.ControlBase().preprocess_image


def _default_control_upscale_algorithm() -> str:
    return str(comfy.controlnet.ControlBase().upscale_algorithm)


def _validate_target_geometry(width: int, height: int, compression_ratio: int) -> tuple[int, int, int, int]:
    pixel_width = int(width)
    pixel_height = int(height)
    ratio = max(1, int(compression_ratio))

    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError("JLC Flux2 Hint Latent Cache Prep requires width and height > 0.")

    if pixel_width % ratio != 0 or pixel_height % ratio != 0:
        raise ValueError(
            "JLC Flux2 Hint Latent Cache Prep width/height must be divisible by "
            f"the active VAE compression ratio ({ratio}). Got width={pixel_width}, height={pixel_height}."
        )

    expected_w = pixel_width // ratio
    expected_h = pixel_height // ratio
    return expected_w, expected_h, pixel_width, pixel_height


def _iter_slots(
    slot_count: int,
    control_image_1: torch.Tensor,
    control_image_2: torch.Tensor | None,
    control_image_3: torch.Tensor | None,
    control_image_4: torch.Tensor | None,
) -> Iterable[tuple[int, torch.Tensor]]:
    images = (control_image_1, control_image_2, control_image_3, control_image_4)
    active = max(1, min(_MAX_HINT_SLOTS, int(slot_count)))
    for index, image in enumerate(images[:active], start=1):
        if image is not None:
            yield index, image


class JLCFlux2HintLatentCachePrep:
    """Pre-warm the shared CPU hint-latent cache for one to four hints.

    This node always prepares when its workflow branch executes. Use a
    downstream lazy Switch / Group Controller branch to decide whether the prep
    path or the inference path should run.
    """

    DEPRECATED = True
    DESCRIPTION = (
        "Deprecated specialized hint-latent preparation for existing workflows. "
        "Prepares one to four hints in the persistent CPU cache. Prefer automatic "
        "preparation (Alternative C for eligible hint and inpaint requests) or JLC "
        "Flux2 Conditioning Cache Prep for explicit preparation."
    )
    CATEGORY = "JLC Flux2 ControlNet/Deprecated"
    SEARCH_ALIASES = [
        "hint latent cache",
        "legacy ControlNet cache",
    ]
    FUNCTION = "prepare"
    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING")
    RETURN_NAMES = ("control_image_1", "cache_set", "cache_report")
    OUTPUT_TOOLTIPS = (
        "Active control image passed through for downstream use.",
        "Whether the requested persistent preparation completed successfully.",
        "JSON report of preparation, cache hits and admission results.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE", {"tooltip": "VAE used to encode the conditioning image latents."}),
                "control_image_1": ("IMAGE", {"tooltip": "Control hint image for this slot. Resized to sampling geometry when prepared."}),
                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": 16384,
                        "step": 16,
                        "tooltip": "Final output/image width used by the inference latent. Hint images may differ and will be resized to this width before VAE encoding.",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 16,
                        "max": 16384,
                        "step": 16,
                        "tooltip": "Final output/image height used by the inference latent. Hint images may differ and will be resized to this height before VAE encoding.",
                    },
                ),
                "slot_count": (
                    "INT",
                    {"tooltip": "Number of active image slots. Higher slots are ignored.",
                        "default": 4,
                        "min": 1,
                        "max": _MAX_HINT_SLOTS,
                        "step": 1,
                    },
                ),
                "clear_before_prepare": ("BOOLEAN", {"tooltip": "Clear the corresponding shared persistent cache before preparing the requested entries.", "default": False}),
                "diagnostics": ("BOOLEAN", {"tooltip": "Enable detailed preparation and cache diagnostics in the server log.", "default": True}),
            },
            "optional": {
                "control_image_2": ("IMAGE", {"tooltip": "Control hint image for this slot. Resized to sampling geometry when prepared."}),
                "control_image_3": ("IMAGE", {"tooltip": "Control hint image for this slot. Resized to sampling geometry when prepared."}),
                "control_image_4": ("IMAGE", {"tooltip": "Control hint image for this slot. Resized to sampling geometry when prepared."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def prepare(
        self,
        vae,
        control_image_1,
        width=1024,
        height=1024,
        slot_count=4,
        clear_before_prepare=False,
        diagnostics=True,
        control_image_2=None,
        control_image_3=None,
        control_image_4=None,
    ):
        if clear_before_prepare:
            clear_hint_latent_cache(diagnostics=bool(diagnostics))

        if vae is None:
            raise ValueError(
                "JLC Flux2 Hint Latent Cache Prep requires a VAE so it can encode control hints."
            )

        if not HINT_LATENT_CACHE.is_enabled():
            report = "JLC Flux2 hint-latent cache is disabled or has zero capacity; prep skipped."
            if diagnostics:
                logging.info("%s %s", PROJECT_LOG_PREFIX, report)
            return (control_image_1, False, report)

        compression_ratio = _FLUX2_CONTROL_COMPRESSION_RATIO * int(
            vae.spacial_compression_encode()
        )
        expected_w, expected_h, _, _ = _validate_target_geometry(
            int(width),
            int(height),
            compression_ratio,
        )

        latent_format = comfy.latent_formats.Flux2()
        preprocess_image = _default_control_preprocess_callable()
        upscale_algorithm = _default_control_upscale_algorithm()

        prepared = 0
        hits = 0
        misses = 0
        inserted = 0
        skipped = 0

        for slot_index, image in _iter_slots(
            slot_count,
            control_image_1,
            control_image_2,
            control_image_3,
            control_image_4,
        ):
            result = prepare_hint_latent(
                _image_to_control_hint(image),
                target_latent_width=expected_w,
                target_latent_height=expected_h,
                vae=vae,
                control_compression_ratio=_FLUX2_CONTROL_COMPRESSION_RATIO,
                preprocess_image=preprocess_image,
                interpolation=upscale_algorithm,
                latent_format=latent_format,
                diagnostics=bool(diagnostics),
            )
            if result.hit:
                hits += 1
                prepared += 1
                continue

            misses += 1
            if result.inserted:
                inserted += 1
                prepared += 1
            else:
                skipped += 1
                if diagnostics and result.request is not None:
                    logging.info(
                        "%s Hint-latent prep slot %d cache insert skipped; key=%s.",
                        PROJECT_LOG_PREFIX,
                        slot_index,
                        result.request.short_key,
                    )

        info = hint_latent_cache_info()
        report = (
            "JLC Flux2 hint-latent prep complete: "
            f"prepared={prepared}, hits={hits}, misses={misses}, inserted={inserted}, "
            f"skipped={skipped}, cache_entries={info['entry_count']}, "
            f"total_bytes={info['total_bytes']}."
        )
        if diagnostics:
            logging.info("%s %s", PROJECT_LOG_PREFIX, report)
        cache_set = prepared > 0 and skipped == 0
        return (control_image_1, bool(cache_set), report)
