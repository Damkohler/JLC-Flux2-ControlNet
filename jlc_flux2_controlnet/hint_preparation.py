"""Prepare a static BCHW control hint without binding a side model.

Identifies static requests by hint, VAE, preprocessing and geometry; runs exact
resize, encode and latent conversion, with optional persistent CPU admission.
The result is usable without binding the side model.

Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
Concept and implementation by J. L. Córdova, with development assistance from
ChatGPT (OpenAI) and Claude Code (Anthropic). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
Copyright (c) 2026 J. L. Córdova. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

import torch

import comfy.model_management
import comfy.utils

from .constants import PROJECT_LOG_PREFIX
from .hint_latent_cache import (
    HINT_LATENT_CACHE,
    HintLatentCacheKey,
    make_hint_latent_cache_key,
)


@dataclass(frozen=True)
class PreparedHint:
    latent: torch.Tensor
    request: HintLatentCacheKey | None
    hit: bool
    inserted: bool


def make_hint_request(
    image, *, target_latent_width, target_latent_height, vae,
    control_compression_ratio, interpolation, preprocess_image, latent_format,
) -> HintLatentCacheKey:
    compression = control_compression_ratio * vae.spacial_compression_encode()
    return make_hint_latent_cache_key(
        image=image,
        target_latent_width=target_latent_width,
        target_latent_height=target_latent_height,
        target_pixel_width=target_latent_width * compression,
        target_pixel_height=target_latent_height * compression,
        vae=vae,
        preprocess_image=preprocess_image,
        interpolation=interpolation,
        resize_mode="common_upscale",
        crop_mode="center",
        latent_format=latent_format,
    )


def encode_with_vae(vae, pixels):
    """Encode during sampling, then restore the models that ComfyUI moved aside.

    Without dynamic VRAM, ComfyUI refills all free GPU memory with weights unless
    it is told what to leave. Sampling would then spill into shared memory, so
    leave as much as was free before.
    """
    management = comfy.model_management
    loaded_models = management.loaded_models(only_currently_used=True)
    leave_free = max((
        management.get_free_memory(model.load_device) - management.extra_reserved_memory()
        for model in loaded_models if not model.is_dynamic()
    ), default=0)
    try:
        return vae.encode(pixels)
    finally:
        management.load_models_gpu(loaded_models, memory_required=max(0, leave_free))


def prepare_hint_latent(
    image: torch.Tensor,
    *,
    target_latent_width: int,
    target_latent_height: int,
    vae,
    control_compression_ratio: int,
    interpolation: str,
    preprocess_image,
    latent_format,
    diagnostics: bool,
    seen_requests: set[str] | None = None,
    request: HintLatentCacheKey | None = None,
    admit: bool = True,
) -> PreparedHint | None:
    """Return a usable hint. With seen_requests, only attempt each enabled key once."""
    cache_enabled = HINT_LATENT_CACHE.is_enabled()
    if not cache_enabled and seen_requests is not None:
        return None
    compression = control_compression_ratio * vae.spacial_compression_encode()
    pixel_width = target_latent_width * compression
    pixel_height = target_latent_height * compression
    if cache_enabled:
        if request is None:
            request = make_hint_request(
                image,
                target_latent_width=target_latent_width,
                target_latent_height=target_latent_height,
                vae=vae,
                control_compression_ratio=control_compression_ratio,
                interpolation=interpolation,
                preprocess_image=preprocess_image,
                latent_format=latent_format,
            )
        if seen_requests is not None:
            if request.key in seen_requests:
                return None
            seen_requests.add(request.key)
        cached = HINT_LATENT_CACHE.get(request, diagnostics=diagnostics)
        if cached is not None:
            return PreparedHint(cached, request, hit=True, inserted=False)
        if diagnostics:
            logging.info(
                "%s Hint-latent cache miss: encoding control image; key=%s.",
                PROJECT_LOG_PREFIX,
                request.short_key,
            )

    hint = comfy.utils.common_upscale(image, pixel_width, pixel_height, interpolation, "center")
    hint = preprocess_image(hint)
    hint = encode_with_vae(vae, hint.movedim(1, -1))
    if latent_format is not None:
        hint = latent_format.process_in(hint)

    inserted = admit and request is not None and HINT_LATENT_CACHE.put(
        request, hint, diagnostics=diagnostics
    )
    return PreparedHint(hint, request, hit=False, inserted=inserted)


def warm_control_hint(control, geometry: tuple[int, int], seen_requests: set[str]) -> None:
    """Warm one configured child without touching its runtime or model state."""
    if control.strength == 0.0 or control.vae is None or control.cond_hint_original is None:
        return
    width, height = geometry
    prepare_hint_latent(
        **control._hint_preparation_args(width, height),
        diagnostics=control.diagnostics_enabled,
        seen_requests=seen_requests,
    )
