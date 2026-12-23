"""Conditioning-delivered sampler wrappers for static FLUX.2 preparation.

OUTER_SAMPLE owns the working set and PREPARE_SAMPLING prepares eligible static
requests before native model loading. Conservative geometry, chain, sampler and
batch checks govern admission; exact runtime matching and existing inline
fallback preserve the native lifecycle.

Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
Concept and implementation by J. L. Córdova, with development assistance from
ChatGPT (OpenAI). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
Copyright (c) 2026 J. L. Córdova. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
import os
from functools import partial

import torch

import comfy.latent_formats
import comfy.patcher_extension as pe
import comfy.samplers

from .composition import JLCFlux2ComposedControl
from .constants import EXPECTED_FLUX2_LATENT_CHANNELS, EXPECTED_MASK_CHANNELS, PROJECT_LOG_PREFIX
from .control import JLCFlux2Control
from .hint_preparation import HINT_LATENT_CACHE, make_hint_request, prepare_hint_latent
from .inpaint_context_cache import (
    INPAINT_CONTEXT_CACHE,
    make_inpaint_context_cache_key,
    prepare_inpaint_context_tensors,
    speculative_inpaint_batch,
)
from .inpaint_control import JLCFlux2InpaintControl
from .prepared_conditioning import HINT, INPAINT, WORKING_SET_KEY, PreparedConditioning

WRAPPER_KEY = "jlc_flux2_controlnet.sampler_preparation"
_NATIVE_SAMPLER_FUNCTIONS = tuple(
    getattr(comfy.samplers.k_diffusion_sampling, f"sample_{name}")
    for name in comfy.samplers.KSAMPLER_NAMES
    if name not in {"dpm_fast", "dpm_adaptive"}
    and hasattr(comfy.samplers.k_diffusion_sampling, f"sample_{name}")
)


def _supports_geometry(model, model_options, noise, latent_image, sampler, latent_shapes):
    if (
        not callable(getattr(model, "get_model_object", None))
        or not callable(getattr(model, "get_additional_models_with_key", None))
        or not isinstance(model.get_model_object("latent_format"), comfy.latent_formats.Flux2)
        or noise.ndim != 4
        or noise.is_nested
        or latent_image is None
        or noise.shape != latent_image.shape
        or noise.shape[1] != EXPECTED_FLUX2_LATENT_CHANNELS
        or min(noise.shape) <= 0
        or (latent_shapes is not None and list(latent_shapes) != [noise.shape])
        or type(sampler) is not comfy.samplers.KSAMPLER
        or sampler.sampler_function not in _NATIVE_SAMPLER_FUNCTIONS
        or model.get_additional_models_with_key("multigpu")
        or model_options.get("multigpu_clones")
        or model_options.get("context_handler") is not None
        or "sampler_calc_cond_batch_function" in model_options
        or model_options.get("sampler_pre_cfg_function")
    ):
        return False

    for boundary, allowed in (
        (pe.WrappersMP.OUTER_SAMPLE, outer_sample),
        (pe.WrappersMP.PREPARE_SAMPLING, prepare_sampling),
        (pe.WrappersMP.SAMPLER_SAMPLE, None),
        (pe.WrappersMP.PREDICT_NOISE, None),
        (pe.WrappersMP.CALC_COND_BATCH, None),
    ):
        wrappers = pe.get_all_wrappers(boundary, model_options["transformer_options"])
        if any(wrapper is not allowed for wrapper in wrappers):
            return False
    return True


def outer_sample(executor, noise, latent_image, sampler, *args, **kwargs):
    """Own the prepared set for the exact native CFGGuider.sample options clone."""
    guider = getattr(executor, "class_obj", None)
    options = getattr(guider, "model_options", None)
    transformer = options.get("transformer_options") if isinstance(options, dict) else None
    if not isinstance(transformer, dict):
        return executor(noise, latent_image, sampler, *args, **kwargs)
    inherited = transformer.get(WORKING_SET_KEY)
    if inherited is not None and inherited.owner_options_id == id(options):
        return executor(noise, latent_image, sampler, *args, **kwargs)

    # A genuinely nested native call receives its own model-options dictionary.
    # Remove a parent handle even if the child's sampling path is ineligible.
    transformer.pop(WORKING_SET_KEY, None)
    working_set = None
    try:
        if os.getenv("JLC_FLUX2_DISABLE_SAMPLER_PREP") != "1" and _supports_geometry(
            getattr(guider, "model_patcher", None), options, noise, latent_image,
            sampler, kwargs.get("latent_shapes")
        ):
            working_set = PreparedConditioning(options, tuple(noise.shape[-2:]))
            transformer[WORKING_SET_KEY] = working_set
        return executor(noise, latent_image, sampler, *args, **kwargs)
    finally:
        if working_set is not None:
            working_set.close()
        transformer.pop(WORKING_SET_KEY, None)


def _configured_controls(conds):
    """Yield final configured children in native conditioning order."""
    controls = {}
    regional = set()
    for group in conds.values():
        for conditioning in group:
            control = conditioning.get("control")
            cropped = "area" in conditioning or conditioning.get("set_area_to_bounds")
            while isinstance(control, (JLCFlux2ComposedControl, JLCFlux2Control)):
                children = control.children if isinstance(control, JLCFlux2ComposedControl) else (control,)
                for child in children:
                    controls[id(child)] = child
                    if cropped:
                        regional.add(id(child))
                control = control.previous_controlnet
    for identity, child in controls.items():
        if identity not in regional and child.strength != 0.0 and child.vae is not None:
            yield child


def _stage_hint(working_set, control, width, height):
    hint = control.cond_hint_original
    # Batched hints use the accepted stateful native broadcasting path.
    if hint is None or hint.ndim != 4 or hint.shape[0] != 1:
        return
    args = control._hint_preparation_args(width, height)
    request = make_hint_request(**args)
    estimate = hint.shape[0] * EXPECTED_FLUX2_LATENT_CHANNELS * width * height * 8
    diagnostics = control.diagnostics_enabled

    def prepare():
        prepared = prepare_hint_latent(**args, diagnostics=diagnostics, request=request, admit=False)
        admit = None if prepared.hit else partial(
            HINT_LATENT_CACHE.put, request, prepared.latent, diagnostics=diagnostics
        )
        return (prepared.latent,), admit

    working_set.stage(HINT, request.key, estimate, prepare)


def _stage_inpaint(working_set, control, width, height):
    args = control._inpaint_preparation_args(width, height)
    batch = speculative_inpaint_batch(**args)
    if batch is None:
        return
    request = make_inpaint_context_cache_key(**args)
    # The mask may be singleton when the masked source has more than one image.
    estimate = batch * (EXPECTED_MASK_CHANNELS + EXPECTED_FLUX2_LATENT_CHANNELS) * width * height * 4
    diagnostics = control.diagnostics_enabled

    def prepare():
        cached = INPAINT_CONTEXT_CACHE.get(request, diagnostics=diagnostics)
        if cached is not None:
            return cached, None
        values = prepare_inpaint_context_tensors(**args)
        return values, partial(INPAINT_CONTEXT_CACHE.put, request, *values, diagnostics=diagnostics)

    working_set.stage(INPAINT, request.key, estimate, prepare, storage_dtype=torch.float32)


def prepare_sampling(executor, model, noise_shape, conds, *args, **kwargs):
    """Stage requests immediately before native discovery and joint model load."""
    model_options = kwargs.get("model_options", args[0] if args else None)
    transformer = model_options.get("transformer_options") if isinstance(model_options, dict) else None
    working_set = transformer.get(WORKING_SET_KEY) if isinstance(transformer, dict) else None
    if (
        working_set is not None
        and working_set.owner_options_id == id(model_options)
        and not working_set.started
        and not working_set.closed
        and len(noise_shape) == 4
        and tuple(noise_shape[-2:]) == working_set.geometry
    ):
        working_set.started = True
        height, width = working_set.geometry
        controls = tuple(_configured_controls(conds))
        for control in controls:
            _stage_hint(working_set, control, width, height)
            if isinstance(control, JLCFlux2InpaintControl):
                _stage_inpaint(working_set, control, width, height)
        if any(control.diagnostics_enabled for control in controls):
            logging.info(
                "%s Sampler-local preparation retained %d requests (%d bytes) before native model loading.",
                PROJECT_LOG_PREFIX, working_set.request_count, working_set.payload_bytes,
            )
    return executor(model, noise_shape, conds, *args, **kwargs)
