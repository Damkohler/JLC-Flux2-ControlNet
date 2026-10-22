"""
JLC Runtime VRAM Safety Gate - Experimental
-------------------------------------------

Purpose
-------
A non-invasive ComfyUI admission-control node that estimates sampling memory
pressure immediately before sampling. It does not load, unload, pin, offload,
or otherwise alter ComfyUI model-management state.

The node mirrors ComfyUI's current sampling preflight as closely as practical:
  * converts positive/negative CONDITIONING with comfy.sampler_helpers.convert_cond
  * calls comfy.sampler_helpers.estimate_memory for the MODEL + LATENT shape
  * adds additional-model inference requirements (for example ControlNet)
  * takes a current VRAM/RAM snapshot for diagnostics only
  * classifies the job against a user-configured VRAM reserve
  * optionally warns or blocks before the sampler starts

For FLUX/FLUX.2 reference conditioning, ComfyUI's model memory estimator already
accounts for reference_latents. This node also computes a second estimate with
reference_latents removed, allowing it to report the estimated incremental
reference-conditioning cost and, where mathematically possible, recommend a
uniform reference-image resize percentage.

This is deliberately an observer/gate. It never replaces ComfyUI Dynamic VRAM.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Iterable

import torch

import comfy.model_management as model_management
import comfy.sampler_helpers as sampler_helpers

try:
    import psutil
except Exception:  # pragma: no cover - ComfyUI normally depends on psutil.
    psutil = None


NODE_VERSION = "0.1.0"
PROJECT_LOG_PREFIX = "[JLC VRAM Gate]"

ACTION_MODES = [
    "report_only",
    "warn_on_pressure",
    "block_red",
    "block_amber_or_red",
]


def _bytes_to_mib(value: float | int | None) -> float | None:
    if value is None:
        return None
    return float(value) / (1024.0 ** 2)


def _bytes_to_gib(value: float | int | None) -> float | None:
    if value is None:
        return None
    return float(value) / (1024.0 ** 3)


def _fmt_gib(value: float | int | None) -> str:
    gib = _bytes_to_gib(value)
    if gib is None:
        return "n/a"
    return f"{gib:.2f} GiB"


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _conditioning_metadata(conditioning: Any) -> Iterable[dict[str, Any]]:
    """Yield metadata dicts from raw ComfyUI CONDITIONING."""
    if not isinstance(conditioning, (list, tuple)):
        return
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        metadata = item[1]
        if isinstance(metadata, dict):
            yield metadata


def _reference_latents_from_conditioning(conditioning: Any) -> list[torch.Tensor]:
    latents: list[torch.Tensor] = []
    for metadata in _conditioning_metadata(conditioning):
        refs = metadata.get("reference_latents")
        if refs is None:
            continue
        if torch.is_tensor(refs):
            refs = [refs]
        if isinstance(refs, (list, tuple)):
            for ref in refs:
                if torch.is_tensor(ref):
                    latents.append(ref)
    return latents


def _unique_tensors(tensors: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    """Deduplicate the same tensor object attached to more than one cond stream."""
    out: list[torch.Tensor] = []
    seen: set[int] = set()
    for tensor in tensors:
        key = id(tensor)
        if key in seen:
            continue
        seen.add(key)
        out.append(tensor)
    return out


def _spatial_units(tensor: torch.Tensor) -> int:
    """Mirror FLUX extra_conds_shapes: product of dimensions after B,C."""
    if tensor.ndim <= 2:
        return 0
    return int(math.prod(int(v) for v in tensor.shape[2:]))


def _strip_reference_latents(
    converted_conds: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Shallow-copy converted cond dicts and remove only native reference metadata."""
    stripped: dict[str, list[dict[str, Any]]] = {}
    for stream_name, items in converted_conds.items():
        new_items: list[dict[str, Any]] = []
        for item in items:
            copied = item.copy()
            copied.pop("reference_latents", None)
            copied.pop("reference_latents_method", None)
            new_items.append(copied)
        stripped[stream_name] = new_items
    return stripped


def _estimate_sampling_memory(
    model: Any,
    noise_shape: list[int],
    converted_conds: dict[str, list[dict[str, Any]]],
) -> tuple[float, float, float, list[Any]]:
    """Mirror ComfyUI's prepare_sampling estimator without loading any model."""
    memory_required, minimum_memory_required = sampler_helpers.estimate_memory(
        model,
        noise_shape,
        converted_conds,
    )

    additional_models, additional_inference_memory = (
        sampler_helpers.get_additional_models(
            converted_conds,
            model.model_dtype(),
        )
    )

    memory_required = float(memory_required) + float(additional_inference_memory)
    minimum_memory_required = float(minimum_memory_required) + float(
        additional_inference_memory
    )
    return (
        memory_required,
        minimum_memory_required,
        float(additional_inference_memory),
        additional_models,
    )


def _device_for_model(model: Any):
    device = getattr(model, "load_device", None)
    if device is None:
        device = model_management.get_torch_device()
    return device


def _memory_snapshot(model: Any) -> dict[str, Any]:
    device = _device_for_model(model)

    total_vram = None
    free_vram = None
    try:
        total_vram = int(model_management.get_total_memory(device))
    except Exception as exc:
        logging.debug("%s total VRAM query failed: %r", PROJECT_LOG_PREFIX, exc)

    try:
        free_vram = int(model_management.get_free_memory(device))
    except Exception as exc:
        logging.debug("%s free VRAM query failed: %r", PROJECT_LOG_PREFIX, exc)

    loaded_model_bytes = None
    try:
        loaded_model_bytes = int(model.loaded_size())
    except Exception:
        pass

    model_size_cached_bytes = None
    try:
        cached_size = int(getattr(model, "size", 0))
        if cached_size > 0:
            model_size_cached_bytes = cached_size
    except Exception:
        pass

    ram_total = None
    ram_available = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            ram_total = int(vm.total)
            ram_available = int(vm.available)
        except Exception:
            pass

    return {
        "device": str(device),
        "total_vram_bytes": total_vram,
        "free_vram_bytes": free_vram,
        "currently_used_vram_bytes": (
            None
            if total_vram is None or free_vram is None
            else max(0, int(total_vram) - int(free_vram))
        ),
        "model_loaded_weight_bytes": loaded_model_bytes,
        "model_size_cached_bytes": model_size_cached_bytes,
        "system_ram_total_bytes": ram_total,
        "system_ram_available_bytes": ram_available,
    }


def _reference_summary(
    model: Any,
    positive: Any,
    negative: Any,
) -> dict[str, Any]:
    pos_refs = _reference_latents_from_conditioning(positive)
    neg_refs = _reference_latents_from_conditioning(negative)
    unique_refs = _unique_tensors([*pos_refs, *neg_refs])

    unique_spatial = sum(_spatial_units(t) for t in unique_refs)
    effective_spatial = sum(_spatial_units(t) for t in pos_refs) + sum(
        _spatial_units(t) for t in neg_refs
    )
    latent_storage_bytes = sum(_tensor_nbytes(t) for t in unique_refs)

    downscale_ratio = None
    approx_source_megapixels = None
    try:
        latent_format = model.model.latent_format
        ratio = getattr(latent_format, "spacial_downscale_ratio", None)
        if ratio is not None:
            downscale_ratio = int(ratio)
            approx_source_megapixels = (
                float(unique_spatial) * float(downscale_ratio ** 2) / 1_000_000.0
            )
    except Exception:
        pass

    return {
        "positive_reference_count": len(pos_refs),
        "negative_reference_count": len(neg_refs),
        "unique_reference_count": len(unique_refs),
        "unique_reference_latent_shapes": [list(t.shape) for t in unique_refs],
        "unique_reference_latent_storage_bytes": latent_storage_bytes,
        "unique_reference_spatial_units": unique_spatial,
        "effective_reference_spatial_units_across_conditioning": effective_spatial,
        "latent_spatial_downscale_ratio": downscale_ratio,
        "approx_source_megapixels_from_latents": approx_source_megapixels,
    }


def _resize_recommendation(
    *,
    current_estimate: float,
    no_reference_estimate: float,
    budget: float,
) -> dict[str, Any] | None:
    """
    Estimate a uniform linear resize factor for all references.

    ComfyUI's FLUX memory estimate is linear in the reference latent spatial area.
    If the no-reference baseline fits inside the requested budget, the reference
    contribution can therefore be scaled by area. Width/height scale is sqrt(area).
    """
    if current_estimate <= budget:
        return None

    reference_delta = max(0.0, current_estimate - no_reference_estimate)
    if reference_delta <= 0.0:
        return {
            "possible": False,
            "reason": "estimator_reports_no_positive_reference_delta",
        }

    available_for_references = budget - no_reference_estimate
    if available_for_references <= 0.0:
        return {
            "possible": False,
            "reason": "no_reference_baseline_already_exceeds_budget",
        }

    area_factor = available_for_references / reference_delta
    if area_factor >= 1.0:
        return None
    if area_factor <= 0.0:
        return {
            "possible": False,
            "reason": "no_reference_budget_available",
        }

    linear_scale = math.sqrt(area_factor)
    return {
        "possible": True,
        "area_factor": float(area_factor),
        "linear_scale": float(linear_scale),
        "linear_scale_percent": float(linear_scale * 100.0),
        "linear_reduction_percent": float((1.0 - linear_scale) * 100.0),
    }


def _status_from_estimates(
    *,
    full_estimate: float,
    minimum_estimate: float,
    budget: float,
) -> tuple[str, str]:
    if minimum_estimate > budget:
        return (
            "RED",
            "Even ComfyUI's minimum sampling-memory estimate exceeds the "
            "configured safe VRAM budget.",
        )
    if full_estimate > budget:
        return (
            "AMBER",
            "ComfyUI's full/batched estimate exceeds the configured safe "
            "VRAM budget, while its minimum estimate still fits. Expect "
            "aggressive dynamic offloading, reduced batching, or severe slowdown.",
        )
    return (
        "GREEN",
        "Both ComfyUI sampling-memory estimates fit inside the configured "
        "safe VRAM budget.",
    )


def _build_report(data: dict[str, Any]) -> str:
    status = data["status"]
    status_reason = data["status_reason"]
    snapshot = data["snapshot"]
    refs = data["references"]
    estimates = data["estimates"]

    lines = [
        f"JLC Runtime VRAM Safety Gate v{NODE_VERSION}",
        f"STATUS: {status}",
        status_reason,
        "",
        (
            f"GPU {snapshot['device']}: total={_fmt_gib(snapshot['total_vram_bytes'])}, "
            f"free-now={_fmt_gib(snapshot['free_vram_bytes'])}"
        ),
        (
            f"Configured reserve={data['settings']['reserve_vram_mb']} MiB; "
            f"safe sampling budget={_fmt_gib(data['safe_budget_bytes'])}"
        ),
        (
            f"Comfy estimate (corrected): full/batched={_fmt_gib(estimates['corrected_full_bytes'])}, "
            f"minimum={_fmt_gib(estimates['corrected_minimum_bytes'])}; "
            f"multiplier={data['settings']['estimate_multiplier']:.3f}"
        ),
        (
            f"Raw Comfy estimate: full/batched={_fmt_gib(estimates['raw_full_bytes'])}, "
            f"minimum={_fmt_gib(estimates['raw_minimum_bytes'])}"
        ),
    ]

    if refs["unique_reference_count"] > 0:
        approx_mp = refs["approx_source_megapixels_from_latents"]
        approx_mp_text = "n/a" if approx_mp is None else f"{approx_mp:.2f} MP"
        lines.extend(
            [
                "",
                (
                    f"References: unique={refs['unique_reference_count']}, "
                    f"positive attachments={refs['positive_reference_count']}, "
                    f"negative attachments={refs['negative_reference_count']}"
                ),
                (
                    f"Reference latent spatial units={refs['unique_reference_spatial_units']:,}; "
                    f"approx source area={approx_mp_text}; "
                    f"CPU latent storage={_fmt_gib(refs['unique_reference_latent_storage_bytes'])}"
                ),
                (
                    f"Estimated reference contribution: "
                    f"full={_fmt_gib(estimates['reference_delta_full_corrected_bytes'])}, "
                    f"minimum={_fmt_gib(estimates['reference_delta_minimum_corrected_bytes'])}"
                ),
            ]
        )

        rec_green = data.get("resize_recommendation_for_green")
        rec_nonred = data.get("resize_recommendation_for_nonred")

        if rec_green and rec_green.get("possible"):
            lines.append(
                "Reference-only GREEN target: resize every reference to about "
                f"{rec_green['linear_scale_percent']:.1f}% of current width and height "
                f"(~{rec_green['linear_reduction_percent']:.1f}% linear reduction)."
            )
        elif status == "AMBER" and rec_green:
            lines.append(
                "Reference-only GREEN target is not possible: the non-reference "
                "baseline already exceeds the configured full/batched budget."
            )

        if status == "RED":
            if rec_nonred and rec_nonred.get("possible"):
                lines.append(
                    "Reference-only RED→AMBER target: resize every reference to about "
                    f"{rec_nonred['linear_scale_percent']:.1f}% of current width and height "
                    f"(~{rec_nonred['linear_reduction_percent']:.1f}% linear reduction)."
                )
            elif rec_nonred:
                lines.append(
                    "Reference-only RED recovery is not possible: even the "
                    "non-reference minimum estimate exceeds the configured budget. "
                    "Reduce target resolution/other conditioning pressure or lower the "
                    "configured reserve."
                )
    elif status != "GREEN":
        lines.extend(
            [
                "",
                "No native reference_latents were found, so a reference-resize "
                "recommendation cannot reduce this pressure.",
            ]
        )

    ram_available = snapshot.get("system_ram_available_bytes")
    if ram_available is not None:
        lines.append(
            f"System RAM available now={_fmt_gib(ram_available)} "
            "(diagnostic only)."
        )

    lines.extend(
        [
            "",
            "NOTE: free-now VRAM is a snapshot and is not the pass/fail criterion; "
            "ComfyUI may unload/offload models before sampling.",
            "This node does not change ComfyUI memory-management state.",
        ]
    )
    return "\n".join(lines)


class JLCRuntimeVRAMSafetyGate:
    """Non-invasive pre-sampling VRAM admission-control prototype."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "action": (
                    ACTION_MODES,
                    {
                        "default": "warn_on_pressure",
                        "tooltip": (
                            "report_only never warns/blocks; warn_on_pressure logs "
                            "AMBER/RED; block_red stops only RED; "
                            "block_amber_or_red also stops likely-thrashing AMBER jobs."
                        ),
                    },
                ),
                "reserve_vram_mb": (
                    "INT",
                    {
                        "default": 1536,
                        "min": 0,
                        "max": 16384,
                        "step": 128,
                        "tooltip": (
                            "VRAM deliberately kept outside the sampling-memory "
                            "budget for dynamic weight residency, allocator overhead, "
                            "and estimation error. This is a prototype calibration knob."
                        ),
                    },
                ),
                "estimate_multiplier": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.5,
                        "max": 3.0,
                        "step": 0.05,
                        "round": 0.01,
                        "tooltip": (
                            "Empirical correction applied to ComfyUI's own memory "
                            "estimate. Keep at 1.00 initially; raise only from measured "
                            "runs if ComfyUI systematically underestimates your workload."
                        ),
                    },
                ),
                "diagnostics": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Log the human-readable report. The JSON output is "
                            "always produced for later calibration."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = (
        "MODEL",
        "CONDITIONING",
        "CONDITIONING",
        "LATENT",
        "BOOLEAN",
        "STRING",
        "STRING",
    )
    RETURN_NAMES = (
        "model",
        "positive",
        "negative",
        "latent",
        "green",
        "report",
        "diagnostics_json",
    )
    FUNCTION = "evaluate"
    CATEGORY = "JLC Utilities"
    DESCRIPTION = (
        "Experimental non-invasive pre-sampling VRAM admission gate. Reuses "
        "ComfyUI's own sampling-memory estimator, reports native reference-latent "
        "cost, and can warn or stop before likely memory overflow/thrashing."
    )

    def evaluate(
        self,
        model,
        positive,
        negative,
        latent,
        action="warn_on_pressure",
        reserve_vram_mb=1536,
        estimate_multiplier=1.0,
        diagnostics=True,
    ):
        if not isinstance(latent, dict) or "samples" not in latent:
            raise ValueError(
                "JLC Runtime VRAM Safety Gate requires a LATENT containing 'samples'."
            )

        samples = latent["samples"]
        if not torch.is_tensor(samples):
            raise TypeError(
                "JLC Runtime VRAM Safety Gate expected latent['samples'] to be a tensor."
            )

        noise_shape = [int(v) for v in samples.shape]
        converted_conds = {
            "positive": sampler_helpers.convert_cond(positive),
            "negative": sampler_helpers.convert_cond(negative),
        }

        raw_full, raw_minimum, additional_inference, additional_models = (
            _estimate_sampling_memory(model, noise_shape, converted_conds)
        )

        stripped_conds = _strip_reference_latents(converted_conds)
        no_ref_full, no_ref_minimum, _, _ = _estimate_sampling_memory(
            model,
            noise_shape,
            stripped_conds,
        )

        multiplier = max(0.01, float(estimate_multiplier))
        corrected_full = raw_full * multiplier
        corrected_minimum = raw_minimum * multiplier
        corrected_no_ref_full = no_ref_full * multiplier
        corrected_no_ref_minimum = no_ref_minimum * multiplier

        snapshot = _memory_snapshot(model)
        total_vram = snapshot["total_vram_bytes"]
        if total_vram is None or total_vram <= 0:
            raise RuntimeError(
                "JLC Runtime VRAM Safety Gate could not determine total device memory."
            )

        reserve_bytes = max(0, int(reserve_vram_mb)) * 1024 * 1024
        safe_budget = max(0.0, float(total_vram) - float(reserve_bytes))

        status, status_reason = _status_from_estimates(
            full_estimate=corrected_full,
            minimum_estimate=corrected_minimum,
            budget=safe_budget,
        )

        references = _reference_summary(model, positive, negative)

        resize_green = _resize_recommendation(
            current_estimate=corrected_full,
            no_reference_estimate=corrected_no_ref_full,
            budget=safe_budget,
        )
        resize_nonred = _resize_recommendation(
            current_estimate=corrected_minimum,
            no_reference_estimate=corrected_no_ref_minimum,
            budget=safe_budget,
        )

        data: dict[str, Any] = {
            "node": "JLC Runtime VRAM Safety Gate",
            "node_version": NODE_VERSION,
            "status": status,
            "status_reason": status_reason,
            "green": status == "GREEN",
            "settings": {
                "action": str(action),
                "reserve_vram_mb": int(reserve_vram_mb),
                "estimate_multiplier": float(multiplier),
            },
            "latent_shape": noise_shape,
            "safe_budget_bytes": safe_budget,
            "snapshot": snapshot,
            "estimates": {
                "raw_full_bytes": raw_full,
                "raw_minimum_bytes": raw_minimum,
                "raw_no_reference_full_bytes": no_ref_full,
                "raw_no_reference_minimum_bytes": no_ref_minimum,
                "corrected_full_bytes": corrected_full,
                "corrected_minimum_bytes": corrected_minimum,
                "corrected_no_reference_full_bytes": corrected_no_ref_full,
                "corrected_no_reference_minimum_bytes": corrected_no_ref_minimum,
                "reference_delta_full_corrected_bytes": max(
                    0.0, corrected_full - corrected_no_ref_full
                ),
                "reference_delta_minimum_corrected_bytes": max(
                    0.0, corrected_minimum - corrected_no_ref_minimum
                ),
                "additional_model_inference_bytes": additional_inference,
                "additional_model_count": len(additional_models),
            },
            "references": references,
            "resize_recommendation_for_green": resize_green,
            "resize_recommendation_for_nonred": resize_nonred,
        }

        report = _build_report(data)
        diagnostics_json = json.dumps(data, sort_keys=True, indent=2)

        if diagnostics:
            if status == "GREEN" or action == "report_only":
                logging.info("%s\n%s", PROJECT_LOG_PREFIX, report)
            else:
                logging.warning("%s\n%s", PROJECT_LOG_PREFIX, report)

        should_block = (
            (action == "block_red" and status == "RED")
            or (action == "block_amber_or_red" and status in {"AMBER", "RED"})
        )

        if (
            not diagnostics
            and action == "warn_on_pressure"
            and status in {"AMBER", "RED"}
        ):
            logging.warning(
                "%s Admission warning: %s. Workflow allowed to continue.",
                PROJECT_LOG_PREFIX,
                status,
            )

        if should_block:
            raise RuntimeError(report)

        return (
            model,
            positive,
            negative,
            latent,
            status == "GREEN",
            report,
            diagnostics_json,
        )


NODE_CLASS_MAPPINGS = {
    "JLCRuntimeVRAMSafetyGate": JLCRuntimeVRAMSafetyGate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JLCRuntimeVRAMSafetyGate": (
        "\u2003JLC Runtime VRAM Safety Gate - Experimental"
    ),
}
