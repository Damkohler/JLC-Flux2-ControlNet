"""Shared node-level controls for independent persistent CPU cache services.

Concept and implementation by J. L. Córdova, with development assistance from
ChatGPT (OpenAI) and Claude Code (Anthropic). Copyright (c) 2026 J. L. Córdova. MIT License.

Explicit node execution may configure or clear its own shared persistent cache
domain. Default inherit uses current server policy, initially 32 entries and
256 MiB. Zero limits or disabled retention leave eligible automatic preparation
and runtime fallback available.

ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
SPDX-License-Identifier: MIT
"""

import logging

from ..jlc_flux2_controlnet.constants import PROJECT_LOG_PREFIX


def cache_control_inputs(domain: str):
    """Return optional widgets with identical defaults for either domain."""
    preparation = (
        "Active references are still encoded when needed."
        if domain == "reference-latent"
        else "Automatic preparation and runtime fallback continue."
    )
    return {
        "override_cache_settings": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    f"Apply the displayed settings to the shared CPU {domain} cache "
                    "when this node executes. Off (default) inherits the current "
                    "server policy, initially 32 entries and 256 MiB. Clearing is independent."
                ),
            },
        ),
        "cache_enabled": (
            "BOOLEAN",
            {
                "default": True,
                "tooltip": (
                    f"With override enabled, allow persistent reuse in the shared {domain} "
                    f"cache (default on). Off clears and disables retention. {preparation}"
                ),
            },
        ),
        "cache_max_entries": (
            "INT",
            {
                "default": 32,
                "min": 0,
                "max": 256,
                "step": 1,
                "tooltip": (
                    f"With override enabled, maximum entries in the shared {domain} "
                    "cache (default 32). Least recently used entries are evicted. "
                    "Zero disables persistent retention."
                ),
            },
        ),
        "cache_max_cpu_mb": (
            "INT",
            {
                "default": 256,
                "min": 0,
                "max": 4096,
                "step": 16,
                "tooltip": (
                    f"With override enabled, maximum retained CPU payload in the shared "
                    f"{domain} cache in MiB (1 MiB = 1,048,576 bytes; default 256). "
                    "Zero disables retention. Other caches, GPU memory and the "
                    "prepared values of a running sampler are independent."
                ),
            },
        ),
        "clear_cache_before_run": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    f"Clear the shared {domain} cache when this node actually executes, "
                    "before optional early preparation (default off). Works in inherit mode. A "
                    "cached node output may skip this action."
                ),
            },
        ),
    }


def apply_cache_controls(
    cache,
    domain: str,
    *,
    override_cache_settings: bool,
    cache_enabled: bool,
    cache_max_entries: int,
    cache_max_cpu_mb: int,
    clear_cache_before_run: bool,
    diagnostics: bool,
):
    """Apply an explicit policy action to exactly the supplied shared cache."""
    if override_cache_settings:
        max_entries = max(0, int(cache_max_entries))
        max_cpu_bytes = max(0, int(cache_max_cpu_mb)) * 1024 * 1024

    if clear_cache_before_run:
        cache.clear(reason="node_clear_before_run", diagnostics=bool(diagnostics))
    if override_cache_settings:
        cache.configure(
            max_entries=max_entries,
            max_cpu_bytes=max_cpu_bytes,
            enabled=bool(cache_enabled),
            diagnostics=bool(diagnostics),
        )

    if diagnostics:
        info = cache.info()
        effective_enabled = (
            info["enabled"] and info["max_entries"] > 0 and info["max_cpu_bytes"] > 0
        )
        logging.info(
            "%s Shared %s cache policy: %s, enabled=%s, effective_enabled=%s, "
            "max_entries=%d, max_cpu_bytes=%d, clear_requested=%s.",
            PROJECT_LOG_PREFIX,
            domain,
            "overridden" if override_cache_settings else "inherited",
            info["enabled"],
            effective_enabled,
            info["max_entries"],
            info["max_cpu_bytes"],
            bool(clear_cache_before_run),
        )
